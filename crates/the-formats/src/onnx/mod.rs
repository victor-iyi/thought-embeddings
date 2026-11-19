//! The ONNX graph builder and its checker.
//!
//! The protobuf is written by hand, fields in tag order, so the bytes equal those of a generated encoder. The
//! checker decodes a `ModelProto`, then checks that every value is defined once and before it is read, that every
//! operator is one this crate knows, and infers every value's type and shape (with named dynamic axes) through the
//! graph, so a graph output whose declared shape disagrees is caught.

mod builder;
mod decode;
mod encode;
mod infer;
mod model;
mod wire;

use std::collections::BTreeMap;

pub use builder::{Builder, Value};

use crate::{Contents, Dtype, FormatKind, FormatsError, TensorInfo, TensorView};

/// The operators the checker infers shapes for, and so the only ones it accepts (default domain).
pub const OPERATORS: [&str; 27] = [
  "Add",
  "Cast",
  "Concat",
  "Conv",
  "Cos",
  "Div",
  "Gather",
  "Gelu",
  "Identity",
  "LayerNormalization",
  "Less",
  "MatMul",
  "Mul",
  "Neg",
  "Range",
  "ReduceSum",
  "Reshape",
  "Shape",
  "Sin",
  "Softmax",
  "Split",
  "Sqrt",
  "Squeeze",
  "Sub",
  "Transpose",
  "Unsqueeze",
  "Where",
];

/// One dimension of a value's shape.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Dim {
  /// A fixed size.
  Fixed(i64),
  /// A named dynamic axis (`batch`, `length`): every dimension with the name has the same size.
  Param(String),
  /// A size nothing determines.
  Unknown,
}

impl Dim {
  /// A named dynamic axis.
  #[must_use]
  pub fn param(name: &str) -> Self {
    Self::Param(name.to_owned())
  }
}

/// An attribute of a node.
#[derive(Clone, Debug, PartialEq)]
pub struct Attribute {
  /// Its name (`axis`, `perm`).
  pub name: String,
  /// Its value.
  pub value: AttrValue,
}

impl Attribute {
  /// An integer attribute.
  #[must_use]
  pub fn int(name: &str, value: i64) -> Self {
    Self {
      name: name.to_owned(),
      value: AttrValue::Int(value),
    }
  }

  /// A float attribute.
  #[must_use]
  pub fn float(name: &str, value: f32) -> Self {
    Self {
      name: name.to_owned(),
      value: AttrValue::Float(value),
    }
  }

  /// A list-of-integers attribute.
  #[must_use]
  pub fn ints(name: &str, values: &[i64]) -> Self {
    Self {
      name: name.to_owned(),
      value: AttrValue::Ints(values.to_vec()),
    }
  }

  /// A string attribute.
  #[must_use]
  pub fn string(name: &str, value: &str) -> Self {
    Self {
      name: name.to_owned(),
      value: AttrValue::Str(value.to_owned()),
    }
  }
}

/// The value of an attribute.
#[derive(Clone, Debug, PartialEq)]
pub enum AttrValue {
  /// An integer.
  Int(i64),
  /// A float.
  Float(f32),
  /// A list of integers.
  Ints(Vec<i64>),
  /// A string.
  Str(String),
  /// A kind this crate neither writes nor uses (a tensor, a graph, a list of floats), by its `AttributeType`.
  Unsupported(i64),
}

/// A graph input or output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValueInfo {
  /// Its name.
  pub name: String,
  /// Its element type, lowercase (`f32`, `bool`), or the ONNX type number for one with no [`Dtype`].
  pub dtype: String,
  /// Its dimensions; `None` when the rank is not declared.
  pub dims: Option<Vec<Dim>>,
}

/// What a graph holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphInfo {
  /// The model's IR version.
  pub ir_version: i64,
  /// The default domain's opset.
  pub opset: i64,
  /// The producer's name.
  pub producer: String,
  /// The graph's name.
  pub name: String,
  /// The graph inputs, in order.
  pub inputs: Vec<ValueInfo>,
  /// The graph outputs, in order.
  pub outputs: Vec<ValueInfo>,
  /// How many nodes there are.
  pub nodes: usize,
  /// How many nodes use each operator.
  pub operators: BTreeMap<String, usize>,
  /// How many initializers there are.
  pub initializers: usize,
}

/// A constant tensor of a graph, borrowed from the file's bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Initializer<'a> {
  /// Its name.
  pub name: String,
  /// Its element type.
  pub dtype: Dtype,
  /// Its dimensions.
  pub shape: Vec<u64>,
  /// Its `raw_data`.
  pub bytes: &'a [u8],
}

impl Initializer<'_> {
  /// The initializer as a tensor view.
  #[must_use]
  pub fn view(&self) -> TensorView<'_> {
    TensorView {
      name: &self.name,
      dtype: self.dtype,
      shape: &self.shape,
      bytes: self.bytes,
    }
  }
}

/// Checks the ONNX model in `bytes`: its structure, its operators, and the types and shapes through its graph.
///
/// # Errors
///
/// [`FormatsError::Malformed`] for bytes that are not a `ModelProto`, [`FormatsError::UndefinedValue`] for a value
/// read before anything defines it, [`FormatsError::UnknownOperator`] for an operator outside [`OPERATORS`], and
/// [`FormatsError::Graph`] for a value defined twice, a wrong number of inputs, or types or shapes that disagree
/// (with each other, or with a declared output).
///
/// # Examples
///
/// ```
/// use the_formats::Dtype;
/// use the_formats::onnx::{self, Builder, Dim};
///
/// # fn main() -> Result<(), the_formats::FormatsError> {
/// let mut graph = Builder::new(20, 9);
/// let x = graph.input("x", Dtype::F32, &[Dim::param("batch"), Dim::Fixed(4)]);
/// let y = graph.node("Neg", &[&x], 1, &[]);
/// graph.output(&y[0], "y");
///
/// let mut bytes = Vec::new();
/// graph.finish(&mut bytes)?;
/// let info = onnx::check(&bytes)?;
///
/// assert_eq!(info.outputs[0].dims, Some(vec![Dim::param("batch"), Dim::Fixed(4)]), "the shape is inferred");
/// # Ok(())
/// # }
/// ```
pub fn check(bytes: &[u8]) -> Result<GraphInfo, FormatsError> {
  let model = decode::model(bytes)?;
  let inferred = infer::graph(&model)?;

  for output in &model.outputs {
    let at = || format!("graph output `{}`", output.name);
    let Some(found) = inferred.get(output.name.as_str()) else {
      return Err(FormatsError::UndefinedValue {
        reader: "graph output".into(),
        value: output.name.clone(),
      });
    };

    if output.elem != 0 && found.elem != 0 && output.elem != found.elem {
      return Err(FormatsError::graph(
        at(),
        format!(
          "declared {} but computed {}",
          elem_name(output.elem),
          elem_name(found.elem)
        ),
      ));
    }

    if let (Some(declared), Some(computed)) = (&output.dims, &found.dims)
      && !infer::compatible(declared, computed)
    {
      return Err(FormatsError::graph(
        at(),
        format!("declared shape {declared:?} but computed {computed:?}"),
      ));
    }
  }

  Ok(model.info())
}

/// The initializers of the ONNX model in `bytes`, borrowed from it, in file order.
///
/// # Errors
///
/// [`FormatsError::Malformed`] for bytes that are not a `ModelProto`, and [`FormatsError::Tensor`] for an
/// initializer whose values are not in `raw_data`, or whose type has no [`Dtype`].
pub fn initializers(bytes: &[u8]) -> Result<Vec<Initializer<'_>>, FormatsError> {
  decode::model(bytes)?
    .initializers
    .into_iter()
    .map(|init| {
      let dtype = elem_dtype(init.elem).ok_or_else(|| {
        FormatsError::tensor(&init.name, format!("element type {} has no view", elem_name(init.elem)))
      })?;
      let Some((raw, _)) = init.raw else {
        return Err(FormatsError::tensor(&init.name, "its values are not in `raw_data`"));
      };
      let shape = init
        .dims
        .iter()
        .map(|&dim| u64::try_from(dim))
        .collect::<Result<Vec<_>, _>>();
      let shape = shape.map_err(|_| FormatsError::tensor(&init.name, "a negative dimension"))?;
      let view = TensorView {
        name: &init.name,
        dtype,
        shape: &shape,
        bytes: raw,
      };
      view.validate()?;

      Ok(Initializer {
        name: init.name,
        dtype,
        shape,
        bytes: raw,
      })
    })
    .collect()
}

/// What `inspect` reports: the graph, the initializers as tensors, the metadata properties; nothing is checked
/// beyond decoding.
pub(crate) fn contents(bytes: &[u8]) -> Result<Contents, FormatsError> {
  let model = decode::model(bytes)?;
  let graph = Some(model.info());
  let tensors = model
    .initializers
    .iter()
    .map(|init| TensorInfo {
      name: init.name.clone(),
      dtype: elem_name(init.elem),
      shape: init.dims.iter().map(|&dim| u64::try_from(dim).unwrap_or(0)).collect(),
      offset: init.raw.map_or(0, |(_, offset)| offset as u64),
      len: init.raw.map_or(0, |(raw, _)| raw.len() as u64),
      param_id: None,
    })
    .collect();

  Ok(Contents {
    format: FormatKind::Onnx,
    tensors,
    metadata: model.metadata.into_iter().collect(),
    graph,
    entries: Vec::new(),
  })
}

/// The ONNX `TensorProto.DataType` of a dtype.
pub(crate) const fn elem_code(dtype: Dtype) -> i64 {
  match dtype {
    Dtype::F32 => 1,
    Dtype::U8 => 2,
    Dtype::I8 => 3,
    Dtype::I16 => 5,
    Dtype::I32 => 6,
    Dtype::I64 => 7,
    Dtype::Bool => 9,
    Dtype::F16 => 10,
    Dtype::F64 => 11,
    Dtype::Bf16 => 16,
  }
}

/// The dtype of an ONNX element type, if it has one.
pub(crate) fn elem_dtype(code: i64) -> Option<Dtype> {
  Dtype::ALL.into_iter().find(|&dtype| elem_code(dtype) == code)
}

/// The lowercase name of an ONNX element type: a dtype's name, or `onnx<code>` for any other.
pub(crate) fn elem_name(code: i64) -> String {
  elem_dtype(code).map_or_else(|| format!("onnx{code}"), |dtype| dtype.name().to_owned())
}
