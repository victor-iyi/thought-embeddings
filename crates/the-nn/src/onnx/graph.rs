//! The graph an export builds: the ONNX builder, the module's tensors by path, the scope of the module being emitted,
//! the constants its nodes share, and the first error met.

use std::collections::{BTreeMap, HashMap};
use std::io::Write;

use burn::tensor::Tensor;
use the_formats::Dtype;
use the_formats::onnx::{Attribute, Builder, OpType, Value};

use super::OnnxError;
use crate::error::NnError;
use crate::precision::LN_EPSILON;
use crate::weights::OwnedTensor;

/// The ONNX element type of `f32`, for `Cast`.
pub(crate) const FLOAT: i64 = 1;

/// An ONNX graph being emitted, module by module.
///
/// A module's parameters are read from the tensors the graph was made with, by path: the scope of the module being
/// emitted, then the field. Like the builder below it, the graph keeps going after an error and reports the first
/// one from [`finish`](Self::finish), so an [`Emit`](super::Emit) implementation returns values, never a `Result`.
#[derive(Debug)]
pub struct Graph<'a> {
  /// The builder the nodes go into.
  builder: Builder,
  /// The model's tensors on the host, by path.
  tensors: &'a BTreeMap<String, OwnedTensor>,
  /// The path of the module being emitted, one segment per field.
  scope: Vec<String>,
  /// Constants already added, by name, so each is one initializer however many nodes read it.
  constants: HashMap<String, Value>,
  /// The first error met.
  error: Option<NnError>,
}

impl<'a> Graph<'a> {
  /// An empty graph over `tensors` (the model's, by path) at `opset` and IR version `ir_version`, its scope `root`.
  #[must_use]
  pub fn new(opset: i64, ir_version: i64, tensors: &'a BTreeMap<String, OwnedTensor>, root: &str) -> Self {
    Self {
      builder: Builder::new(opset, ir_version),
      tensors,
      scope: root
        .split('.')
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .collect(),
      constants: HashMap::new(),
      error: None,
    }
  }

  /// The builder, for graph inputs, outputs and metadata.
  pub const fn builder(&mut self) -> &mut Builder {
    &mut self.builder
  }

  /// Records `error` when it is the first one.
  pub fn fail(&mut self, error: impl Into<NnError>) {
    if self.error.is_none() {
      self.error = Some(error.into());
    }
  }

  /// Runs `emit` with `field` added to the scope, so the parameters it reads are the field's.
  pub fn scoped<T>(&mut self, field: &str, emit: impl FnOnce(&mut Self) -> T) -> T {
    self.scope.push(field.to_owned());
    let out = emit(self);
    self.scope.pop();

    out
  }

  /// The path of `field` in the current scope.
  fn path(&self, field: &str) -> String {
    let mut parts = self.scope.clone();
    parts.push(field.to_owned());

    parts.join(".")
  }

  /// The parameter `field` of the module in scope, as an initializer named by its path.
  pub fn param(&mut self, field: &str) -> Value {
    let path = self.path(field);
    let Some(tensor) = self.tensors.get(&path) else {
      self.fail(OnnxError::Tensor {
        path,
        reason: "the module holds no such tensor".into(),
      });
      return self.placeholder();
    };

    if tensor.dtype != Dtype::F32 {
      let reason = format!("a {} parameter; the graph computes in f32", tensor.dtype.name());
      self.fail(OnnxError::Tensor { path, reason });
      return self.placeholder();
    }

    self.builder.initializer(&tensor.view())
  }

  /// A tensor the module derives from its parameters (not one of them), read back as f32 and stored under `field`.
  pub fn derived<const D: usize>(&mut self, field: &str, tensor: Tensor<D>) -> Value {
    let path = self.path(field);
    let shape: Vec<u64> = tensor.dims().iter().map(|&dim| dim as u64).collect();

    match tensor.try_into_vec_as::<f32>() {
      Ok(values) => self.floats(&path, &shape, &values),
      Err(error) => {
        self.fail(OnnxError::Tensor {
          path,
          reason: error.to_string(),
        });
        self.placeholder()
      }
    }
  }

  /// An f32 initializer named `name`, of `shape`, holding `values`.
  pub(crate) fn floats(&mut self, name: &str, shape: &[u64], values: &[f32]) -> Value {
    // The little-endian bytes are made once and dropped here; the builder keeps its own copy of every initializer,
    // so a view over `values` would save no copy, and the f32s need their file order on any host.
    let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();

    self.builder.initializer(&the_formats::TensorView {
      name,
      dtype: Dtype::F32,
      shape,
      bytes: &bytes,
    })
  }

  /// An f32 constant shared by `name`: added the first time, then reused.
  pub(crate) fn shared_floats(&mut self, name: String, shape: &[u64], values: &[f32]) -> Value {
    let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();

    self.constant(name, Dtype::F32, shape, &bytes)
  }

  /// A constant shared by name: added once, then reused.
  fn constant(&mut self, name: String, dtype: Dtype, shape: &[u64], bytes: &[u8]) -> Value {
    if let Some(value) = self.constants.get(&name) {
      return *value;
    }

    let value = self.builder.initializer(&the_formats::TensorView {
      name: &name,
      dtype,
      shape,
      bytes,
    });
    self.constants.insert(name, value);

    value
  }

  /// A 1-D `int64` constant: axes, a shape, split sizes.
  pub(crate) fn ints(&mut self, values: &[i64]) -> Value {
    let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
    let name = values.iter().map(i64::to_string).collect::<Vec<_>>().join(",");

    self.constant(format!("c.i64[{name}]"), Dtype::I64, &[values.len() as u64], &bytes)
  }

  /// A scalar `int64` constant.
  pub(crate) fn int(&mut self, value: i64) -> Value {
    self.constant(format!("c.i64({value})"), Dtype::I64, &[], &value.to_le_bytes())
  }

  /// A scalar f32 constant.
  pub(crate) fn float(&mut self, value: f32) -> Value {
    self.constant(format!("c.f32({value:?})"), Dtype::F32, &[], &value.to_le_bytes())
  }

  /// A value that stands in for one an error kept from being made, so emitting can go on to `finish`.
  fn placeholder(&mut self) -> Value {
    self.float(0.0)
  }

  /// The `N` values of `inputs`, or placeholders and a recorded error when there are not exactly `N`.
  pub(crate) fn take<const N: usize>(&mut self, module: &'static str, inputs: &[Value]) -> [Value; N] {
    if let Ok(values) = <[Value; N]>::try_from(inputs) {
      return values;
    }

    self.fail(OnnxError::Inputs {
      module,
      expected: N,
      found: inputs.len(),
    });
    let placeholder = self.placeholder();

    [placeholder; N]
  }

  /// The one output of a module, or a placeholder and a recorded error.
  pub(crate) fn single(&mut self, module: &'static str, outputs: &[Value]) -> Value {
    let [value] = self.take::<1>(module, outputs);

    value
  }

  /// A node of `op` with one output.
  pub(crate) fn op(&mut self, op: OpType, inputs: &[&Value], attributes: &[Attribute]) -> Value {
    let outputs = self.builder.node(op, inputs, 1, attributes);

    match outputs.as_slice() {
      [value] => *value,
      _ => self.placeholder(),
    }
  }

  /// `x` with axes of size 1 inserted at `axes`.
  pub(crate) fn unsqueeze(&mut self, x: &Value, axes: &[i64]) -> Value {
    let axes = self.ints(axes);

    self.op(OpType::Unsqueeze, &[x, &axes], &[])
  }

  /// `x` with the axes of size 1 at `axes` removed.
  pub(crate) fn squeeze(&mut self, x: &Value, axes: &[i64]) -> Value {
    let axes = self.ints(axes);

    self.op(OpType::Squeeze, &[x, &axes], &[])
  }

  /// `x` with its axes in the order `perm`.
  pub(crate) fn transpose(&mut self, x: &Value, perm: &[i64]) -> Value {
    self.op(OpType::Transpose, &[x], &[Attribute::ints("perm", perm)])
  }

  /// `x` reshaped to `shape`, where `0` keeps the input's dimension.
  pub(crate) fn reshape(&mut self, x: &Value, shape: &[i64]) -> Value {
    let shape = self.ints(shape);

    self.op(OpType::Reshape, &[x, &shape], &[])
  }

  /// `x` as f32.
  pub(crate) fn cast_float(&mut self, x: &Value) -> Value {
    self.op(OpType::Cast, &[x], &[Attribute::int("to", FLOAT)])
  }

  /// The size of axis `axis` of `x`, as an `int64` scalar.
  pub(crate) fn size(&mut self, x: &Value, axis: i64) -> Value {
    let shape = self.op(
      OpType::Shape,
      &[x],
      &[Attribute::int("start", axis), Attribute::int("end", axis + 1)],
    );

    self.squeeze(&shape, &[0])
  }

  /// `0, 1, .. len - 1` as `int64`, for an `int64` scalar `len`.
  pub(crate) fn range(&mut self, len: &Value) -> Value {
    let (zero, one) = (self.int(0), self.int(1));

    self.op(OpType::Range, &[&zero, len, &one], &[])
  }

  /// `x W + b` with the `Linear` at `field`: Burn stores `W` as `[in, out]`, so no transpose is needed.
  pub(crate) fn linear(&mut self, field: &str, x: &Value) -> Value {
    let (weight, bias) = self.scoped(field, |graph| (graph.param("weight"), graph.param("bias")));
    let product = self.op(OpType::MatMul, &[x, &weight], &[]);

    self.op(OpType::Add, &[&product, &bias], &[])
  }

  /// The `LayerNorm` at `field` over the last axis of `x`, with the epsilon every norm of the models uses.
  pub(crate) fn layer_norm(&mut self, field: &str, x: &Value) -> Value {
    let (gamma, beta) = self.scoped(field, |graph| (graph.param("gamma"), graph.param("beta")));

    #[expect(clippy::cast_possible_truncation, reason = "the epsilon attribute is an f32 in ONNX")]
    let epsilon = LN_EPSILON as f32;

    self.op(
      OpType::LayerNormalization,
      &[x, &gamma, &beta],
      &[Attribute::int("axis", -1), Attribute::float("epsilon", epsilon)],
    )
  }

  /// The exact (erf) GELU, Burn's `gelu`.
  pub(crate) fn gelu(&mut self, x: &Value) -> Value {
    self.op(OpType::Gelu, &[x], &[Attribute::string("approximate", "none")])
  }

  /// Checks the graph and writes it into `out`; returns the bytes written.
  ///
  /// # Errors
  ///
  /// The first error recorded while emitting, then the errors of [`Builder::finish`].
  pub fn finish<W: Write>(self, out: W) -> Result<u64, NnError> {
    if let Some(error) = self.error {
      return Err(error);
    }

    Ok(self.builder.finish(out)?)
  }
}
