//! Type and shape inference through a graph, for the operators of [`OpType`](super::OpType).
//!
//! Dimensions are fixed, named or unknown. Small integer tensors (shape vectors, axes, scalars) also carry their
//! values when known, so `Shape -> Squeeze -> Range` or a `Reshape` to a constant shape keeps named axes.

mod ops;
mod shapes;

use std::collections::{HashMap, HashSet};

use super::model::{Model, Node};
use super::{AttrValue, Dim, OpType, elem_dtype, elem_name};
use crate::FormatsError;

/// The ONNX element type of `int64`.
const INT64: i64 = 7;

/// The ONNX element type of `bool`.
const BOOL: i64 = 9;

/// The highest rank inferred from a shape vector's length alone; above it the rank is left unknown.
const MAX_RANK: usize = 64;

/// The longest integer tensor whose values are tracked.
const MAX_TRACKED: u64 = 64;

/// A value's type: element type (0 when unknown) and dimensions (`None` when the rank is unknown).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Ty {
  /// The ONNX element type.
  pub(super) elem: i64,
  /// The dimensions.
  pub(super) dims: Option<Vec<Dim>>,
}

impl Ty {
  /// A type of known rank.
  const fn new(elem: i64, dims: Vec<Dim>) -> Self {
    Self { elem, dims: Some(dims) }
  }
}

/// Every value's type so far, and the known values of small integer tensors.
#[derive(Default)]
struct Env {
  /// Types by value name.
  types: HashMap<String, Ty>,
  /// Known values, flattened, by value name.
  values: HashMap<String, Vec<Dim>>,
}

/// One node's view of the environment, with helpers for its inputs and attributes.
pub(super) struct Ctx<'a> {
  /// The node.
  node: &'a Node,
  /// The environment.
  env: &'a Env,
}

/// What an operator infers for one output: its type and, for a small integer tensor, its values.
pub(super) type Out = (Ty, Option<Vec<Dim>>);

impl Ctx<'_> {
  /// The type of input `index`, which must be present.
  fn input(&self, index: usize) -> Result<&Ty, String> {
    self.opt(index).ok_or_else(|| format!("input {index} is required"))
  }

  /// The type of input `index`, or `None` when it is omitted.
  fn opt(&self, index: usize) -> Option<&Ty> {
    let name = self.node.inputs.get(index).filter(|name| !name.is_empty())?;

    self.env.types.get(name.as_str())
  }

  /// The known values of input `index`.
  fn value(&self, index: usize) -> Option<&[Dim]> {
    let name = self.node.inputs.get(index)?;

    self.env.values.get(name.as_str()).map(Vec::as_slice)
  }

  /// The known values of input `index` when every one is a number.
  fn ints(&self, index: usize) -> Option<Vec<i64>> {
    self
      .value(index)?
      .iter()
      .map(|dim| {
        if let Dim::Fixed(value) = dim {
          Some(*value)
        } else {
          None
        }
      })
      .collect()
  }

  /// Checks that the node has between `min` and `max` inputs.
  fn arity(&self, min: usize, max: usize) -> Result<(), String> {
    let count = self.node.inputs.len();
    if count < min || count > max {
      let wanted = if min == max {
        format!("{min}")
      } else {
        format!("{min} to {max}")
      };
      return Err(format!("{count} inputs; the operator takes {wanted}"));
    }

    Ok(())
  }

  /// The integer attribute `name`, or `default`.
  fn int(&self, name: &str, default: i64) -> Result<i64, String> {
    match self.node.attribute(name) {
      None => Ok(default),
      Some(AttrValue::Int(value)) => Ok(*value),
      Some(_) => Err(format!("attribute `{name}` is not an integer")),
    }
  }

  /// The list-of-integers attribute `name`, if present.
  fn ints_attr(&self, name: &str) -> Result<Option<Vec<i64>>, String> {
    match self.node.attribute(name) {
      None => Ok(None),
      Some(AttrValue::Ints(values)) => Ok(Some(values.clone())),
      Some(_) => Err(format!("attribute `{name}` is not a list of integers")),
    }
  }

  /// The string attribute `name`, if present.
  fn str_attr(&self, name: &str) -> Result<Option<&str>, String> {
    match self.node.attribute(name) {
      None => Ok(None),
      Some(AttrValue::Str(value)) => Ok(Some(value)),
      Some(_) => Err(format!("attribute `{name}` is not a string")),
    }
  }

  /// The number of outputs the node declares.
  fn outputs(&self) -> usize {
    self.node.outputs.len()
  }
}

/// Infers the type of every value of `model`, checking the graph's structure on the way.
pub(super) fn graph(model: &Model<'_>) -> Result<HashMap<String, Ty>, FormatsError> {
  let mut env = Env::default();
  seed(model, &mut env)?;
  for node in &model.nodes {
    visit(node, &mut env)?;
  }

  if let Some(missing) = model
    .outputs
    .iter()
    .find(|output| !env.types.contains_key(output.name.as_str()))
  {
    return Err(FormatsError::UndefinedValue {
      reader: "graph output".into(),
      value: missing.name.clone(),
    });
  }

  Ok(env.types)
}

/// Defines the graph inputs and the initializers, with the values of small integer initializers.
fn seed(model: &Model<'_>, env: &mut Env) -> Result<(), FormatsError> {
  for input in &model.inputs {
    let ty = Ty {
      elem: input.elem,
      dims: input.dims.clone(),
    };
    if env.types.insert(input.name.clone(), ty).is_some() {
      return Err(FormatsError::graph(
        format!("graph input `{}`", input.name),
        "the name is used twice",
      ));
    }
  }

  // An initializer may share its name with a graph input (older IR versions list both); two initializers may not.
  let mut initialized = HashSet::new();
  for init in &model.initializers {
    let at = || format!("initializer `{}`", init.name);
    if !initialized.insert(init.name.as_str()) {
      return Err(FormatsError::graph(at(), "the name is used twice"));
    }

    let dims = init
      .dims
      .iter()
      .map(|&dim| if dim < 0 { None } else { Some(Dim::Fixed(dim)) })
      .collect::<Option<Vec<_>>>();
    let dims = dims.ok_or_else(|| FormatsError::graph(at(), "a negative dimension"))?;
    let numel = init
      .dims
      .iter()
      .try_fold(1_u64, |total, &dim| total.checked_mul(dim.unsigned_abs()));
    if let (Some((raw, _)), Some(dtype)) = (init.raw, elem_dtype(init.elem))
      && numel.and_then(|numel| numel.checked_mul(dtype.size())) != Some(raw.len() as u64)
    {
      return Err(FormatsError::graph(
        at(),
        format!("{} raw bytes for dims {:?} of {}", raw.len(), init.dims, dtype.name()),
      ));
    }

    if let (INT64, Some((raw, _)), Some(numel)) = (init.elem, init.raw, numel)
      && numel <= MAX_TRACKED
    {
      let values = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| Dim::Fixed(i64::from_le_bytes(*chunk)))
        .collect();
      env.values.insert(init.name.clone(), values);
    }

    env.types.insert(init.name.clone(), Ty::new(init.elem, dims));
  }

  Ok(())
}

/// Checks one node's operator and inputs, and defines its outputs.
fn visit(node: &Node, env: &mut Env) -> Result<(), FormatsError> {
  let known = node.domain.is_empty() || node.domain == "ai.onnx";
  let Some(op) = OpType::from_name(&node.op).filter(|_| known) else {
    let op = if known {
      node.op.clone()
    } else {
      format!("{}.{}", node.domain, node.op)
    };
    return Err(FormatsError::UnknownOperator {
      node: node.name.clone(),
      op,
    });
  };

  if let Some(missing) = node
    .inputs
    .iter()
    .find(|name| !name.is_empty() && !env.types.contains_key(name.as_str()))
  {
    return Err(FormatsError::UndefinedValue {
      reader: format!("node `{}`", node.name),
      value: missing.clone(),
    });
  }

  let outs = ops::infer(op, &Ctx { node, env }).map_err(|reason| FormatsError::graph(node.at(), reason))?;
  if outs.len() != node.outputs.len() {
    return Err(FormatsError::graph(
      node.at(),
      format!("{} outputs; the operator defines {}", node.outputs.len(), outs.len()),
    ));
  }

  for (name, (ty, values)) in node.outputs.iter().zip(outs) {
    if name.is_empty() {
      continue;
    }

    if env.types.insert(name.clone(), ty).is_some() {
      return Err(FormatsError::graph(
        node.at(),
        format!("output `{name}` is already defined"),
      ));
    }

    if let Some(values) = values {
      env.values.insert(name.clone(), values);
    }
  }

  Ok(())
}

/// Whether a declared shape agrees with a computed one: same rank, and no two known dimensions differ.
pub(super) fn compatible(declared: &[Dim], computed: &[Dim]) -> bool {
  declared.len() == computed.len()
    && declared.iter().zip(computed).all(|pair| match pair {
      (Dim::Unknown, _) | (_, Dim::Unknown) => true,
      (a, b) => a == b,
    })
}

/// Checks that two element types agree when both are known.
fn same_elem(a: &Ty, b: &Ty) -> Result<(), String> {
  if a.elem != 0 && b.elem != 0 && a.elem != b.elem {
    return Err(format!(
      "element types {} and {} differ",
      elem_name(a.elem),
      elem_name(b.elem)
    ));
  }

  Ok(())
}
