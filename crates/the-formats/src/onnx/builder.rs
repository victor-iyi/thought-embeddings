//! The graph builder: inputs, initializers and nodes in order, outputs named last.

use std::collections::BTreeMap;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};

use super::model::{Init, Io, Model, Node};
use super::{Attribute, Dim, OpType, elem_code, encode, infer};
use crate::{Dtype, FormatsError, TensorView};

/// The id the next builder takes, so a value is never mistaken for one of another builder.
static NEXT_BUILDER: AtomicU64 = AtomicU64::new(0);

/// A value of the graph being built: a graph input, an initializer, or a node's output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Value {
  /// The id of the builder that made it.
  builder: u64,
  /// Its index in that builder's table of values.
  index: usize,
}

/// A node as the builder holds it: values by index.
#[derive(Debug)]
struct Pending {
  /// The operator.
  op: OpType,
  /// The values read.
  inputs: Vec<Value>,
  /// The values defined.
  outputs: Vec<usize>,
  /// The attributes.
  attributes: Vec<Attribute>,
}

/// An ONNX graph built node by node and written by [`finish`](Self::finish).
///
/// A node's outputs are named `<op>_<n>` (`<op>_<n>_<i>` for several), where `op` is the operator in lowercase and
/// `n` the node's place counting from 1; nodes are named `<Op>_<index>`. [`output`](Self::output) renames a node's
/// output to the graph output's name, or adds an `Identity` node when the value is an input, an initializer or
/// already an output. The output types and shapes are inferred, never declared by hand.
#[derive(Debug)]
pub struct Builder {
  /// This builder's id.
  id: u64,
  /// The opset of the default domain.
  opset: i64,
  /// The IR version.
  ir_version: i64,
  /// The producer's name.
  producer: String,
  /// The graph's name.
  graph_name: String,
  /// Every value's name, by index.
  names: Vec<String>,
  /// Which values are node outputs that may still be renamed.
  renamable: Vec<bool>,
  /// The graph inputs: value index, type and dimensions.
  inputs: Vec<(usize, i64, Vec<Dim>)>,
  /// The initializers: value index, type, dimensions and bytes.
  initializers: Vec<(usize, i64, Vec<i64>, Vec<u8>)>,
  /// The nodes, in order.
  nodes: Vec<Pending>,
  /// The graph outputs, by value index.
  outputs: Vec<usize>,
  /// The metadata properties.
  metadata: BTreeMap<String, String>,
  /// The first error met while building, reported by `finish`.
  error: Option<FormatsError>,
}

impl Builder {
  /// An empty graph for `opset` of the default domain (20 for our exports) and IR version `ir_version` (9).
  #[must_use]
  pub fn new(opset: i64, ir_version: i64) -> Self {
    Self {
      id: NEXT_BUILDER.fetch_add(1, Ordering::Relaxed),
      opset,
      ir_version,
      producer: "thought-embeddings".to_owned(),
      graph_name: "graph".to_owned(),
      names: Vec::new(),
      renamable: Vec::new(),
      inputs: Vec::new(),
      initializers: Vec::new(),
      nodes: Vec::new(),
      outputs: Vec::new(),
      metadata: BTreeMap::new(),
      error: None,
    }
  }

  /// Sets the producer's name (`thought-embeddings` unless set).
  pub fn producer(&mut self, name: &str) {
    name.clone_into(&mut self.producer);
  }

  /// Sets the graph's name (`graph` unless set).
  pub fn graph_name(&mut self, name: &str) {
    name.clone_into(&mut self.graph_name);
  }

  /// A new value named `name`.
  fn value(&mut self, name: String, renamable: bool) -> usize {
    self.names.push(name);
    self.renamable.push(renamable);

    self.names.len() - 1
  }

  /// The index of `value` in this builder, or `None` for a value of another builder.
  fn index(&self, value: &Value) -> Option<usize> {
    (value.builder == self.id && value.index < self.names.len()).then_some(value.index)
  }

  /// Adds a graph input of `dtype` and `shape`; a [`Dim::Param`] is a dynamic axis.
  pub fn input(&mut self, name: &str, dtype: Dtype, shape: &[Dim]) -> Value {
    let index = self.value(name.to_owned(), false);
    self.inputs.push((index, elem_code(dtype), shape.to_vec()));

    Value {
      builder: self.id,
      index,
    }
  }

  /// Adds a constant tensor, copying its bytes; the value is named after the tensor.
  pub fn initializer(&mut self, tensor: &TensorView<'_>) -> Value {
    if let Err(error) = tensor.validate() {
      self.error.get_or_insert(error);
    }

    let dims = tensor
      .shape
      .iter()
      .map(|&dim| i64::try_from(dim).unwrap_or(i64::MAX))
      .collect();
    let index = self.value(tensor.name.to_owned(), false);
    self
      .initializers
      .push((index, elem_code(tensor.dtype), dims, tensor.bytes.to_vec()));

    Value {
      builder: self.id,
      index,
    }
  }

  /// Adds a node applying `op` to `inputs` with `outputs` outputs, and returns them.
  pub fn node(&mut self, op: OpType, inputs: &[&Value], outputs: usize, attributes: &[Attribute]) -> Vec<Value> {
    let place = self.nodes.len() + 1;
    let lower = op.name().to_lowercase();
    let defined: Vec<usize> = (0..outputs)
      .map(|output| {
        let name = if outputs == 1 {
          format!("{lower}_{place}")
        } else {
          format!("{lower}_{place}_{output}")
        };
        self.value(name, true)
      })
      .collect();

    self.nodes.push(Pending {
      op,
      inputs: inputs.iter().map(|&&value| value).collect(),
      outputs: defined.clone(),
      attributes: attributes.to_vec(),
    });

    defined
      .into_iter()
      .map(|index| Value {
        builder: self.id,
        index,
      })
      .collect()
  }

  /// Makes `value` the graph output `name`.
  pub fn output(&mut self, value: &Value, name: &str) {
    if let Some(index) = self.index(value)
      && self.renamable[index]
    {
      self.renamable[index] = false;
      name.clone_into(&mut self.names[index]);
      self.outputs.push(index);
      return;
    }

    let renamed = self.node(OpType::Identity, &[value], 1, &[]);
    self.output(&renamed[0], name);
  }

  /// Adds the metadata property `key`; a later value for the same key replaces an earlier one.
  pub fn metadata(&mut self, key: &str, value: &str) {
    self.metadata.insert(key.to_owned(), value.to_owned());
  }

  /// Checks the graph, infers its output types and shapes, and writes it into `out`; returns the bytes written.
  ///
  /// # Errors
  ///
  /// Every error of [`check`](super::check) for the graph built (a value of another builder is an undefined one),
  /// [`FormatsError::Tensor`] for an initializer whose bytes disagree with its shape, and [`FormatsError::Write`]
  /// when `out` fails.
  pub fn finish<W: Write>(self, out: W) -> Result<u64, FormatsError> {
    if let Some(error) = self.error {
      return Err(error);
    }

    let name = |index: usize| self.names[index].clone();
    let read = |value: &Value| {
      self
        .index(value)
        .map_or_else(|| "<a value of another builder>".to_owned(), name)
    };
    let mut model = Model {
      ir_version: self.ir_version,
      opset: self.opset,
      producer: self.producer.clone(),
      graph_name: self.graph_name.clone(),
      metadata: self
        .metadata
        .iter()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect(),
      ..Model::default()
    };

    model.inputs = self
      .inputs
      .iter()
      .map(|(index, elem, dims)| Io {
        name: name(*index),
        elem: *elem,
        dims: Some(dims.clone()),
      })
      .collect();
    model.initializers = self
      .initializers
      .iter()
      .map(|(index, elem, dims, bytes)| Init {
        name: name(*index),
        elem: *elem,
        dims: dims.clone(),
        raw: Some((bytes, 0)),
      })
      .collect();
    model.nodes = self
      .nodes
      .iter()
      .enumerate()
      .map(|(place, node)| Node {
        name: format!("{}_{place}", node.op),
        op: node.op.name().to_owned(),
        domain: String::new(),
        inputs: node.inputs.iter().map(read).collect(),
        outputs: node.outputs.iter().map(|&index| name(index)).collect(),
        attributes: node.attributes.clone(),
      })
      .collect();

    let inferred = infer::graph(&model)?;
    model.outputs = self
      .outputs
      .iter()
      .map(|&index| {
        let output = name(index);
        let found = inferred.get(output.as_str()).cloned().unwrap_or_default();
        Io {
          name: output,
          elem: found.elem,
          dims: found.dims,
        }
      })
      .collect();

    encode::write(&model, out)
  }
}
