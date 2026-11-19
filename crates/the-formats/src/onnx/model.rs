//! The model both the builder and the decoder produce, and the encoder and the checker read.

use std::collections::BTreeMap;

use super::{Attribute, Dim, GraphInfo, ValueInfo, elem_name};

/// A `ModelProto` with the fields this crate reads and writes.
#[derive(Debug, Default)]
pub(super) struct Model<'a> {
  /// The IR version.
  pub(super) ir_version: i64,
  /// The default domain's opset.
  pub(super) opset: i64,
  /// The producer's name.
  pub(super) producer: String,
  /// The graph's name.
  pub(super) graph_name: String,
  /// The nodes, in order.
  pub(super) nodes: Vec<Node>,
  /// The initializers, in order.
  pub(super) initializers: Vec<Init<'a>>,
  /// The graph inputs.
  pub(super) inputs: Vec<Io>,
  /// The graph outputs.
  pub(super) outputs: Vec<Io>,
  /// The metadata properties, in order.
  pub(super) metadata: Vec<(String, String)>,
}

/// A `NodeProto`.
#[derive(Debug, Default)]
pub(super) struct Node {
  /// Its name.
  pub(super) name: String,
  /// Its operator.
  pub(super) op: String,
  /// Its operator's domain; empty for the default.
  pub(super) domain: String,
  /// The values it reads; an empty name is an omitted optional input.
  pub(super) inputs: Vec<String>,
  /// The values it defines.
  pub(super) outputs: Vec<String>,
  /// Its attributes.
  pub(super) attributes: Vec<Attribute>,
}

impl Node {
  /// Where the node is, for an error: `node `name` (Op)`.
  pub(super) fn at(&self) -> String {
    format!("node `{}` ({})", self.name, self.op)
  }

  /// The attribute `name`, if present.
  pub(super) fn attribute(&self, name: &str) -> Option<&super::AttrValue> {
    self
      .attributes
      .iter()
      .find(|attribute| attribute.name == name)
      .map(|attribute| &attribute.value)
  }
}

/// A `TensorProto` used as an initializer.
#[derive(Debug, Default)]
pub(super) struct Init<'a> {
  /// Its name.
  pub(super) name: String,
  /// Its ONNX element type.
  pub(super) elem: i64,
  /// Its dimensions.
  pub(super) dims: Vec<i64>,
  /// Its `raw_data` and where that starts in the file (0 for a model being built); `None` when the values are
  /// stored another way.
  pub(super) raw: Option<(&'a [u8], usize)>,
}

/// A `ValueInfoProto` of a tensor.
#[derive(Debug, Default)]
pub(super) struct Io {
  /// Its name.
  pub(super) name: String,
  /// Its ONNX element type; 0 when not declared.
  pub(super) elem: i64,
  /// Its dimensions; `None` when the shape is not declared.
  pub(super) dims: Option<Vec<Dim>>,
}

impl Io {
  /// The public description.
  fn info(&self) -> ValueInfo {
    ValueInfo {
      name: self.name.clone(),
      dtype: elem_name(self.elem),
      dims: self.dims.clone(),
    }
  }
}

impl Model<'_> {
  /// The public summary.
  pub(super) fn info(&self) -> GraphInfo {
    let mut operators = BTreeMap::new();
    for node in &self.nodes {
      *operators.entry(node.op.clone()).or_insert(0) += 1;
    }

    GraphInfo {
      ir_version: self.ir_version,
      opset: self.opset,
      producer: self.producer.clone(),
      name: self.graph_name.clone(),
      inputs: self.inputs.iter().map(Io::info).collect(),
      outputs: self.outputs.iter().map(Io::info).collect(),
      nodes: self.nodes.len(),
      operators,
      initializers: self.initializers.len(),
    }
  }
}
