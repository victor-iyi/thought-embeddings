//! Encodes a model as a `ModelProto`, fields in tag order as a generated encoder writes them.
//!
//! Everything but the initializers' `raw_data` is encoded into small buffers; the raw bytes are written straight
//! from where they are, so a large model is not copied once more to be written.

use std::io::Write;

use super::model::{Init, Io, Model, Node};
use super::wire::{bytes, delimited, float, int, message};
use super::{AttrValue, Attribute, Dim};
use crate::FormatsError;

/// A stretch of the output: encoded here, or raw bytes borrowed from the model.
enum Part<'a> {
  /// Bytes encoded into a buffer.
  Owned(Vec<u8>),
  /// An initializer's `raw_data`.
  Raw(&'a [u8]),
}

impl Part<'_> {
  /// The stretch's length.
  fn len(&self) -> u64 {
    match self {
      Self::Owned(bytes) => bytes.len() as u64,
      Self::Raw(bytes) => bytes.len() as u64,
    }
  }
}

/// Writes `model` into `out` and returns the bytes written.
pub(super) fn write<W: Write>(model: &Model<'_>, mut out: W) -> Result<u64, FormatsError> {
  let graph = graph(model)?;
  let graph_len: u64 = graph.iter().map(Part::len).sum();

  let mut head = Vec::new();
  int(&mut head, 1, model.ir_version);
  bytes(&mut head, 2, model.producer.as_bytes());
  delimited(&mut head, 7, graph_len);

  let mut tail = Vec::new();
  message(&mut tail, 8, |opset| {
    bytes(opset, 1, b"");
    int(opset, 2, model.opset);
  });
  for (key, value) in &model.metadata {
    message(&mut tail, 14, |entry| {
      bytes(entry, 1, key.as_bytes());
      bytes(entry, 2, value.as_bytes());
    });
  }

  let to_io = FormatsError::write("onnx");
  out.write_all(&head).map_err(&to_io)?;
  for part in &graph {
    match part {
      Part::Owned(bytes) => out.write_all(bytes),
      Part::Raw(bytes) => out.write_all(bytes),
    }
    .map_err(&to_io)?;
  }

  out.write_all(&tail).map_err(&to_io)?;
  out.flush().map_err(&to_io)?;

  Ok(head.len() as u64 + graph_len + tail.len() as u64)
}

/// The `GraphProto`'s body, as parts.
fn graph<'a>(model: &Model<'a>) -> Result<Vec<Part<'a>>, FormatsError> {
  let mut parts = Vec::new();
  let mut buffer = Vec::new();

  for node in &model.nodes {
    let body = node_body(node)?;
    bytes(&mut buffer, 1, &body);
  }

  bytes(&mut buffer, 2, model.graph_name.as_bytes());
  for init in &model.initializers {
    let raw = init.raw.map_or(&[][..], |(raw, _)| raw);
    let head = tensor_head(init, raw.len() as u64);
    delimited(&mut buffer, 5, head.len() as u64 + raw.len() as u64);
    buffer.extend_from_slice(&head);
    parts.push(Part::Owned(std::mem::take(&mut buffer)));
    parts.push(Part::Raw(raw));
  }

  for io in &model.inputs {
    message(&mut buffer, 11, |body| value_info(body, io));
  }

  for io in &model.outputs {
    message(&mut buffer, 12, |body| value_info(body, io));
  }

  parts.push(Part::Owned(buffer));

  Ok(parts)
}

/// A `NodeProto`'s body.
fn node_body(node: &Node) -> Result<Vec<u8>, FormatsError> {
  let mut body = Vec::new();
  for input in &node.inputs {
    bytes(&mut body, 1, input.as_bytes());
  }

  for output in &node.outputs {
    bytes(&mut body, 2, output.as_bytes());
  }

  bytes(&mut body, 3, node.name.as_bytes());
  bytes(&mut body, 4, node.op.as_bytes());
  for attribute in &node.attributes {
    let encoded = attribute_body(attribute).ok_or_else(|| {
      FormatsError::graph(
        node.at(),
        format!("attribute `{}` is of a kind this crate does not write", attribute.name),
      )
    })?;
    bytes(&mut body, 5, &encoded);
  }

  if !node.domain.is_empty() {
    bytes(&mut body, 7, node.domain.as_bytes());
  }

  Ok(body)
}

/// An `AttributeProto`'s body: name, value, then type; `None` for an unsupported kind.
fn attribute_body(attribute: &Attribute) -> Option<Vec<u8>> {
  let mut body = Vec::new();
  bytes(&mut body, 1, attribute.name.as_bytes());
  let kind = match &attribute.value {
    AttrValue::Float(value) => {
      float(&mut body, 2, *value);
      1
    }
    AttrValue::Int(value) => {
      int(&mut body, 3, *value);
      2
    }
    AttrValue::Str(value) => {
      bytes(&mut body, 4, value.as_bytes());
      3
    }
    AttrValue::Ints(values) => {
      // Repeated fields of ONNX's proto2 schema are not packed.
      for &value in values {
        int(&mut body, 8, value);
      }

      7
    }
    AttrValue::Unsupported(_) => return None,
  };
  int(&mut body, 20, kind);

  Some(body)
}

/// A `TensorProto`'s fields before the raw bytes: dims, type, name, and `raw_data`'s key and length.
fn tensor_head(init: &Init<'_>, raw_len: u64) -> Vec<u8> {
  let mut head = Vec::new();
  for &dim in &init.dims {
    int(&mut head, 1, dim);
  }

  int(&mut head, 2, init.elem);
  bytes(&mut head, 8, init.name.as_bytes());
  delimited(&mut head, 9, raw_len);

  head
}

/// A `ValueInfoProto`'s body for a tensor.
fn value_info(body: &mut Vec<u8>, io: &Io) {
  bytes(body, 1, io.name.as_bytes());
  message(body, 2, |type_proto| {
    message(type_proto, 1, |tensor| {
      int(tensor, 1, io.elem);
      if let Some(dims) = &io.dims {
        message(tensor, 2, |shape| {
          for dim in dims {
            message(shape, 1, |entry| match dim {
              Dim::Fixed(value) => int(entry, 1, *value),
              Dim::Param(name) => bytes(entry, 2, name.as_bytes()),
              Dim::Unknown => {}
            });
          }
        });
      }
    });
  });
}
