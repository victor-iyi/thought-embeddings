//! Decodes the fields of a `ModelProto` this crate uses; every other field is skipped.

use super::model::{Init, Io, Model, Node};
use super::wire::{Field, Reader};
use super::{AttrValue, Attribute, Dim};
use crate::FormatsError;

/// The model in `bytes`.
pub(super) fn model(bytes: &[u8]) -> Result<Model<'_>, FormatsError> {
  let mut model = Model::default();
  let mut reader = Reader::new(bytes);
  let mut graph = None;

  while let Some((number, field)) = reader.next()? {
    match number {
      1 => model.ir_version = field.int("ir_version")?,
      2 => model.producer = field.text("producer_name")?,
      7 => graph = Some(field.message("graph")?),
      8 => {
        let (domain, version) = opset(field.message("opset_import")?)?;
        if domain.is_empty() || domain == "ai.onnx" {
          model.opset = version;
        }
      }
      14 => model.metadata.push(property(field.message("metadata_props")?)?),
      _ => {}
    }
  }

  let Some(mut graph) = graph else {
    return Err(FormatsError::malformed("onnx", "the model has no graph"));
  };

  while let Some((number, field)) = graph.next()? {
    match number {
      1 => model.nodes.push(node(field.message("node")?)?),
      2 => model.graph_name = field.text("graph name")?,
      5 => model.initializers.push(tensor(field.message("initializer")?)?),
      11 => model.inputs.push(value_info(field.message("graph input")?)?),
      12 => model.outputs.push(value_info(field.message("graph output")?)?),
      _ => {}
    }
  }

  Ok(model)
}

/// An `OperatorSetIdProto`: its domain and version.
fn opset(mut reader: Reader<'_>) -> Result<(String, i64), FormatsError> {
  let (mut domain, mut version) = (String::new(), 0);
  while let Some((number, field)) = reader.next()? {
    match number {
      1 => domain = field.text("opset domain")?,
      2 => version = field.int("opset version")?,
      _ => {}
    }
  }

  Ok((domain, version))
}

/// A `StringStringEntryProto`.
fn property(mut reader: Reader<'_>) -> Result<(String, String), FormatsError> {
  let (mut key, mut value) = (String::new(), String::new());
  while let Some((number, field)) = reader.next()? {
    match number {
      1 => key = field.text("metadata key")?,
      2 => value = field.text("metadata value")?,
      _ => {}
    }
  }

  Ok((key, value))
}

/// A `NodeProto`.
fn node(mut reader: Reader<'_>) -> Result<Node, FormatsError> {
  let mut node = Node::default();
  while let Some((number, field)) = reader.next()? {
    match number {
      1 => node.inputs.push(field.text("node input")?),
      2 => node.outputs.push(field.text("node output")?),
      3 => node.name = field.text("node name")?,
      4 => node.op = field.text("op_type")?,
      5 => node.attributes.push(attribute(field.message("attribute")?)?),
      7 => node.domain = field.text("node domain")?,
      _ => {}
    }
  }

  Ok(node)
}

/// An `AttributeProto`, by its declared type, or by the field present when an old writer left the type out.
fn attribute(mut reader: Reader<'_>) -> Result<Attribute, FormatsError> {
  let (mut name, mut kind) = (String::new(), 0);
  let (mut float, mut int, mut text, mut ints) = (None, None, None, Vec::new());
  while let Some((number, field)) = reader.next()? {
    match (number, field) {
      (1, _) => name = field.text("attribute name")?,
      (2, Field::Fixed32(bits)) => float = Some(f32::from_bits(bits)),
      (3, _) => int = Some(field.int("attribute i")?),
      (4, _) => text = Some(field.text("attribute s")?),
      (8, _) => field.ints("attribute ints", &mut ints)?,
      (20, _) => kind = field.int("attribute type")?,
      _ => {}
    }
  }

  let value = match (kind, float, int, text) {
    (1, Some(value), ..) | (0, Some(value), None, None) => AttrValue::Float(value),
    (2, _, Some(value), _) | (0, None, Some(value), None) => AttrValue::Int(value),
    (3, _, _, Some(value)) | (0, None, None, Some(value)) => AttrValue::Str(value),
    (7 | 0, None, None, None) => AttrValue::Ints(ints),
    (1..=3, ..) => {
      return Err(FormatsError::malformed(
        "onnx",
        format!("attribute `{name}` has no value of its type"),
      ));
    }
    (other, ..) => AttrValue::Unsupported(other),
  };

  Ok(Attribute { name, value })
}

/// A `TensorProto`.
fn tensor(mut reader: Reader<'_>) -> Result<Init<'_>, FormatsError> {
  let mut init = Init::default();
  while let Some((number, field)) = reader.next()? {
    match (number, field) {
      (1, _) => field.ints("tensor dims", &mut init.dims)?,
      (2, _) => init.elem = field.int("tensor data_type")?,
      (8, _) => init.name = field.text("tensor name")?,
      (9, Field::Bytes(raw, offset)) => init.raw = Some((raw, offset)),
      _ => {}
    }
  }

  Ok(init)
}

/// A `ValueInfoProto` of a tensor type.
fn value_info(mut reader: Reader<'_>) -> Result<Io, FormatsError> {
  let mut io = Io::default();
  while let Some((number, field)) = reader.next()? {
    match number {
      1 => io.name = field.text("value name")?,
      2 => {
        let mut type_proto = field.message("value type")?;
        while let Some((number, field)) = type_proto.next()? {
          if number == 1 {
            tensor_type(field.message("tensor_type")?, &mut io)?;
          }
        }
      }
      _ => {}
    }
  }

  Ok(io)
}

/// A `TypeProto.Tensor`: the element type and the shape.
fn tensor_type(mut reader: Reader<'_>, io: &mut Io) -> Result<(), FormatsError> {
  while let Some((number, field)) = reader.next()? {
    match number {
      1 => io.elem = field.int("elem_type")?,
      2 => {
        let mut dims = Vec::new();
        let mut shape = field.message("shape")?;
        while let Some((number, field)) = shape.next()? {
          if number == 1 {
            dims.push(dimension(field.message("dim")?)?);
          }
        }

        io.dims = Some(dims);
      }
      _ => {}
    }
  }

  Ok(())
}

/// A `TensorShapeProto.Dimension`.
fn dimension(mut reader: Reader<'_>) -> Result<Dim, FormatsError> {
  let mut dim = Dim::Unknown;
  while let Some((number, field)) = reader.next()? {
    match number {
      1 => dim = Dim::Fixed(field.int("dim_value")?),
      2 => dim = Dim::Param(field.text("dim_param")?),
      _ => {}
    }
  }

  Ok(dim)
}
