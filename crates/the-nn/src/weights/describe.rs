//! What a host shows of a container and of a weight file: the tensor names a container carries, the name a file's
//! container has, and a file's contents as one JSON document. The command line and the Python package print these.

use serde_json::{Value, json};
use the_formats::{Contents, FormatKind};

use super::{Format, Naming};

impl Format {
  /// The container a file's header names, by the name [`Format`] uses for it (`torch`, not the header's `pytorch`).
  #[must_use]
  pub const fn of(kind: FormatKind) -> Self {
    match kind {
      FormatKind::Bpk => Self::Bpk,
      FormatKind::Safetensors => Self::Safetensors,
      FormatKind::Torch => Self::Torch,
      FormatKind::Onnx => Self::Onnx,
    }
  }

  /// The tensor names the container can carry.
  #[must_use]
  pub const fn namings(self) -> &'static [Naming] {
    match self {
      Self::Bpk | Self::Onnx => &[Naming::Burn],
      Self::Torch => &[Naming::Torch],
      Self::Safetensors => &[Naming::Burn, Naming::Torch],
    }
  }
}

/// What a weight file holds, as one JSON document: `format` (named as [`Format`] names it), `tensors`, `metadata`,
/// `graph` (ONNX only, else `null`) and `entries` (a `PyTorch` archive's).
#[must_use]
pub fn describe(contents: &Contents) -> Value {
  let tensors: Vec<Value> = contents
    .tensors
    .iter()
    .map(|tensor| {
      json!({
        "name": tensor.name,
        "dtype": tensor.dtype,
        "shape": tensor.shape,
        "offset": tensor.offset,
        "len": tensor.len,
        "param_id": tensor.param_id,
      })
    })
    .collect();

  let entries: Vec<Value> = contents
    .entries
    .iter()
    .map(|entry| json!({"name": entry.name, "offset": entry.offset, "len": entry.len, "compressed": entry.compressed}))
    .collect();

  let value = |value: &the_formats::onnx::ValueInfo| json!({"name": value.name, "dtype": value.dtype});

  let graph = contents.graph.as_ref().map(|graph| {
    json!({
      "ir_version": graph.ir_version,
      "opset": graph.opset,
      "producer": graph.producer,
      "name": graph.name,
      "inputs": graph.inputs.iter().map(value).collect::<Vec<_>>(),
      "outputs": graph.outputs.iter().map(value).collect::<Vec<_>>(),
      "nodes": graph.nodes,
      "operators": graph.operators,
      "initializers": graph.initializers,
    })
  });

  json!({
    "format": Format::of(contents.format).name(),
    "tensors": tensors,
    "metadata": contents.metadata,
    "graph": graph,
    "entries": entries,
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn every_header_kind_is_a_format_and_every_format_carries_at_least_one_naming() {
    for kind in [
      FormatKind::Bpk,
      FormatKind::Safetensors,
      FormatKind::Torch,
      FormatKind::Onnx,
    ] {
      assert!(Format::ALL.contains(&Format::of(kind)));
    }

    for format in Format::ALL {
      assert!(!format.namings().is_empty(), "{format:?}");
    }

    assert_eq!(Format::of(FormatKind::Torch).name(), "torch");
  }
}
