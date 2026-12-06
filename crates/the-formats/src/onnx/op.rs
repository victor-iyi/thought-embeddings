//! The operators the checker infers shapes for: `OpType`, named as ONNX names them.

use the_store::Closed;

/// An operator of the default domain that the checker infers shapes for, and so the only kind it accepts; named as
/// ONNX spells it (`MatMul`, `LayerNormalization`), which is what a node's `op_type` holds.
///
/// Declared in alphabetical order, so [`OpType::NAMES`] is sorted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Closed)]
#[closed(rename_all = "PascalCase", kind = "onnx operator")]
pub enum OpType {
  /// Elementwise sum, with broadcasting.
  Add,
  /// A change of element type.
  Cast,
  /// Joins tensors along an axis.
  Concat,
  /// Convolution.
  Conv,
  /// Elementwise cosine.
  Cos,
  /// Elementwise quotient, with broadcasting.
  Div,
  /// Picks entries along an axis by index.
  Gather,
  /// The GELU activation.
  Gelu,
  /// The input, unchanged.
  Identity,
  /// Layer normalisation over the trailing axes.
  LayerNormalization,
  /// Elementwise `<`, with broadcasting.
  Less,
  /// Matrix product, batched.
  MatMul,
  /// Elementwise product, with broadcasting.
  Mul,
  /// Elementwise negation.
  Neg,
  /// A sequence from a start, a limit and a step.
  Range,
  /// Sum over axes.
  ReduceSum,
  /// A new shape for the same elements.
  Reshape,
  /// The shape of a tensor, as a tensor.
  Shape,
  /// Elementwise sine.
  Sin,
  /// Softmax along an axis.
  Softmax,
  /// Cuts a tensor into parts along an axis.
  Split,
  /// Elementwise square root.
  Sqrt,
  /// Drops axes of size one.
  Squeeze,
  /// Elementwise difference, with broadcasting.
  Sub,
  /// Permutes the axes.
  Transpose,
  /// Inserts axes of size one.
  Unsqueeze,
  /// Picks from two tensors by a condition, with broadcasting.
  Where,
}

#[cfg(test)]
mod tests {
  use super::OpType;

  #[test]
  fn every_operator_keeps_its_onnx_spelling_in_sorted_order() {
    assert_eq!(
      OpType::NAMES,
      [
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
      ]
    );
    assert!(OpType::NAMES.is_sorted());
    assert_eq!(OpType::from_name("matmul"), None, "an operator's spelling is exact");
  }
}
