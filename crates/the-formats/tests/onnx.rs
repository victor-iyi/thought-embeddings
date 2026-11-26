//! Golden bytes for the ONNX graph, `check` catching an undefined value, and malformed input as an error.

mod common;

use proptest::prelude::*;
use the_formats::onnx::{self, Attribute, Builder, Dim, Initializer, OpType, Value};
use the_formats::{Dtype, FormatsError, TensorView, inspect_bytes};

use common::{TestResult, fixture, fixture_case, mutate, refused};

/// What a helper of these tests returns.
type Built<T> = Result<T, Box<dyn std::error::Error>>;

/// The golden graph's builder, with its initializers looked up by name.
struct Block<'a> {
  /// The graph.
  graph: Builder,
  /// The golden file's initializers.
  weights: &'a [Initializer<'a>],
}

impl Block<'_> {
  /// The golden initializer `name`, added to the graph.
  fn weight(&mut self, name: &str) -> Built<Value> {
    let found = self
      .weights
      .iter()
      .find(|init| init.name == name)
      .ok_or(format!("no initializer `{name}`"))?;

    Ok(self.graph.initializer(&found.view()))
  }

  /// A one-output node.
  fn op(&mut self, op: OpType, inputs: &[&Value], attributes: &[Attribute]) -> Value {
    self.graph.node(op, inputs, 1, attributes)[0]
  }

  /// `x @ W + b` with the weights `name.weight` and `name.bias`.
  fn linear(&mut self, x: &Value, name: &str) -> Built<Value> {
    let weight = self.weight(&format!("{name}.weight"))?;
    let bias = self.weight(&format!("{name}.bias"))?;
    let product = self.op(OpType::MatMul, &[x, &weight], &[]);

    Ok(self.op(OpType::Add, &[&product, &bias], &[]))
  }

  /// Layer normalisation with the weights `name.weight` and `name.bias`.
  fn layer_norm(&mut self, x: &Value, name: &str) -> Built<Value> {
    let gain = self.weight(&format!("{name}.weight"))?;
    let bias = self.weight(&format!("{name}.bias"))?;
    let attributes = [Attribute::int("axis", -1), Attribute::float("epsilon", 1e-5)];

    Ok(self.op(OpType::LayerNormalization, &[x, &gain, &bias], &attributes))
  }

  /// Rotary position embedding of `x` by `cos` and `sin`.
  fn rope(&mut self, x: &Value, cos: &Value, sin: &Value, split: &Value) -> Value {
    let halves = self
      .graph
      .node(OpType::Split, &[x, split], 2, &[Attribute::int("axis", -1)]);
    let neg = self.op(OpType::Neg, &[&halves[1]], &[]);
    let rotated = self.op(OpType::Concat, &[&neg, &halves[0]], &[Attribute::int("axis", -1)]);
    let straight = self.op(OpType::Mul, &[x, cos], &[]);
    let turned = self.op(OpType::Mul, &[&rotated, sin], &[]);

    self.op(OpType::Add, &[&straight, &turned], &[])
  }

  /// The query, key or value heads of `normed` through the linear layer `name`.
  fn heads(&mut self, normed: &Value, name: &str, shape: &Value) -> Built<Value> {
    let projected = self.linear(normed, name)?;
    let split = self.op(OpType::Reshape, &[&projected, shape], &[]);

    Ok(self.op(OpType::Transpose, &[&split], &[Attribute::ints("perm", &[0, 2, 1, 3])]))
  }
}

/// The golden block's constants, in the order they were written.
struct Constants {
  /// `[0, 0, heads, head width]`.
  heads_shape: Value,
  /// `[0, 0, width]`.
  merge_shape: Value,
  /// The scalar 0.
  zero: Value,
  /// The scalar 1.
  one: Value,
  /// Axes `[0]`, `[1]`, `[2]` and `[1, 2]`.
  axes: [Value; 4],
  /// The halves of a head, `[4, 4]`.
  split: Value,
  /// The rotary inverse frequencies.
  inv_freq: Value,
  /// `1 / sqrt(head width)`.
  scale: Value,
  /// Minus infinity.
  neg_inf: Value,
}

impl Constants {
  /// Adds every constant to the block.
  fn new(g: &mut Block<'_>) -> Built<Self> {
    Ok(Self {
      heads_shape: g.weight("c.heads_shape")?,
      merge_shape: g.weight("c.merge_shape")?,
      zero: g.weight("c.zero")?,
      one: g.weight("c.one")?,
      axes: [
        g.weight("c.ax0")?,
        g.weight("c.ax1")?,
        g.weight("c.ax2")?,
        g.weight("c.ax12")?,
      ],
      split: g.weight("c.split")?,
      inv_freq: g.weight("c.inv_freq")?,
      scale: g.weight("c.scale")?,
      neg_inf: g.weight("c.neg_inf")?,
    })
  }
}

/// Rebuilds the golden encoder block (convolution, attention with rotary positions and a padding mask, MLP, two
/// poolings; 70 nodes) from its own initializers, in the order its nodes and initializers were first written.
fn rebuild(weights: &[Initializer<'_>]) -> Built<Vec<u8>> {
  let mut graph = Builder::new(20, 9);
  graph.producer("thought-embeddings-probe");
  graph.graph_name("block");
  let x = graph.input(
    "x",
    Dtype::F32,
    &[Dim::param("batch"), Dim::Fixed(8), Dim::param("length")],
  );
  let mask = graph.input("mask", Dtype::Bool, &[Dim::param("batch"), Dim::param("length")]);
  let mut g = Block { graph, weights };
  let c = Constants::new(&mut g)?;
  let [squeeze, sequence, feature, mask_axes] = &c.axes;

  // The convolution over [batch, channels, length], then to [batch, length, width].
  let (conv_weight, conv_bias) = (g.weight("conv.weight")?, g.weight("conv.bias")?);
  let kernel = [Attribute::ints("kernel_shape", &[3]), Attribute::ints("pads", &[1, 1])];
  let conv = g.op(OpType::Conv, &[&x, &conv_weight, &conv_bias], &kernel);
  let hidden = g.op(OpType::Transpose, &[&conv], &[Attribute::ints("perm", &[0, 2, 1])]);

  // Attention with rotary positions and the padding mask.
  let normed = g.layer_norm(&hidden, "ln1")?;
  let query = g.heads(&normed, "q", &c.heads_shape)?;
  let key = g.heads(&normed, "k", &c.heads_shape)?;
  let value = g.heads(&normed, "v", &c.heads_shape)?;

  let length_1 = g.op(
    OpType::Shape,
    &[&hidden],
    &[Attribute::int("start", 1), Attribute::int("end", 2)],
  );
  let length = g.op(OpType::Squeeze, &[&length_1, squeeze], &[]);
  let positions = g.op(OpType::Range, &[&c.zero, &length, &c.one], &[]);
  let positions = g.op(OpType::Cast, &[&positions], &[Attribute::int("to", 1)]);
  let positions = g.op(OpType::Unsqueeze, &[&positions, sequence], &[]);
  let angles = g.op(OpType::Mul, &[&positions, &c.inv_freq], &[]);
  let cos = g.op(OpType::Cos, &[&angles], &[]);
  let sin = g.op(OpType::Sin, &[&angles], &[]);
  let query = g.rope(&query, &cos, &sin, &c.split);
  let key = g.rope(&key, &cos, &sin, &c.split);

  let key_t = g.op(OpType::Transpose, &[&key], &[Attribute::ints("perm", &[0, 1, 3, 2])]);
  let scores = g.op(OpType::MatMul, &[&query, &key_t], &[]);
  let scores = g.op(OpType::Mul, &[&scores, &c.scale], &[]);
  let mask_4d = g.op(OpType::Unsqueeze, &[&mask, mask_axes], &[]);
  let scores = g.op(OpType::Where, &[&mask_4d, &scores, &c.neg_inf], &[]);
  let attention = g.op(OpType::Softmax, &[&scores], &[Attribute::int("axis", -1)]);
  let attended = g.op(OpType::MatMul, &[&attention, &value], &[]);
  let attended = g.op(
    OpType::Transpose,
    &[&attended],
    &[Attribute::ints("perm", &[0, 2, 1, 3])],
  );
  let attended = g.op(OpType::Reshape, &[&attended, &c.merge_shape], &[]);
  let attended = g.linear(&attended, "o")?;
  let hidden = g.op(OpType::Add, &[&hidden, &attended], &[]);

  // The MLP and the final norm.
  let normed = g.layer_norm(&hidden, "ln2")?;
  let wide = g.linear(&normed, "fc1")?;
  let wide = g.op(OpType::Gelu, &[&wide], &[Attribute::string("approximate", "none")]);
  let narrow = g.linear(&wide, "fc2")?;
  let hidden = g.op(OpType::Add, &[&hidden, &narrow], &[]);
  let hidden = g.layer_norm(&hidden, "lnf")?;

  // Masked mean pooling.
  let mask_f = g.op(OpType::Cast, &[&mask], &[Attribute::int("to", 1)]);
  let mask_f = g.op(OpType::Unsqueeze, &[&mask_f, feature], &[]);
  let masked = g.op(OpType::Mul, &[&hidden, &mask_f], &[]);
  let total = g.op(
    OpType::ReduceSum,
    &[&masked, sequence],
    &[Attribute::int("keepdims", 0)],
  );
  let count = g.op(
    OpType::ReduceSum,
    &[&mask_f, sequence],
    &[Attribute::int("keepdims", 0)],
  );
  let mean = g.op(OpType::Div, &[&total, &count], &[]);

  // Attention pooling.
  let score = g.linear(&hidden, "score")?;
  let mask_3d = g.op(OpType::Unsqueeze, &[&mask, feature], &[]);
  let score = g.op(OpType::Where, &[&mask_3d, &score, &c.neg_inf], &[]);
  let share = g.op(OpType::Softmax, &[&score], &[Attribute::int("axis", 1)]);
  let shared = g.op(OpType::Mul, &[&share, &hidden], &[]);
  let pooled = g.op(
    OpType::ReduceSum,
    &[&shared, sequence],
    &[Attribute::int("keepdims", 0)],
  );

  let mean = g.op(OpType::Identity, &[&mean], &[]);
  g.graph.output(&mean, "mean_pool");
  let pooled = g.op(OpType::Identity, &[&pooled], &[]);
  g.graph.output(&pooled, "attn_pool");

  let mut bytes = Vec::new();
  let written = g.graph.finish(&mut bytes)?;
  assert_eq!(written, bytes.len() as u64);

  Ok(bytes)
}

#[test]
fn the_golden_block_is_rebuilt_byte_for_byte_from_its_own_weights() -> TestResult {
  let golden = fixture("block_hand.onnx")?;
  let weights = onnx::initializers(&golden)?;

  let rebuilt = rebuild(&weights)?;

  assert_eq!(weights.len(), 34);
  assert!(
    rebuilt == golden,
    "the graph differs from the one onnx.checker, onnxruntime and tract accepted"
  );

  Ok(())
}

#[test]
fn the_golden_block_checks_with_its_dynamic_axes_inferred_through_the_graph() -> TestResult {
  let info = onnx::check(&fixture("block_hand.onnx")?)?;

  assert_eq!(
    (info.opset, info.ir_version, info.nodes, info.operators.len()),
    (20, 9, 70, 23)
  );
  for output in &info.outputs {
    assert_eq!(output.dtype, Dtype::F32);
    assert_eq!(
      output.dims,
      Some(vec![Dim::param("batch"), Dim::Fixed(32)]),
      "{}",
      output.name
    );
  }

  Ok(())
}

#[test]
fn a_value_no_one_defines_is_caught_by_the_builder() -> TestResult {
  let mut other = Builder::new(20, 9);
  let foreign = other.input("elsewhere", Dtype::F32, &[Dim::Fixed(1)]);
  let mut graph = Builder::new(20, 9);
  let x = graph.input("x", Dtype::F32, &[Dim::Fixed(1)]);
  let sum = graph.node(OpType::Add, &[&x, &foreign], 1, &[]);
  graph.output(&sum[0], "y");

  let error = refused(graph.finish(Vec::new()))?;

  assert!(matches!(&error, FormatsError::UndefinedValue { .. }), "{error}");

  Ok(())
}

#[test]
fn a_value_no_one_defines_is_caught_in_a_file() -> TestResult {
  let bytes = proto::model(
    &[proto::node("Neg", &["ghost"], &["y"])],
    &[("x", 1, &[1])],
    &[("y", 1, &[1])],
  );

  let error = refused(onnx::check(&bytes))?;

  assert!(
    matches!(&error, FormatsError::UndefinedValue { value, .. } if value == "ghost"),
    "{error}"
  );

  Ok(())
}

#[test]
fn a_declared_output_shape_that_disagrees_with_the_graph_is_caught() -> TestResult {
  let bytes = proto::model(
    &[proto::node("Neg", &["x"], &["y"])],
    &[("x", 1, &[3])],
    &[("y", 1, &[4])],
  );

  let error = refused(onnx::check(&bytes))?;

  assert!(error.to_string().contains("graph output `y`"), "{error}");

  Ok(())
}

#[test]
fn shapes_that_cannot_meet_are_caught_where_they_meet() -> TestResult {
  let mut graph = Builder::new(20, 9);
  let left = graph.input("a", Dtype::F32, &[Dim::Fixed(2), Dim::Fixed(3)]);
  let right = graph.input("b", Dtype::F32, &[Dim::Fixed(4), Dim::Fixed(5)]);
  let product = graph.node(OpType::MatMul, &[&left, &right], 1, &[]);
  graph.output(&product[0], "c");

  let error = refused(graph.finish(Vec::new()))?;

  assert!(error.to_string().contains("inner dimensions 3 and 4 differ"), "{error}");

  Ok(())
}

#[test]
fn an_operator_outside_the_supported_set_is_refused_by_check_and_listed_by_inspect() -> TestResult {
  let exported = fixture("burn_mlp.onnx")?;

  let error = refused(onnx::check(&exported))?;
  let contents = inspect_bytes(&exported)?;

  assert!(matches!(error, FormatsError::UnknownOperator { .. }), "{error}");
  assert!(contents.graph.ok_or("no graph")?.nodes > 0);

  Ok(())
}

#[test]
fn outputs_of_inputs_and_initializers_get_an_identity_and_metadata_is_written() -> TestResult {
  let bytes = [0_u8; 8];
  let mut graph = Builder::new(20, 9);
  let x = graph.input("x", Dtype::F32, &[Dim::param("n")]);
  let w = graph.initializer(&TensorView {
    name: "w",
    dtype: Dtype::F32,
    shape: &[2],
    bytes: &bytes,
  });
  graph.output(&x, "x_out");
  graph.output(&w, "w_out");
  graph.metadata("the.card", "{}");

  let mut file = Vec::new();
  graph.finish(&mut file)?;
  let info = onnx::check(&file)?;
  let contents = inspect_bytes(&file)?;

  assert_eq!(info.operators.get("Identity"), Some(&2));
  assert_eq!(info.outputs[1].dims, Some(vec![Dim::Fixed(2)]));
  assert_eq!(contents.metadata.get("the.card").map(String::as_str), Some("{}"));

  Ok(())
}

#[test]
fn sizes_at_the_edge_of_an_i64_are_errors_or_unknown_never_an_overflow() -> TestResult {
  let (weight, edges) = ([0_u8; 4], [i64::MIN, -1, i64::MAX].map(i64::to_le_bytes).concat());
  let mut graph = Builder::new(20, 9);
  let x = graph.input("x", Dtype::F32, &[Dim::Fixed(1), Dim::Fixed(1), Dim::Fixed(i64::MAX)]);
  let w = graph.initializer(&TensorView {
    name: "w",
    dtype: Dtype::F32,
    shape: &[1, 1, 1],
    bytes: &weight,
  });
  let pads = [Attribute::ints("pads", &[i64::MAX, i64::MAX])];
  let conv = graph.node(OpType::Conv, &[&x, &w], 1, &pads);
  graph.output(&conv[0], "y");

  let conv = refused(graph.finish(Vec::new()))?;

  let mut graph = Builder::new(20, 9);
  let [start, delta, limit] = [(0, "start"), (8, "delta"), (16, "limit")].map(|(at, name)| {
    graph.initializer(&TensorView {
      name,
      dtype: Dtype::I64,
      shape: &[],
      bytes: &edges[at..at + 8],
    })
  });
  let range = graph.node(OpType::Range, &[&start, &limit, &delta], 1, &[]);
  graph.output(&range[0], "r");
  let mut file = Vec::new();
  graph.finish(&mut file)?;

  assert!(conv.to_string().contains("overflow"), "{conv}");
  assert_eq!(
    onnx::check(&file)?.outputs[0].dims,
    Some(vec![Dim::Unknown]),
    "MIN / -1 overflows, so the length is unknown"
  );

  Ok(())
}

proptest! {
  #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

  #[test]
  fn a_truncated_or_bit_flipped_graph_is_an_error_never_a_panic(edit in common::edits()) {
    let bytes = mutate(&fixture_case("block_hand.onnx")?, &edit);

    let _ = onnx::check(&bytes);
    let _ = onnx::initializers(&bytes);
    let _ = inspect_bytes(&bytes);
  }
}

/// A hand encoder of the few protobuf messages the tests above need, independent of the crate's.
mod proto {
  /// One graph input or output: its name, element type and dimensions.
  pub type Io<'a> = (&'a str, u64, &'a [u64]);

  /// A varint.
  fn varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
      out.push(value.to_le_bytes()[0] | 0x80);
      value >>= 7;
    }

    out.push(value.to_le_bytes()[0]);
  }

  /// A length-delimited field.
  fn bytes(out: &mut Vec<u8>, field: u64, body: &[u8]) {
    varint(out, (field << 3) | 2);
    varint(out, body.len() as u64);
    out.extend_from_slice(body);
  }

  /// A varint field.
  fn int(out: &mut Vec<u8>, field: u64, value: u64) {
    varint(out, field << 3);
    varint(out, value);
  }

  /// A `NodeProto` without attributes.
  pub fn node(op: &str, inputs: &[&str], outputs: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    for name in inputs {
      bytes(&mut out, 1, name.as_bytes());
    }

    for name in outputs {
      bytes(&mut out, 2, name.as_bytes());
    }

    bytes(&mut out, 3, b"n0");
    bytes(&mut out, 4, op.as_bytes());

    out
  }

  /// A `ValueInfoProto` of a tensor with fixed dimensions.
  fn value_info(name: &str, elem: u64, dims: &[u64]) -> Vec<u8> {
    let mut shape = Vec::new();
    for &dim in dims {
      let mut entry = Vec::new();
      int(&mut entry, 1, dim);
      bytes(&mut shape, 1, &entry);
    }

    let mut tensor = Vec::new();
    int(&mut tensor, 1, elem);
    bytes(&mut tensor, 2, &shape);
    let mut type_proto = Vec::new();
    bytes(&mut type_proto, 1, &tensor);
    let mut out = Vec::new();
    bytes(&mut out, 1, name.as_bytes());
    bytes(&mut out, 2, &type_proto);

    out
  }

  /// A whole `ModelProto` of opset 20.
  pub fn model(nodes: &[Vec<u8>], inputs: &[Io<'_>], outputs: &[Io<'_>]) -> Vec<u8> {
    let mut graph = Vec::new();
    for node in nodes {
      bytes(&mut graph, 1, node);
    }

    for (name, elem, dims) in inputs {
      bytes(&mut graph, 11, &value_info(name, *elem, dims));
    }

    for (name, elem, dims) in outputs {
      bytes(&mut graph, 12, &value_info(name, *elem, dims));
    }

    let mut opset = Vec::new();
    int(&mut opset, 2, 20);
    let mut out = Vec::new();
    int(&mut out, 1, 9);
    bytes(&mut out, 7, &graph);
    bytes(&mut out, 8, &opset);

    out
  }
}
