//! The emitters of the shared blocks: the rotary stack and its blocks, and the attentive pool.

use the_formats::onnx::{Attribute, OpType, Value};

use super::Emit;
use super::graph::Graph;
use crate::blocks::{AttentivePool, RotaryBlock, RotaryStack};

/// The frequencies of a rotation of heads of width `head`, the device's own table rounded once to f32.
fn frequencies(head: usize) -> Vec<f32> {
  #[expect(clippy::cast_possible_truncation, reason = "the table is f32 as the device's is")]
  let values = crate::blocks::frequencies(head)
    .into_iter()
    .map(|value| value as f32)
    .collect();

  values
}

/// `[W, n, d] -> [W, n, d]`: the blocks over shared rotation tables, then the final norm.
///
/// Inputs: `x [W, n, d]`, the positions `[n]` (f32, the same for every row), and the keys' additive mask and
/// validity `[W, n]`. The cosines and sines `[n, rot / 2]` are computed once in the graph, from a `Range` of
/// positions, and broadcast over rows and heads.
impl Emit for RotaryStack {
  fn emit(&self, graph: &mut Graph<'_>, inputs: &[Value]) -> Vec<Value> {
    let [x, positions, additive, valid] = graph.take::<4>("RotaryStack", inputs);
    let head = self.blocks.first().map_or(0, RotaryBlock::head_width);
    let half = head / 2;

    let (cos, sin) = if half == 0 {
      // A head of one channel turns nothing; the blocks never read the tables.
      let zero = graph.float(0.0);
      (zero, zero)
    } else {
      let table = graph.shared_floats(format!("c.rotary(head={head})"), &[half as u64], &frequencies(head));
      let positions = graph.unsqueeze(&positions, &[1]);
      let angles = graph.op(OpType::Mul, &[&positions, &table], &[]);

      (
        graph.op(OpType::Cos, &[&angles], &[]),
        graph.op(OpType::Sin, &[&angles], &[]),
      )
    };

    let additive = graph.unsqueeze(&additive, &[1, 2]);
    let valid = graph.unsqueeze(&valid, &[1, 2]);
    let mut x = x;

    for (index, block) in self.blocks.iter().enumerate() {
      let outputs = graph.scoped("blocks", |graph| {
        graph.scoped(&index.to_string(), |graph| {
          block.emit(graph, &[x, cos, sin, additive, valid])
        })
      });
      x = graph.single("RotaryBlock", &outputs);
    }

    vec![graph.layer_norm("norm", &x)]
  }
}

/// `[W, n, d] -> [W, n, d]`: pre-norm rotary attention, then the feed-forward maps; dropout is absent.
///
/// Inputs: `x [W, n, d]`, the rotation's cosines and sines `[n, rot / 2]`, and the keys' additive mask and validity
/// `[W, 1, 1, n]`. The scores are `q . k / sqrt(head)` plus the mask, the softmax runs over keys, and the weights are
/// multiplied by the validity so a row with no valid key yields zeros.
impl Emit for RotaryBlock {
  fn emit(&self, graph: &mut Graph<'_>, inputs: &[Value]) -> Vec<Value> {
    let [x, cos, sin, additive, valid] = graph.take::<5>("RotaryBlock", inputs);
    let (heads, head) = (to_i64(self.heads), to_i64(self.head));

    let normed = graph.layer_norm("norm1", &x);
    let queries = graph.linear("q", &normed);
    let queries = split_heads(graph, &queries, heads, head);
    let queries = self.rotate(graph, &queries, &cos, &sin);
    let keys = graph.linear("k", &normed);
    let keys = split_heads(graph, &keys, heads, head);
    let keys = self.rotate(graph, &keys, &cos, &sin);
    let values = graph.linear("v", &normed);
    let values = split_heads(graph, &values, heads, head);

    #[expect(
      clippy::cast_precision_loss,
      reason = "a head's width is a small integer, exact in f64"
    )]
    #[expect(
      clippy::cast_possible_truncation,
      reason = "the scale is an f32 on the device as here"
    )]
    let scale = graph.float((1.0 / (self.head as f64).sqrt()) as f32);

    let keys = graph.transpose(&keys, &[0, 1, 3, 2]);
    let scores = graph.op(OpType::MatMul, &[&queries, &keys], &[]);
    let scores = graph.op(OpType::Mul, &[&scores, &scale], &[]);
    let scores = graph.op(OpType::Add, &[&scores, &additive], &[]);
    let weights = graph.op(OpType::Softmax, &[&scores], &[Attribute::int("axis", -1)]);
    let weights = graph.op(OpType::Mul, &[&weights, &valid], &[]);
    let merged = graph.op(OpType::MatMul, &[&weights, &values], &[]);
    let merged = graph.transpose(&merged, &[0, 2, 1, 3]);
    let merged = graph.reshape(&merged, &[0, 0, heads * head]);

    let attended = graph.linear("o", &merged);
    let x = graph.op(OpType::Add, &[&x, &attended], &[]);
    let hidden = graph.layer_norm("norm2", &x);
    let hidden = graph.linear("fc1", &hidden);
    let hidden = graph.gelu(&hidden);
    let hidden = graph.linear("fc2", &hidden);

    vec![graph.op(OpType::Add, &[&x, &hidden], &[])]
  }
}

impl RotaryBlock {
  /// `x [W, heads, n, head]` with each head's channel pairs turned, channel `i` with channel `i + rot / 2`, as
  /// [`Rotation::apply`](crate::blocks::Rotation::apply) does; an odd last channel stays.
  fn rotate(&self, graph: &mut Graph<'_>, x: &Value, cos: &Value, sin: &Value) -> Value {
    let half = self.head / 2;

    if half == 0 {
      return *x;
    }

    // Split into the two halves, and the odd last channel when there is one.
    let mut sizes = vec![to_i64(half); 2];
    if self.head % 2 == 1 {
      sizes.push(1);
    }

    let split = graph.ints(&sizes);
    let parts = graph
      .builder()
      .node(OpType::Split, &[x, &split], sizes.len(), &[Attribute::int("axis", -1)]);
    let [first, second] = graph.take::<2>("Split", parts.get(..2).unwrap_or_default());

    let by_cos = graph.op(OpType::Mul, &[&first, cos], &[]);
    let by_sin = graph.op(OpType::Mul, &[&second, sin], &[]);
    let turned_first = graph.op(OpType::Sub, &[&by_cos, &by_sin], &[]);
    let by_cos = graph.op(OpType::Mul, &[&second, cos], &[]);
    let by_sin = graph.op(OpType::Mul, &[&first, sin], &[]);
    let turned_second = graph.op(OpType::Add, &[&by_cos, &by_sin], &[]);

    let mut turned = vec![turned_first, turned_second];
    turned.extend(parts.get(2).copied());
    let turned: Vec<&Value> = turned.iter().collect();

    graph.op(OpType::Concat, &turned, &[Attribute::int("axis", -1)])
  }
}

/// `[W, n, heads * head] -> [W, heads, n, head]`.
fn split_heads(graph: &mut Graph<'_>, x: &Value, heads: i64, head: i64) -> Value {
  let x = graph.reshape(x, &[0, 0, heads, head]);

  graph.transpose(&x, &[0, 2, 1, 3])
}

/// `[W, n, d] -> [W, d]`: a softmax over the valid rows of a learned score, then the weighted sum.
///
/// Inputs: `x [W, n, d]` and the rows' additive mask and validity `[W, n]`. An item with no valid row pools to zeros.
impl Emit for AttentivePool {
  fn emit(&self, graph: &mut Graph<'_>, inputs: &[Value]) -> Vec<Value> {
    let [x, additive, valid] = graph.take::<3>("AttentivePool", inputs);

    let scores = graph.linear("score", &x);
    let scores = graph.transpose(&scores, &[0, 2, 1]);
    let additive = graph.unsqueeze(&additive, &[1]);
    let scores = graph.op(OpType::Add, &[&scores, &additive], &[]);
    let weights = graph.op(OpType::Softmax, &[&scores], &[Attribute::int("axis", -1)]);
    let valid = graph.unsqueeze(&valid, &[1]);
    let weights = graph.op(OpType::Mul, &[&weights, &valid], &[]);
    let pooled = graph.op(OpType::MatMul, &[&weights, &x], &[]);

    vec![graph.squeeze(&pooled, &[1])]
  }
}

/// The keys of a stage as its attention and pools read them, both `[W, n]` f32.
#[derive(Clone, Copy, Debug)]
pub(super) struct Keys {
  /// 0 where a key is valid, [`MASKED`](crate::blocks::MASKED) where not; added to the scores.
  pub(super) additive: Value,
  /// 1 where a key is valid, 0 where not; multiplies the weights.
  pub(super) valid: Value,
}

/// The additive mask and the validity `[W, n]` of a `bool` validity table, as
/// [`key_mask`](crate::blocks::key_mask) makes them: 0 where valid, [`MASKED`](crate::blocks::MASKED) where not.
pub(super) fn keys(graph: &mut Graph<'_>, valid: &Value) -> Keys {
  let (open, closed) = (graph.float(0.0), graph.float(crate::blocks::MASKED));

  Keys {
    additive: graph.op(OpType::Where, &[valid, &open, &closed], &[]),
    valid: graph.cast_float(valid),
  }
}

/// A size as an ONNX `int64`; every size of a model is far below `i64::MAX`.
pub(super) fn to_i64(size: usize) -> i64 {
  i64::try_from(size).unwrap_or(i64::MAX)
}
