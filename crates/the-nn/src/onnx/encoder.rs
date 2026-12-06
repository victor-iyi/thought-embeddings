//! The emitters of the thought encoder's own modules, of the fit that feeds it, and of the model.

use burn::tensor::FloatDType;
use the_formats::onnx::{Attribute, OpType, Value};

use super::blocks::{keys, to_i64};
use super::graph::Graph;
use super::{Emit, OnnxError};
use crate::batch::{FitScale, FitTables};
use crate::config::ModelKind;
use crate::encoder::{Encoder, Head, MontageProjection, Stem, WordPool};
use crate::model::Model;

/// `[N, T, C] -> [N, T, K]`: the samples through the montage's filters, each window scaled by its gain.
///
/// Inputs: the fitted samples `[N, T, C]` and the gains `[N, 1, 1]`. The filters `A = (Y diag(exp g)) P` are
/// computed once on the device and stored as one initializer, `filters [C, K]`: the training montage is baked in, and
/// the graph needs no exponential.
impl Emit for MontageProjection {
  fn emit(&self, graph: &mut Graph<'_>, inputs: &[Value]) -> Vec<Value> {
    let [samples, gain] = graph.take::<2>("MontageProjection", inputs);
    let filters = graph.derived("filters", self.filters(FloatDType::F32));
    let projected = graph.op(OpType::MatMul, &[&samples, &filters], &[]);

    vec![graph.op(OpType::Mul, &[&projected, &gain], &[])]
  }
}

/// `[N, T, K] -> [N, n, d]`: the unpadded strided convolution over time, GELU, the norm.
impl Emit for Stem {
  fn emit(&self, graph: &mut Graph<'_>, inputs: &[Value]) -> Vec<Value> {
    let [x] = graph.take::<1>("Stem", inputs);
    let (weight, bias) = graph.scoped("conv", |graph| (graph.param("weight"), graph.param("bias")));
    let x = graph.transpose(&x, &[0, 2, 1]);
    let attributes = [
      Attribute::ints("kernel_shape", &[to_i64(self.kernel)]),
      Attribute::ints("strides", &[to_i64(self.stride)]),
      Attribute::ints("pads", &[0, 0]),
      Attribute::ints("dilations", &[1]),
    ];
    let tokens = graph.op(OpType::Conv, &[&x, &weight, &bias], &attributes);
    let tokens = graph.transpose(&tokens, &[0, 2, 1]);
    let tokens = graph.gelu(&tokens);

    vec![graph.layer_norm("norm", &tokens)]
  }
}

/// `[N, n, d_t] -> [N, d_w]`: the attentive pool over a window's valid tokens, then the map to the word width.
///
/// Inputs: the tokens and their keys' additive mask and validity `[N, n]`.
impl Emit for WordPool {
  fn emit(&self, graph: &mut Graph<'_>, inputs: &[Value]) -> Vec<Value> {
    let pooled = graph.scoped("pool", |graph| self.pool.emit(graph, inputs));
    let pooled = graph.single("AttentivePool", &pooled);

    vec![graph.linear("map", &pooled)]
  }
}

/// `[B, d_w] -> [B, d_e]`: `Linear`, GELU, `Linear`; dropout is absent.
impl Emit for Head {
  fn emit(&self, graph: &mut Graph<'_>, inputs: &[Value]) -> Vec<Value> {
    let [x] = graph.take::<1>("Head", inputs);
    let hidden = graph.linear("fc1", &x);
    let hidden = graph.gelu(&hidden);

    vec![graph.linear("fc2", &hidden)]
  }
}

/// Fitted samples of one tile to sentence vectors.
///
/// Inputs: the fitted samples `[N, T, C]`, the gains `[N]`, the windows' valid sample counts `[N]` (`int64`), the
/// table rows of the word slots `[B, L]` (`int64`, `N` for an empty slot) and the word mask `[B, L]` (`bool`). Output:
/// the sentence vectors `[B, d_e]`, not normalised.
///
/// Token `i` of a window is valid when `s i` is below the window's count, the stem's rule for a window whose valid
/// samples start at its lead. Temporal positions are `i * s * 125 / rate_hz` and word positions the slot index, made
/// in the graph from a `Range` over the tile's own sizes, so one graph runs every tile shape. A temporal position is
/// the index times the step in f32, where the device rounds the f64 product once: the two agree exactly whenever the
/// step and its multiples are exact in f32, as at 500 and 1000 Hz.
impl Emit for Encoder {
  fn emit(&self, graph: &mut Graph<'_>, inputs: &[Value]) -> Vec<Value> {
    let [samples, gain, lengths, place, word_mask] = graph.take::<5>("Encoder", inputs);

    let gain = graph.unsqueeze(&gain, &[1, 2]);
    let projected = graph.scoped("projection", |graph| self.projection.emit(graph, &[samples, gain]));
    let projected = graph.single("MontageProjection", &projected);
    let tokens = graph.scoped("stem", |graph| self.stem.emit(graph, &[projected]));
    let tokens = graph.single("Stem", &tokens);

    // A token is valid when the first of its samples is: `s i < length`.
    let count = graph.size(&tokens, 1);
    let index = graph.range(&count);
    let stride = graph.int(to_i64(self.stem.stride));
    let first = graph.op(OpType::Mul, &[&index, &stride], &[]);
    let lengths = graph.unsqueeze(&lengths, &[1]);
    let token_valid = graph.op(OpType::Less, &[&first, &lengths], &[]);
    let token_keys = keys(graph, &token_valid);

    #[expect(clippy::cast_possible_truncation, reason = "positions are f32 on the device as here")]
    let step = graph.float(self.position_step() as f32);
    let positions = graph.cast_float(&index);
    let positions = graph.op(OpType::Mul, &[&positions, &step], &[]);

    let temporal = [tokens, positions, token_keys.additive, token_keys.valid];
    let tokens = graph.scoped("temporal", |graph| self.temporal.emit(graph, &temporal));
    let tokens = graph.single("RotaryStack", &tokens);
    let words = graph.scoped("word_pool", |graph| {
      self
        .word_pool
        .emit(graph, &[tokens, token_keys.additive, token_keys.valid])
    });
    let words = graph.single("WordPool", &words);

    // The tile's word vectors, then one zero row that every empty slot points at; each slot gathers its row.
    let width = self.word_pool.map.weight.dims()[1];
    let zero = graph.shared_floats(format!("c.zero_row({width})"), &[1, width as u64], &vec![0.0; width]);
    let table = graph.op(OpType::Concat, &[&words, &zero], &[Attribute::int("axis", 0)]);
    let x = graph.op(OpType::Gather, &[&table, &place], &[Attribute::int("axis", 0)]);

    let slots = graph.size(&place, 1);
    let slots = graph.range(&slots);
    let positions = graph.cast_float(&slots);
    let word_keys = keys(graph, &word_mask);

    let reading = [x, positions, word_keys.additive, word_keys.valid];
    let x = graph.scoped("words", |graph| self.words.emit(graph, &reading));
    let x = graph.single("RotaryStack", &x);
    let sentences = graph.scoped("sentence_pool", |graph| {
      self
        .sentence_pool
        .emit(graph, &[x, word_keys.additive, word_keys.valid])
    });
    let sentences = graph.single("AttentivePool", &sentences);

    graph.scoped("head", |graph| self.head.emit(graph, &[sentences]))
  }
}

/// The thought encoder under its variant's name, as the model's weight files name its tensors. The ONNX graph is
/// written for the thought encoder only: a windowed model is refused with [`OnnxError::Unsupported`].
impl Emit for Model {
  fn emit(&self, graph: &mut Graph<'_>, inputs: &[Value]) -> Vec<Value> {
    match self {
      Self::Encoder(encoder) => graph.scoped("Encoder", |graph| encoder.emit(graph, inputs)),
      Self::Windowed(_) => {
        graph.fail(OnnxError::Unsupported {
          kind: ModelKind::Windowed,
        });
        Vec::new()
      }
    }
  }
}

/// The fit, its tables baked in as initializers under `fit.`: raw samples to fitted samples and gains.
///
/// Inputs: the raw samples `[N, T, C]`, the windows' classes `[N]` (`int64`) and the samples' validity `[N, T]`
/// (f32). Outputs: the fitted samples `[N, T, C]`, `((x - shift[g]) * scale[g]) * good[r] * valid` (or the samples
/// times the transpose of the group's matrix for Euclidean alignment), and the gains `[N]`, `C` over the good channels
/// of each window's recording (0 for a recording with none). `g` and `r` are read from the class in the graph.
impl Emit for FitTables {
  fn emit(&self, graph: &mut Graph<'_>, inputs: &[Value]) -> Vec<Value> {
    let [samples, class, valid] = graph.take::<3>("FitTables", inputs);
    let channels = self.channels as u64;
    let (groups, recordings) = (self.groups() as u64, self.recordings() as u64);
    let flags: Vec<f32> = self.good.iter().map(|flag| f32::from(u8::from(*flag != 0))).collect();

    let shift = graph.floats("fit.shift", &[groups, channels], &self.shift);
    let scale = match &self.scale {
      FitScale::Diagonal(scale) => graph.floats("fit.scale", &[groups, channels], scale),
      FitScale::Full(matrix) => graph.floats("fit.scale", &[groups, channels, channels], matrix),
    };
    let good = graph.floats("fit.good", &[recordings, channels], &flags);
    let class_group = indices(graph, "fit.class_group", &self.class_group);
    let class_recording = indices(graph, "fit.class_recording", &self.class_recording);

    let gather = |graph: &mut Graph<'_>, table: &Value, rows: &Value| {
      graph.op(OpType::Gather, &[table, rows], &[Attribute::int("axis", 0)])
    };
    let group = gather(graph, &class_group, &class);
    let recording = gather(graph, &class_recording, &class);

    let shift = gather(graph, &shift, &group);
    let shift = graph.unsqueeze(&shift, &[1]);
    let centred = graph.op(OpType::Sub, &[&samples, &shift], &[]);
    let scale = gather(graph, &scale, &group);
    let scaled = match &self.scale {
      FitScale::Diagonal(_) => {
        let scale = graph.unsqueeze(&scale, &[1]);
        graph.op(OpType::Mul, &[&centred, &scale], &[])
      }
      FitScale::Full(_) => {
        // Row `c` of a group's matrix gives output channel `c`, so the samples multiply its transpose.
        let matrix = graph.transpose(&scale, &[0, 2, 1]);
        graph.op(OpType::MatMul, &[&centred, &matrix], &[])
      }
    };

    let good = gather(graph, &good, &recording);
    let good_rows = graph.unsqueeze(&good, &[1]);
    let valid = graph.unsqueeze(&valid, &[2]);
    let fitted = graph.op(OpType::Mul, &[&scaled, &good_rows], &[]);
    let fitted = graph.op(OpType::Mul, &[&fitted, &valid], &[]);

    // `C / good`, and 0 where a recording has no good channel: the division's infinity is never selected.
    let axes = graph.ints(&[1]);
    let count = graph.op(OpType::ReduceSum, &[&good, &axes], &[Attribute::int("keepdims", 0)]);
    let (zero, total) = (graph.float(0.0), graph.float(channels_f32(self.channels)));
    let some = graph.op(OpType::Less, &[&zero, &count], &[]);
    let gain = graph.op(OpType::Div, &[&total, &count], &[]);
    let gain = graph.op(OpType::Where, &[&some, &gain, &zero], &[]);

    vec![fitted, gain]
  }
}

/// The validity `[N, T]` (f32) of samples laid out as the stem expects: `length` valid rows after the stem's lead.
pub(super) fn sample_valid(graph: &mut Graph<'_>, stem: &Stem, samples: &Value, lengths: &Value) -> Value {
  let rows = graph.size(samples, 1);
  let rows = graph.range(&rows);
  let lead = graph.int(to_i64(stem.lead()));
  let offset = graph.op(OpType::Sub, &[&rows, &lead], &[]);
  let lengths = graph.unsqueeze(lengths, &[1]);
  let before_end = graph.op(OpType::Less, &[&offset, &lengths], &[]);
  let minus_one = graph.int(-1);
  let after_start = graph.op(OpType::Less, &[&minus_one, &offset], &[]);
  let before_end = graph.cast_float(&before_end);
  let after_start = graph.cast_float(&after_start);

  graph.op(OpType::Mul, &[&before_end, &after_start], &[])
}

/// An `int64` initializer of row indices.
fn indices(graph: &mut Graph<'_>, name: &str, rows: &[u32]) -> Value {
  let values: Vec<u8> = rows.iter().flat_map(|row| i64::from(*row).to_le_bytes()).collect();

  graph.builder().initializer(&the_formats::TensorView {
    name,
    dtype: the_formats::Dtype::I64,
    shape: &[rows.len() as u64],
    bytes: &values,
  })
}

/// A channel count as an f32, exact for every count below 2^24, as the device's fit computes it.
#[expect(
  clippy::cast_precision_loss,
  reason = "channel counts are far below 2^24, where f32 is exact"
)]
const fn channels_f32(count: usize) -> f32 {
  count as f32
}
