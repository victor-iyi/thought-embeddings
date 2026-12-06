//! The profile of one step, a stage at a time: each stage's forward pass, and its forward and backward passes
//! together, over every tile (or every reading) of the step.
//!
//! A stage reads inputs made before the clock starts and cut from the graph, so its row is its own cost and nothing
//! upstream. Every routine ends in a device wait. The multiply-adds a row counts are the closed forms' over the
//! shapes the device runs (every window at its tile's width), so the rate is what the device achieves.

use the::compute::Compute;
use the::compute::burn::tensor::{FloatDType, Tensor};
use the::compute::ops::sum_all;
use the::nn::blocks::{Rotation, key_mask};
use the::nn::cost::macs_block_linear;
use the::nn::dropout::Mode;
use the::nn::encoder::Encoder;
use the::train::feed::StemGeometry;

use super::step::Prepared;
use crate::error::BenchError;
use crate::suite::Suite;
use crate::suites::compute::device::sync;
use crate::suites::lazily;

/// What a stage reads: the step, and the tensors every stage upstream of it made, cut from the graph.
pub(super) struct Context {
  /// The step.
  pub(super) step: Prepared,
  /// The step's encoder: the same weights as the step's model, held on their own so a stage borrows no enum.
  encoder: Encoder,
  /// Each tile's inputs to the stages of the temporal part.
  tiles: Vec<TileInputs>,
  /// The readings' inputs to the stages of the word part.
  readings: ReadingInputs,
  /// The closed form of the encoder at the text width.
  pub(super) macs: Macs,
}

/// One tile's tensors between two stages.
struct TileInputs {
  /// `[W, T, C]`: the fitted samples.
  fitted: Tensor<3>,
  /// `[W]`: each window's gain.
  gain: Tensor<1>,
  /// `[W, T, K]`: after the projection.
  projected: Tensor<3>,
  /// `[W, n, d_t]`: after the stem.
  tokens: Tensor<3>,
  /// `[W, 1, 1, n]`: the additive key mask of the tokens.
  mask: Tensor<4>,
  /// `[W, n]`: the temporal positions.
  positions: Tensor<2>,
  /// `[W, n, d_t]`: after the temporal stack.
  stacked: Tensor<3>,
}

/// The readings' tensors between two stages.
struct ReadingInputs {
  /// `[B, L, d_w]`: the words gathered into readings.
  gathered: Tensor<3>,
  /// `[B, 1, 1, L]`: the additive key mask of the slots.
  mask: Tensor<4>,
  /// `[B, L]`: the slots' positions.
  positions: Tensor<2>,
  /// `[B, L, d_w]`: after the word stack.
  stacked: Tensor<3>,
}

/// The multiply-adds of each stage over the step, from the closed forms at the padded shapes.
pub(super) struct Macs {
  /// Elements the fit writes: it has no multiply-adds.
  pub(super) fit: u64,
  /// The projection: its filters once, then every window's product.
  pub(super) projection: u64,
  /// The stem.
  pub(super) stem: u64,
  /// The attention halves of the temporal blocks.
  pub(super) attention: u64,
  /// The feed-forward halves of the temporal blocks.
  pub(super) feed_forward: u64,
  /// Both halves.
  pub(super) stack: u64,
  /// The word pool.
  pub(super) pool: u64,
  /// The word stack.
  pub(super) words: u64,
  /// The sentence pool and the head.
  pub(super) head: u64,
}

impl Macs {
  /// The forward multiply-adds of the whole step, every stage counted once (the temporal stack, not its halves).
  pub(super) const fn forward(&self) -> u64 {
    self.projection + self.stem + self.stack + self.pool + self.words + self.head
  }
}

impl Context {
  /// Makes the step's inputs stage by stage, on `compute`.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] when the step or one of its tensors cannot be made.
  pub(super) fn make(step: Prepared) -> Result<Self, BenchError> {
    let encoder = step.encoder()?.clone();
    let device = step.compute.device();
    let batch = &step.batch;
    let filters = encoder.filters(FloatDType::F32);

    let mut tiles = Vec::new();
    let mut word_vectors = Vec::new();

    for (index, tile) in batch.tiles.iter().enumerate() {
      let cx = batch.tile_cx(index, Mode::Train);
      let fitted = step.fit.forward(tile);
      let gain = step.fit.gain(tile);
      let projected = encoder
        .projection
        .forward(fitted.clone(), &filters, gain.clone())
        .detach();
      let tokens = encoder.stem.forward(projected.clone()).detach();
      let mask = key_mask(encoder.stem.token_valid(tile.valid.clone(), tile.tokens));
      let positions = encoder.temporal_positions(tile.windows, tile.tokens, FloatDType::F32, device);
      let stacked = encoder
        .temporal
        .forward(tokens.clone(), &positions, &mask, &cx)
        .detach();

      word_vectors.push(encoder.word_pool.forward(stacked.clone(), &mask).detach());
      tiles.push(TileInputs {
        fitted,
        gain,
        projected,
        tokens,
        mask,
        positions,
        stacked,
      });
    }

    let (rows, words) = (batch.rows, batch.words);
    let table = encoder.table(word_vectors);
    let [_, width] = table.dims();
    let gathered = table
      .select(0, batch.place.clone())
      .reshape([rows, words, width])
      .detach();
    let mask = key_mask(batch.word_mask.clone());
    let positions = encoder.word_positions(rows, words, FloatDType::F32, device);
    let stacked = encoder
      .words
      .forward(gathered.clone(), &positions, &mask, &batch.readings_cx(Mode::Train))
      .detach();

    let macs = macs(&step);

    Ok(Self {
      tiles,
      readings: ReadingInputs {
        gathered,
        mask,
        positions,
        stacked,
      },
      macs,
      encoder,
      step,
    })
  }
}

/// The closed forms of the step's stages, at the shapes its device runs.
fn macs(step: &Prepared) -> Macs {
  let config = &step.sizes.config;
  let closed = config.with_text(step.sizes.text_dim as u64);
  let channels = step.sizes.channels as u64;
  let (d_t, f_t, layers) = (
    u64::from(config.temporal.width),
    config.temporal.feed_forward() as u64,
    u64::from(config.temporal.layers),
  );

  let mut totals = Macs {
    fit: 0,
    projection: closed.filters(channels),
    stem: 0,
    attention: 0,
    feed_forward: 0,
    stack: 0,
    pool: 0,
    words: 0,
    head: 0,
  };

  // The fit runs over every sample of a tile, the stem's padding included: `s n + k - s` per window.
  let geometry = StemGeometry::of_encoder(config);

  for tile in &step.batch.tiles {
    let tokens = tile.tokens as u64;
    let window = closed.window(channels, u64::from(geometry.stride) * tokens);
    let count = tile.windows as u64;
    // A block's linear work split by the closed form itself: with no feed-forward width it is the attention's maps,
    // and what the feed-forward width adds is the feed-forward maps, so the two rows sum to the stack's.
    let maps = macs_block_linear(tokens, d_t, 0);
    let attention = layers * maps + window.quadratic;
    let feed_forward = layers * (macs_block_linear(tokens, d_t, f_t) - maps);

    totals.fit += count * geometry.samples(tile.tokens) as u64 * channels;
    totals.projection += count * window.projection;
    totals.stem += count * window.stem;
    totals.attention += count * attention;
    totals.feed_forward += count * feed_forward;
    totals.stack += count * (window.linear + window.quadratic);
    totals.pool += count * window.pool;
  }

  let reading = closed.reading(step.layout.words as u64);
  let rows = step.layout.rows as u64;

  totals.words = rows * (reading.linear + reading.quadratic);
  totals.head = rows * reading.pool_and_head;

  totals
}

/// How a context is made, the first time a benchmark asks for it.
pub(super) type Make<'a> = dyn Fn() -> Result<Context, BenchError> + 'a;

/// What the step's stage `name` is: whether it has weights, how many units (tiles, or the readings) make the step,
/// and the multiply-adds it counts.
struct Spec {
  /// The stage's name in the benchmark's.
  name: &'static str,
  /// Whether it has weights, so a backward pass has something to do.
  weighted: bool,
  /// How many units of the context the stage runs over.
  units: fn(&Context) -> usize,
  /// The multiply-adds it counts.
  counted: fn(&Context) -> u64,
}

/// Adds the benchmarks `stage/<name>/forward` and, for a stage with weights, `stage/<name>/backward`.
///
/// `forward(context, unit)` is the stage's output for tile (or the readings) number `unit`; `units` of them make
/// the step. The backward row runs the forward pass and then the backward pass from the sum of its output.
fn stage<const D: usize>(
  (suite, context, make, compute): (&mut Suite, &mut Option<Context>, &Make<'_>, &Compute),
  Spec {
    name,
    weighted,
    units,
    counted,
  }: Spec,
  forward: impl Fn(&Context, usize) -> Tensor<D>,
) -> Result<(), BenchError> {
  suite.bench(&format!("stage/{name}/forward"), |b| {
    let context = lazily(context, make)?;

    b.throughput_items(counted(context));

    b.try_iter_with_setup(
      || Ok(()),
      |()| {
        let outputs: Vec<Tensor<D>> = (0..units(context)).map(|unit| forward(context, unit)).collect();

        sync(compute)?;

        Ok(outputs)
      },
    )
  })?;

  if !weighted {
    return Ok(());
  }

  suite.bench(&format!("stage/{name}/backward"), |b| {
    let context = lazily(context, make)?;

    b.throughput_items(3 * counted(context));

    b.try_iter_with_setup(
      || Ok(()),
      |()| {
        let gradients: Vec<_> = (0..units(context))
          .map(|unit| sum_all(forward(context, unit)).backward())
          .collect();

        sync(compute)?;

        Ok(gradients)
      },
    )
  })
}

/// The attention half of every block of the encoder's temporal stack, in order, over tile `unit`.
fn attention_halves(c: &Context, unit: usize) -> Tensor<3> {
  let inputs = &c.tiles[unit];
  let cx = c.step.batch.tile_cx(unit, Mode::Train);
  let head = c.step.sizes.config.temporal.head_width();
  let rotation = Rotation::new(&inputs.positions, head, FloatDType::F32);

  c.encoder
    .temporal
    .blocks()
    .iter()
    .fold(inputs.tokens.clone(), |x, block| {
      block.attention_half(x, &rotation, &inputs.mask, &cx)
    })
}

/// The feed-forward half of every block of the encoder's temporal stack, in order, over tile `unit`.
fn feed_forward_halves(c: &Context, unit: usize) -> Tensor<3> {
  let cx = c.step.batch.tile_cx(unit, Mode::Train);

  c.encoder
    .temporal
    .blocks()
    .iter()
    .fold(c.tiles[unit].tokens.clone(), |x, block| block.feed_forward_half(x, &cx))
}

/// The stage benchmarks.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a stage fails.
pub(super) fn benchmarks(
  suite: &mut Suite,
  context: &mut Option<Context>,
  make: &Make<'_>,
  compute: &Compute,
) -> Result<(), BenchError> {
  let tiles: fn(&Context) -> usize = |context| context.tiles.len();
  let one: fn(&Context) -> usize = |_| 1;
  let with = |name, weighted, units, counted| Spec {
    name,
    weighted,
    units,
    counted,
  };

  stage(
    (suite, context, make, compute),
    with("fit", false, tiles, |c| c.macs.fit),
    |c, unit| c.step.fit.forward(&c.step.batch.tiles[unit]),
  )?;

  stage(
    (suite, context, make, compute),
    with("projection", true, tiles, |c| c.macs.projection),
    |c, unit| {
      let filters = c.encoder.filters(FloatDType::F32);
      let inputs = &c.tiles[unit];

      c.encoder
        .projection
        .forward(inputs.fitted.clone(), &filters, inputs.gain.clone())
    },
  )?;

  stage(
    (suite, context, make, compute),
    with("stem", true, tiles, |c| c.macs.stem),
    |c, unit| c.encoder.stem.forward(c.tiles[unit].projected.clone()),
  )?;

  stage(
    (suite, context, make, compute),
    with("temporal-attention", true, tiles, |c| c.macs.attention),
    attention_halves,
  )?;

  stage(
    (suite, context, make, compute),
    with("temporal-feed-forward", true, tiles, |c| c.macs.feed_forward),
    feed_forward_halves,
  )?;

  stage(
    (suite, context, make, compute),
    with("temporal-stack", true, tiles, |c| c.macs.stack),
    |c, unit| {
      let inputs = &c.tiles[unit];
      let cx = c.step.batch.tile_cx(unit, Mode::Train);

      c.encoder
        .temporal
        .forward(inputs.tokens.clone(), &inputs.positions, &inputs.mask, &cx)
    },
  )?;

  stage(
    (suite, context, make, compute),
    with("pool", true, tiles, |c| c.macs.pool),
    |c, unit| {
      let inputs = &c.tiles[unit];

      c.encoder.word_pool.forward(inputs.stacked.clone(), &inputs.mask)
    },
  )?;

  stage(
    (suite, context, make, compute),
    with("word-stack", true, one, |c| c.macs.words),
    |c, _| {
      let readings = &c.readings;

      c.encoder.words.forward(
        readings.gathered.clone(),
        &readings.positions,
        &readings.mask,
        &c.step.batch.readings_cx(Mode::Train),
      )
    },
  )?;

  stage(
    (suite, context, make, compute),
    with("head", true, one, |c| c.macs.head),
    |c, _| {
      let readings = &c.readings;
      let pooled = c
        .encoder
        .sentence_pool
        .forward(readings.stacked.clone(), &readings.mask);

      c.encoder.head.forward(pooled, &c.step.batch.readings_cx(Mode::Train))
    },
  )
}
