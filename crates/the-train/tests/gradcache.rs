//! `GradCache` within 1e-5 of the full batch at dropout 0.1 on Flex, for chunks of 2 and 4 readings and for any
//! layout of consecutive chunks; and a windowed run asked for chunks is refused when it starts, before any batch.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

use std::collections::BTreeMap;
use std::error::Error;

use burn::module::{Module, ModuleVisitor, Param};
use burn::optim::GradientsParams;
use burn::tensor::{Bool, Int, Tensor, TensorData};
use the_nn::batch::{DeviceBatch, FitOp, FitScale, FitTables, Tile};
use the_nn::config::{EncoderConfig, HeadConfig, ModelConfig, StackConfig};
use the_nn::dropout::MaskSource;
use the_nn::harmonics::MontageBasis;
use the_nn::model::{Input, Model};
use the_store::{Cancel, Store};
use the_train::feed::StepPlan;
use the_train::lifecycle::Outcome;
use the_train::objective::{Objective, StepMasks};
use the_train::optim::{StepGradients, Stepper, cached_gradients, full_gradients};
use the_train::parts::{InfoNce, LossPart, OptimPart, SchedulePart};
use the_train::recipe::Exec;
use the_train::testing::{HashedText, flex_compute, scratch_spec, windowed_recipe};
use the_view::testing;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Channels of the synthetic recordings.
const CHANNELS: usize = 6;

/// The text width.
const TEXT_DIM: usize = 8;

/// The sample rate of the synthetic recordings, in Hz.
const RATE_HZ: f64 = 500.0;

/// The step's update index and the run's seed: the dropout masks' keys beside the rows.
const UPDATE: u64 = 3;

/// The run's seed.
const SEED: u64 = 17;

/// Readings in the batch; texts are `reading % TEXTS`.
const READINGS: usize = 8;

/// Unique texts in the batch.
const TEXTS: usize = 4;

/// The largest gradient difference allowed, relative to the largest gradient. Measured here: at most 7.8e-7 over
/// every layout below; the bound is the one `GradCache` is held to.
const TOLERANCE: f64 = 1e-5;

/// One reading of the synthetic batch: its row id and its windows (tokens, window row id).
struct Reading {
  /// The reading's dropout row id.
  key: u32,
  /// Each word's window: its tokens and its dropout row id.
  windows: Vec<(usize, u32)>,
}

/// Eight readings of one to three words, windows of 2, 3 or 5 tokens.
fn readings() -> Vec<Reading> {
  (0..READINGS)
    .map(|reading| {
      let words = 1 + reading % 3;
      let key = u32::try_from(reading).expect("few readings");

      Reading {
        key: 40 + key,
        windows: (0..words)
          .map(|word| {
            (
              [2, 3, 5][(reading + word) % 3],
              100 + 10 * key + u32::try_from(word).expect("few words"),
            )
          })
          .collect(),
      }
    })
    .collect()
}

/// Word slots of every batch: the most words a reading has, the same in every chunk.
const SLOTS: usize = 3;

/// A deterministic sample of window `key` at time `t`, channel `c`.
#[expect(clippy::cast_precision_loss, reason = "small integers")]
fn sample(key: u32, t: usize, c: usize) -> f32 {
  ((key as f32) * 0.37 + (t as f32) * 0.21 + (c as f32) * 1.3).sin()
}

/// The device batch of `readings` (in order), at the step's update and seed, with masks drawn on the device.
fn batch(readings: &[Reading]) -> DeviceBatch {
  let device = flex_compute().expect("Flex resolves").device();

  // Windows by token count, in reading then word order inside each: one tile per count.
  let mut by_tokens: BTreeMap<usize, Vec<(usize, usize, u32)>> = BTreeMap::new();

  for (row, reading) in readings.iter().enumerate() {
    for (slot, &(tokens, key)) in reading.windows.iter().enumerate() {
      by_tokens.entry(tokens).or_default().push((row, slot, key));
    }
  }

  let windows: usize = by_tokens.values().map(Vec::len).sum();
  let mut place = vec![i32::try_from(windows).expect("few windows"); readings.len() * SLOTS];
  let mut tiles = Vec::new();
  let mut table = 0;

  for (&tokens, list) in &by_tokens {
    let length = Tile::samples_for(tokens);
    let count = list.len();
    let samples: Vec<f32> = list
      .iter()
      .flat_map(|&(_, _, key)| (0..length).flat_map(move |t| (0..CHANNELS).map(move |c| sample(key, t, c))))
      .collect();
    let keys: Vec<i32> = list
      .iter()
      .map(|&(_, _, key)| i32::try_from(key).expect("small keys"))
      .collect();

    for (at, &(row, slot, _)) in list.iter().enumerate() {
      place[row * SLOTS + slot] = i32::try_from(table + at).expect("few windows");
    }

    tiles.push(Tile {
      samples: Tensor::from_data(TensorData::new(samples, [count, length, CHANNELS]), device),
      valid: Tensor::<2, Bool>::from_data(TensorData::new(vec![true; count * length], [count, length]), device),
      class: Tensor::<1, Int>::from_data(TensorData::new(vec![0_i32; count], [count]), device),
      keys: Tensor::<1, Int>::from_data(TensorData::new(keys, [count]), device),
      tokens,
      windows: count,
    });
    table += count;
  }

  let word_mask: Vec<bool> = readings
    .iter()
    .flat_map(|reading| (0..SLOTS).map(move |slot| slot < reading.windows.len()))
    .collect();
  let keys: Vec<i32> = readings
    .iter()
    .map(|reading| i32::try_from(reading.key).expect("small keys"))
    .collect();

  DeviceBatch {
    tiles,
    place: Tensor::from_data(TensorData::new(place, [readings.len() * SLOTS]), device),
    word_mask: Tensor::from_data(TensorData::new(word_mask, [readings.len(), SLOTS]), device),
    keys: Tensor::from_data(TensorData::new(keys, [readings.len()]), device),
    rows: readings.len(),
    words: SLOTS,
    update: UPDATE,
    seed: SEED,
    masks: MaskSource::Device,
  }
}

/// The identity fit: one group, one recording, every channel good.
fn fit() -> Result<FitOp> {
  let tables = FitTables {
    shift: vec![0.0; CHANNELS],
    scale: FitScale::Diagonal(vec![1.0; CHANNELS]),
    good: vec![1; CHANNELS],
    class_group: vec![0],
    class_recording: vec![0],
    channels: CHANNELS,
    clamp: None,
  };

  Ok(FitOp::new(&tables, flex_compute()?)?)
}

/// A small encoder at dropout 0.1 over a six-channel spiral montage.
fn model() -> Result<Model> {
  let config = EncoderConfig {
    degree: 2,
    filters: 4,
    temporal: StackConfig {
      width: 8,
      heads: 2,
      layers: 1,
      kernel: Some(25),
      stride: Some(4),
    },
    words: StackConfig {
      width: 16,
      heads: 2,
      layers: 1,
      kernel: None,
      stride: None,
    },
    head: HeadConfig::Plain { hidden: 16 },
    dropout: 0.1,
    ..EncoderConfig::default()
  };
  let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
  let names: Vec<String> = (0..CHANNELS).map(|c| format!("E{c}")).collect();
  #[expect(clippy::cast_precision_loss, reason = "few channels")]
  let positions: Vec<[f64; 3]> = (0..CHANNELS)
    .map(|c| {
      let z = 1.0 - 1.1 * (c as f64 + 0.5) / CHANNELS as f64;
      let r = (1.0 - z * z).sqrt();
      let angle = golden * c as f64;

      [9.0 * r * angle.cos(), 9.0 * r * angle.sin(), 9.0 * z]
    })
    .collect();
  let montage = MontageBasis::from_positions(&names, &positions, config.degree)?;

  Ok(Model::build(
    &ModelConfig::Encoder(config),
    &montage,
    RATE_HZ,
    TEXT_DIM,
    SEED,
    flex_compute()?,
  )?)
}

/// The step's masks: reading `r` reads text `r % TEXTS`, every text a candidate of every anchor.
fn masks() -> Result<StepMasks> {
  let mut plan = StepPlan::default();
  let readers = u16::try_from(READINGS / TEXTS)?;

  for reading in 0..READINGS {
    plan.units.push(u32::try_from(reading)?);
    plan.column.push(u32::try_from(reading % TEXTS)?);
    plan.text.push(u32::try_from(reading % TEXTS)?);
    plan.candidate.extend([1; TEXTS]);
    plan.count.extend([readers; TEXTS]);
  }

  Ok(StepMasks::new(&plan, flex_compute()?.device())?)
}

/// Unit text vectors, `[TEXTS, TEXT_DIM]`.
#[expect(clippy::cast_precision_loss, reason = "small integers")]
fn texts() -> Tensor<2> {
  let values: Vec<f32> = (0..TEXTS)
    .flat_map(|text| {
      let row: Vec<f32> = (0..TEXT_DIM).map(|d| ((text * 7 + d * 3) as f32 * 0.9).cos()).collect();
      let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();

      row.into_iter().map(move |v| v / norm)
    })
    .collect();

  Tensor::from_data(
    TensorData::new(values, [TEXTS, TEXT_DIM]),
    flex_compute().expect("Flex resolves").device(),
  )
}

/// Every gradient of `module` in `grads`, by parameter, as f64.
fn collect<M: Module>(grads: &GradientsParams, module: &M) -> Vec<Vec<f64>> {
  /// Reads each parameter's gradient.
  struct Read<'a>(&'a GradientsParams, Vec<Vec<f64>>);

  impl ModuleVisitor for Read<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
      let values: Vec<f32> = self
        .0
        .get::<D>(param.id)
        .map_or_default(|grad| grad.into_data().convert::<f32>().try_to_vec().unwrap_or_default());

      self.1.push(values.into_iter().map(f64::from).collect());
    }
  }

  let mut read = Read(grads, Vec::new());
  module.visit(&mut read);

  read.1
}

/// The largest difference between two gradients over the largest absolute value of the first.
fn relative(want: &[Vec<f64>], got: &[Vec<f64>]) -> f64 {
  let peak = want.iter().flatten().fold(0.0_f64, |peak, v| peak.max(v.abs()));
  let error = want
    .iter()
    .zip(got)
    .flat_map(|(a, b)| {
      assert_eq!(a.len(), b.len(), "one gradient per parameter element");
      a.iter().zip(b).map(|(x, y)| (x - y).abs())
    })
    .fold(0.0_f64, f64::max);

  error / peak
}

/// The cached gradients of the batch cut into consecutive chunks of `sizes` readings.
fn cached(model: &Model, objective: &Objective, sizes: &[usize]) -> Result<StepGradients> {
  let all = readings();
  let mut start = 0;
  let mut batches = Vec::new();

  for &size in sizes {
    batches.push(batch(&all[start..start + size]));
    start += size;
  }

  assert_eq!(start, READINGS, "the chunks cover the batch");

  let chunks: Vec<Input<'_>> = batches.iter().map(Input::from).collect();
  let (gradients, _) = cached_gradients(model, objective, &chunks, &fit()?, &texts(), &masks()?);

  Ok(gradients)
}

#[test]
fn gradcache_equals_the_full_batch_within_1e_5_for_any_chunk_layout() -> Result<()> {
  let model = model()?;
  let objective = Objective::new(&LossPart::InfoNce(InfoNce::default()), flex_compute()?)?;
  let full = batch(&readings());
  let (want, terms) = full_gradients(&model, &objective, &full, &fit()?, &texts(), &masks()?);
  let want_model = collect(&want.model, &model);
  let want_scale = collect(&want.objective, &objective);

  assert!(
    want_model.iter().flatten().any(|g| *g != 0.0),
    "the full batch has a gradient"
  );
  assert_eq!(terms.anchors, 8, "every reading is an anchor");

  let layouts: [&[usize]; 6] = [&[2, 2, 2, 2], &[4, 4], &[3, 5], &[1, 7], &[5, 1, 2], &[8]];
  let mut worst = 0.0_f64;

  for sizes in layouts {
    let got = cached(&model, &objective, sizes)?;
    let model_error = relative(&want_model, &collect(&got.model, &model));
    let scale_error = relative(&want_scale, &collect(&got.objective, &objective));

    println!("chunks {sizes:?}: model gradient {model_error:.3e}, logit scale gradient {scale_error:.3e} (relative)");
    assert!(model_error < TOLERANCE, "chunks {sizes:?}: {model_error:.3e}");
    assert!(scale_error < TOLERANCE, "chunks {sizes:?}: {scale_error:.3e}");
    worst = worst.max(model_error).max(scale_error);
  }

  println!("largest relative difference over every layout: {worst:.3e}");

  Ok(())
}

#[test]
fn dropout_is_on_in_both_passes() -> Result<()> {
  let model = model()?;
  let objective = Objective::new(&LossPart::InfoNce(InfoNce::default()), flex_compute()?)?;
  let full = batch(&readings());
  let train = model.encode(&full, &fit()?, the_nn::model::Mode::Train);
  let evaluate = model.encode(&full, &fit()?, the_nn::model::Mode::Evaluate);
  let difference = (train - evaluate)
    .abs()
    .max()
    .into_data()
    .convert::<f32>()
    .try_to_vec::<f32>();

  assert!(
    difference.is_ok_and(|values| values[0] > 1e-4),
    "dropout 0.1 changes the sentence vectors, so the masks of the two passes are put to the test"
  );

  // And a GradCache step updates the model and the scale, its scalars in the ring.
  let mut stepper = Stepper::new(&OptimPart::default(), &SchedulePart::default(), flex_compute()?, 10)?;
  let batches: Vec<DeviceBatch> = [0..4, 4..8]
    .into_iter()
    .map(|range| batch(&readings()[range]))
    .collect();
  let chunks: Vec<Input<'_>> = batches.iter().map(Input::from).collect();
  let before = objective
    .logit_scale
    .val()
    .into_data()
    .convert::<f32>()
    .try_to_vec::<f32>()
    .map_err(|e| format!("{e:?}"))?;
  let (_, objective) = stepper.grad_cache(model, objective, &chunks, &fit()?, &texts(), &masks()?, (0, 10));
  let after = objective
    .logit_scale
    .val()
    .into_data()
    .convert::<f32>()
    .try_to_vec::<f32>()
    .map_err(|e| format!("{e:?}"))?;
  let scalars = stepper.drain()?;

  assert_ne!(before, after, "the logit scale took a gradient in pass 2 and moved");
  assert_eq!(scalars.len(), 1);

  Ok(())
}

#[test]
fn grad_cache_chunks_are_refused_for_the_windowed_model() -> Result<()> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_reading_cohort(&store, "reading", 1)?;

  let recipe = windowed_recipe(&store, "reading")?.with("optim.grad_cache.chunk", serde_json::json!(2))?;
  let spec = scratch_spec(&store, "reading", &["read"], recipe, 0, 1)?;

  // The program refuses as it is built, after the model and before its feed starts: no batch is made.
  let started = the_train::run(
    &store,
    &spec,
    flex_compute()?,
    &Exec::default(),
    &HashedText,
    None,
    &Cancel::new(),
  );

  let message = match started {
    Err(error) => error.to_string(),
    Ok(Outcome::Finished(_)) => return Err("the run trained".into()),
    Ok(other) => format!("{other:?}"),
  };
  println!("refused: {message}");

  assert!(
    message.contains("optim.grad_cache.chunk") && message.contains("windowed"),
    "{message}"
  );

  Ok(())
}
