//! The whole step: the thought encoder and the windowed model each trained for one step, and the closed forms
//! the step's work is counted by.

use rayon::prelude::*;
use the::compute::Compute;
use the::compute::burn::tensor::{Bool, Int, Tensor, TensorData};
use the::compute::ops::sum_all;
use the::nn::batch::FitOp;
use the::nn::config::{HeadConfig, ModelConfig, StackConfig, WindowedConfig};
use the::nn::cost::{ClosedForm, CostShape};
use the::nn::dropout::{MaskSource, Mode, upload_keys};
use the::nn::model::Model;
use the::nn::windowed::WindowedBatch;

use super::lengths::Workload;
use super::stages::{Context, Make};
use super::step::{SEED, id, identity_fit, made_up, montage, word_mask};
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::compute::device::sync;
use crate::suites::lazily;

/// Readings the windowed model's step has at full size: each reading is a window for every one of its slots.
const WINDOWED_READINGS: usize = 8;

/// The windowed model's sizes in a quick run: its default shapes, scaled down.
fn tiny_windowed() -> WindowedConfig {
  WindowedConfig {
    channels: 6,
    window: 21,
    degree: 2,
    mixer_heads: 4,
    filters: 8,
    kernel: 5,
    conformer_heads: 4,
    conformer_layers: 2,
    words: StackConfig {
      width: 16,
      heads: 4,
      layers: 2,
      kernel: None,
      stride: None,
    },
    head: HeadConfig::Plain { hidden: 16 },
    dropout: 0.1,
    brain: None,
  }
}

/// The benchmarks `encoder/step`, `windowed/step` and `cost/closed-form`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a step fails.
pub(super) fn benchmarks(
  suite: &mut Suite,
  context: &mut Option<Context>,
  make: &Make<'_>,
  compute: &Compute,
  workload: &Workload,
) -> Result<(), BenchError> {
  suite.bench("encoder/step", |b| {
    let context = lazily(context, make)?;

    b.throughput_items(3 * context.macs.forward());

    b.try_iter_with_setup(
      || Ok(()),
      |()| {
        let step = &context.step;
        let sentences = step.model.encode(&step.batch, &step.fit, Mode::Train);
        let gradients = sum_all(sentences).backward();

        sync(compute)?;

        let MaskSource::Host(host) = &step.batch.masks else {
          return Err(BenchError::Check("the step reads host masks".to_owned()));
        };

        check(host.fallbacks() == 0, "every dropout site found its host mask")?;

        Ok(gradients)
      },
    )
  })?;

  let quick = suite.quick();

  suite.bench("windowed/step", |b| {
    let config = if quick {
      tiny_windowed()
    } else {
      WindowedConfig::default()
    };
    let workload = if quick {
      workload.clone()
    } else {
      workload.first(WINDOWED_READINGS)
    };
    let step = WindowedStep::make(compute, &config, &workload)?;

    b.throughput_items(step.batch.rows as u64);

    b.try_iter_with_setup(
      || Ok(()),
      |()| {
        let sentences = step.model.encode(&step.batch, &step.fit, Mode::Train);
        let gradients = sum_all(sentences).backward();

        sync(compute)?;

        Ok(gradients)
      },
    )
  })?;

  let mut lines = Vec::new();

  suite.bench("cost/closed-form", |b| {
    let context = lazily(context, make)?;
    let step = &context.step;
    let closed = step.sizes.config.with_text(step.sizes.text_dim as u64);
    let channels = id(step.sizes.channels);
    let (exact, padded) = (step.workload.windows.clone(), step.padded_samples());
    let (words, slots) = (step.workload.readings.clone(), step.padded_words());

    let shape = |windows: &[u32], readings: &[u32]| {
      closed.forward(&CostShape {
        channels,
        window_samples: windows,
        words_per_reading: readings,
      })
    };

    let (needed, run) = (shape(&exact, &words), shape(&padded, &slots));

    b.throughput_items((exact.len() + words.len()) as u64);

    b.try_iter(|| {
      let (needed, run) = (shape(&exact, &words), shape(&padded, &slots));

      check(
        run.macs >= needed.macs,
        "a padded step does at least the work of an exact one",
      )?;

      Ok((needed, run))
    })?;

    lines = cost_notes(&closed, (needed.macs, run.macs), context);

    Ok(())
  })?;

  for line in lines {
    suite.note(line);
  }

  Ok(())
}

/// The lines under the table that print the closed forms: the parameters module by module, the step's multiply-adds
/// as it needs them and as the device runs them, and what each stage row counts.
fn cost_notes(closed: &the::nn::cost::WithText<'_>, (needed, run): (u64, u64), context: &Context) -> Vec<String> {
  let parameters = closed.params_by_module();
  let stages = &context.macs;

  #[expect(
    clippy::cast_precision_loss,
    reason = "a ratio of two counts below 2^53, shown to two places"
  )]
  let waste = run as f64 / needed.max(1) as f64;

  vec![
    format!(
      "cost: {} parameters: projection {}, stem {}, temporal {}, word pool {}, words {}, sentence pool {}, head {}",
      parameters.total(),
      parameters.projection,
      parameters.stem,
      parameters.temporal,
      parameters.word_pool,
      parameters.words,
      parameters.sentence_pool,
      parameters.head
    ),
    format!(
      "cost: one step's forward multiply-adds: {needed} at the exact lengths, {run} at the padded shapes the device \
       runs ({waste:.2} times); a training step counts three times the padded forward"
    ),
    format!(
      "cost: multiply-adds each stage row counts: projection {}, stem {}, temporal attention {}, temporal \
       feed-forward {}, temporal stack {}, pool {}, word stack {}, head {}; the rate column is multiply-adds a second",
      stages.projection,
      stages.stem,
      stages.attention,
      stages.feed_forward,
      stages.stack,
      stages.pool,
      stages.words,
      stages.head
    ),
  ]
}

/// The windowed model's step, on fixed windows: the model and the batch it reads.
struct WindowedStep {
  /// The windowed model.
  model: Model,
  /// The fit.
  fit: FitOp,
  /// One fixed window per word slot.
  batch: WindowedBatch,
}

impl WindowedStep {
  /// The windowed model of `config` and a step of `workload`'s readings: every slot of a reading holds one window of
  /// the model's fixed length, whole where the reading has a word.
  fn make(compute: &Compute, config: &WindowedConfig, workload: &Workload) -> Result<Self, BenchError> {
    let (channels, window) = (config.channels as usize, config.window as usize);
    let basis = montage(channels, config.degree)?;
    let model = Model::build(
      &ModelConfig::Windowed(config.clone()),
      &basis,
      500.0,
      768,
      SEED,
      compute,
    )
    .map_err(BenchError::other)?;

    let fit = identity_fit(channels, compute)?;

    let (rows, words) = (workload.readings.len(), workload.most_words());
    let slots = word_mask(workload, words);
    let windows = rows * words;

    let mut samples = vec![0.0_f32; windows * window * channels];

    // One window to a chunk, so the values do not depend on the number of threads.
    samples
      .par_chunks_mut(window * channels)
      .zip(slots.par_iter())
      .enumerate()
      .for_each(|(at, (values, &real))| {
        if real {
          for (index, value) in values.iter_mut().enumerate() {
            *value = made_up(at * 131 + index * 7);
          }
        }
      });

    let device = compute.device();
    let valid: Vec<bool> = slots
      .iter()
      .flat_map(|&real| std::iter::repeat_n(real, window))
      .collect();
    let window_keys: Vec<u32> = (0..windows).map(id).collect();
    let keys: Vec<u32> = (0..rows).map(id).collect();

    let batch = WindowedBatch {
      samples: Tensor::from_data(TensorData::new(samples, [windows, window, channels]), device),
      valid: Tensor::<2, Bool>::from_data(TensorData::new(valid, [windows, window]), device),
      class: Tensor::<1, Int>::from_data(TensorData::new(vec![0_i32; windows], [windows]), device),
      window_keys: upload_keys(&window_keys, device),
      slots: Tensor::<2, Bool>::from_data(TensorData::new(slots.clone(), [rows, words]), device),
      fixated: Tensor::<2, Bool>::from_data(TensorData::new(slots, [rows, words]), device),
      keys: upload_keys(&keys, device),
      rows,
      words,
      update: 0,
      seed: SEED,
      masks: MaskSource::Device,
    };

    Ok(Self { model, fit, batch })
  }
}
