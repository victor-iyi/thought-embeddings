//! What a run leaves on disk: one real state of the encoder, and the bytes a run can leave locally and on a tier.

use the::compute::Compute;
use the::compute::burn::tensor::Tensor;
use the::compute::ops::sum_all;
use the::nn::dropout::Mode;
use the::nn::weights::to_bpk;
use the::runs::artifacts::{CURSOR, StatePart};
use the::store::{Key, npy_bytes};
use the::train::objective::{Objective, Terms};
use the::train::optim::Stepper;
use the::train::recipe::{Exec, Recipe};
use the_train::testing::DEMO_RECIPE;

use super::state::publish;
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::compute::device;
use crate::suites::feed::rig::DEFAULT_RECIPE;
use crate::suites::nn::Workload;
use crate::suites::nn::step::{Prepared, Sizes};
use crate::table::bytes;

/// How long the run the bound is printed for lasts, in seconds: one hour.
const HOUR: u64 = 3_600;

/// The unit the written states hold.
const UNIT: u64 = 1;

/// The `tier_every` setting that pushes some cadence states, beside the default of none.
const TIER_EVERY: u32 = 4;

/// The run the written states belong to.
const RUN: Key = Key::from_bytes([1; 32]);

/// A state's files: each a name and its bytes.
type Files = Vec<(String, Vec<u8>)>;

/// The bytes of one real state of each part, as published.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct States {
  /// A full state: model, objective, optimiser, montage, basis and cursor.
  full: u64,
  /// A `Weights` state: the model alone.
  weights: u64,
}

/// The full states one attempt of `seconds` seconds leaves on disk until a collection: one per cadence period, one per
/// request, and the end state. The same number of `Weights` states can ride with them.
const fn states_per_attempt(seconds: u64, checkpoint_secs: u64, requests: u64) -> u64 {
  seconds.div_ceil(if checkpoint_secs == 0 { 1 } else { checkpoint_secs }) + requests + 1
}

/// The full states an attempt pushes to a tier: the end state, and every `tier_every`-th cadence state (none for 0).
const fn pushed_to_tier(seconds: u64, checkpoint_secs: u64, tier_every: u32) -> u64 {
  let cadence = seconds / if checkpoint_secs == 0 { 1 } else { checkpoint_secs };

  1 + if tier_every == 0 {
    0
  } else {
    cadence / tier_every as u64
  }
}

/// One real step of the encoder of `sizes` under `recipe`'s loss and optimiser, then the files of its two states as
/// the program writes them: a full state (model, objective, optimiser, montage, basis, cursor) and a `Weights` state
/// (model and cursor).
///
/// # Errors
///
/// [`BenchError::Other`] if the model, the objective, the optimiser or a file fails, and [`BenchError::Check`] if the
/// optimiser kept no state.
fn states(compute: &Compute, sizes: Sizes, recipe: &Recipe) -> Result<(Files, Files), BenchError> {
  let montage = sizes.montage()?;
  let Prepared { model, fit, batch, .. } = Prepared::make(compute, sizes, Workload::tiny(), true)?;

  let objective = Objective::new(&recipe.loss, compute).map_err(BenchError::other)?;
  let mut stepper =
    Stepper::new(&recipe.optim, &recipe.schedule, compute, recipe.exec.log_every).map_err(BenchError::other)?;

  // The loss is the sum of the sentence vectors: a real backward pass over every parameter, so the optimiser keeps a
  // moment for each of them, which is what a full state holds.
  let zero = || Tensor::<1>::zeros([1], &compute.training());
  let total = sum_all(model.encode(&batch, &fit, Mode::Train));

  let terms = Terms {
    total,
    e2t: zero(),
    t2e: zero(),
    var: zero(),
    cov: zero(),
    scale: zero(),
    anchors: 0,
    short_band: 0,
  };

  let (model, objective) = stepper.step(model, objective, terms, 0, 1);

  let weights = to_bpk(&model).map_err(BenchError::other)?;
  let optimiser = stepper.record().map_err(BenchError::other)?;

  check(
    optimiser.len() > weights.len(),
    "the optimiser holds moments for every weight",
  )?;

  // The montage files as the program writes them beside the model: the channels and positions as JSON, and the
  // harmonic basis as one `[C, H]` f64 array.
  let layout = serde_json::json!({ "channels": montage.channels, "xyz": montage.xyz, "degree": montage.degree });
  let shape = [montage.channels.len() as u64, montage.width() as u64];
  let cursor = br#"{"units":{"done":1}}"#.to_vec();

  let full = vec![
    ("model.bpk".to_owned(), weights.clone()),
    (
      "objective.bpk".to_owned(),
      to_bpk(&objective).map_err(BenchError::other)?,
    ),
    ("optim.bpk".to_owned(), optimiser),
    ("montage.json".to_owned(), serde_json::to_vec_pretty(&layout)?),
    ("montage/basis.npy".to_owned(), npy_bytes(&shape, &montage.y)?),
    (CURSOR.to_owned(), cursor.clone()),
  ];
  let best = vec![("model.bpk".to_owned(), weights), (CURSOR.to_owned(), cursor)];

  Ok((full, best))
}

/// The lines under the table that say what `states` weigh and what an hour-long attempt can leave.
fn notes(states: States, exec: &Exec, label: &str) -> Vec<String> {
  let secs = exec.checkpoint.secs;
  let local = states_per_attempt(HOUR, secs, 0);
  let each = states.full + states.weights;

  let tier = |every: u32| {
    let pushed = pushed_to_tier(HOUR, secs, every);

    format!("{} states pushed, at most {}", pushed, bytes(pushed * each))
  };

  vec![
    format!(
      "retention: one real state of {label}: a full state is {} ({} bytes), a weights state {} ({} bytes)",
      bytes(states.full),
      states.full,
      bytes(states.weights),
      states.weights
    ),
    format!(
      "retention: per attempt, one hour at checkpoint.secs {secs} with no request leaves at most {local} full and \
       {local} weights states locally until a collection: {} (every restart adds its own)",
      bytes(local * each)
    ),
    format!(
      "retention: per attempt, one hour on a tier at tier_every {}: {}; at tier_every {TIER_EVERY}: {}; the record \
       and the segments come on top",
      exec.tier_every,
      tier(exec.tier_every),
      tier(TIER_EVERY)
    ),
  ]
}

/// The benchmark `retention/bound`: the two states made once, then published to a fresh store each iteration.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the states cannot be made or written.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let quick = suite.quick();
  let compute = device::shared(suite)?;
  let exec = Exec::default();
  let mut lines = Vec::new();

  suite.bench("retention/bound", |b| {
    let scratch = b.scratch();
    let (text, label) = if quick {
      (
        DEMO_RECIPE,
        "a few-parameter encoder and the demo recipe's optimiser (a quick run)",
      )
    } else {
      (DEFAULT_RECIPE, "the default encoder and the default recipe's optimiser")
    };
    let recipe = Recipe::parse(text).map_err(BenchError::other)?;

    // The model, its step and the files are made before the clock: the row times the writes alone.
    let (full, weights) = states(compute, Sizes::of(quick), &recipe)?;
    let mut last = None;

    b.throughput_bytes(full.iter().map(|(_, file)| file.len() as u64).sum());

    // A fresh scratch store each iteration, so every publish is a first one and writes its bytes.
    b.try_iter_with_setup(
      || Ok((scratch.store()?, full.clone(), weights.clone())),
      |(store, full, weights)| {
        let states = States {
          full: publish(&store, &RUN, UNIT, StatePart::Full, full)?
            .manifest
            .total_bytes(),
          weights: publish(&store, &RUN, UNIT, StatePart::Weights, weights)?
            .manifest
            .total_bytes(),
        };
        last = Some(states);

        Ok(states)
      },
    )?;

    if let Some(states) = last {
      lines = notes(states, &exec, label);
    }

    Ok(())
  })?;

  for line in lines {
    suite.note(line);
  }

  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn an_hour_at_the_default_cadence_leaves_seven_full_states() {
    assert_eq!(states_per_attempt(HOUR, 600, 0), 7);
    assert_eq!(states_per_attempt(HOUR, 600, 2), 9);
    assert_eq!(states_per_attempt(10, 600, 0), 2, "a short run still ends with a state");
  }

  #[test]
  fn a_tier_gets_the_end_state_and_every_nth_cadence_state() {
    assert_eq!(pushed_to_tier(HOUR, 600, 0), 1);
    assert_eq!(pushed_to_tier(HOUR, 600, 4), 2);
    assert_eq!(pushed_to_tier(HOUR, 600, 1), 7);
  }
}
