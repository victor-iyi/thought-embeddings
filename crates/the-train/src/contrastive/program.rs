//! [`ContrastiveFit`] built from a run's inputs, and its slices: updates, the scalars they leave, and validation.

use std::collections::BTreeMap;
use std::time::Instant;

use burn::module::Module;
use serde_json::value::RawValue;
use the_nn::model::Model;
use the_runs::event::{Event, ScalarName};
use the_store::{Artifact, Cancel};
use the_verdict::MetricName;

use super::embed::{Layout, embed_units};
use super::pass::Pass;
use super::score::placed;
use super::{ContrastiveError, ContrastiveFit};
use crate::error::TrainError;
use crate::feed::{FedStep, Feed};
use crate::lifecycle::{
  Best, Boundary, Budget, Program, ProgramInfo, Progress, RunCx, Scored, Snapshot, StatePart, Unit,
};
use crate::objective::Objective;
use crate::optim::ring::Scalars;

/// The scalar every evaluation writes: how long it took, embedding and scoring together.
const EVALUATE_MS: &str = "time/evaluate_ms";

/// The program's name, as a recipe's `program` slot writes it.
const NAME: &str = "contrastive";

impl ContrastiveFit {
  /// The model and the objective.
  ///
  /// # Errors
  ///
  /// [`ContrastiveError::Taken`] when a step failed half way and left them out.
  pub(super) fn modules(&self) -> Result<(&Model, &Objective), TrainError> {
    match (&self.model, &self.objective) {
      (Some(model), Some(objective)) => Ok((model, objective)),
      _ => Err(ContrastiveError::Taken.into()),
    }
  }

  /// One update: `accumulate` batches, the last of which steps the optimiser; `cancel` reaches the feed's start.
  ///
  /// # Errors
  ///
  /// The errors of the feed, the loss masks and the model.
  pub(super) fn update(&mut self, cancel: &Cancel) -> Result<(), TrainError> {
    for _ in 0..self.schedule.accumulate {
      self.batch(cancel)?;
    }

    self.done += 1;

    Ok(())
  }

  /// One batch: the loss of the next step of the plan, its gradient, and the stepper's share of the update.
  ///
  /// # Errors
  ///
  /// The errors of the feed, the loss masks and the model.
  fn batch(&mut self, cancel: &Cancel) -> Result<(), TrainError> {
    let step = next_fed(self.feed(cancel)?)?;
    self.step += 1;

    for (count, &packed) in self.packed.iter_mut().zip(&step.plan.packed_by_role) {
      *count += u64::from(packed);
    }

    self.pass_fed(step, Pass::Step).map(drop)
  }

  /// Writes the scalars of every step the ring holds but the last updates its lag leaves queued, each at the unit
  /// its update finished: a read that never waits for the step the device is computing.
  ///
  /// # Errors
  ///
  /// The stepper's error for a failed read, and the journal's.
  fn flush(&mut self, cx: &mut RunCx<'_>) -> Result<(), TrainError> {
    let scalars = self.stepper.drain_lagged()?;

    self.write(cx, scalars)
  }

  /// Writes every step's scalars the ring holds, the newest included, each at the unit its update finished.
  ///
  /// # Errors
  ///
  /// As [`flush`](Self::flush).
  fn flush_all(&mut self, cx: &mut RunCx<'_>) -> Result<(), TrainError> {
    let scalars = self.stepper.drain()?;

    self.write(cx, scalars)
  }

  /// Writes `scalars`, each step's at the unit its update finished, in the epoch of its last batch.
  ///
  /// # Errors
  ///
  /// The journal's errors.
  fn write(&self, cx: &mut RunCx<'_>, scalars: Scalars) -> Result<(), TrainError> {
    for (update, values) in scalars {
      let v = values
        .into_iter()
        .map(|(name, value)| Ok((ScalarName::new(name)?, value)))
        .collect::<Result<BTreeMap<_, _>, the_runs::RunsError>>()?;
      let epoch = self.schedule.epoch_of(update * self.schedule.accumulate);

      cx.events.emit(update + 1, Event::Scalars { epoch: Some(epoch), v })?;
    }

    Ok(())
  }

  /// The validation readings' vectors, placed among every reading of the frame; `cancel` reaches the feed's start.
  ///
  /// # Errors
  ///
  /// The errors of the feed and the model, and [`ContrastiveError::Read`].
  pub(super) fn validation_vectors(&mut self, cancel: &Cancel) -> Result<the_verdict::Normalised, TrainError> {
    let rows = self.sampler.batch_size() as usize;
    let units = self.validation.units.clone();
    let model = self.modules()?.0.valid();

    // Validation packs its readings too: they count, by role, among the readings packed before selection.
    for &row in &self.validation.rows {
      if let Some(role) = self.scorer.readings.roles[row]
        && let Some(count) = self.packed.get_mut(role as usize)
      {
        *count += 1;
      }
    }

    self.feed(cancel)?;

    let feed = self.feed.as_mut().ok_or(ContrastiveError::Taken)?;
    let mut layout = Layout {
      windowed: self.windowed.as_mut(),
      ladder: &self.options.ladder,
      seed: self.seed,
      compute: &self.compute,
      words: self.words.is_some(),
    };
    // Scoring runs to its end once begun: a stop is answered after it, between two slices.
    let values = embed_units(&model, feed, &self.fit, &mut layout, &units, rows, &Cancel::new())?;
    let dim = values.len().checked_div(units.len()).unwrap_or(0);

    placed(self.scorer.readings.units.len(), dim, &self.validation.rows, &values)
  }
}

#[cfg(feature = "testing")]
impl ContrastiveFit {
  /// One update, then every scalar the ring holds read and dropped, for a benchmark that steps the program by hand:
  /// when it returns, no update and no scalar read is still queued on the device.
  ///
  /// # Errors
  ///
  /// The errors of the feed, the loss masks and the model, and the stepper's error for a failed read.
  pub fn update_settled(&mut self, cancel: &Cancel) -> Result<(), TrainError> {
    self.update(cancel)?;
    self.stepper.drain()?;

    Ok(())
  }
}

impl Program for ContrastiveFit {
  fn info(&self) -> ProgramInfo {
    ProgramInfo {
      name: NAME,
      unit: Unit::Update,
      total: Some(self.schedule.total),
      done: self.done,
      parts: self.recipe.parts(),
    }
  }

  fn advance(&mut self, cx: &mut RunCx<'_>, budget: Budget) -> Result<Progress, TrainError> {
    let mut did = 0;

    // The feed's first start may build a resident arena over the whole fold: the run's interrupt stops it, and the
    // stop is answered here, between slices.
    if self.feed.is_none()
      && let Err(error) = self.feed(cx.cancel)
    {
      if !(error.is_cancelled() && cx.cancel.is_cancelled()) {
        return Err(error);
      }

      self.flush(cx)?;

      return Ok(Progress {
        done: self.done,
        finished: false,
        boundary: Boundary::None,
      });
    }

    loop {
      if self.done >= self.schedule.total {
        self.flush(cx)?;

        return Ok(Progress {
          done: self.done,
          finished: true,
          boundary: Boundary::None,
        });
      }

      let before = self.step;
      self.update(cx.cancel)?;
      did += 1;

      if self.done.is_multiple_of(self.log_every) {
        self.flush(cx)?;
      }

      if self.schedule.evaluates(before, self.step) {
        self.flush(cx)?;

        return Ok(Progress {
          done: self.done,
          finished: self.done >= self.schedule.total,
          boundary: Boundary::Selection,
        });
      }

      if budget.spent(did) || cx.cancel.is_cancelled() {
        self.flush(cx)?;

        return Ok(Progress {
          done: self.done,
          finished: false,
          boundary: Boundary::None,
        });
      }
    }
  }

  fn evaluate(&mut self, cx: &mut RunCx<'_>) -> Result<Vec<Scored>, TrainError> {
    let started = Instant::now();

    // Verdict's rank fills the pool: the feed's worker holds while validation embeds and scores, and goes on after.
    self.feed(cx.cancel)?.hold(true);

    let scored = self.validation_vectors(cx.cancel).and_then(|embeddings| {
      let validation = &self.validation;

      self.scorer.score(
        cx.store,
        &validation.built,
        (&validation.model, validation.resamples),
        &embeddings,
        &Cancel::new(),
      )
    });

    if let Some(feed) = self.feed.as_ref() {
      feed.hold(false);
    }

    let cached = scored?;

    let value = selection_value(&cached.card, self.recipe.select.balanced_k()).ok_or(ContrastiveError::NoMetric)?;
    let text = serde_json::to_string(&cached.card).map_err(|error| ContrastiveError::Read(error.to_string()))?;
    let card = RawValue::from_string(text).map_err(|error| ContrastiveError::Read(error.to_string()))?;

    #[expect(clippy::cast_precision_loss, reason = "milliseconds of one evaluation")]
    let elapsed = started.elapsed().as_millis() as f64;
    let epoch = self.schedule.epoch_of(self.step.saturating_sub(1));

    cx.events.emit(
      self.done,
      Event::Scalars {
        epoch: Some(epoch),
        v: BTreeMap::from([(ScalarName::new(EVALUATE_MS)?, elapsed)]),
      },
    )?;

    Ok(vec![Scored {
      label: self.validation.built.spec.label(),
      key: cached.key,
      card,
      value,
    }])
  }

  fn settle(&mut self, cx: &mut RunCx<'_>) -> Result<(), TrainError> {
    self.flush_all(cx)
  }

  fn ready(&mut self, cx: &mut RunCx<'_>) -> Result<(), TrainError> {
    self.start_early(cx.cancel)
  }

  fn snapshot(&mut self, part: StatePart) -> Result<Snapshot, TrainError> {
    self.state(part)
  }

  fn keep_best(&mut self) -> Result<Best, TrainError> {
    self.keep()
  }

  fn snapshot_with_best(&mut self, part: StatePart, best: bool) -> Result<(Snapshot, Option<Snapshot>), TrainError> {
    self.state_with_best(part, best)
  }

  fn restore(&mut self, state: &Artifact) -> Result<(), TrainError> {
    self.put_back(state)
  }

  fn packed(&self) -> [u64; 4] {
    self.packed
  }
}

/// The next step of `feed` as its worker made it, past the end of an epoch.
///
/// # Errors
///
/// The feed's errors, and [`ContrastiveError::Empty`] when two epochs in a row hold no batch.
fn next_fed(feed: &mut Feed) -> Result<FedStep, TrainError> {
  for _ in 0..2 {
    if let Some(step) = feed.next_fed()? {
      return Ok(step);
    }
  }

  Err(ContrastiveError::Empty("the feed ended two epochs in a row without a batch".to_owned()).into())
}

/// The value a run selects on in `card`: its balanced top-`k` when `balanced` names a cut, else its rank percentile.
///
/// # Examples
///
/// The test `a_word_level_run_learns_one_target_per_word` in `contrastive::words::tests` selects on the balanced
/// top-10 of a vocabulary gallery.
fn selection_value(card: &the_verdict::Scorecard, balanced: Option<u32>) -> Option<f64> {
  match balanced {
    Some(k) => card
      .balanced
      .iter()
      .find(|metric| metric.top.k == k)
      .map(|metric| metric.top.value),
    None => card.metric(MetricName::RankPercentile).map(|metric| metric.value),
  }
}
