//! [`ContrastiveFit`] built from a run's inputs, and its slices: updates, the scalars they leave, and validation.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use burn::module::Module;
use serde_json::value::RawValue;
use the_compute::Compute;
use the_nn::batch::{DeviceBatch, FitOp};
use the_nn::model::{Input, Mode, Model};
use the_nn::weights::{from_bpk, to_bpk};
use the_runs::event::{Event, ScalarName};
use the_store::{Artifact, Cancel};
use the_verdict::{MetricName, ModelFit};
use the_view::{Role, UNSET};

use super::embed::{Layout, embed_units, encode};
use super::feeding::{next_plan, next_step};
use super::schedule::Schedule;
use super::score::{Scorer, label, placed};
use super::{ContrastiveError, ContrastiveFit, Inputs, Validation, legacy_layout, montage, text_table};
use crate::error::TrainError;
use crate::feed::{FeedMode, FeedOptions, FeedSource, StepPlan};
use crate::guard::TrainFrame;
use crate::lifecycle::{Boundary, Budget, Program, ProgramInfo, Progress, RunCx, Scored, Snapshot, StatePart, Unit};
use crate::objective::{Objective, StepMasks};
use crate::optim::{StepGradients, Stepper, cached_gradients, gradients_of};
use crate::parts::{OptimPart, SelectPart};
use crate::recipe::Exec;
use crate::sampler::sampler;

/// The scalar every evaluation writes: how long it took, embedding and scoring together.
const EVALUATE_MS: &str = "time/evaluate_ms";

/// The next step of a feed: its batch (none when the worker only plans) and its plan.
pub(super) type Step = (Option<DeviceBatch>, Arc<StepPlan>);

/// What a pass does with its gradients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Pass {
  /// The stepper's share of the update: a training step.
  Step,
  /// Nothing: the gradients are handed back, and no optimiser state moves.
  Warm,
}

/// The program's name, as a recipe's `program` slot writes it.
const NAME: &str = "contrastive";

impl ContrastiveFit {
  /// The program for `inputs` under `exec` on `compute`, scoring through `scorer`: the model built from the recipe
  /// and the frame's montage with the run's seed, at update 0.
  ///
  /// # Errors
  ///
  /// [`ContrastiveError::Empty`] for a run with no update or no validation reading, [`ContrastiveError::Unsupported`]
  /// for `GradCache` on the Python-equivalent arm, and the errors of the guard, the sampler, the feed, the model, the
  /// objective and the stepper.
  pub(crate) fn new(inputs: &Inputs, scorer: Scorer, exec: &Exec, compute: &Compute) -> Result<Self, TrainError> {
    let mut recipe = inputs.spec.recipe.clone();
    recipe.exec = exec.clone();
    let seed = inputs.spec.seed;

    let OptimPart::Adamw(adamw) = &recipe.optim;
    let SelectPart::RankPercentile(select) = &recipe.select;
    let chunk = adamw.grad_cache.chunk as usize;

    let frame = Arc::new(TrainFrame::new(inputs.frame.clone(), &inputs.splits)?);
    let source = FeedSource::new(Arc::clone(&frame), inputs.fitted.as_ref())?;
    let sampler = sampler(&frame, &recipe.sampler, seed)?;
    let config = recipe.model.config();
    let legacy = legacy_layout(&config);

    // A batch has its own interrupt: a stop is answered between slices, never inside a batch the feed builds (the
    // run's interrupt reaches only the build of a resident arena, through `feed`). Under `GradCache` each chunk is
    // packed on its own, and the fixed-window arm lays its fixed windows out from the plan, so in both the
    // worker only plans; the arm reads no tile, so it never builds a resident arena either.
    let from_recipe = FeedOptions::from_recipe(&recipe, seed);
    let options = FeedOptions {
      cancel: Cancel::new(),
      plan_only: chunk > 0 || legacy.is_some(),
      mode: if legacy.is_some() {
        FeedMode::Stream
      } else {
        from_recipe.mode
      },
      ..from_recipe
    };

    let montage = montage(&inputs.frame, &config)?;
    let built = Model::build(&config, &montage, frame.rate_hz(), inputs.text.dim, seed, compute)?;
    // A model built fresh names its parameters by its encoder's paths, one loaded from a state by its own. Loading
    // the built weights back names them as every restore will, so the optimiser's state (keyed by parameter id)
    // finds its parameters after a resume.
    let bytes = to_bpk(&built)?;
    let (model, _) = from_bpk(built, &bytes, compute)?;
    let objective = Objective::new(&recipe.loss, compute)?;
    let stepper = Stepper::new(&recipe.optim, &recipe.schedule, compute, exec.log_every)?;
    let fit = FitOp::new(source.fit_tables(), compute)?;

    let texts = text_table(inputs, &frame, &scorer, compute)?;

    let schedule = Schedule::new(
      &*sampler,
      u64::from(recipe.budget.epochs),
      u64::from(adamw.accumulate),
      u64::from(select.every),
    );

    if schedule.total == 0 {
      return Err(
        ContrastiveError::Empty(format!(
          "{} batches in {} epochs",
          schedule.ends.last().copied().unwrap_or(0),
          recipe.budget.epochs
        ))
        .into(),
      );
    }

    if chunk > 0 && legacy.is_some() {
      return Err(
        ContrastiveError::Unsupported(
          "optim.grad_cache.chunk under model.kind = \"legacy\": the arm's fixed windows are not cut into chunks"
            .to_owned(),
        )
        .into(),
      );
    }

    let validation = validation(&scorer, select.gallery, recipe.eval.monitor_resamples)?;

    Ok(Self {
      seed,
      compute: compute.clone(),
      source,
      sampler,
      options,
      feed: None,
      arenas: None,
      arena: None,
      model: Some(model),
      objective: Some(objective),
      stepper,
      fit,
      texts,
      montage,
      schedule,
      done: 0,
      step: 0,
      log_every: u64::from(exec.log_every.max(1)),
      chunk,
      legacy,
      packed: [0; 4],
      scorer,
      validation,
      recipe,
    })
  }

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
  fn update(&mut self, cancel: &Cancel) -> Result<(), TrainError> {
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
    let step = self
      .next_batch(true, cancel)?
      .ok_or_else(|| ContrastiveError::Empty("the feed ended without a batch".to_owned()))?;
    self.step += 1;

    for (count, &packed) in self.packed.iter_mut().zip(&step.1.packed_by_role) {
      *count += u64::from(packed);
    }

    self.pass(step, Pass::Step).map(drop)
  }

  /// The next step of the feed: its batch (none when the worker only plans: under `GradCache`, for the
  /// fixed-window arm, and while warming) and its plan. Past the end of an epoch when `past_epoch`; else `None`
  /// at its end. `cancel` reaches the feed's start.
  ///
  /// # Errors
  ///
  /// The feed's errors.
  pub(super) fn next_batch(&mut self, past_epoch: bool, cancel: &Cancel) -> Result<Option<Step>, TrainError> {
    let planned = self.options.plan_only;
    let feed = self.feed(cancel)?;

    Ok(match (planned, past_epoch) {
      (true, true) => Some((None, next_plan(feed)?)),
      (true, false) => feed.next_plan()?.map(|plan| (None, plan)),
      (false, true) => {
        let (batch, plan) = next_step(feed)?;
        Some((Some(batch), plan))
      }
      (false, false) => feed.next()?.map(|(batch, plan)| (Some(batch), plan)),
    })
  }

  /// One forward and backward pass over `step`: for [`Pass::Step`], the stepper's share of the update; for
  /// [`Pass::Warm`], nothing but the gradients, handed back so the caller decides when they are dropped. A step with
  /// no batch is packed here a chunk at a time under `GradCache`; the fixed-window arm lays it out from its plan.
  ///
  /// # Errors
  ///
  /// The errors of the feed, the loss masks and the model.
  pub(super) fn pass(&mut self, (batch, plan): Step, pass: Pass) -> Result<Option<StepGradients>, TrainError> {
    let (update, total) = (self.done, self.schedule.total);
    let device = self.compute.device().clone();

    let masks = StepMasks::new(&plan, &device)?;
    let texts = masks.texts(&self.texts);
    let model = self.model.take().ok_or(ContrastiveError::Taken)?;
    let objective = self.objective.take().ok_or(ContrastiveError::Taken)?;
    let mut gradients = None;

    let (model, objective) = match batch {
      None if self.chunk > 0 => {
        let feed = self.feed.as_mut().ok_or(ContrastiveError::Taken)?;
        let mut chunks: Vec<DeviceBatch> = Vec::new();

        // The worker only planned this step; each chunk is packed and uploaded here, once. They stay on the step
        // thread: a chunk's tiles are cut from its own readings, and the ring holds one host step per slot.
        // A short batch's padding rows come last; a chunk holds its real readings and is padded to its size.
        for units in plan.units.chunks(self.chunk) {
          let real = units.iter().take_while(|&&unit| unit != UNSET).count();
          let (mut chunk, spent) = feed.batch_padded(&units[..real], units.len())?;
          chunk.update = plan.update;
          feed.recycle(spent);
          chunks.push(chunk);
        }

        let inputs: Vec<Input<'_>> = chunks.iter().map(Input::from).collect();

        match pass {
          Pass::Step => self
            .stepper
            .grad_cache(model, objective, &inputs, &self.fit, &texts, &masks, (update, total)),
          Pass::Warm => {
            gradients = Some(cached_gradients(&model, &objective, &inputs, &self.fit, &texts, &masks).0);

            (model, objective)
          }
        }
      }
      batch => {
        let feed = self.feed.as_ref().ok_or(ContrastiveError::Taken)?;
        let mut layout = Layout {
          legacy: self.legacy.as_mut(),
          ladder: &self.options.ladder,
          seed: self.seed,
          compute: &self.compute,
        };
        let z = encode(
          &model,
          feed,
          (batch.as_ref(), &plan),
          &self.fit,
          &mut layout,
          Mode::Train,
        )?;
        let terms = objective.forward(z, texts, &masks);

        match pass {
          Pass::Step => self.stepper.step(model, objective, terms, update, total),
          Pass::Warm => {
            gradients = Some(gradients_of(&terms.total, &model, &objective));

            (model, objective)
          }
        }
      }
    };

    self.model = Some(model);
    self.objective = Some(objective);

    if let Some(feed) = self.feed.as_mut() {
      feed.recycle(plan);
    }

    Ok(gradients)
  }

  /// Writes every step's scalars the ring holds, each at the unit its update finished.
  ///
  /// # Errors
  ///
  /// The stepper's error for a failed read, and the journal's.
  fn flush(&mut self, cx: &mut RunCx<'_>) -> Result<(), TrainError> {
    for (update, values) in self.stepper.drain()? {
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
  fn validation_vectors(&mut self, cancel: &Cancel) -> Result<the_verdict::Normalised, TrainError> {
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
      legacy: self.legacy.as_mut(),
      ladder: &self.options.ladder,
      seed: self.seed,
      compute: &self.compute,
    };
    // Scoring runs to its end once begun: a stop is answered after it, between two slices.
    let values = embed_units(&model, feed, &self.fit, &mut layout, &units, rows, &Cancel::new())?;
    let dim = values.len().checked_div(units.len()).unwrap_or(0);

    placed(self.scorer.readings.units.len(), dim, &self.validation.rows, &values)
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

    let value = cached
      .card
      .metric(MetricName::RankPercentile)
      .map(|metric| metric.value)
      .ok_or(ContrastiveError::NoMetric)?;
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
      label: label(self.validation.built.spec),
      key: cached.key,
      card,
      value,
    }])
  }

  fn snapshot(&mut self, part: StatePart) -> Result<Snapshot, TrainError> {
    self.state(part)
  }

  fn restore(&mut self, state: &Artifact) -> Result<(), TrainError> {
    self.put_back(state)
  }

  fn packed(&self) -> [u64; 4] {
    self.packed
  }
}

/// What validation scores for `select`'s gallery, built once: the validation readings as queries, the training and
/// validation readings as candidates, the training subjects as the model fit.
///
/// # Errors
///
/// [`ContrastiveError::Empty`] when the fold has no validation reading; the errors of building the gallery.
fn validation(scorer: &Scorer, spec: the_verdict::GallerySpec, resamples: u32) -> Result<Validation, TrainError> {
  let readings = &scorer.readings;
  let queries = readings.with_role(Role::Validation);

  if queries.is_empty() {
    return Err(ContrastiveError::Empty("the fold has no validation reading to select on".to_owned()).into());
  }

  let mut candidates = readings.with_role(Role::Train);
  candidates.extend(&queries);
  candidates.sort_unstable();

  let rows = if spec.is_text() {
    queries.clone()
  } else {
    candidates.clone()
  };
  let units = rows.iter().map(|&row| readings.units[row]).collect();

  Ok(Validation {
    built: scorer.build(spec, &queries, &candidates)?,
    rows,
    units,
    model: ModelFit::declared(scorer.subjects(&[Role::Train])),
    resamples,
  })
}
