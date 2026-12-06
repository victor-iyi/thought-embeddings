//! [`ContrastiveFit`] built from a run's inputs: the host-only legs (the sampler, its schedule and the validation
//! gallery) on the pool beside the step thread, which builds and uploads everything that lives on the device.

use std::sync::Arc;

use the_compute::Compute;
use the_nn::batch::FitOp;
use the_nn::model::Model;
use the_nn::weights::named;
use the_store::Cancel;
use the_verdict::ModelFit;
use the_view::Role;

use super::schedule::Schedule;
use super::score::Scorer;
use super::words::{set_subjects, word_table};
use super::{ContrastiveError, ContrastiveFit, Inputs, Validation, montage, text_table, windowed_layout};
use crate::error::TrainError;
use crate::feed::{FeedMode, FeedOptions, FeedSource};
use crate::guard::TrainFrame;
use crate::objective::Objective;
use crate::optim::{Stepper, lag_for};
use crate::parts::OptimPart;
use crate::recipe::Exec;
use crate::sampler::{Sampler, sampler};

/// What the pool plans beside the step thread: the sampler and its schedule.
type Planned = (Arc<dyn Sampler>, Schedule);

/// What the step thread builds: everything that lives on the device.
struct OnDevice {
  /// The montage the model is built over.
  montage: the_nn::harmonics::MontageBasis,
  /// The model, its parameters named by their paths.
  model: Model,
  /// The objective.
  objective: Objective,
  /// The optimiser.
  stepper: Stepper,
  /// The fit, on the device.
  fit: FitOp,
  /// The text targets, on the device.
  texts: burn::tensor::Tensor<2>,
  /// For word readings, each epoch row's row of `texts`.
  words: Option<Arc<[u32]>>,
}

impl ContrastiveFit {
  /// The program for `inputs` under `exec` on `compute`, scoring through `scorer`: the model built from the recipe
  /// and the frame's montage with the run's seed, at update 0.
  ///
  /// The sampler, its schedule and the validation gallery are built on the pool while this thread builds and uploads
  /// the model, the objective, the stepper, the fit and the text targets; errors are reported in the order the
  /// legs were once run one after another.
  ///
  /// # Errors
  ///
  /// [`ContrastiveError::Empty`] for a run with no update or no validation reading, [`ContrastiveError::Unsupported`]
  /// for `GradCache` on the windowed model, and the errors of the guard, the sampler, the feed, the model, the
  /// objective and the stepper.
  pub(crate) fn new(inputs: &Inputs, scorer: Scorer, exec: &Exec, compute: &Compute) -> Result<Self, TrainError> {
    let mut recipe = inputs.spec.recipe.clone();
    recipe.exec = exec.clone();
    let seed = inputs.spec.seed;

    let OptimPart::Adamw(adamw) = &recipe.optim;
    let chunk = adamw.grad_cache.chunk as usize;

    let frame = Arc::new(TrainFrame::new(inputs.frame.clone(), &inputs.splits)?);
    let source = FeedSource::new(Arc::clone(&frame), inputs.fitted.as_ref())?;
    let config = recipe.model.config();
    let windowed = windowed_layout(&config);

    // A batch has its own interrupt: a stop is answered between slices, never inside a batch the feed builds (the
    // run's interrupt reaches only the lease and build of a resident arena). The worker builds each step's loss
    // masks, and under `GradCache` cuts the step into chunks and packs each. The windowed model lays its fixed
    // windows out from the plan, so its worker only plans (and builds the masks); it reads no tile, so it never
    // builds a resident arena either.
    let from_recipe = FeedOptions::from_recipe(&recipe, seed);
    let options = FeedOptions {
      cancel: Cancel::new(),
      plan_only: windowed.is_some(),
      chunk: adamw.grad_cache.chunk,
      step_masks: !recipe.view.unit().is_word(),
      mode: if windowed.is_some() {
        FeedMode::Stream
      } else {
        from_recipe.mode
      },
      ..from_recipe
    };

    let epochs = u64::from(recipe.budget.epochs);
    let accumulate = u64::from(adamw.accumulate);
    let every = u64::from(recipe.select.every());
    let (gallery, resamples) = (recipe.select.gallery(), recipe.eval.monitor_resamples);

    let mut planned: Option<Result<Planned, TrainError>> = None;
    let mut validated: Option<Result<Validation, TrainError>> = None;

    // Every upload stays on this thread; the pool's jobs only plan and build host tables.
    let device = rayon::in_place_scope(|scope| {
      let (planned, validated, frame, scorer) = (&mut planned, &mut validated, &frame, &scorer);
      let recipe_sampler = &recipe.sampler;

      scope.spawn(move |_| {
        *planned = Some(sampler(frame, recipe_sampler, seed).map(|sampler| {
          let schedule = Schedule::new(&*sampler, epochs, accumulate, every);

          (sampler, schedule)
        }));
      });
      scope.spawn(move |_| *validated = Some(validation(scorer, gallery, resamples)));

      on_device(inputs, (frame, &source, scorer), &recipe, compute)
    });

    let (sampler, schedule) = planned.unwrap_or_else(|| Err(ContrastiveError::Taken.into()))?;
    let device = device?;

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

    if chunk > 0 && windowed.is_some() {
      return Err(
        ContrastiveError::Unsupported(
          "optim.grad_cache.chunk under model.kind = \"windowed\": its fixed windows are not cut into chunks"
            .to_owned(),
        )
        .into(),
      );
    }

    let validation = validated.unwrap_or_else(|| Err(ContrastiveError::Taken.into()))?;
    let OnDevice {
      montage,
      model,
      objective,
      stepper,
      fit,
      texts,
      words,
    } = device;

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
      best: None,
      objective: Some(objective),
      stepper,
      fit,
      texts,
      words,
      montage,
      schedule,
      done: 0,
      step: 0,
      log_every: u64::from(exec.log_every.max(1)),
      chunk,
      windowed,
      packed: [0; 4],
      scorer,
      validation,
      recipe,
    })
  }
}

/// The legs that upload, on the calling thread in this order: the model (named by its paths, so the optimiser's
/// state keyed by parameter id finds its parameters after a resume, with no tensor read back or uploaded again),
/// the objective, the stepper, the fit and the text targets.
///
/// # Errors
///
/// The errors of the montage, the model, the objective, the stepper, the fit and the text targets.
fn on_device(
  inputs: &Inputs,
  (frame, source, scorer): (&TrainFrame, &FeedSource, &Scorer),
  recipe: &crate::recipe::Recipe,
  compute: &Compute,
) -> Result<OnDevice, TrainError> {
  let config = recipe.model.config();
  let montage = montage(&inputs.frame, &config)?;
  let mut built = Model::build(
    &config,
    &montage,
    frame.rate_hz(),
    inputs.text.dim,
    inputs.spec.seed,
    compute,
  )?;

  recipe.control.apply_to(&mut built);
  set_subjects(&mut built, source);

  let model = named(built, compute);
  let objective = Objective::new(&recipe.loss, compute)?;
  let stepper = Stepper::new(&recipe.optim, &recipe.schedule, compute, recipe.exec.log_every)?.with_lag(lag(compute));
  let fit = FitOp::new(source.fit_tables(), compute)?;
  let (texts, words) = if recipe.view.unit().is_word() {
    let (texts, words) = word_table(inputs, frame, scorer, compute)?;

    (texts, Some(words))
  } else {
    (text_table(inputs, frame, scorer, compute)?, None)
  };

  Ok(OnDevice {
    montage,
    model,
    objective,
    stepper,
    fit,
    texts,
    words,
  })
}

/// Updates a lagged drain of a run on the device of `compute` leaves queued: the backend's, unless a test set
/// another on this thread.
fn lag(compute: &Compute) -> usize {
  let lag = lag_for(compute.identity().id.backend);

  #[cfg(feature = "testing")]
  let lag = crate::testing::lag_override().unwrap_or(lag);

  lag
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

  let mut built = scorer.build(spec, &queries, &candidates)?;

  // Validation's queries are the rows selection reads: a split over stimuli names them selected-on only after.
  if let the_verdict::Fit::TrainStimuli { validated, .. } = &mut built.fit {
    validated.clear();
  }

  Ok(Validation {
    built,
    rows,
    units,
    model: ModelFit::declared(scorer.subjects(&[Role::Train])),
    resamples,
  })
}

#[cfg(test)]
mod tests;
