//! [`run`]: one contrastive run from its spec to its record: inputs, bill and key, then the lifecycle.

mod card;

use std::sync::Arc;

use burn::tensor::{Tensor, TensorData};
use rayon::ThreadPool;
use rayon::prelude::*;
use the_compute::Compute;
use the_runs::artifacts::publish_inputs;
use the_runs::live::host_name;
use the_runs::probe::Probe;
use the_store::{Cancel, Key, Store};
use the_verdict::artifacts::text::TextProvider;
use the_view::{UNSET, View};

use super::inputs::{Inputs, Text, prepare, prepare_in};
use super::score::Scorer;
use super::words::fold_readings;
use super::{ContrastiveError, ContrastiveFit};
use card::identity;

use crate::error::TrainError;
use crate::feed::{FeedMode, resolved_mode};
use crate::guard::TrainFrame;
use crate::keys::{InputsBill, RunSpec};
use crate::lifecycle::{Lifecycle, OpenUploads, Outcome, RunIdentity};
use crate::matrix::SlotParts;
use crate::parts::Program;
use crate::recipe::{Control, Exec, shuffle_rows};
pub(crate) use card::{card_field, card_spec};

/// Runs `spec` to its record, or to a stop: the one entry point for a first start, a resume and a hit.
///
/// The inputs are prepared first (each a store artifact, found on a rerun), so the run's key is known before anything
/// trains; a store that holds the record answers [`Outcome::Hit`] at once. `exec` says how the run executes and never
/// moves its key. `probe` samples the device once a second into the run's system stream.
///
/// # Errors
///
/// The errors of preparing the inputs (the view, the provider, Verdict), of the program, and of the lifecycle. A
/// failure after the attempt started leaves the run where the same call continues it.
///
/// # Examples
///
/// ```no_run
/// use the_compute::Compute;
/// use the_store::{Cancel, Store};
/// use the_train::catalog::{Catalog, PlanOptions};
/// use the_train::lifecycle::Outcome;
/// use the_train::recipe::Exec;
/// use the_verdict::artifacts::text::TextProvider;
///
/// /// Trains the first run of the demo plan and prints its held-out headline.
/// fn first(store: &Store, compute: &Compute, provider: &dyn TextProvider) -> Result<(), the_train::error::TrainError> {
///   let cancel = Cancel::new();
///   let options = PlanOptions::default();
///   let plan = the_train::plan(store, &Catalog::find()?, "demo", "demo", &options, provider, &cancel)?;
///   let outcome = the_train::run(store, &plan.runs[0].spec, compute, &Exec::default(), provider, None, &cancel)?;
///
///   if let Outcome::Finished(run) | Outcome::Hit(run) = outcome {
///     println!("{}", the_train::evaluate(store, &run, compute, &cancel)?.headline());
///   }
///
///   Ok(())
/// }
/// ```
pub fn run(
  store: &Store,
  spec: &RunSpec,
  compute: &Compute,
  exec: &Exec,
  provider: &dyn TextProvider,
  probe: Option<Box<dyn Probe>>,
  cancel: &Cancel,
) -> Result<Outcome, TrainError> {
  run_with(store, spec, compute, exec, provider, cancel, |lifecycle| match probe {
    Some(probe) => lifecycle.with_probe(probe),
    None => lifecycle,
  })
}

/// The key `spec` runs under, with the inputs it reads built or found first (as [`run`] does before anything trains):
/// what a status, a pause or a takeover names the run by.
///
/// # Errors
///
/// The errors of preparing the inputs.
pub fn run_key(store: &Store, spec: &RunSpec, provider: &dyn TextProvider, cancel: &Cancel) -> Result<Key, TrainError> {
  Ok(run_bill(store, spec, provider, cancel)?.1)
}

/// The bill of inputs `spec` reads and the key it runs under, every input built or found first: what [`run`] keys a
/// run by, without loading what only training reads.
///
/// # Errors
///
/// The errors of preparing the inputs.
pub fn run_bill(
  store: &Store,
  spec: &RunSpec,
  provider: &dyn TextProvider,
  cancel: &Cancel,
) -> Result<(InputsBill, Key), TrainError> {
  let inputs = prepare(store, spec, Text::Provider(provider), cancel)?;

  Ok((inputs.bill, inputs.key))
}

/// [`run`], with the lifecycle set up further by `configure`: a probe, or what a host runs once the attempt opens
/// ([`Lifecycle::with_on_open`]); in a test build also a cadence in units or a hook at each point.
///
/// # Errors
///
/// As [`run`].
pub fn run_with<'a>(
  store: &'a Store,
  spec: &RunSpec,
  compute: &'a Compute,
  exec: &'a Exec,
  provider: &dyn TextProvider,
  cancel: &'a Cancel,
  configure: impl FnOnce(Lifecycle<'a>) -> Lifecycle<'a>,
) -> Result<Outcome, TrainError> {
  let inputs = prepare(store, spec, Text::Provider(provider), cancel)?;

  run_inputs(store, &inputs, compute, exec, cancel, configure)
}

/// A run's inputs built or found once (as [`run`] does before anything trains), with the key they make: what a host
/// names the run by before handing the same inputs to [`run_prepared`].
#[derive(Debug)]
pub struct Prepared(Inputs);

impl Prepared {
  /// The key the run runs under.
  #[must_use]
  pub fn key(&self) -> Key {
    self.0.key
  }
}

/// Builds, or finds, the inputs `spec` reads and the key it runs under, for [`run_prepared`].
///
/// # Errors
///
/// The errors of preparing the inputs.
pub fn prepare_run(
  store: &Store,
  spec: &RunSpec,
  provider: &dyn TextProvider,
  cancel: &Cancel,
) -> Result<Prepared, TrainError> {
  Ok(Prepared(prepare(store, spec, Text::Provider(provider), cancel)?))
}

/// [`run_with`] on inputs already prepared by [`prepare_run`]: nothing is prepared a second time.
///
/// # Errors
///
/// As [`run`], less the errors of preparing the inputs.
pub fn run_prepared<'a>(
  store: &'a Store,
  prepared: &Prepared,
  compute: &'a Compute,
  exec: &'a Exec,
  cancel: &'a Cancel,
  configure: impl FnOnce(Lifecycle<'a>) -> Lifecycle<'a>,
) -> Result<Outcome, TrainError> {
  run_inputs(store, &prepared.0, compute, exec, cancel, configure)
}

/// The program [`run_prepared`] builds for `prepared`, at update 0 and outside any lifecycle: for a benchmark that
/// steps it and reads its state by hand.
///
/// # Errors
///
/// The errors of reading the frame's readings, of loading the scorer and of building the program.
#[cfg(feature = "testing")]
pub fn program(
  store: &Store,
  prepared: &Prepared,
  compute: &Compute,
  exec: &Exec,
  cancel: &Cancel,
) -> Result<ContrastiveFit, TrainError> {
  fit(store, &prepared.0, compute, exec, cancel, None)
}

/// The inputs of a planned run on any machine, every one built or found (here or on the tier) in `view`, the
/// dataset opened by the plan's index key (not by its local pin) and narrowed to the run's tasks
/// ([`on_tasks`](super::inputs::on_tasks)): what a worker checks against the plan's bill, then runs.
///
/// # Errors
///
/// The errors of preparing the inputs.
pub(crate) fn planned_inputs(
  store: &Store,
  spec: &RunSpec,
  view: Arc<View>,
  provider: &dyn TextProvider,
  cancel: &Cancel,
) -> Result<Inputs, TrainError> {
  prepare_in(store, view, spec, Text::Provider(provider), cancel)
}

/// [`run`] on inputs already prepared ([`planned_inputs`]), its resident arena leased from the worker's arenas and
/// its feed on the slot's pool (`slot`), with the lifecycle set up further by `configure` (the worker's owner and
/// claim). The run's uploader comes back still open beside the outcome ([`Lifecycle::run_deferred`]): the caller
/// drains it before it gives the claim back. A scorer handed in is dropped unread when the run is not trained.
///
/// # Errors
///
/// As [`run`].
pub(crate) fn run_planned<'a>(
  store: &'a Store,
  inputs: &Inputs,
  compute: &'a Compute,
  exec: &'a Exec,
  cancel: &'a Cancel,
  slot: SlotParts<'_>,
  configure: impl FnOnce(Lifecycle<'a>) -> Lifecycle<'a>,
) -> Result<(Outcome, Option<OpenUploads>), TrainError> {
  let SlotParts {
    arenas,
    pool,
    scorer,
    program,
  } = slot;
  let (identity, lifecycle) = begin(store, inputs, compute, exec, cancel)?;

  configure(lifecycle).run_deferred(identity, |_| {
    let program = match program {
      Some(program) => program,
      None => on_pool(
        fit(store, inputs, compute, exec, cancel, scorer)?.sharing(Some(Arc::clone(arenas))),
        pool,
      ),
    };

    Ok(Box::new(program) as Box<dyn crate::lifecycle::Program>)
  })
}

impl ContrastiveFit {
  /// The program of the planned run on `inputs`, made before its lifecycle starts: built on the device, on the
  /// slot's pool, its resident arena leased from the worker's arenas when its feed reads one. What a slot makes for
  /// its next run while the run before it reads its last held-out batch; [`run_planned`] then runs it as it would
  /// have built it.
  ///
  /// # Errors
  ///
  /// As the program's build in [`run_planned`], and the errors of [`Arenas::lease`](crate::matrix::Arenas::lease).
  pub(crate) fn ahead(
    store: &Store,
    inputs: &Inputs,
    compute: &Compute,
    exec: &Exec,
    cancel: &Cancel,
    slot: SlotParts<'_>,
  ) -> Result<Self, TrainError> {
    let SlotParts {
      arenas, pool, scorer, ..
    } = slot;
    let fitted = fit(store, inputs, compute, exec, cancel, scorer)?;
    let mut program = on_pool(fitted.sharing(Some(Arc::clone(arenas))), pool);

    if resolved_mode(&program.source, &program.options, &program.compute) == FeedMode::Resident {
      program.arena = Some(arenas.lease(&program.source, &program.compute, cancel)?);
    }

    Ok(program)
  }
}

/// The run on its prepared inputs: the bill and the identity, then the lifecycle `configure` finishes setting up. The
/// program builds its own resident arena.
///
/// # Errors
///
/// As [`run`].
fn run_inputs<'a>(
  store: &'a Store,
  inputs: &Inputs,
  compute: &'a Compute,
  exec: &'a Exec,
  cancel: &'a Cancel,
  configure: impl FnOnce(Lifecycle<'a>) -> Lifecycle<'a>,
) -> Result<Outcome, TrainError> {
  let (identity, lifecycle) = begin(store, inputs, compute, exec, cancel)?;

  configure(lifecycle).run(identity, |_| {
    let program = fit(store, inputs, compute, exec, cancel, None)?;

    Ok(Box::new(program) as Box<dyn crate::lifecycle::Program>)
  })
}

/// A run's identity and its lifecycle, before `configure`: the bill published, the tier set when the store has one.
///
/// # Errors
///
/// The store's errors, and those of [`identity`].
fn begin<'a>(
  store: &'a Store,
  inputs: &Inputs,
  compute: &'a Compute,
  exec: &'a Exec,
  cancel: &'a Cancel,
) -> Result<(RunIdentity, Lifecycle<'a>), TrainError> {
  // The ridge baseline trains no model, so it has no lifecycle: it stops before a run is opened rather than training
  // the contrastive model under its name.
  if inputs.spec.recipe.program == Program::Ridge {
    return Err(
      ContrastiveError::Unsupported(
        "program = \"ridge\" is fitted by `the_train::ridge::ridge`, not trained".to_owned(),
      )
      .into(),
    );
  }

  let (bill, _) = publish_inputs(&store.without_tier(), &inputs.bill.lines())?;
  let identity = identity(inputs, bill.manifest.key, compute, exec)?;

  let mut lifecycle = Lifecycle::new(store, exec, cancel).with_compute(compute);

  if store.has_remote() {
    lifecycle = lifecycle.with_remote(store, host_name());
  }

  Ok((identity, lifecycle))
}

// What only training reads is loaded once the lifecycle builds the program: a run the store already holds never
// reads its text vectors or makes its gaze features.
/// The run's program, on `scorer` when one was loaded ahead, else on one loaded now.
///
/// # Errors
///
/// The errors of reading the frame's readings, of [`Scorer::load`] and of [`ContrastiveFit::new`].
fn fit(
  store: &Store,
  inputs: &Inputs,
  compute: &Compute,
  exec: &Exec,
  cancel: &Cancel,
  scorer: Option<Scorer>,
) -> Result<ContrastiveFit, TrainError> {
  if let Some(scorer) = scorer {
    return ContrastiveFit::new(inputs, scorer, exec, compute);
  }

  let stored = fold_readings(store, &inputs.view, &inputs.frame, &inputs.spec.recipe, None, cancel)?;
  let scorer = Scorer::load(store, inputs, stored, cancel)?;

  ContrastiveFit::new(inputs, scorer, exec, compute)
}

/// `program`, its feed started on `pool` when one is given.
fn on_pool(mut program: ContrastiveFit, pool: Option<&Arc<ThreadPool>>) -> ContrastiveFit {
  if let Some(pool) = pool {
    #[cfg(all(test, feature = "testing"))]
    crate::matrix::logged::saw_pool(pool);

    program.options.pool = Some(Arc::clone(pool));
  }

  program
}

/// The spec the newest state of the unfinished run `run` records in its card: what starting it again runs. `None` when
/// this store pins no state of it.
///
/// # Errors
///
/// [`ContrastiveError::Record`] when the pinned state is not in the store or its card holds no spec that reads, and
/// the store's errors.
///
/// # Examples
///
/// ```
/// use the_store::{Key, Store};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let run: Key = "0".repeat(64).parse()?;
///
/// assert!(the_train::stopped_spec(&store, &run)?.is_none(), "an empty store holds no state of any run");
/// # Ok(())
/// # }
/// ```
pub fn stopped_spec(store: &Store, run: &Key) -> Result<Option<RunSpec>, TrainError> {
  Ok(crate::host::resumable(store, run)?.map(|resumable| resumable.spec))
}

/// Rows of the text table one rayon task copies at the least: a row is one memory copy, so a task of fewer would cost
/// more to hand out than to do.
const TEXT_ROWS_PER_TASK: usize = 64;

/// The text targets on the device, `[stimuli, d_e]`: row `i` the vector of the splits' stimulus row `i`, zero for a
/// stimulus no training or validation reading reads.
///
/// Each row is copied as stored, f32, from the mapped targets ([`Scorer::stored_vectors`]): the same bits as the
/// scoring copy narrowed back, with no conversion. The unit test `the_text_table_holds_the_stored_rows_bit_for_bit`
/// shows it on a demo fold.
///
/// # Errors
///
/// [`ContrastiveError::Text`] for a training or validation reading whose text has no vector, or a width that is not
/// the provider's; the store's error for targets that do not map.
pub(crate) fn text_table(
  inputs: &Inputs,
  frame: &TrainFrame,
  scorer: &Scorer,
  compute: &Compute,
) -> Result<Tensor<2>, TrainError> {
  let values = text_values(inputs, frame, scorer)?;
  let rows = inputs.splits.stimuli().len().max(1);
  let dim = values.len() / rows;

  Ok(Tensor::from_data(
    TensorData::new(values, [rows, dim]),
    compute.device(),
  ))
}

/// The host values of [`text_table`], `[stimuli.max(1), d_e]` row-major.
///
/// # Errors
///
/// As [`text_table`].
fn text_values(inputs: &Inputs, frame: &TrainFrame, scorer: &Scorer) -> Result<Vec<f32>, TrainError> {
  let stimuli = inputs.splits.stimuli();
  let dim = scorer.vectors.vectors.dim();

  if dim != inputs.text.dim {
    return Err(
      ContrastiveError::Text(format!(
        "the vectors are {dim} wide; the provider said {}",
        inputs.text.dim
      ))
      .into(),
    );
  }

  let mut needed = vec![false; stimuli.len()];
  // Stimuli read by validation, which the shuffled control never moves.
  let mut validated = vec![false; stimuli.len()];

  for (unit, validation) in frame
    .train()
    .iter()
    .map(|unit| (unit, false))
    .chain(frame.validation().iter().map(|unit| (unit, true)))
  {
    if let Some(info) = frame.unit(*unit)
      && info.stimulus != UNSET
      && let Some(flag) = needed.get_mut(info.stimulus as usize)
    {
      *flag = true;
      validated[info.stimulus as usize] |= validation;
    }
  }

  // A needed text without a vector is an error, the first in row order; any other is a zero row.
  for (&id, _) in stimuli.iter().zip(&needed).filter(|(_, needed)| **needed) {
    scorer.text_row(id)?;
  }

  let file = scorer.stored_vectors()?;
  let stored = file.as_slice::<f32>()?;
  let ids = &scorer.vectors.ids;
  let mut values = vec![0.0_f32; stimuli.len().max(1) * dim];

  // Each row is its own copy, so the table is the same at any thread count.
  values
    .par_chunks_mut(dim)
    .zip(stimuli)
    .with_min_len(TEXT_ROWS_PER_TASK)
    .for_each(|(into, id)| {
      if let Ok(at) = ids.binary_search(id) {
        into.copy_from_slice(&stored[at * dim..(at + 1) * dim]);
      }
    });

  if inputs.spec.recipe.control == Control::Shuffled {
    let training: Vec<usize> = (0..stimuli.len())
      .filter(|&row| needed[row] && !validated[row])
      .collect();

    shuffle_rows(&mut values, dim, &training, inputs.spec.seed);
  }

  Ok(values)
}

#[cfg(all(test, feature = "testing"))]
mod tests;
