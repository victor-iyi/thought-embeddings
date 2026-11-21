//! A run's state: the model, the objective and the optimiser's moments written to the store and put back, and the
//! full-state read and cadence seal of a contrastive program.

use std::cell::RefCell;

use the::nn::model::Model;
use the::nn::weights::{digest, from_bpk, to_bpk, to_bpk_with_digest};
use the::runs::artifacts::{CURSOR, StatePart};
use the::store::{Artifact, Cancel, Key, Store};
use the::train::ContrastiveFit;
use the::train::contrastive::prepare_run;
use the::train::feed::FeedMode;
use the::train::lifecycle::Program;
use the::train::objective::Objective;
use the::train::optim::{Stepper, parameters};
use the_train::testing::HashedText;

use super::Shared;
use super::composed::{exec, spec};
use super::direct::Direct;
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::feed::rig::{Rig, SEED};
use crate::suites::lazily;
use crate::suites::runs::state;
use crate::table::bytes;

/// The updates the state of these benchmarks is taken after: enough that the optimiser holds moments.
const UPDATES: u64 = 2;

/// A state's files: each a name and its bytes.
type Files = Vec<(String, Vec<u8>)>;

/// The state's files as the program writes them, without the montage: model, objective and optimiser.
///
/// # Errors
///
/// [`BenchError::Other`] when a tensor cannot be read back to the host.
fn files(run: &Direct<'_>) -> Result<(Files, Key), BenchError> {
  let (model, weights) = to_bpk_with_digest(run.model()?).map_err(BenchError::other)?;

  Ok((
    vec![
      ("model.bpk".to_owned(), model),
      (
        "objective.bpk".to_owned(),
        to_bpk(run.objective()?).map_err(BenchError::other)?,
      ),
      (
        "optim.bpk".to_owned(),
        run.stepper().record().map_err(BenchError::other)?,
      ),
      (CURSOR.to_owned(), br#"{"done":2}"#.to_vec()),
    ],
    weights,
  ))
}

/// Publishes the files as a full state of one attempt of a run, in `store`.
///
/// # Errors
///
/// [`BenchError::Other`] when the store refuses the state.
fn publish(store: &Store, files: Files) -> Result<Artifact, BenchError> {
  state::publish(store, &Key::from_bytes([2; 32]), UPDATES, StatePart::Full, files)
}

/// A run after a few updates, ready to be written.
///
/// # Errors
///
/// [`BenchError::Other`] for a step that fails.
fn trained(rig: &Rig) -> Result<Direct<'_>, BenchError> {
  let mut run = Direct::new(rig, SEED, FeedMode::Stream)?;

  for _ in 0..UPDATES.min(run.total()) {
    run.update()?;
  }

  run.settle()?;

  Ok(run)
}

/// The benchmarks `state/write`, `state/restore`, `seal/state-reads` and `seal/flex`. `state/write` keeps the files
/// it wrote first for `state/restore`, which trains its own only when it runs alone.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a state cannot be written, or a restored model or optimiser is not the one written.
pub(super) fn benchmarks(suite: &mut Suite, shared: &mut Shared) -> Result<(), BenchError> {
  let lazy = &shared.rig;
  let notes = &mut shared.notes;
  let mut written: Option<(Files, Key)> = None;

  // The trained run is dropped when the row ends: the restore does not need its device memory.
  suite.bench("state/write", |b| {
    let run = trained(lazy.get(b.scratch())?)?;
    let scratch = b.scratch();

    let (first, weights) = files(&run)?;
    let total: usize = first.iter().map(|(_, file)| file.len()).sum();

    notes.push(format!(
      "state: a full state of this model is {} (model {}, objective {}, optimiser {}), before the montage files",
      bytes(total as u64),
      bytes(first[0].1.len() as u64),
      bytes(first[1].1.len() as u64),
      bytes(first[2].1.len() as u64),
    ));

    written = Some((first, weights));
    b.throughput_bytes(total as u64);

    // A fresh store each time, so every publish is a first one that writes its bytes.
    b.try_iter_with_setup(
      || scratch.store(),
      |store| {
        let (files, _) = files(&run)?;

        publish(&store, files)
      },
    )
  })?;

  suite.bench("state/restore", |b| {
    let rig = lazy.get(b.scratch())?;
    let store = b.scratch_store()?;

    let (written, weights) = match written.take() {
      Some(written) => written,
      None => files(&trained(rig)?)?,
    };
    let optimiser = written[2].1.clone();
    let state = publish(&store, written)?;

    let read = |name: &str| -> Result<Vec<u8>, BenchError> {
      let path = state.path(name).map_err(BenchError::other)?;

      std::fs::read(&path).map_err(|source| BenchError::Io { path, source })
    };

    b.throughput_bytes(state.manifest.total_bytes());

    // What a restore puts a state into: a model, an objective and an optimiser that were never trained.
    let fresh = || -> Result<_, BenchError> {
      Ok((
        rig.model(SEED + 1)?,
        Objective::new(&rig.recipe.loss, rig.compute).map_err(BenchError::other)?,
        Stepper::new(
          &rig.recipe.optim,
          &rig.recipe.schedule,
          rig.compute,
          rig.recipe.exec.log_every,
        )
        .map_err(BenchError::other)?,
      ))
    };

    let restore = |(model, objective, mut stepper): (Model, Objective, Stepper)| -> Result<_, BenchError> {
      let (model, _) = from_bpk(model, &read("model.bpk")?, rig.compute).map_err(BenchError::other)?;
      let (objective, _) = from_bpk(objective, &read("objective.bpk")?, rig.compute).map_err(BenchError::other)?;
      let expected = parameters(&model) + parameters(&objective);

      stepper
        .restore(&read("optim.bpk")?, rig.compute, expected)
        .map_err(BenchError::other)?;

      Ok((model, objective, stepper))
    };

    // Once, before the clock: what was put back is what was written. The reads that say so are not the restore.
    let (model, _, stepper) = restore(fresh()?)?;

    check(
      digest(&model).map_err(BenchError::other)? == weights,
      "the restored model has the weights that were written",
    )?;

    check(
      stepper.record().map_err(BenchError::other)? == optimiser,
      "the restored optimiser holds the moments that were written",
    )?;

    b.try_iter_with_setup(fresh, restore)
  })?;

  seal(suite, shared)
}

/// A contrastive program trained for [`UPDATES`] updates, checked before any clock: its seal is one device read and
/// holds the five files of a full state.
///
/// # Errors
///
/// [`BenchError::Other`] when the program cannot be built, stepped or read, and [`BenchError::Benchmark`] when a
/// seal reads the device more than once or misses a file.
fn trained_program(rig: &Rig, cancel: &Cancel) -> Result<RefCell<ContrastiveFit>, BenchError> {
  let exec = exec();
  let spec = spec(rig, SEED, "seal-flex")?;
  let prepared = prepare_run(rig.store(), &spec, &HashedText, cancel).map_err(BenchError::other)?;
  let mut program =
    the::train::contrastive::program(rig.store(), &prepared, rig.compute, &exec, cancel).map_err(BenchError::other)?;

  for _ in 0..UPDATES {
    program.update_settled(cancel).map_err(BenchError::other)?;
  }

  let before = ContrastiveFit::device_reads();
  let (snapshot, _) = program
    .snapshot_with_best(StatePart::Full, false)
    .map_err(BenchError::other)?;

  check(
    ContrastiveFit::device_reads() - before == 1,
    "a cadence seal reads the device once",
  )?;
  check(
    snapshot.files.len() == 5,
    "a full state holds the model, the objective, the optimiser and the montage with its basis",
  )?;

  Ok(RefCell::new(program))
}

/// The benchmarks `seal/state-reads` and `seal/flex`, over one trained contrastive program that whichever runs first
/// builds.
///
/// `seal/state-reads` times the program's own full-state read alone: the model, the objective and the moments read
/// in one transaction and encoded. `seal/flex` times one cadence seal: that read, then the publication of the state
/// with its cursor; each iteration's untimed set-up makes one more update while the schedule has one, reads every
/// scalar it left on the device, and opens a fresh store. Both count the device reads where the program makes them.
///
/// # Errors
///
/// As [`trained_program`], and [`BenchError::Other`] when a seal or a publication fails.
fn seal(suite: &mut Suite, shared: &mut Shared) -> Result<(), BenchError> {
  let lazy = &shared.rig;
  let cancel = Cancel::new();
  let mut program: Option<RefCell<ContrastiveFit>> = None;

  suite.bench("seal/state-reads", |b| {
    let program = lazily(&mut program, || trained_program(lazy.get(b.scratch())?, &cancel))?;

    b.throughput_items(1);
    b.ops("device reads", ContrastiveFit::device_reads);

    b.try_iter(|| {
      let (snapshot, _) = program
        .borrow_mut()
        .snapshot_with_best(StatePart::Full, false)
        .map_err(BenchError::other)?;

      Ok(snapshot)
    })
  })?;

  suite.bench("seal/flex", |b| {
    let program = lazily(&mut program, || trained_program(lazy.get(b.scratch())?, &cancel))?;
    let scratch = b.scratch();

    b.throughput_items(1);
    b.ops("device reads", ContrastiveFit::device_reads);

    // The set-up steps the program and the routine seals it, one after the other.
    b.try_iter_with_setup(
      || {
        let mut program = program.borrow_mut();
        let info = program.info();

        if info.total.is_some_and(|total| info.done < total) {
          program.update_settled(&cancel).map_err(BenchError::other)?;
        }

        scratch.store()
      },
      |store| {
        let mut program = program.borrow_mut();
        let unit = program.info().done;
        let (snapshot, _) = program
          .snapshot_with_best(StatePart::Full, false)
          .map_err(BenchError::other)?;

        let mut files = snapshot.files;
        files.push((
          CURSOR.to_owned(),
          serde_json::to_vec_pretty(&snapshot.cursor).map_err(BenchError::other)?,
        ));

        state::publish(&store, &Key::from_bytes([4; 32]), unit, StatePart::Full, files)
      },
    )
  })
}

#[cfg(test)]
mod tests {
  use crate::suites::probe::counted;
  use crate::testing::TestResult;

  #[test]
  fn a_seal_and_its_state_read_each_read_the_device_once_through_the_program() -> TestResult {
    for row in ["seal/flex", "seal/state-reads"] {
      assert_eq!(
        counted(crate::suites::train, row)?.count,
        1,
        "{row}: one device read per seal"
      );
    }

    Ok(())
  }
}
