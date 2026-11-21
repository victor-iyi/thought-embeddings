//! A state read in one transaction holds the bytes the per-tensor reads wrote, and costs one device read; a best
//! kept on the device publishes the bytes a best taken to the host would, and costs no read until the seal.

use the_store::{Cancel, Store};
use the_verdict::artifacts::unit_readings;
use the_view::testing;

use std::collections::BTreeMap;

use the_compute::NUMERICS_EPOCH;
use the_nn::weights::{to_bpk, to_bpk_with_digest};
use the_runs::RunReader;
use the_runs::event::Event;

use super::{BASIS, MODEL, MONTAGE, OBJECTIVE, OPTIM, basis_npy, montage_json};
use crate::contrastive::{ContrastiveFit, Scorer, Text, prepare};
use crate::error::TrainError;
use crate::lifecycle::{
  Best, Budget, Lifecycle, Outcome, Program, ProgramInfo, Progress, RunCx, Scored, SelectionRule, Snapshot, StatePart,
  Unit,
};
use crate::recipe::{Exec, Recipe};
use crate::testing::{DEMO_RECIPE, DEMO_TRIALS_RECIPE, HashedText, demo_stores, scratch_spec, test_compute};

/// What a test returns.
pub(crate) type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// A program built fresh over a demo dataset, with the store it reads kept alive.
pub(crate) struct Built {
  /// Keeps the store's folder alive.
  pub(crate) _root: tempfile::TempDir,
  /// The store.
  pub(crate) store: Store,
  /// The compute the program runs on.
  pub(crate) compute: the_compute::Compute,
  /// The program, at update 0.
  pub(crate) program: ContrastiveFit,
}

/// The demo runs a test trains: the cued trials (the encoder) and the sentences.
pub(crate) const RUNS: [(&str, &[&str], &str); 2] = [
  ("demo-trials", &["cued"], DEMO_TRIALS_RECIPE),
  ("demo", &["listen", "read"], DEMO_RECIPE),
];

/// A fresh program for the demo run `(dataset, tasks, recipe)`, with `recipe` changed by `change`.
pub(crate) fn built(
  (dataset, tasks, recipe): (&str, &[&str], &str),
  change: impl FnOnce(Recipe) -> Result<Recipe>,
) -> Result<Built> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  demo_stores(&store)?;

  let cancel = Cancel::new();
  let recipe = change(Recipe::parse(recipe)?)?;
  let spec = scratch_spec(&store, dataset, tasks, recipe, 0, 1)?;
  let inputs = prepare(&store, &spec, Text::Provider(&HashedText), &cancel)?;
  let stored = unit_readings(&store, &inputs.view, &inputs.frame, &cancel)?;
  let scorer = Scorer::load(&store, &inputs, stored, &cancel)?;
  let compute = test_compute()?;
  let program = ContrastiveFit::new(&inputs, scorer, &Exec::default(), &compute)?;

  Ok(Built {
    _root: root,
    store,
    compute,
    program,
  })
}

/// `program` after `updates` real updates.
fn trained(program: &mut ContrastiveFit, updates: u64) -> Result<()> {
  let cancel = Cancel::new();

  for _ in 0..updates {
    program.update(&cancel)?;
  }

  Ok(())
}

/// A snapshot's files: each relative path and its bytes.
type Files = Vec<(String, Vec<u8>)>;

/// The files of a full state as the per-tensor path wrote them, and its weights.
fn per_tensor(program: &ContrastiveFit) -> Result<(Files, the_store::Key)> {
  let (model, objective) = program.modules()?;
  let (bytes, weights) = to_bpk_with_digest(model)?;
  let files = vec![
    (MODEL.to_owned(), bytes),
    (OBJECTIVE.to_owned(), to_bpk(objective)?),
    (OPTIM.to_owned(), program.stepper.record()?),
    (MONTAGE.to_owned(), montage_json(&program.montage)?),
    (BASIS.to_owned(), basis_npy(&program.montage)?),
  ];

  Ok((files, weights))
}

#[test]
fn a_full_state_in_one_read_equals_the_per_tensor_state() -> Result<()> {
  for run in RUNS {
    for threads in [1, 0] {
      let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
      let mut built = built(run, Ok)?;

      pool.install(|| -> Result<()> {
        trained(&mut built.program, 3)?;

        let (files, weights) = per_tensor(&built.program)?;
        let state = built.program.state(StatePart::Full)?;

        assert_eq!(
          state.weights, weights,
          "{}, {threads} threads: the weights digest",
          run.0
        );
        assert_eq!(state.files.len(), files.len(), "{}: the same files", run.0);

        for ((name, bytes), (expected, reference)) in state.files.iter().zip(&files) {
          assert_eq!(name, expected, "{}: the files in the same order", run.0);
          assert!(bytes == reference, "{}, {threads} threads: the bytes of {name}", run.0);
        }

        let weights_only = built.program.state(StatePart::Weights)?;

        assert_eq!(
          weights_only.files,
          files[..1].to_vec(),
          "{}: a weights state holds the model",
          run.0
        );
        assert_eq!(weights_only.weights, weights);

        Ok(())
      })?;
    }
  }

  Ok(())
}

#[test]
fn a_full_state_costs_one_sync_point() -> Result<()> {
  let mut built = built(RUNS[0], Ok)?;
  trained(&mut built.program, 2)?;

  for part in [StatePart::Full, StatePart::Weights, StatePart::Full] {
    let before = ContrastiveFit::device_reads();
    built.program.state(part)?;

    assert_eq!(ContrastiveFit::device_reads() - before, 1, "{part:?}: one device read");
  }

  Ok(())
}

#[test]
fn a_best_costs_no_read_until_the_seal() -> Result<()> {
  let mut built = built(RUNS[0], Ok)?;
  trained(&mut built.program, 1)?;

  let before = ContrastiveFit::device_reads();
  assert!(matches!(built.program.keep()?, Best::Kept));
  trained(&mut built.program, 1)?;
  assert!(matches!(built.program.keep()?, Best::Kept));
  assert_eq!(ContrastiveFit::device_reads() - before, 0, "no read at a best");

  let (full, best) = built.program.state_with_best(StatePart::Full, true)?;
  assert_eq!(
    ContrastiveFit::device_reads() - before,
    1,
    "one read at the seal, the best in it"
  );
  assert!(best.is_some(), "the kept best rides with the full state");
  assert_eq!(
    best.map(|best| best.weights),
    Some(full.weights),
    "the later best replaced the first"
  );

  let (_, none) = built.program.state_with_best(StatePart::Full, true)?;
  assert!(none.is_none(), "a best is read once, then dropped");

  Ok(())
}

/// A contrastive program whose every evaluation is a new best, by a value that rises with its updates; `keeps`
/// says whether its bests stay on the device (the program's own path) or are taken to the host (the default).
struct Rising {
  /// The program.
  program: ContrastiveFit,
  /// Whether bests stay on the device.
  keeps: bool,
}

impl Program for Rising {
  fn info(&self) -> ProgramInfo {
    self.program.info()
  }

  fn advance(&mut self, cx: &mut RunCx<'_>, budget: Budget) -> std::result::Result<Progress, TrainError> {
    self.program.advance(cx, budget)
  }

  fn evaluate(&mut self, _cx: &mut RunCx<'_>) -> std::result::Result<Vec<Scored>, TrainError> {
    #[expect(clippy::cast_precision_loss, reason = "a handful of updates")]
    let value = self.program.done as f64 / 100.0;

    Ok(vec![crate::testing::fixture_card("rising", value)?])
  }

  fn settle(&mut self, cx: &mut RunCx<'_>) -> std::result::Result<(), TrainError> {
    self.program.settle(cx)
  }

  fn keep_best(&mut self) -> std::result::Result<Best, TrainError> {
    if self.keeps {
      self.program.keep_best()
    } else {
      Ok(Best::Taken(self.program.snapshot(StatePart::Weights)?))
    }
  }

  fn snapshot_with_best(
    &mut self,
    part: StatePart,
    best: bool,
  ) -> std::result::Result<(Snapshot, Option<Snapshot>), TrainError> {
    if self.keeps {
      self.program.snapshot_with_best(part, best)
    } else {
      Ok((self.program.snapshot(part)?, None))
    }
  }

  fn ready(&mut self, cx: &mut RunCx<'_>) -> std::result::Result<(), TrainError> {
    self.program.ready(cx)
  }

  fn snapshot(&mut self, part: StatePart) -> std::result::Result<Snapshot, TrainError> {
    self.program.snapshot(part)
  }

  fn restore(&mut self, state: &the_store::Artifact) -> std::result::Result<(), TrainError> {
    self.program.restore(state)
  }

  fn packed(&self) -> [u64; 4] {
    self.program.packed()
  }
}

/// Every state line of a finished run with the bytes of its files (the JSON ones, which name the attempt, by their
/// names only), and every non-time scalar; with the reads its seals made.
fn journal_of(keeps: bool) -> Result<(Vec<String>, u64)> {
  let built = built(RUNS[0], Ok)?;
  let (store, compute) = (built.store.clone(), built.compute.clone());
  let identity = crate::testing::identity(&store, "rising", Unit::Update, SelectionRule::default())?;
  let key = identity.key();
  let exec = Exec::default();
  let cancel = Cancel::new();
  let program = Rising {
    program: built.program,
    keeps,
  };

  let before = ContrastiveFit::device_reads();
  let outcome = Lifecycle::new(&store, &exec, &cancel)
    .with_compute(&compute)
    .with_unit_cadence(6)
    .run(identity, move |_| Ok(Box::new(program)))?;
  let reads = ContrastiveFit::device_reads() - before;

  let Outcome::Finished(_) = outcome else {
    return Err(format!("the run ended {outcome:?}").into());
  };

  let reader = RunReader::open(&store, &key, NUMERICS_EPOCH)?;
  let mut lines = Vec::new();

  for read in reader.lines().iter().filter(|read| !read.lost) {
    match &read.line.event {
      Event::State {
        state,
        weights,
        unit,
        part,
        why,
        ..
      } => {
        let artifact = store.get(state)?.ok_or("a state line names a state the store holds")?;
        let mut files = BTreeMap::new();

        for file in &artifact.manifest.files {
          let digest = if std::path::Path::new(&file.path)
            .extension()
            .is_some_and(|extension| extension == "json")
          {
            String::new()
          } else {
            blake3::hash(&std::fs::read(artifact.path(&file.path)?)?).to_string()
          };

          files.insert(file.path.clone(), digest);
        }

        lines.push(format!("state {unit} {part:?} {why:?} {weights} {files:?}"));
      }
      Event::Selection { value, best, .. } => lines.push(format!("selection {} {value} {best}", read.line.u)),
      Event::Scalars { v, .. } => {
        for (name, value) in v.iter().filter(|(name, _)| !name.as_str().starts_with("time/")) {
          lines.push(format!(
            "scalar {} {} {:016x}",
            read.line.u,
            name.as_str(),
            value.to_bits()
          ));
        }
      }
      _ => {}
    }
  }

  Ok((lines, reads))
}

#[test]
fn a_kept_best_publishes_the_bytes_a_taken_best_would() -> Result<()> {
  let (taken, taken_reads) = journal_of(false)?;
  let (kept, kept_reads) = journal_of(true)?;
  let bests = kept.iter().filter(|line| line.contains(" Weights Best ")).count();
  let selections = kept.iter().filter(|line| line.starts_with("selection")).count();

  println!("{bests} bests published, {selections} selections; seal reads: taken {taken_reads}, kept {kept_reads}");
  assert!(
    selections > bests,
    "more than one best between two seals: {selections} bests, {bests} published"
  );
  assert!(bests >= 2, "bests rode with two states: {bests}");

  let differs = taken.iter().zip(&kept).find(|(a, b)| a != b);
  assert!(
    taken == kept,
    "the same states, files, weights and lines; first difference {differs:?}"
  );
  assert!(kept_reads < taken_reads, "a kept best costs no read of its own");

  Ok(())
}
