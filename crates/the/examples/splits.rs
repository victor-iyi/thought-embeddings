//! Every within-dataset split of a dataset: built, timed and summarised.
//!
//! `cargo run -p the --example splits`
//!
//! With no arguments it runs on a small synthetic dataset (six subjects, two tasks) and needs no data. For a real
//! dataset, built and pinned in the workspace's store (`the ingest build --dataset <id>`), add `-- --dataset <id>`
//! and build with `--release`. `--help` lists every argument.
//!
//! A split says, fold by fold, which subjects train, which validate and which one is held out. The example reads only
//! THE-IR, so it names no dataset's format. What it does:
//!
//! 1. Opens a view of the dataset.
//! 2. Chooses the unit (the sentence if the dataset has sentence texts, else the trial) and the protocols: `loso`,
//!    `loso-stimulus` (20%), `transfer-task` when the dataset has several tasks, and `enrollment` (20%).
//! 3. Builds each protocol's split and times it. Each fold's promises are checked as it is built: no subject trains
//!    or validates and is also tested, and a held-out or calibration stimulus is on one side only.
//! 4. Sums the folds: units per role, exclusions by reason, and stimuli left out as near-duplicates.
//! 5. Logs the split, its first fold in full, every skipped fold with its reason, and the exclusions. For transfer it
//!    also logs each pair of training task and evaluated task: how many of the evaluated task's test stimuli the
//!    training side saw too (exactly, once normalised, or as a near-duplicate), as a range over held-out subjects,
//!    and in how many folds it saw none of them.

#[path = "common/mod.rs"]
mod common;

use std::collections::BTreeMap;
use std::error::Error;
use std::time::Instant;

use clap::Parser;
use the::ir::{Capability, DatasetIndex, EventKind};
use the::view::{Protocol, Role, Split, View, testing};

use crate::common::{Common, TARGET};

/// Builds every within-dataset split of the dataset and logs a summary of each.
fn main() -> Result<(), Box<dyn Error>> {
  let args = Arguments::parse();

  // Held until `main` returns: dropping it flushes the logs.
  let _guard = args.common.telemetry()?;

  // 1. Open a view of the dataset. The synthetic one has six subjects in two tasks, with shared and near-duplicate
  //    stimuli: enough for every protocol to build folds.
  let opened = args.common.open("readers", testing::readers)?;
  let view = View::open(&opened.store, &opened.dataset)?;
  let index = view.dataset().index();

  // 2. The unit a split places, and the protocols this dataset allows.
  let unit = if index.has(Capability::TextSentence) {
    EventKind::Sentence
  } else {
    EventKind::Trial
  };

  for protocol in protocols(index) {
    // 3. Build the split. It is a store artifact: a second run finds it.
    let started = Instant::now();
    let splits = view.splits(&Split::new(protocol, unit).seed(args.seed))?;
    let ms = started.elapsed().as_millis();
    let folds = splits.folds();

    // 4. Sum what the folds hold.
    let mut units = [0_u64; 4];
    let mut excluded: BTreeMap<&str, u64> = BTreeMap::new();

    // Per (training task, evaluated task): each fold's exact, normalised and near overlap, and whether it is novel.
    let mut overlap: BTreeMap<(String, String), Vec<[u64; 4]>> = BTreeMap::new();

    for fold in folds {
      for (total, n) in units.iter_mut().zip(fold.units) {
        *total += n;
      }

      for (reason, n) in &fold.excluded {
        *excluded.entry(reason).or_default() += n;
      }

      for (task, cell) in &fold.overlap {
        let counts = [cell.exact, cell.normalized, cell.near, u64::from(cell.novel)];

        overlap
          .entry((fold.task.clone().unwrap_or_default(), task.clone()))
          .or_default()
          .push(counts);
      }
    }

    // Summed over folds, not distinct: a stimulus left out in two folds counts twice.
    let near_duplicates_summed: u64 = folds.iter().map(|fold| fold.near_duplicates).sum();

    // 5. Log the split, then its detail.
    tracing::info!(
      target: TARGET,
      protocol = ?protocol,
      unit = unit.name(),
      folds = folds.len(),
      skipped = splits.skipped().len(),
      train = units[Role::Train.index()],
      validation = units[Role::Validation.index()],
      test = units[Role::Test.index()],
      calibration = units[Role::Calibration.index()],
      near_duplicates_summed,
      outcome = ?splits.outcome(),
      ms,
      "split"
    );

    if let Some(first) = folds.first() {
      tracing::info!(target: TARGET, protocol = ?protocol, fold = ?first, "first fold");
    }

    for skipped in splits.skipped() {
      tracing::info!(target: TARGET, protocol = ?protocol, ?skipped, "skipped fold");
    }

    for (reason, n) in excluded {
      tracing::info!(target: TARGET, protocol = ?protocol, reason, units = n, "excluded over every fold");
    }

    // Ranges over held-out subjects, not means: one subject's odd count stays visible.
    for ((train, eval), cells) in overlap {
      let range = |i: usize| {
        let values = cells.iter().map(|c| c[i]);

        format!("{}..{}", values.clone().min().unwrap_or(0), values.max().unwrap_or(0))
      };

      let novel = cells.iter().filter(|c| c[3] == 1).count();

      tracing::info!(
        target: TARGET,
        train,
        eval,
        exact = range(0),
        normalized = range(1),
        near = range(2),
        novel_folds = novel,
        folds = cells.len(),
        "transfer cell"
      );
    }
  }

  Ok(())
}

/// Builds and summarises every within-dataset split of a dataset.
#[derive(Debug, Parser)]
struct Arguments {
  /// The dataset and the log level.
  #[command(flatten)]
  common: Common,
  /// The seed of every choice the protocols make.
  #[arg(long, default_value_t = 0)]
  seed: u64,
}

/// The protocols to build, in the order they are logged; task transfer only for a dataset with several tasks.
fn protocols(index: &DatasetIndex) -> Vec<Protocol> {
  let mut protocols = vec![Protocol::Loso, Protocol::LosoStimulus { percent: 20 }];

  if index.has(Capability::TasksMulti) {
    protocols.push(Protocol::TransferTask);
  }

  protocols.push(Protocol::Enrollment { percent: 20 });

  protocols
}
