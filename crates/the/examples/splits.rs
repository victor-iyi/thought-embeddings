//! Every within-dataset protocol's split of a pinned dataset, built, timed and summarised.
//!
//! It opens the dataset pinned in the default store and reads only THE-IR, so it names no dataset's format. The unit
//! is the sentence if the dataset has sentence texts, else the trial. For `loso`, `loso-stimulus` (20%),
//! `transfer-task` (when the dataset has several tasks) and `enrollment` (20%) it logs the folds, the store outcome
//! and the time, the first fold in full, and the totals: units per role, exclusions by reason, stimuli left out as
//! near-duplicates (summed over folds), skipped folds and why, and for transfer the range over held-out subjects of
//! each evaluated task's overlap with the training task (exact, normalised, near) and how many cells are never-seen.
//! Each fold's promises (no subject in two roles; held-out and calibration stimuli on one side only) are checked as
//! it is built.
//!
//! `cargo run --release -p the --example splits -- --dataset zuco1`; `--help` lists every argument.

use std::collections::BTreeMap;
use std::error::Error;
use std::time::Instant;

use clap::builder::PossibleValuesParser;
use clap::{ArgAction, Parser};
use the::ir::{Capability, EventKind};
use the::store::Store;
use the::telemetry::{self, Options, Verbosity};
use the::view::{Protocol, Split, View};

// The default filters show the workspace's own targets at info and dependencies at warn; an example's module path is
// its file name, so its events name a workspace target to be shown like a library crate's.
/// The `tracing` target of every event here.
const TARGET: &str = "the::example";

/// Builds and summarises every within-dataset split of a pinned dataset.
#[derive(Debug, Parser)]
struct Arguments {
  /// The dataset: one with an adapter, built and pinned in the default store (`the ingest build --dataset <id>`).
  #[arg(long, default_value = the::data::DEFAULT, value_parser = PossibleValuesParser::new(the::data::IMPLEMENTED))]
  dataset: String,
  /// The seed of every choice the protocols make.
  #[arg(long, default_value_t = 0)]
  seed: u64,
  /// More detail (`-v` debug, `-vv` trace); `THE_LOG` overrides it.
  #[arg(short, long, action = ArgAction::Count, conflicts_with = "quiet")]
  verbose: u8,
  /// Warnings and errors only; `THE_LOG` overrides it.
  #[arg(short, long)]
  quiet: bool,
}

fn main() -> Result<(), Box<dyn Error>> {
  let args = Arguments::parse();

  // Held until `main` returns: dropping it flushes the logs.
  let _guard = telemetry::init(Options {
    verbosity: Verbosity::from_flags(args.quiet, args.verbose),
    ..Options::default()
  })?;

  let store = Store::open(the::store::default_root()?)?;
  let view = View::open(&store, &args.dataset)?;
  let index = view.dataset().index();

  let unit = if index.has(Capability::TextSentence) {
    EventKind::Sentence
  } else {
    EventKind::Trial
  };

  let mut protocols = vec![Protocol::Loso, Protocol::LosoStimulus { percent: 20 }];

  if index.has(Capability::TasksMulti) {
    protocols.push(Protocol::TransferTask);
  }

  protocols.push(Protocol::Enrollment { percent: 20 });

  for protocol in protocols {
    let started = Instant::now();
    let splits = view.splits(&Split::new(protocol, unit).seed(args.seed))?;
    let ms = started.elapsed().as_millis();
    let folds = splits.folds();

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

    tracing::info!(
      target: TARGET,
      protocol = ?protocol,
      unit = unit.name(),
      folds = folds.len(),
      skipped = splits.skipped().len(),
      train = units[0],
      validation = units[1],
      test = units[2],
      calibration = units[3],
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
