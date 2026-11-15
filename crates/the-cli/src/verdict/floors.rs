//! `the verdict floors`: the brain-free floors of a built dataset's readings, fold by fold, through the store.

use std::process::ExitCode;

use clap::ValueEnum;
use color_eyre::eyre::{Result, ensure, eyre};
use serde::Serialize;
use the::ir::{EventKind, StreamKind};
use the::store::{Cancel, Store};
use the::verdict::{
  Fit, FloorCache, FloorInputs, FloorSpec, GallerySpec, LosoSummary, Scorecard, ScoringContext, floor_scorecards,
  frame_readings,
};
use the::view::{Epoch, Protocol, Signal, Split, View};

use super::{Sampling, galleries, print, spec};
use crate::output::emit;

/// The dataset a command acts on when none is named.
const DEFAULT_DATASET: &str = the::data::DEFAULT;

/// What an epoch is anchored on, and so what one reading is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Anchor {
  /// A sentence read: its stimulus is the sentence and its length the sentence's word count.
  Sentence,
  /// A trial: its stimulus is the class label, and it has no word count.
  Trial,
  /// A word read: its stimulus is the sentence it sits in.
  Word,
  /// A fixation: its stimulus is the sentence it sits in.
  Fixation,
}

impl Anchor {
  /// The event kind epochs are made around.
  const fn event(self) -> EventKind {
    match self {
      Self::Sentence => EventKind::Sentence,
      Self::Trial => EventKind::Trial,
      Self::Word => EventKind::Word,
      Self::Fixation => EventKind::Fixation,
    }
  }

  /// The event kind a fold is made of: the unit whose text is the stimulus.
  const fn unit(self) -> EventKind {
    match self {
      Self::Sentence | Self::Word | Self::Fixation => EventKind::Sentence,
      Self::Trial => EventKind::Trial,
    }
  }
}

/// The options of `the verdict floors`.
#[derive(Debug, clap::Args)]
pub struct Args {
  /// The built dataset to read.
  #[arg(long, default_value = DEFAULT_DATASET)]
  dataset: String,
  /// Only these tasks of the dataset [default: every task].
  #[arg(long, value_delimiter = ',', value_name = "TASK")]
  tasks: Vec<String>,
  /// What one reading is.
  #[arg(long, value_enum, default_value_t = Anchor::Sentence)]
  anchor: Anchor,
  /// The gallery: cross-reader, cross-reader-band:TOL, text or text-band:TOL.
  #[arg(long, value_parser = spec::gallery, default_value = "cross-reader", value_name = "GALLERY")]
  gallery: GallerySpec,
  /// The floors, comma-separated: length:TOL or signature:total|multiset|profile [default: length at 0, 1 and 2,
  /// leaving out any that every candidate of a banded gallery already passes].
  #[arg(long, value_parser = spec::floor, value_delimiter = ',', value_name = "FLOOR")]
  floors: Vec<FloorSpec>,
  /// Only this fold (a row of the dataset's leave-one-subject-out folds, from 0).
  #[arg(long, conflicts_with = "loso", value_name = "N")]
  fold: Option<usize>,
  /// Every fold, then each floor's spread over them (the default).
  #[arg(long)]
  loso: bool,
  /// How intervals are resampled.
  #[command(flatten)]
  sampling: Sampling,
}

/// One floor of one fold, as `--json` prints it.
#[derive(Debug, Serialize)]
struct FloorReport {
  /// The floor.
  floor: FloorSpec,
  /// `found` when the store held the floor's ranking, `made` when this run ranked it.
  cache: &'static str,
  /// The floor's metrics with their intervals, chance levels and basis.
  scorecard: Scorecard,
}

/// One fold, as `--json` prints it.
#[derive(Debug, Serialize)]
struct FoldReport {
  /// The fold's row.
  fold: usize,
  /// The held-out subject, whose readings are the queries.
  held_out: String,
  /// The key of the readings artifact the floors are keyed on.
  readings: String,
  /// Each floor.
  floors: Vec<FloorReport>,
}

/// A floor's spread over the folds, as `--json` prints it.
#[derive(Debug, Serialize)]
struct Spread {
  /// The floor.
  floor: FloorSpec,
  /// Its metrics over the folds.
  summary: LosoSummary,
}

/// The whole document `--json` prints.
#[derive(Debug, Serialize)]
struct Document {
  /// The dataset.
  dataset: String,
  /// What one reading is.
  anchor: String,
  /// The tasks read; empty for every task.
  tasks: Vec<String>,
  /// The gallery.
  gallery: GallerySpec,
  /// Each fold.
  folds: Vec<FoldReport>,
  /// Each floor's spread, when more than one fold ran.
  spreads: Vec<Spread>,
}

/// Prints the floors of the folds `args` names, as a table per fold and a spread per floor, or as one JSON document.
///
/// # Errors
///
/// An error when the dataset is not built, a fold is out of range, a floor or gallery cannot run on its readings
/// (a signature floor has no piece counts here), the store fails, or the run is cancelled.
pub(super) fn run(store: &Store, args: &Args, json: bool, cancel: &Cancel) -> Result<ExitCode> {
  let inputs = FloorInputs::default();

  let asked = print::chosen_floors(&args.floors, args.gallery, &inputs, json);

  ensure!(!asked.is_empty(), "no floor was asked for");

  let view = View::open(store, &args.dataset)?.with_cancel(cancel.clone());
  let tasks: Vec<&str> = args.tasks.iter().map(String::as_str).collect();
  let view = if tasks.is_empty() { view } else { view.tasks(&tasks)? };

  let stream = view.stream(StreamKind::Neural)?.to_owned();
  let epochs = view.epochs(&Epoch::new(args.anchor.event(), stream))?;
  let masks = view.masks(&epochs, args.anchor.unit())?;
  let splits = view.splits(&Split::new(Protocol::Loso, args.anchor.unit()))?;
  let base = view.frame(&epochs, &Signal::default())?;

  let count = splits.folds().len();
  let folds: Vec<usize> = match args.fold {
    Some(fold) => {
      ensure!(
        fold < count,
        "fold {fold} is out of range: the dataset has {count} folds"
      );
      vec![fold]
    }
    None => (0..count).collect(),
  };

  let context = ScoringContext {
    dataset: dataset_name(args),
    bootstrap: args.sampling.bootstrap(),
    ..ScoringContext::default()
  };

  let mut reports = Vec::with_capacity(folds.len());
  let mut by_floor: Vec<Vec<Scorecard>> = vec![Vec::new(); asked.len()];

  // One fold at a time: each floor's ranking and each bootstrap already run on all cores.
  for fold in folds {
    let frame = base.clone().fold(&masks, &splits, fold)?;
    let stored = frame_readings(store, &view, &frame, cancel)?;
    let readings = &stored.readings.readings;
    let selection = stored.readings.selection()?;

    let texts = args.gallery.is_text().then(|| galleries::stimuli(readings));
    let gallery = galleries::build(args.gallery, readings, &selection.queries, texts.as_deref())?;

    let cached = FloorCache::new(store).rankings(&asked, &gallery, &inputs, &Fit::None, cancel)?;
    let cards = floor_scorecards(&gallery, readings, &cached.rankings, &context, cancel)?;
    let held_out = splits
      .folds()
      .get(fold)
      .map(|held| held.held_out.clone())
      .ok_or_else(|| eyre!("fold {fold}"))?;

    if !json {
      println!("fold {fold}: held out {held_out}");
      print::floor_table(&cards);
      println!("{}", print::cache_line(cached.hits, cached.made));
    }

    for (slot, (_, card)) in by_floor.iter_mut().zip(&cards) {
      slot.push(card.clone());
    }

    reports.push(FoldReport {
      fold,
      held_out,
      readings: stored.key.to_hex(),
      floors: cards
        .into_iter()
        .zip(&cached.outcomes)
        .map(|((floor, scorecard), &outcome)| FloorReport {
          floor,
          cache: print::outcome_word(outcome),
          scorecard,
        })
        .collect(),
    });
  }

  let spreads: Vec<Spread> = if reports.len() > 1 {
    asked
      .iter()
      .zip(&by_floor)
      .map(|(floor, cards)| {
        Ok(Spread {
          floor: floor.clone(),
          summary: LosoSummary::from_folds(cards)?,
        })
      })
      .collect::<Result<_>>()?
  } else {
    Vec::new()
  };

  if json {
    emit(&Document {
      dataset: args.dataset.clone(),
      anchor: format!("{:?}", args.anchor).to_lowercase(),
      tasks: args.tasks.clone(),
      gallery: args.gallery,
      folds: reports,
      spreads,
    })?;
  } else {
    for spread in &spreads {
      print::spread(&spread.floor, &spread.summary);
    }
  }

  Ok(ExitCode::SUCCESS)
}

/// The name a number's basis gives its dataset: the id, the tasks when narrowed, and what one reading is.
fn dataset_name(args: &Args) -> String {
  let anchor = format!("{:?}", args.anchor).to_lowercase();

  if args.tasks.is_empty() {
    format!("{} ({anchor} readings)", args.dataset)
  } else {
    format!("{} ({anchor} readings, tasks {})", args.dataset, args.tasks.join(" "))
  }
}
