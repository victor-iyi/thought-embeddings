//! `the models parity`, `targets` and `pieces`: the artifacts a text model makes for a dataset, built or found.
//!
//! The targets are computed on Flex in `f32` whatever device trains later, so their key names no device. A model
//! whose files are not in the store stops the action with the `fetch` line, unless the artifact is already there.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::ValueEnum;
use color_eyre::eyre::Result;
use serde::Serialize;
use the::store::{Cancel, Key, Store};
use the::text::Texts;
use the::verdict::artifacts::text::TextLevel;
use the::view::View;

use super::{outcome, registry};
use crate::output::emit;
use crate::train::compute;

/// Which text of each unit is embedded.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum LevelArg {
  /// The sentence a reader read.
  Sentence,
  /// A trial's class label.
  Label,
}

impl From<LevelArg> for TextLevel {
  fn from(level: LevelArg) -> Self {
    match level {
      LevelArg::Sentence => Self::Sentence,
      LevelArg::Label => Self::Label,
    }
  }
}

/// `the models parity NAME --reference FILE.npz`.
#[derive(Debug, clap::Args)]
pub struct ParityArgs {
  /// The model, by its name in the registry.
  name: String,
  /// The reference implementation's outputs, as the parity script writes them.
  #[arg(long, value_name = "FILE.npz")]
  reference: PathBuf,
}

/// `the models targets --dataset ID --model NAME [--level sentence|label] [--tasks A,B]`.
#[derive(Debug, clap::Args)]
pub struct TargetsArgs {
  /// The dataset, by id.
  #[arg(long)]
  dataset: String,
  /// The model that embeds the texts, by its name in the registry.
  #[arg(long)]
  model: String,
  /// Which text of each unit is embedded.
  #[arg(long, value_enum, default_value_t = LevelArg::Sentence)]
  level: LevelArg,
  /// Narrow the view to these tasks [default: all of them]; the targets cover every text of the dataset either way.
  #[arg(long, value_delimiter = ',', value_name = "A,B")]
  tasks: Option<Vec<String>>,
}

/// `the models pieces --dataset ID --tokenizer NAME`.
#[derive(Debug, clap::Args)]
pub struct PiecesArgs {
  /// The dataset, by id.
  #[arg(long)]
  dataset: String,
  /// The model whose tokeniser counts the pieces, by its name in the registry.
  #[arg(long)]
  tokenizer: String,
  /// Which text of each unit is counted.
  #[arg(long, value_enum, default_value_t = LevelArg::Sentence)]
  level: LevelArg,
}

/// What `parity --json` prints.
#[derive(Debug, Serialize)]
struct Parity {
  /// The `text.parity` artifact's key.
  key: Key,
  /// `created` when the gate ran now, `hit` when the record was found.
  outcome: String,
  /// Whether every check held.
  passed: bool,
  /// What failed; empty when the gate passed.
  failures: Vec<String>,
}

/// Runs, or finds, the parity gate of the model against `args.reference`.
///
/// A gate that fails is recorded too, printed with its reasons, and exits with status 1.
///
/// # Errors
///
/// The model is not in the registry or is not a BERT-family encoder, its files are not in the store, or the reference
/// is malformed or names another revision.
pub fn parity(store: &Store, args: &ParityArgs, json: bool, cancel: &Cancel) -> Result<ExitCode> {
  let registry = registry()?;
  let entry = registry.get(&args.name)?;
  let compute = compute(store, Some("flex"))?;

  let stored = the::text::parity(store, entry, &args.reference, &compute, cancel)?;

  let printed = Parity {
    key: stored.artifact.key(),
    outcome: outcome(stored.outcome),
    passed: stored.report.passed(),
    failures: stored.report.failures.clone(),
  };

  if json {
    emit(&printed)?;
  } else if printed.passed {
    anstream::println!(
      "{}: the parity gate passed ({}, {})",
      args.name,
      printed.key,
      printed.outcome
    );
  } else {
    anstream::println!("{}: the parity gate failed ({}):", args.name, printed.key);

    for failure in &printed.failures {
      anstream::println!("  {failure}");
    }
  }

  Ok(if printed.passed {
    ExitCode::SUCCESS
  } else {
    ExitCode::FAILURE
  })
}

/// What `targets --json` prints.
#[derive(Debug, Serialize)]
struct Targets {
  /// The `text.targets` artifact's key: what a run keys on.
  key: Key,
  /// The group hash of its vectors.
  vectors: Key,
  /// `created`, `fetched` or `hit`.
  outcome: String,
  /// The vectors' width.
  dim: usize,
  /// The model that embedded the texts.
  model: String,
  /// The dataset the texts are from.
  dataset: String,
}

/// Builds, or finds, the targets of the dataset's texts under the model.
///
/// # Errors
///
/// The dataset is not built or a task is not its own, the model is not in the registry or embeds nothing, or its
/// files are not in the store and the targets are not either (the message is the fetch command).
pub fn targets(store: &Store, args: &TargetsArgs, json: bool, cancel: &Cancel) -> Result<ExitCode> {
  let view = open_view(store, &args.dataset, args.tasks.as_deref())?;
  let level = TextLevel::from(args.level);
  let texts = Texts::of_view(&view, level);

  let registry = registry()?;
  let entry = registry.get(&args.model)?;
  let compute = compute(store, Some("flex"))?;

  let stored = the::text::targets(store, entry, &texts, level, &compute, cancel)?;

  let printed = Targets {
    key: stored.key(),
    vectors: stored.vectors(),
    outcome: outcome(stored.outcome),
    dim: stored.dim,
    model: args.model.clone(),
    dataset: args.dataset.clone(),
  };

  if json {
    emit(&printed)?;
  } else {
    anstream::println!(
      "text targets of {} under {}: {} ({}, width {})",
      printed.dataset,
      printed.model,
      printed.key,
      printed.outcome,
      printed.dim
    );
  }

  Ok(ExitCode::SUCCESS)
}

/// What `pieces --json` prints.
#[derive(Debug, Serialize)]
struct Pieces {
  /// The `text.pieces` artifact's key.
  key: Key,
  /// `created`, `fetched` or `hit`.
  outcome: String,
  /// The model whose tokeniser counted.
  tokenizer: String,
  /// The dataset the texts are from.
  dataset: String,
}

/// Builds, or finds, the piece counts of the dataset's texts under the model's tokeniser.
///
/// # Errors
///
/// The dataset is not built, the model is not in the registry or lists no tokeniser, or the tokeniser is not in the
/// store (the message is the fetch command).
pub fn pieces(store: &Store, args: &PiecesArgs, json: bool, cancel: &Cancel) -> Result<ExitCode> {
  let view = open_view(store, &args.dataset, None)?;
  let level = TextLevel::from(args.level);
  let texts = Texts::of_view(&view, level);

  let registry = registry()?;
  let entry = registry.get(&args.tokenizer)?;

  let stored = the::text::pieces(store, entry, &texts, level, cancel)?;

  let printed = Pieces {
    key: stored.artifact.key(),
    outcome: outcome(stored.outcome),
    tokenizer: args.tokenizer.clone(),
    dataset: args.dataset.clone(),
  };

  if json {
    emit(&printed)?;
  } else {
    anstream::println!(
      "piece counts of {} under {}: {} ({})",
      printed.dataset,
      printed.tokenizer,
      printed.key,
      printed.outcome
    );
  }

  Ok(ExitCode::SUCCESS)
}

/// The dataset's view, narrowed to `tasks` when given.
///
/// # Errors
///
/// The dataset is not built, or a task is not its own.
fn open_view(store: &Store, dataset: &str, tasks: Option<&[String]>) -> Result<View> {
  let view = View::open(store, dataset)?;

  Ok(match tasks {
    Some(tasks) => view.tasks(&tasks.iter().map(String::as_str).collect::<Vec<_>>())?,
    None => view,
  })
}

#[cfg(test)]
mod tests {
  use clap::ValueEnum as _;
  use the::text::{TEXT_LEVELS, level_name};
  use the::verdict::artifacts::text::TextLevel;

  use super::LevelArg;

  #[test]
  fn every_text_level_the_library_lists_is_one_the_flag_takes_by_its_name() {
    assert_eq!(LevelArg::value_variants().len(), TEXT_LEVELS.len());

    for level in TEXT_LEVELS {
      assert_eq!(
        LevelArg::from_str(level_name(level), false).map(TextLevel::from),
        Ok(level)
      );
    }
  }
}
