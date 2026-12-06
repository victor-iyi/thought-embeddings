//! `the runs events`, `the runs diff` and `the runs export`: a run's events as the one reader yields them, the paths
//! at which two runs differ, and a run written out for other tools.

use color_eyre::eyre::{Result, eyre};
use serde::Serialize;
use serde_json::{Map, Value};
use std::path::PathBuf;
use std::process::ExitCode;
use the::runs::RunFollower;
use the::runs::event::{Event, EventKind};
use the::runs::export::Format;
use the::runs::reader::{FOLLOW_EVERY, Following, ReadLine, Source};
use the::store::{Cancel, Store};

use crate::closed::closed;
use crate::output::emit;

/// The fields of a run's `open` line that say what it is: recipe, exec and its place in a matrix.
const COMPARED: [&str; 11] = [
  "experiment",
  "arm",
  "scratch",
  "dataset",
  "tasks",
  "protocol",
  "seed",
  "fold",
  "recipe",
  "exec",
  "text",
];

/// `the runs events RUN [--follow] [--kinds K,..]`.
#[derive(Debug, clap::Args)]
pub struct EventsArgs {
  /// The run: a key, a unique prefix, a name, `PLAN#index` or a `keep.<name>` pin.
  run: String,
  /// Keep reading while the run is live, printing new events as they come (JSON lines with --json).
  #[arg(long)]
  follow: bool,
  /// Only these kinds of event (`open`, `scalars`, `score`, `selection`, ...).
  #[arg(
    long,
    value_delimiter = ',',
    value_name = "KIND,..",
    value_parser = closed::<EventKind>()
  )]
  kinds: Option<Vec<EventKind>>,
}

/// `the runs diff A B`.
#[derive(Debug, clap::Args)]
pub struct DiffArgs {
  /// The left run: a key, a unique prefix, a name, `PLAN#index` or a `keep.<name>` pin.
  #[arg(value_name = "RUN")]
  left: String,
  /// The right run, named as the left one is.
  #[arg(value_name = "RUN")]
  right: String,
}

/// `the runs export RUN --format csv|tfevents|json --out PATH`.
#[derive(Debug, clap::Args)]
pub struct ExportArgs {
  /// The run: a key, a unique prefix, a name, `PLAN#index` or a `keep.<name>` pin.
  run: String,
  /// The file's format.
  #[arg(long, value_parser = closed::<Format>())]
  format: Format,
  /// The file to write; a name ending in `.zst` is written compressed.
  #[arg(long, value_name = "FILE")]
  out: PathBuf,
}

/// One event as `events` prints it.
#[derive(Debug, Serialize)]
struct Printed {
  /// The line, as the journal holds it.
  line: Value,
  /// Where it was read: a segment's or the record's key, or `journal`.
  source: String,
  /// The attempt that wrote it.
  attempt: u32,
  /// Whether a later attempt did its work again.
  lost: bool,
}

/// Prints a run's events, and with `--follow` the new ones while it is live.
///
/// # Errors
///
/// An unknown run, and the errors of reading it.
pub fn events(store: &Store, args: &EventsArgs, json: bool, cancel: &Cancel) -> Result<ExitCode> {
  let wanted = |line: &ReadLine| {
    args
      .kinds
      .as_ref()
      .is_none_or(|kinds| kinds.contains(&line.line.event.kind()))
  };

  if !args.follow {
    let reader = the::runs::open(store, &args.run)?;
    let printed: Vec<Printed> = reader
      .lines()
      .iter()
      .filter(|line| wanted(line))
      .map(to_printed)
      .collect::<Result<_>>()?;

    if json {
      emit(&printed)?;
    } else {
      printed.iter().for_each(print);
    }

    return Ok(ExitCode::SUCCESS);
  }

  // The follower reads only what each tick added; the first read returns every line the run holds.
  let run = the::runs::list::resolve(store, &args.run)?;
  let mut follower = RunFollower::open(store, &run)?;

  loop {
    let news = follower.wait(FOLLOW_EVERY, cancel)?;

    for line in news.lines.iter().filter(|line| wanted(line)) {
      let line = to_printed(line)?;

      if json {
        anstream::println!("{}", serde_json::to_string(&line)?);
      } else {
        print(&line);
      }
    }

    if !matches!(news.following, Following::Live) || cancel.is_cancelled() {
      return Ok(ExitCode::SUCCESS);
    }
  }
}

/// One line as printed: its JSON, where it was read, its attempt and whether it was lost.
///
/// # Errors
///
/// A line that does not encode.
fn to_printed(line: &ReadLine) -> Result<Printed> {
  Ok(Printed {
    line: serde_json::from_slice(&line.line.encode()?)?,
    source: match line.source {
      Source::Artifact(key) => key.to_hex(),
      Source::Journal => "journal".to_owned(),
    },
    attempt: line.attempt,
    lost: line.lost,
  })
}

/// Prints one line as its JSON, marked when its work was done again.
fn print(line: &Printed) {
  let mark = if line.lost { "lost " } else { "" };
  anstream::println!("{mark}{}", line.line);
}

/// What a run is, from its first `open` line: the fields of [`COMPARED`].
///
/// # Errors
///
/// An unknown run, or one with no `open` line yet.
fn described(store: &Store, id: &str) -> Result<Value> {
  let reader = the::runs::open(store, id)?;
  let open = reader
    .lines()
    .iter()
    .find_map(|line| match &line.line.event {
      Event::Open(open) => Some(open),
      _ => None,
    })
    .ok_or_else(|| eyre!("run {id} has no `open` line yet: nothing says what it is"))?;

  let Value::Object(fields) = serde_json::to_value(open.as_ref())? else {
    return Err(eyre!("run {id}'s `open` line is not an object"));
  };

  let kept: Map<String, Value> = fields
    .into_iter()
    .filter(|(name, _)| COMPARED.contains(&name.as_str()))
    .collect();

  Ok(Value::Object(kept))
}

/// Prints the paths at which two runs differ.
///
/// # Errors
///
/// An unknown run, or one with no `open` line.
pub fn diff(store: &Store, args: &DiffArgs, json: bool) -> Result<ExitCode> {
  let left = described(store, &args.left)?;
  let right = described(store, &args.right)?;
  let differences = the::runs::diff::paths(&left, &right);

  if json {
    emit(&differences)?;
  } else if differences.is_empty() {
    anstream::println!("the two runs do not differ");
  } else {
    for difference in &differences {
      anstream::println!("{}: {} -> {}", difference.path, difference.left, difference.right);
    }
  }

  Ok(ExitCode::SUCCESS)
}

/// Writes a run's events to a file.
///
/// # Errors
///
/// An unknown run, and the export's errors.
pub fn export(store: &Store, args: &ExportArgs, json: bool) -> Result<ExitCode> {
  let reader = the::runs::open(store, &args.run)?;
  the::runs::export::to_file(store, &reader, args.format, &args.out)?;

  if json {
    emit(&serde_json::json!({ "run": reader.run(), "format": args.format.to_string(), "out": args.out }))?;
  } else {
    anstream::println!("wrote {} as {}", args.out.display(), args.format);
  }

  Ok(ExitCode::SUCCESS)
}
