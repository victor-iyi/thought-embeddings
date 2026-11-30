//! Test helpers: one synthetic run, or a plan of runs, written through this crate's own writers and nothing else.
//!
//! [`run`] writes a bill, `spec.segments` segments with scalars, one score whose card is a committed Verdict
//! scorecard (with its basis, chance and floors), a state per segment, optionally a second attempt that stepped back,
//! and then a record and a report (finished) or a live folder with a status (running, paused, stopped, stale,
//! failed). [`plan()`] writes several and publishes the plan that names them. [`Attempt`] is a live attempt a test
//! drives itself, as a trainer would; [`open_file`] is the open file a test that begins attempts itself hands
//! [`attempt::begin`](crate::attempt::begin). The dashboard's and the command line's tests and examples build every
//! synthetic run here; there is no second builder.
//!
//! A running or paused run holds its lock for as long as this process lives, as a trainer would; [`release`] lets it
//! go, which leaves it stale.
//!
//! # Examples
//!
//! ```
//! use the_runs::testing::{self, Ending, Synthetic};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let root = tempfile::tempdir()?;
//! let store = the_store::Store::open(root.path())?;
//!
//! let run = testing::run(&store, &Synthetic { ending: Ending::Stopped, ..Synthetic::default() })?;
//! let listed = the_runs::list(&store)?;
//!
//! assert_eq!((listed[0].key, listed[0].state), (run, the_runs::list::State::Stopped));
//! # Ok(())
//! # }
//! ```

mod attempt;
mod ending;
mod open;
mod tiers;

use std::sync::Mutex;

use serde_json::json;
use the_store::{Key, Recipe, Store};

use crate::artifacts::{InputLine, Naming, publish_inputs, run_producer, run_recipe};
use crate::error::RunsError;
use crate::event::Why;
use crate::live::Live;
use crate::pins::{self, Keep};
use crate::plan::{self, PLAN_SCHEMA, PlanFile, PlannedRun};
use attempt::Attempting;

pub use attempt::Attempt;
pub use open::open_file;
pub use tiers::{Seen, Watched};

/// The numerics epoch synthetic runs are keyed by unless a spec says otherwise.
pub const EPOCH: &str = "synthetic-epoch";

/// What one unit of a synthetic run is.
pub const UNIT: &str = "update";

/// The selection value the synthetic score feeds: the fixture card's `rank_percentile` value.
pub const SELECTION_VALUE: f64 = 0.956_521_739_130_434_9;

/// The metric the synthetic selection reads, as Verdict tags it (`{"metric": ...}`).
pub const SELECTION_METRIC: &str = "rank_percentile";

// Both files are bytes Verdict wrote (a scorecard from `evaluate`, a report from `write_report`); Verdict's own tests
// check that they still are, since this crate cannot depend on it.
/// The committed scorecard every synthetic score carries: Verdict's JSON on one line.
const CARD: &str = include_str!("fixtures/card.json");

/// The committed held-out report: Verdict's layout, holding [`CARD`] under the label `synthetic`, keyed by
/// [`scorecard`]; a synthetic run's report is this with its own record put in.
const REPORT: &str = include_str!("fixtures/report.json");

/// The committed scorecard, without its file's line break.
#[must_use]
pub fn card() -> &'static str {
  CARD.trim_end()
}

/// The committed report, without its file's line break.
#[must_use]
pub fn report() -> &'static str {
  REPORT.trim_end()
}

/// The scorecard key of the synthetic score: the hash of its card.
#[must_use]
pub fn scorecard() -> Key {
  blake3::hash(card().as_bytes()).into()
}

/// How a synthetic run is left.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Ending {
  /// Planned and never started: a bill, no pin, no folder.
  Pending,
  /// Training: its lock held, its status `running`.
  Running,
  /// Parked by a request: its lock held, its status `paused`.
  Paused,
  /// Left after a stop.
  Stopped,
  /// Its lock free while its status says running: it crashed.
  Stale,
  /// Left after an error.
  Failed,
  /// A record, and a report unless the spec says not.
  #[default]
  Finished,
}

/// A synthetic run: plain data.
#[derive(Clone, Debug)]
#[expect(
  clippy::struct_excessive_bools,
  reason = "each switch is one independent property of the run a test asks for, set by name"
)]
pub struct Synthetic {
  /// Its name; empty for `experiment/arm/dataset/protocol/held-out/s<seed>`.
  pub name: String,
  /// The experiment.
  pub experiment: String,
  /// The arm.
  pub arm: String,
  /// The dataset.
  pub dataset: String,
  /// The protocol.
  pub protocol: String,
  /// The held-out subject.
  pub held_out: String,
  /// The validation subjects.
  pub validation: Vec<String>,
  /// The training subjects.
  pub train: Vec<String>,
  /// The seed.
  pub seed: u64,
  /// A recipe outside the catalogue.
  pub scratch: bool,
  /// The segments the run seals, at least one.
  pub segments: u64,
  /// The units of work in each segment, at least one.
  pub units: u64,
  /// How the run is left.
  pub ending: Ending,
  /// A first attempt seals its last segment with no state and crashes; a second restores the state before it, does
  /// that work again and seals after the head.
  pub stepped_back: bool,
  /// A finished run gets a held-out report.
  pub report: bool,
  /// Which states stay pinned at the end.
  pub keep: Keep,
  /// The numerics epoch.
  pub epoch: String,
  /// The open file and the record's card name a text encoder whose parity gate has not passed (`text.parity` is
  /// `null`); otherwise `text` is empty.
  pub unverified_text: bool,
  /// Every attempt names a tuning digest of its own in its device, so each later attempt's `resume` line says the
  /// tuning state changed (`same.tuning` false).
  pub retuned: bool,
}

impl Default for Synthetic {
  fn default() -> Self {
    Self {
      name: String::new(),
      experiment: "demo".to_owned(),
      arm: "base".to_owned(),
      dataset: "demo".to_owned(),
      protocol: "loso".to_owned(),
      held_out: "S01".to_owned(),
      validation: vec!["S02".to_owned()],
      train: vec!["S03".to_owned(), "S04".to_owned()],
      seed: 1,
      scratch: false,
      segments: 2,
      units: 10,
      ending: Ending::Finished,
      stepped_back: false,
      report: true,
      keep: Keep::Best,
      epoch: EPOCH.to_owned(),
      unverified_text: false,
      retuned: false,
    }
  }
}

impl Synthetic {
  /// The run's name.
  #[must_use]
  pub fn name(&self) -> String {
    if self.name.is_empty() {
      format!(
        "{}/{}/{}/{}/{}/s{}",
        self.experiment, self.arm, self.dataset, self.protocol, self.held_out, self.seed
      )
    } else {
      self.name.clone()
    }
  }

  /// The units the run plans.
  #[must_use]
  pub fn total(&self) -> u64 {
    self.segments.max(1) * self.units.max(1)
  }

  /// The keyed recipe's parameters.
  #[must_use]
  pub fn params(&self) -> serde_json::Value {
    json!({
      "name": self.name(),
      "experiment": self.experiment,
      "arm": self.arm,
      "dataset": self.dataset,
      "protocol": self.protocol,
      "held_out": self.held_out,
      "seed": self.seed,
      "scratch": self.scratch,
      "units": self.total(),
    })
  }

  /// The upstream input the run's bill names: a view key no store holds.
  fn view(&self) -> Result<Key, RunsError> {
    Ok(
      Recipe::new("synthetic.view", run_producer("view", 1, &self.epoch))
        .params(&json!({ "dataset": self.dataset, "held_out": self.held_out }))?
        .key(),
    )
  }
}

/// Publishes the bill `spec`'s run names (one input, its view) into `local`, or finds it there; returns its key.
///
/// # Errors
///
/// The errors of publishing the bill.
fn bill(local: &Store, spec: &Synthetic) -> Result<Key, RunsError> {
  let view = spec.view()?;
  let line = InputLine {
    key: view,
    named: Naming::Content,
    content: view,
  };

  Ok(publish_inputs(local, &[line])?.0.manifest.key)
}

/// The key of the run `spec` describes.
///
/// # Errors
///
/// The store's error for parameters that do not serialise.
pub fn key(spec: &Synthetic) -> Result<Key, RunsError> {
  Ok(run_recipe(&spec.params(), &[spec.view()?], &spec.epoch)?.key())
}

/// The locks of running and paused synthetic runs, held for the life of the process.
static HELD: Mutex<Vec<Live>> = Mutex::new(Vec::new());

/// Lets a running or paused synthetic run's lock go, which leaves it stale; `false` when it was not held.
pub fn release(run: &Key) -> bool {
  let mut held = HELD.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
  let before = held.len();
  held.retain(|live| live.run() != run);

  held.len() < before
}

/// Writes the run `spec` describes into `store` (through its local side: nothing is uploaded) and returns its key.
/// A run whose record the store holds already is returned as it is.
///
/// # Errors
///
/// [`RunsError::LiveRun`] when the run is held already, and the errors of the crate's writers.
pub fn run(store: &Store, spec: &Synthetic) -> Result<Key, RunsError> {
  let local = store.without_tier();
  let run = key(spec)?;

  if local.contains(&run) {
    return Ok(run);
  }

  let bill = bill(&local, spec)?;

  if spec.ending == Ending::Pending {
    return Ok(run);
  }

  pins::opened(&local, &run, &bill)?;

  let units = spec.units.max(1);
  let segments = spec.segments.max(1);

  let mut attempt = Attempting::start(local.clone(), spec.clone(), run, bill)?;
  attempt.work(units)?;
  attempt.score()?;

  if spec.stepped_back {
    for index in 1..segments {
      attempt.seal(Why::Cadence, true)?;
      attempt.work((index + 1) * units)?;
    }

    // The last segment names no state, and the attempt crashes: the next restores the state before it.
    attempt.seal(Why::Cadence, false)?;
    attempt.sink.close()?;
    drop(attempt.live);

    attempt = Attempting::start(local.clone(), spec.clone(), run, bill)?;
    attempt.work(segments * units)?;
  } else {
    for index in 1..segments {
      attempt.seal(Why::Cadence, true)?;
      attempt.work((index + 1) * units)?;
    }
  }

  ending::end(&local, spec, attempt)?;

  Ok(run)
}

/// Writes every run of `runs` and publishes the plan that names them, in that order, pinned as its experiment,
/// dataset and protocol (the first run's). Returns the plan's key.
///
/// # Errors
///
/// The errors of [`run`] and of publishing the plan.
pub fn plan(store: &Store, runs: &[Synthetic]) -> Result<Key, RunsError> {
  let local = store.without_tier();
  let mut planned = Vec::with_capacity(runs.len());

  for spec in runs {
    let key = run(store, spec)?;
    let bill = bill(&local, spec)?;

    planned.push(PlannedRun {
      name: spec.name(),
      key,
      bill,
      arm: spec.arm.clone(),
      seed: spec.seed,
      held_out: spec.held_out.clone(),
      spec: spec.params(),
    });
  }

  let first = runs.first().cloned().unwrap_or_default();
  let index = Recipe::new("synthetic.index", run_producer("index", 1, &first.epoch))
    .params(&json!({ "dataset": first.dataset }))?
    .key();

  let file = PlanFile {
    schema: PLAN_SCHEMA.to_owned(),
    experiment: first.experiment,
    dataset: first.dataset,
    protocol: first.protocol,
    epoch: first.epoch,
    index,
    runs: planned,
  };
  let (artifact, _) = plan::publish(&local, &file)?;

  Ok(artifact.manifest.key)
}

#[cfg(test)]
mod tests {
  use super::{CARD, SELECTION_METRIC, SELECTION_VALUE};

  #[test]
  fn the_selection_value_is_the_fixture_cards_value_of_the_selection_metric() -> Result<(), serde_json::Error> {
    let card: serde_json::Value = serde_json::from_str(CARD)?;
    let value = card["metrics"]
      .as_array()
      .into_iter()
      .flatten()
      .find(|metric| metric["name"]["metric"] == SELECTION_METRIC)
      .and_then(|metric| metric["value"].as_f64());

    assert_eq!(
      value,
      Some(SELECTION_VALUE),
      "regenerate the constant with the fixtures"
    );

    Ok(())
  }
}
