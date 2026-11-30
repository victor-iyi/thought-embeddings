//! Where every value of a reply came from: `{"artifact": key, "seq": n}`, `{"journal": run, "seq": n}`, for a value
//! computed from two scorecards `{"scorecards": [a, b]}`, and for a reading taken when the reply was made
//! `{"live": what, "read_unix_ms": t}`. A run summary is written with its own source, and its score fields as whole
//! Verdict metrics, each with its source.

use serde::Serialize;
use serde_json::value::RawValue;
use the_runs::list::{RunSummary, State};
use the_runs::reader;
use the_store::{Key, Store};

use crate::error::DashError;

/// Where a value was read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(untagged)]
pub enum Source {
  /// A published artifact, and the line in it when the value came from a line.
  Artifact {
    /// The artifact's key.
    artifact: Key,
    /// The line's sequence number.
    #[serde(skip_serializing_if = "Option::is_none")]
    seq: Option<u64>,
  },
  /// A run's live folder, and the line when the value came from a line.
  Journal {
    /// The run's key.
    journal: Key,
    /// The line's sequence number.
    #[serde(skip_serializing_if = "Option::is_none")]
    seq: Option<u64>,
  },
  /// A value computed from two scorecard artifacts, such as the paired difference of their per-query columns.
  Scorecards {
    /// The two scorecards' keys, in the order the value takes them.
    scorecards: [Key; 2],
  },
  /// A reading taken live, of no artifact: this machine's probe, the tier's list of claims, or this store's folders.
  Live {
    /// What was read: one of [`Source::PROBE`], [`Source::TIER`] and [`Source::STORE`].
    live: &'static str,
    /// When it was read, milliseconds since the Unix epoch.
    read_unix_ms: u64,
  },
}

impl Source {
  /// The `live` of a reading of this machine's own sensors.
  pub const PROBE: &str = "probe";

  /// The `live` of the tier's list of claims.
  pub const TIER: &str = "tier";

  /// The `live` of a reading of this store's manifests and folders.
  pub const STORE: &str = "store";

  /// A reading of `what` taken at `read_unix_ms`.
  #[must_use]
  pub const fn live(what: &'static str, read_unix_ms: u64) -> Self {
    Self::Live {
      live: what,
      read_unix_ms,
    }
  }

  /// The source of line `seq` of `run` as the reader read it.
  #[must_use]
  pub fn of_line(run: &Key, source: reader::Source, seq: u64) -> Self {
    match source {
      reader::Source::Artifact(artifact) => Self::line(run, Some(artifact), seq),
      reader::Source::Journal => Self::line(run, None, seq),
    }
  }

  /// Line `seq` of `run`: in the segment `artifact` when sealed, else in its live folder.
  #[must_use]
  pub fn line(run: &Key, artifact: Option<Key>, seq: u64) -> Self {
    match artifact {
      Some(artifact) => Self::Artifact {
        artifact,
        seq: Some(seq),
      },
      None => Self::journal_line(*run, seq),
    }
  }

  /// A whole artifact.
  #[must_use]
  pub fn artifact(artifact: Key) -> Self {
    Self::Artifact { artifact, seq: None }
  }

  /// Line `seq` of a run's live folder.
  #[must_use]
  pub fn journal_line(run: Key, seq: u64) -> Self {
    Self::Journal {
      journal: run,
      seq: Some(seq),
    }
  }

  /// A value computed from the scorecards `a` and `b`.
  #[must_use]
  pub fn scorecards(a: Key, b: Key) -> Self {
    Self::Scorecards { scorecards: [a, b] }
  }

  /// A run's live folder.
  #[must_use]
  pub fn journal(run: Key) -> Self {
    Self::Journal {
      journal: run,
      seq: None,
    }
  }

  /// Where `summary` was read: its record once there is one, else its live folder, which finishing removes.
  ///
  /// A finished run has a record, in the local store or on the tier. A run of another numerics epoch shows `foreign`
  /// whatever it was, so its record is looked up in the local store, where its summary was read: one stat.
  #[must_use]
  pub fn of_summary(store: &Store, summary: &RunSummary) -> Self {
    let recorded = match summary.state {
      State::Finished => true,
      State::Foreign => store.contains(&summary.key),
      _ => false,
    };

    if recorded {
      Self::artifact(summary.key)
    } else {
      Self::journal(summary.key)
    }
  }
}

/// A whole Verdict metric, as it was stored, with its source.
#[derive(Clone, Debug, Serialize)]
pub struct SourcedMetric {
  /// Where it was read.
  pub source: Source,
  /// The metric, byte for byte.
  pub metric: Box<RawValue>,
}

impl PartialEq for SourcedMetric {
  /// The same source and the same metric, byte for byte. Shown by the `#[cfg(test)]` test
  /// `an_unchanged_row_keeps_the_json_sent_and_a_changed_one_is_written_again`.
  fn eq(&self, other: &Self) -> bool {
    self.source == other.source && self.metric.get() == other.metric.get()
  }
}

/// One run as a reply shows it: its summary, its source, and its score fields each with its own.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Row {
  /// The run's key.
  pub key: Key,
  /// Its short id.
  pub id: String,
  /// Its name.
  pub name: String,
  /// Its state.
  pub state: State,
  /// A recipe outside the catalogue.
  pub scratch: bool,
  /// The experiment.
  pub experiment: String,
  /// The arm.
  pub arm: String,
  /// The dataset.
  pub dataset: String,
  /// The held-out subjects.
  pub held_out: String,
  /// The seed.
  pub seed: u64,
  /// What one unit is.
  pub unit: String,
  /// Units done.
  pub done: u64,
  /// Units planned.
  pub total: Option<u64>,
  /// Units a second.
  pub rate: Option<f64>,
  /// Seconds left.
  pub eta_s: Option<f64>,
  /// When the newest attempt started.
  pub started_unix_ms: u64,
  /// The heartbeat, or the record's publication.
  pub updated_unix_ms: u64,
  /// The machine.
  pub host: String,
  /// The device.
  pub device: String,
  /// The newest attempt's number.
  pub attempt: u32,
  /// The numerics epoch.
  pub epoch: String,
  /// Where the summary was read: the record once there is one, else the live folder.
  pub source: Source,
  /// The latest selection metric, from the record's card.
  pub selection: Option<SourcedMetric>,
  /// The report's first metric.
  pub headline: Option<SourcedMetric>,
}

impl Row {
  /// The row of `summary`; its record is looked up in `store`'s local side for a foreign run, and its headline is
  /// sourced to the report the summary names.
  ///
  /// # Errors
  ///
  /// None: the row is made from the summary and one local stat; the `Result` is kept for the callers that chain it.
  #[expect(
    clippy::unnecessary_wraps,
    reason = "every row maker the `now` data and the scan take returns a Result, and this is one of them"
  )]
  pub fn of(store: &Store, summary: RunSummary) -> Result<Self, DashError> {
    let source = Source::of_summary(store, &summary);

    let selection = summary.selection.map(|metric| SourcedMetric { source, metric });
    let headline = summary
      .headline
      .zip(summary.report)
      .map(|(metric, report)| SourcedMetric {
        source: Source::artifact(report),
        metric,
      });

    Ok(Self {
      key: summary.key,
      id: summary.id.to_string(),
      name: summary.name,
      state: summary.state,
      scratch: summary.scratch,
      experiment: summary.experiment,
      arm: summary.arm,
      dataset: summary.dataset,
      held_out: summary.held_out,
      seed: summary.seed,
      unit: summary.unit,
      done: summary.done,
      total: summary.total,
      rate: summary.rate,
      eta_s: summary.eta_s,
      started_unix_ms: summary.started_unix_ms,
      updated_unix_ms: summary.updated_unix_ms,
      host: summary.host,
      device: summary.device,
      attempt: summary.attempt,
      epoch: summary.epoch,
      source,
      selection,
      headline,
    })
  }
}

/// The rows of `summaries`, in order.
///
/// # Errors
///
/// As [`Row::of`].
pub fn rows(store: &Store, summaries: Vec<RunSummary>) -> Result<Vec<Row>, DashError> {
  summaries.into_iter().map(|summary| Row::of(store, summary)).collect()
}

#[cfg(test)]
mod tests {
  use the_runs::pins::Pin;
  use the_runs::testing::{self, Synthetic};
  use the_store::Store;

  use super::Row;

  /// What a test returns.
  type Checked = Result<(), Box<dyn std::error::Error>>;

  #[test]
  fn a_runs_row_names_its_report_without_reading_its_pin() -> Checked {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let run = testing::run(
      &store,
      &Synthetic {
        seed: 960,
        ..Synthetic::default()
      },
    )?;
    let report = store.pinned(&Pin::Report.name(&run))?.ok_or("a report pin")?;
    let summary = the_runs::list::summary(&store, &run)?.ok_or("summarised")?;

    // With the pin gone, the row still names the report: it read the key from the summary, not from the pin.
    store.unpin(&Pin::Report.name(&run))?;
    let row = serde_json::to_value(Row::of(&store, summary)?)?;

    assert_eq!(row["headline"]["source"]["artifact"], report.to_hex());
    assert!(row["headline"]["metric"].is_object());

    Ok(())
  }
}
