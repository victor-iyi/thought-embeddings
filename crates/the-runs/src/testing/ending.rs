//! How a synthetic run is left: its last segment sealed as its ending says, then a record and a report, a held lock
//! with a status, or a status alone.

use serde_json::json;
use the_store::{Determinism, Store, write_file};

use super::attempt::{Attempting, DEVICE, fold, text_card};
use super::{Ending, HELD, SELECTION_METRIC, SELECTION_VALUE, Synthetic, UNIT, card, report, scorecard};
use crate::artifacts::{Evaluation, RunParts, SelectionRecord, produce, publish_run, report_recipe, run_recipe};
use crate::control::Request;
use crate::error::RunsError;
use crate::event::{Event, Origin, Why};
use crate::list::REPORT_JSON;
use crate::live::{State, now_unix_ms};
use crate::pins::{self, Keep, Pin};
use crate::segment::chain::{self, Sides};

/// Seals the last segment as `spec.ending` says and leaves the run that way.
///
/// # Errors
///
/// The errors of the crate's writers.
pub(super) fn end(store: &Store, spec: &Synthetic, mut attempt: Attempting) -> Result<(), RunsError> {
  let unit = attempt.unit;
  let control = |request: Request, state: State| Event::Control {
    request,
    from: Origin::Cli,
    state,
  };

  let why = match spec.ending {
    Ending::Paused => {
      attempt.sink.emit(unit, control(Request::Pause, State::Paused))?;
      Why::Pause
    }
    Ending::Stopped => {
      attempt.sink.emit(unit, control(Request::Stop, State::Stopped))?;
      Why::Stop
    }
    Ending::Finished => Why::End,
    Ending::Failed => {
      attempt.sink.emit(
        unit,
        Event::End {
          state: State::Failed,
          run: None,
          output: None,
          error: Some("a synthetic failure".to_owned()),
        },
      )?;
      Why::Cadence
    }
    Ending::Pending | Ending::Running | Ending::Stale => Why::Cadence,
  };

  if spec.ending == Ending::Finished {
    attempt.sink.emit(
      unit,
      Event::End {
        state: State::Finished,
        run: Some(attempt.run),
        output: None,
        error: None,
      },
    )?;
  }

  attempt.seal(why, true)?;

  match spec.ending {
    Ending::Finished => finish(store, spec, attempt),
    Ending::Running | Ending::Paused => {
      let state = if spec.ending == Ending::Running {
        State::Running
      } else {
        State::Paused
      };

      attempt.sink.emit(
        unit,
        Event::Note {
          text: "live".to_owned(),
        },
      )?;
      let status = attempt.status(state);
      attempt.sink.close()?;
      attempt.live.write_status(&status)?;

      HELD
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(attempt.live);

      Ok(())
    }
    Ending::Stopped | Ending::Stale | Ending::Failed | Ending::Pending => {
      let state = match spec.ending {
        Ending::Stopped => State::Stopped,
        Ending::Failed => State::Failed,
        _ => State::Running,
      };

      let status = attempt.status(state);
      attempt.sink.close()?;
      attempt.live.write_status(&status)?;

      Ok(())
    }
  }
}

/// Publishes the record from the chain's segments, moves the pins, removes the live folder, and writes the report.
///
/// # Errors
///
/// The errors of the crate's writers.
fn finish(store: &Store, spec: &Synthetic, attempt: Attempting) -> Result<(), RunsError> {
  let run = attempt.run;
  attempt.sink.close()?;

  let chain = chain::read(store, &run, &spec.epoch, Sides::Local)?;
  let mut segments = Vec::with_capacity(chain.links.len());

  for link in &chain.links {
    if let Some(segment) = store.get(&link.key)? {
      segments.push(segment);
    }
  }

  let Some(selected) = attempt.state.clone() else {
    return Err(RunsError::Malformed {
      key: run,
      kind: crate::artifacts::RUN_KIND,
      reason: "a synthetic run ended with no state".to_owned(),
    });
  };

  let evaluation = Evaluation {
    unit: spec.units.max(1),
    value: SELECTION_VALUE,
    scorecard: scorecard(),
  };
  let selection = SelectionRecord {
    rule: json!({ "metric": SELECTION_METRIC, "label": "synthetic" }),
    evaluations: vec![evaluation],
    winner: Some(evaluation),
  };

  let card_value: serde_json::Value =
    serde_json::from_str(card()).map_err(|error| RunsError::Card(error.to_string()))?;
  let lineage: Vec<_> = chain
    .links
    .iter()
    .map(|link| json!({ "ordinal": link.ordinal, "key": link.key, "output": link.output }))
    .collect();
  let record_card = json!({
    "run": run,
    "name": spec.name(),
    "experiment": spec.experiment,
    "arm": spec.arm,
    "dataset": spec.dataset,
    "protocol": spec.protocol,
    "scratch": spec.scratch,
    "seed": spec.seed,
    "fold": fold(spec),
    "units": { "unit": UNIT, "done": attempt.unit, "total": spec.total() },
    "attempt": attempt.joined.attempt,
    "host": { "name": crate::live::host_name() },
    "device": { "id": DEVICE },
    "build": { "numerics": spec.epoch },
    "text": text_card(spec),
    "inputs": store.pinned(&Pin::Inputs.name(&run))?,
    "started_unix_ms": attempt.started_unix_ms,
    "finished_unix_ms": now_unix_ms(),
    "selection": selected_metric(&card_value),
    "lineage": { "segments": lineage },
  });

  let recipe = run_recipe(&spec.params(), &[spec.view()?], &spec.epoch)?;
  let last = (spec.keep == Keep::Last).then_some(&selected);
  let parts = RunParts {
    card: &record_card,
    recipe_toml: "[synthetic]\n",
    selected: &selected,
    last,
    files: &[],
    selection: &selection,
    segments: &segments,
  };
  let (record, _) = publish_run(store, &recipe, parts)?;

  pins::finished(store, &run)?;
  attempt.live.remove()?;

  if spec.report {
    // Verdict's committed report, with this run's record in place of the one it was written for.
    let mut report: serde_json::Value =
      serde_json::from_str(report()).map_err(|error| RunsError::Card(error.to_string()))?;

    report["record"] = json!({ "run": run, "output": record.manifest.output });

    let bytes = serde_json::to_vec(&report).map_err(RunsError::Encode)?;
    let (report, _) = produce(
      store,
      &report_recipe(&run, &spec.epoch)?,
      Determinism::Recipe,
      move |dir| Ok(vec![write_file(dir, REPORT_JSON, &bytes)?]),
    )?;

    pins::reported(store, &run, &report.manifest.key)?;
  }

  Ok(())
}

/// The card's metric the selection rule names, [`SELECTION_METRIC`], whole; `null` when the card has none.
fn selected_metric(card: &serde_json::Value) -> serde_json::Value {
  card["metrics"]
    .as_array()
    .and_then(|metrics| {
      metrics
        .iter()
        .find(|metric| metric["name"]["metric"] == SELECTION_METRIC)
    })
    .cloned()
    .unwrap_or(serde_json::Value::Null)
}
