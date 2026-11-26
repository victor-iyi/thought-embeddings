//! Selection keeps the earliest best, patience stops early and says why, and a failure between a best and its full state still finishes.

use std::time::Duration;

use the_runs::artifacts::read_json;
use the_runs::live::{self, State};
use the_store::Cancel;
use the_train::error::TrainError;
use the_train::lifecycle::{Hook, Lifecycle, Point, Program, SelectionRule};
use the_train::recipe::Keep;
use the_train::testing::{Bandit, Counter};

use super::support::{
  CADENCE, Checked, EVERY, KINDS, Kind, SEED, TOTAL, exec, finished, last, record_card, run, run_of, store,
};

#[test]
fn selection_keeps_the_earliest_best_and_patience_stops_early_saying_why() -> Checked {
  for kind in KINDS {
    let (_root, store) = store()?;
    let exec = exec(Keep::Last);
    let rule = SelectionRule {
      metric: the_verdict::MetricName::RankPercentile,
      patience: 3,
    };

    // The counter's value rises to unit 200 and stays: every evaluation after it ties.
    let program = move || -> Box<dyn Program> {
      match kind {
        Kind::Counter => Box::new(Counter::new(TOTAL).evaluating(EVERY, 200)),
        Kind::Bandit => Box::new(Bandit::new(SEED, TOTAL, EVERY)),
      }
    };

    let identity = run_of(&store, kind, rule)?;
    let cancel = Cancel::new();
    let run = finished(
      Lifecycle::new(&store, &exec, &cancel)
        .with_cadence(CADENCE)
        .run(identity, |_| Ok(program()))?,
    )?;

    let selection: the_runs::artifacts::SelectionRecord = read_json(run.artifact(), "selection.json")?;
    let card = record_card(&run)?;

    let top = selection
      .evaluations
      .iter()
      .map(|evaluation| evaluation.value)
      .fold(f64::NEG_INFINITY, f64::max);
    let earliest = selection
      .evaluations
      .iter()
      .find(|evaluation| evaluation.value.total_cmp(&top).is_eq());
    assert_eq!(
      selection.winner.map(|winner| winner.unit),
      earliest.map(|evaluation| evaluation.unit),
      "{kind:?}: the earliest best"
    );

    if kind == Kind::Counter {
      assert_eq!(selection.winner.map(|winner| winner.unit), Some(200));
    }

    let done = card["units"]["done"].as_u64().ok_or("units done")?;
    assert!(done < TOTAL, "{kind:?}: stopped early at {done}");
    assert_eq!(
      card["stopped_early"]["reason"], "patience",
      "{kind:?}: the record says why"
    );
    assert_eq!(
      card["selection"]["name"]["metric"], "rank_percentile",
      "{kind:?}: the winner's whole metric"
    );

    let winner = selection.winner.map(|winner| winner.unit).ok_or("a winner")?;
    let after = selection
      .evaluations
      .iter()
      .filter(|evaluation| evaluation.unit > winner)
      .count();
    assert!(
      after >= 3,
      "{kind:?}: patience counted {after} evaluations past the best"
    );
  }

  Ok(())
}

#[test]
fn a_failure_between_the_best_state_and_the_full_one_and_the_same_call_finishes() -> Checked {
  for kind in KINDS {
    let (_root, store) = store()?;
    let exec = exec(Keep::Last);

    // The disk fills once the first best's weights are published, before the full state they ride with.
    let full: Hook<'static> = Box::new(|point| match point {
      Point::BestPublished { .. } => Err(TrainError::Runs(the_runs::RunsError::Io {
        path: "state".into(),
        source: std::io::Error::from_raw_os_error(28),
      })),
      _ => Ok(()),
    });

    let failed = run(&store, kind, &exec, &Cancel::new(), Duration::ZERO, Some(full));
    assert!(failed.is_err(), "{kind:?}: the run fails");

    let key = run_of(&store, kind, SelectionRule::default())?.key();
    assert_eq!(live::observe(&store, &key)?.map(|seen| seen.state), Some(State::Failed));

    let outcome = run(&store, kind, &exec, &Cancel::new(), Duration::ZERO, None)?;
    let run = finished(outcome)?;
    assert_eq!(last(&run)?, kind.expected(), "{kind:?}: the same final model");
  }

  Ok(())
}
