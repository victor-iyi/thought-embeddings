//! Tests of the column store and its reduction.

use std::collections::BTreeMap;

use serde_json::value::RawValue;
use the_runs::AttemptId;
use the_runs::event::{Event, EventKind, Line, Purpose, Same, ScalarName, ScoreRole};
use the_runs::testing::{self, Synthetic};
use the_store::{Key, Store};

use super::{Axis, Columns, Point, RunColumns, reduce};
use crate::api::now::Note;

/// What a test returns.
type Checked = Result<(), Box<dyn std::error::Error>>;

/// A `loss/total` line at unit `seq`.
fn scalars(loss: &ScalarName, seq: u64) -> Line {
  Line {
    seq,
    t: 0.0,
    u: seq,
    event: Event::Scalars {
      epoch: None,
      v: BTreeMap::from([(loss.clone(), 1.0)]),
    },
  }
}

/// The `resume` line of `attempt`.
fn resume(attempt: u32, seq: u64) -> Line {
  Line {
    seq,
    t: 0.0,
    u: seq,
    event: Event::Resume {
      attempt,
      id: AttemptId::from_bytes(u64::from(attempt).to_be_bytes()),
      after: None,
      restored: None,
      lost_units: 0,
      same: Same::default(),
    },
  }
}

#[test]
fn only_views_without_a_record_are_growing_each_with_the_insert_that_kept_it() {
  let [open, sealed] = [1, 2].map(|byte| Key::from_bytes([byte; 32]));

  let mut columns = Columns::new(8, usize::MAX);
  let _ = columns.insert(open, RunColumns::default().with_sealed(false));
  let _ = columns.insert(sealed, RunColumns::default().with_sealed(true));

  let growing: Vec<Key> = columns.growing().map(|(run, _)| *run).collect();
  assert_eq!(growing, [open], "a run with a record gains no line");
  assert!(columns.growing_one(&sealed).is_none());
}

#[test]
fn a_tail_extends_only_the_columns_it_caught_up_with() -> Result<(), Box<dyn std::error::Error>> {
  let run = Key::from_bytes([3; 32]);
  let loss = ScalarName::new("loss/total")?;

  let mut columns = Columns::new(8, usize::MAX);
  let _ = columns.insert(run, RunColumns::default());
  let first = columns.growing_one(&run).ok_or("kept")?.generation;
  columns.extend_kept(&run, first, &scalars(&loss, 0));

  // Built again: a tail that caught up with the first insert adds nothing until it catches up with this one.
  let _ = columns.insert(run, RunColumns::default());
  let second = columns.growing_one(&run).ok_or("kept")?.generation;
  assert_ne!(first, second);

  columns.extend_kept(&run, first, &scalars(&loss, 1));
  columns.extend_kept(&run, second, &scalars(&loss, 2));

  let seqs: Vec<u64> = columns
    .read(&run)
    .ok_or("kept")?
    .series("loss/total")
    .iter()
    .map(|point| point.seq)
    .collect();
  assert_eq!(seqs, [2]);

  Ok(())
}

#[test]
fn a_newer_attempts_resume_lets_the_runs_columns_go_and_an_older_one_does_not() -> Result<(), Box<dyn std::error::Error>>
{
  let run = Key::from_bytes([4; 32]);
  let loss = ScalarName::new("loss/total")?;

  let mut held = RunColumns::default();
  held.push(&scalars(&loss, 0), false, None);
  held.attempt = 2;

  let mut columns = Columns::new(8, usize::MAX);
  let _ = columns.insert(run, held);

  // A tail that starts at the open stretch reads the resume line the columns were built after: they stay.
  columns.extend(&run, &resume(2, 1));
  assert!(columns.holds(&run), "the resume of the attempt the columns hold");

  // The next attempt's work makes some of what they hold lost: the next series request reads the run again.
  columns.extend(&run, &resume(3, 1));
  assert!(!columns.holds(&run), "a later attempt resumed");
  assert_eq!(columns.bytes(), 0);

  Ok(())
}

/// A point of attempt `attempt` at unit `u` with value `y`.
fn point(u: u32, y: f64, lost: bool, attempt: u32) -> Point {
  Point {
    u: u64::from(u),
    epoch: None,
    t: 0.0,
    y,
    seq: u64::from(u),
    lost,
    attempt,
    artifact: None,
  }
}

#[test]
fn a_reduction_keeps_the_points_that_count_and_each_attempts_lost_work_apart() {
  let run = Key::from_bytes([5; 32]);

  // The kept curve is flat; attempt 2's lost stretch overlaps it in x and is far larger, so in one shared bucket it
  // would take every maximum.
  let mut points: Vec<Point> = (0..400).map(|u| point(u, 1.0, false, 3)).collect();
  points.extend((100..200).map(|u| point(u, 50.0 + f64::from(u), true, 2)));

  let sent = reduce(&run, &points, Axis::Units, 20);
  let kept = sent.iter().filter(|point| !point.lost).count();
  let lost: Vec<_> = sent.iter().filter(|point| point.lost).collect();

  assert!(kept >= 20, "every bucket of the kept curve keeps a point: {kept}");
  assert!(
    !lost.is_empty() && lost.len() <= 41,
    "the lost stretch is reduced on its own: {}",
    lost.len()
  );
  assert!(
    lost.iter().all(|point| point.attempt == Some(2)),
    "each lost point names its attempt"
  );
  assert!(
    sent
      .iter()
      .filter(|point| !point.lost)
      .all(|point| point.attempt.is_none())
  );
  assert!(sent.windows(2).all(|pair| pair[0].x <= pair[1].x), "in x order");
  assert_eq!(
    lost.last().map(|point| point.x),
    Some(199.0),
    "the stretch keeps its last point"
  );
}

#[test]
fn the_column_store_never_passes_its_bound() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let mut built = Vec::new();

  for seed in 730..734 {
    let spec = Synthetic {
      seed,
      units: 20 + seed - 730,
      ..Synthetic::default()
    };
    let run = testing::run(&store, &spec)?;
    let reader = the_runs::open(&store, &run.to_hex())?;
    built.push((run, reader.lines().to_vec()));
  }

  // By runs: at most two, the least recently read out first.
  let mut columns = Columns::new(2, usize::MAX);

  for (run, lines) in &built[..3] {
    assert!(columns.insert(*run, RunColumns::from_lines(lines)).is_none());
    assert!(columns.len() <= 2);
  }

  assert!(!columns.holds(&built[0].0), "the oldest went first");

  // By bytes: one run's worth and a half.
  let one = RunColumns::from_lines(&built[0].1).bytes();
  let bound = one + one / 2;
  let mut columns = Columns::new(64, bound);

  for (run, lines) in &built {
    let _ = columns.insert(*run, RunColumns::from_lines(lines));
    assert!(columns.bytes() <= bound, "{} bytes past {bound}", columns.bytes());
  }

  // A run larger than the bound on its own is handed back, never kept.
  let mut small = Columns::new(64, one / 2);
  assert!(small.insert(built[0].0, RunColumns::from_lines(&built[0].1)).is_some());
  assert!(small.is_empty());

  // Lines the tailer adds keep the bound too.
  let (run, lines) = &built[3];
  let mut growing = Columns::new(64, bound);
  let _ = growing.insert(*run, RunColumns::from_lines(lines));
  let template = lines
    .iter()
    .find(|line| line.line.event.kind() == EventKind::Scalars)
    .ok_or("a scalars line")?;

  for seq in 10_000..12_000 {
    let mut line = template.line.clone();
    line.seq = seq;
    growing.extend(run, &line);
    assert!(growing.bytes() <= bound, "{} bytes past {bound}", growing.bytes());
  }

  Ok(())
}

#[test]
fn an_axis_is_named_in_a_request_and_a_reply_as_the_page_spells_it() -> Checked {
  assert_eq!(Axis::NAMES, ["units", "epochs", "time"]);
  assert_eq!(serde_json::to_string(&Axis::ALL)?, r#"["units","epochs","time"]"#);
  assert_eq!(Axis::from_name("time"), Some(Axis::Time));
  assert_eq!(Axis::from_name("Time"), None);

  Ok(())
}

#[test]
fn a_shared_series_stays_as_taken_while_the_view_grows() -> Checked {
  let loss = ScalarName::new("loss/total")?;
  let mut view = RunColumns::default();
  view.push(&scalars(&loss, 0), false, None);
  view.push(&scalars(&loss, 1), false, None);

  // A request takes the series under the lock and reduces it after; the tail grows the view meanwhile.
  let taken = view.shared_series("loss/total").ok_or("the series is held")?;
  let before = view.bytes();
  view.push(&scalars(&loss, 2), false, None);

  assert_eq!(taken.len(), 2, "what was taken does not move");
  assert_eq!(view.series("loss/total").len(), 3, "the view grows");
  assert!(
    view.bytes() >= before,
    "and counts the copy it holds now, never less than before"
  );
  assert!(view.shared_series("counter/none").is_none());

  // Once nothing else holds it, the series grows in place again.
  drop(taken);
  let unshared = view.shared_series("loss/total").ok_or("held")?;
  assert_eq!(std::sync::Arc::strong_count(&unshared), 2, "the view's and this one");

  Ok(())
}

/// A monitor `score` line at `seq` whose card is `card`.
fn score(seq: u64, card: &str) -> Result<Line, serde_json::Error> {
  Ok(Line {
    seq,
    t: 0.0,
    u: seq,
    event: Event::Score {
      role: ScoreRole::Validation,
      purpose: Purpose::Monitor,
      label: "probe".to_owned(),
      scorecard: Key::from_bytes([9; 32]),
      card: RawValue::from_string(card.to_owned())?,
    },
  })
}

#[test]
fn a_tailed_score_with_no_floor_needs_attention_once_noted() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = testing::run(&store, &Synthetic::default())?;
  let view = RunColumns::from_reader(&the_runs::open(&store, &run.to_hex())?)?;
  let before = view.attention_lines().count();
  let next = view.last_seq.map_or(0, |seq| seq + 1);

  let mut columns = Columns::new(4, usize::MAX);
  let _ = columns.insert(run, view);
  columns.extend(
    &run,
    &score(next, r#"{"metrics":[{"floors":[{"floor":"length"}]},{"floors":[]}]}"#)?,
  );
  columns.extend(&run, &score(next + 1, testing::card())?);

  let kept = columns.read(&run).ok_or("the run's view is kept")?;
  let noted: Vec<(u64, Note)> = kept
    .attention_lines()
    .skip(before)
    .map(|(line, note)| (line.line.line.seq, note))
    .collect();

  assert_eq!(
    noted,
    [(next, Note::FloorsMissing)],
    "only the card with a metric of no floor"
  );
  assert_eq!(
    kept
      .attention_lines()
      .nth(before)
      .and_then(|(line, note)| note.words(&line.line.line)),
    Some(("floors_missing", "a score was computed with no floor"))
  );

  Ok(())
}
