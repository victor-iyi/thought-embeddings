//! Writes a small synthetic run whose first attempt crashes after its first segment, starts it again, and reads its
//! events back through the one reader: where each line came from and which lines were done again.
//!
//! Run it with `cargo run -p the-runs --example read_events`. It works in a scratch store under the workspace's
//! `res/tmp`, removed at the end.

use std::collections::BTreeMap;

use serde_json::json;
use the_runs::RunReader;
use the_runs::artifacts::{StatePart, publish_state, run_recipe};
use the_runs::attempt::{self, Seal};
use the_runs::event::{Event, ScalarName, Why};
use the_runs::journal::EventSink;
use the_runs::live::{Live, Opened};
use the_runs::pins::Keep;
use the_runs::reader::Source;
use the_runs::testing;
use the_store::{Key, Store};

/// The numerics epoch the synthetic run is keyed by.
const EPOCH: &str = "example-epoch";

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let res = the_store::workspace_res()?.ok_or("run the example inside the workspace")?;
  let scratch = res.join("tmp");
  std::fs::create_dir_all(&scratch)?;
  let root = tempfile::tempdir_in(&scratch)?;

  let store = Store::open(root.path())?;
  let run = run_recipe(&json!({ "name": "read_events" }), &[], EPOCH)?.key();

  // Attempt 1 seals a segment at unit 3, writes two more units, and crashes.
  attempt(&store, &run, 1..=3, Some(4..=5))?;
  // Attempt 2 restores unit 3, does 4 and 5 again, and seals.
  attempt(&store, &run, 4..=5, None)?;

  let reader = RunReader::open(&store, &run, EPOCH)?;
  println!("seq  source    attempt  u  kind       lost");

  for line in reader.lines() {
    let source = match line.source {
      Source::Artifact(key) => key.to_hex()[..8].to_owned(),
      Source::Journal => "journal".to_owned(),
    };

    println!(
      "{:>3}  {source:<8}  {:>7}  {}  {:<9}  {}",
      line.line.seq,
      line.attempt,
      line.line.u,
      line.line.event.kind(),
      if line.lost { "lost" } else { "" }
    );
  }

  let lost: Vec<u64> = reader
    .lines()
    .iter()
    .filter(|line| line.lost)
    .map(|line| line.line.u)
    .collect();
  println!("chain: {} segments; lost units: {lost:?}", reader.chain().links.len());

  assert_eq!(reader.chain().links.len(), 2, "one segment per attempt");
  // The tail opens with the `sealed` line attempt 1 wrote after its seal at unit 3.
  assert_eq!(lost, [3, 4, 5], "the crashed attempt's tail is kept and marked");

  Ok(())
}

/// One attempt: begins as every attempt does, writes a scalar per unit of `units`, publishes a state and seals;
/// then, when a `tail` is given, writes it and stops without sealing, as a crash would.
#[expect(
  clippy::cast_precision_loss,
  reason = "the units of a synthetic run are far below 2^52"
)]
fn attempt(
  store: &Store,
  run: &Key,
  units: std::ops::RangeInclusive<u64>,
  tail: Option<std::ops::RangeInclusive<u64>>,
) -> Result<(), Box<dyn std::error::Error>> {
  let Opened::Mine(live) = Live::open(store, run)? else {
    return Err("the run is live elsewhere".into());
  };

  // Reconcile, restore, join, the pins, `open.json` and the first lines (`open`, or `resume` after a crash).
  let mut begun = attempt::begin(store, store, &live, EPOCH, |_| {
    testing::open_file(*run, "read_events", "example:0", EPOCH)
  })?;

  let loss = ScalarName::new("loss/total")?;
  let scalar = |sink: &mut EventSink, unit: u64| {
    let v = BTreeMap::from([(loss.clone(), 1.0 / (unit as f64 + 1.0))]);
    sink.emit(unit, Event::Scalars { epoch: None, v })
  };

  for unit in units.clone() {
    scalar(&mut begun.sink, unit)?;
  }

  let last = *units.end();
  let files = vec![("model.bpk".to_owned(), last.to_le_bytes().to_vec())];
  let (state, _) = publish_state(
    store,
    run,
    last,
    &begun.joined.attempt,
    StatePart::Full,
    EPOCH,
    files,
    &json!({}),
  )?;
  begun.sink.emit(
    last,
    Event::Note {
      text: format!("state at unit {last}"),
    },
  )?;

  // Publish the segment, move the pins, then write the `sealed` line.
  let seal = Seal {
    why: Why::Cadence,
    unit: last,
    state: Some(&state),
    best: None,
    keep: Keep::Best,
  };
  attempt::seal(store, &mut begun.joined, &mut begun.sink, EPOCH, &seal)?;

  // By hand, to show a crash: lines past the seal, then the attempt stops with no seal of its own.
  for unit in tail.into_iter().flatten() {
    scalar(&mut begun.sink, unit)?;
  }

  begun.sink.close()?;

  Ok(())
}
