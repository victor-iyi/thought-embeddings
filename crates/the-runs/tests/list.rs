//! States are told apart, a listing walks no chain and reads no tier manifest, a summary carries the run's attempt
//! number, synthetic runs pass `verify` and read back, `verify` reports each break with its ordinal and a losing
//! local copy apart, moving nothing, and the open stretch of an attempt that lost a race reads back lost.

mod common;

use std::sync::atomic::Ordering;

use serde_json::json;
use serde_json::value::RawValue;
use the_runs::RunReader;
use the_runs::artifacts::{StatePart, publish_segment, publish_state, report_recipe, run_recipe};
use the_runs::attempt::{self, Seal};
use the_runs::event::{Event, Parent, Purpose, ScalarName, Why};
use the_runs::journal::EventSink;
use the_runs::list::{Broken, REPORT_JSON, State};
use the_runs::live::{Live, Opened};
use the_runs::pins::{Keep, Pin};
use the_runs::reader::Source;
use the_runs::segment::chain;
use the_runs::testing::{self, Ending, Synthetic, Watched};
use the_store::{Determinism, Key, Producer, Recipe, Store, write_file};

use common::{Attempting, Checked, quarantine, start_in, tiered};

/// A synthetic run that ends as `ending`, told apart from others by its seed.
fn ending(ending: Ending, seed: u64) -> Synthetic {
  Synthetic {
    ending,
    seed,
    ..Synthetic::default()
  }
}

/// One run in every state a store can show without a tier.
fn every_state() -> Vec<(Synthetic, State)> {
  vec![
    (ending(Ending::Pending, 1), State::Pending),
    (ending(Ending::Running, 2), State::Running),
    (ending(Ending::Paused, 3), State::Paused),
    (ending(Ending::Stopped, 4), State::Stopped),
    (ending(Ending::Stale, 5), State::Stale),
    (ending(Ending::Failed, 6), State::Failed),
    (ending(Ending::Finished, 7), State::Finished),
  ]
}

#[test]
fn states_are_told_apart() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let runs = every_state();

  let specs: Vec<Synthetic> = runs.iter().map(|(spec, _)| spec.clone()).collect();
  testing::plan(&store, &specs)?;
  let listed = the_runs::list(&store)?;

  for (spec, state) in &runs {
    let key = testing::key(spec)?;
    let summary = listed.iter().find(|summary| summary.key == key).ok_or("listed")?;

    assert_eq!(summary.state, *state, "{}", spec.name());
    assert_eq!(summary.name, spec.name());
    assert_eq!((summary.seed, summary.held_out.as_str()), (spec.seed, "S01"));
  }

  assert_eq!(listed.len(), runs.len(), "every run once");

  let finished = listed
    .iter()
    .find(|summary| summary.state == State::Finished)
    .ok_or("finished")?;
  let headline = finished
    .headline
    .as_ref()
    .ok_or("a finished run with a report has a headline")?;
  let selection = finished.selection.as_ref().ok_or("and a selection metric")?;

  for metric in [headline, selection] {
    let metric: serde_json::Value = serde_json::from_str(metric.get())?;
    assert!(
      metric.get("basis").is_some(),
      "a whole metric, with its basis: {metric}"
    );
  }

  assert_eq!(finished.epoch, testing::EPOCH);

  for (spec, _) in &runs {
    testing::release(&testing::key(spec)?);
  }

  Ok(())
}

#[test]
fn a_listing_walks_no_chain_and_reads_no_tier_manifest() -> Checked {
  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let runs = every_state();
  let specs: Vec<Synthetic> = runs
    .iter()
    .map(|(spec, _)| Synthetic {
      seed: spec.seed + 100,
      ..spec.clone()
    })
    .collect();

  testing::plan(&tiered(root.path(), drive.path())?, &specs)?;

  let (tier, seen) = Watched::open(drive.path())?;
  let store = Store::open(root.path())?.with_remote(tier);
  let listed = the_runs::list(&store)?;

  assert_eq!(listed.len(), runs.len());
  assert_eq!(seen.reads.load(Ordering::Relaxed), 0, "no read of the tier at all");
  assert_eq!(seen.manifests.load(Ordering::Relaxed), 0, "no tier manifest");

  for spec in &specs {
    testing::release(&testing::key(spec)?);
  }

  Ok(())
}

#[test]
fn a_summary_carries_the_runs_attempt_number() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  let cases = [
    (Ending::Stopped, false, 1),
    (Ending::Stopped, true, 2),
    (Ending::Finished, true, 2),
    (Ending::Paused, true, 2),
  ];

  for (index, (end, stepped_back, attempt)) in cases.into_iter().enumerate() {
    let spec = Synthetic {
      ending: end,
      stepped_back,
      seed: 20 + index as u64,
      ..Synthetic::default()
    };
    let key = testing::run(&store, &spec)?;
    let listed = the_runs::list(&store)?;
    let summary = listed.iter().find(|summary| summary.key == key).ok_or("listed")?;

    assert_eq!(summary.attempt, attempt, "{end:?}, stepped back: {stepped_back}");
    testing::release(&key);
  }

  Ok(())
}

#[test]
fn synthetic_runs_pass_verify_and_read_back_through_the_one_reader() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  let cases = [
    ("finished", Ending::Finished, false),
    ("paused", Ending::Paused, false),
    ("stepped back", Ending::Stopped, true),
  ];

  for (index, (what, end, stepped_back)) in cases.into_iter().enumerate() {
    let spec = Synthetic {
      ending: end,
      stepped_back,
      seed: 30 + index as u64,
      ..Synthetic::default()
    };
    let key = testing::run(&store, &spec)?;

    let report = the_runs::verify(&store, &key.to_hex())?;
    assert!(report.is_clean(), "{what}: {:?}", report.breaks);
    assert!(report.losers.is_empty(), "{what}");
    assert_eq!(report.scores, 1, "{what}: the one score");

    let reader = the_runs::open(&store, &spec.name())?;
    let lines = reader.lines();
    let seqs: Vec<u64> = lines
      .iter()
      .filter(|line| !line.lost)
      .map(|line| line.line.seq)
      .collect();

    assert_eq!(reader.run(), &key, "{what}: found by name");
    assert!(seqs.windows(2).all(|pair| pair[0] < pair[1]), "{what}: in order");
    assert!(
      lines.iter().any(|line| matches!(line.line.event, Event::Score { .. })),
      "{what}: the score reads back"
    );

    if stepped_back {
      assert_eq!(report.attempts, [1, 2], "two attempts in the chain");
      assert!(
        lines.iter().any(|line| line.lost),
        "the stepped-over units read as lost"
      );
    }

    if end == Ending::Finished {
      assert_eq!(reader.record(), Some(&key));
    }

    testing::release(&key);
  }

  Ok(())
}

#[test]
fn verify_on_a_store_with_a_losing_local_segment_names_it_and_moves_nothing() -> Checked {
  let (drive, mine, theirs) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
  let spec = Synthetic {
    ending: Ending::Stopped,
    segments: 1,
    ..Synthetic::default()
  };

  // The other machine sealed ordinal 0 first and pushed it; this one sealed its own.
  let other = tiered(theirs.path(), drive.path())?;
  let run = testing::run(&other, &spec)?;
  let first = the_runs::artifacts::segment_recipe(&run, 0, None, testing::EPOCH)?.key();
  other.push_one(&first)?;

  let store = tiered(mine.path(), drive.path())?;
  testing::run(&store, &spec)?;

  let before = quarantine(&store)?;
  let report = the_runs::verify(&store, &run.to_hex())?;

  assert_eq!(report.losers.len(), 1, "the local copy that lost");
  assert_eq!((report.losers[0].ordinal, report.losers[0].key), (0, first));
  assert!(report.is_clean(), "a loser is not a fork: {:?}", report.breaks);
  assert_eq!(quarantine(&store)?, before, "nothing was set aside");
  assert!(store.contains(&first), "the losing copy is where it was");

  Ok(())
}

#[test]
fn verify_reports_a_link_that_names_another_predecessor_as_a_fork_with_its_ordinal() -> Checked {
  let (drive, a, b, c) = (
    tempfile::tempdir()?,
    tempfile::tempdir()?,
    tempfile::tempdir()?,
    tempfile::tempdir()?,
  );
  let spec = Synthetic {
    ending: Ending::Stopped,
    segments: 2,
    ..Synthetic::default()
  };

  // Ordinal 0 on the tier is A's; ordinal 1 is B's, which names B's own ordinal 0 before it.
  let first = tiered(a.path(), drive.path())?;
  let run = testing::run(&first, &spec)?;
  let zero = the_runs::artifacts::segment_recipe(&run, 0, None, testing::EPOCH)?.key();
  first.push_one(&zero)?;

  let second = tiered(b.path(), drive.path())?;
  testing::run(&second, &spec)?;
  let one_key = the_runs::artifacts::segment_recipe(&run, 1, Some(zero), testing::EPOCH)?.key();
  second.push_one(&one_key)?;

  let fresh = tiered(c.path(), drive.path())?;
  fresh.pin(&Pin::Head.name(&run), &one_key)?;
  let report = the_runs::verify(&fresh, &run.to_hex())?;

  let link = report
    .breaks
    .iter()
    .find(|found| matches!(found.broken, Broken::Link { .. }))
    .ok_or("the fork is reported")?;
  assert_eq!((link.ordinal, link.key), (Some(1), one_key));

  Ok(())
}

#[test]
fn verify_reports_a_wrong_restored_with_its_ordinal() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_recipe(&json!({ "name": "restored" }), &[], testing::EPOCH)?.key();

  // Attempt 1 seals ordinal 0 with a state; attempt 2 says it restored a state ordinal 0 does not name.
  seal_once(&store, &run, None)?;

  let bogus = Recipe::new("synthetic.bogus", Producer::built_in("test", "1")).key();
  let ordinal = seal_once(&store, &run, Some(bogus))?;

  let report = the_runs::verify(&store, &run.to_hex())?;
  let restored = report
    .breaks
    .iter()
    .find(|found| matches!(found.broken, Broken::Restored { .. }))
    .ok_or("the wrong restored is reported")?;

  assert_eq!(restored.ordinal, Some(ordinal));
  assert!(
    matches!(restored.broken, Broken::Restored { attempt: 2, state, .. } if state == bogus),
    "{restored}"
  );

  Ok(())
}

#[test]
fn verify_reports_a_report_whose_record_hash_is_not_the_stored_one() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = testing::run(&store, &Synthetic::default())?;

  // A report that names another output for the record, pinned in place of the real one.
  let other = Recipe::new("synthetic.output", Producer::built_in("test", "1")).key();
  let recipe = report_recipe(&run, "another-epoch")?;
  let mut forged: serde_json::Value = serde_json::from_str(testing::report())?;
  forged["record"] = json!({ "run": run, "output": other });
  let bytes = serde_json::to_vec(&forged)?;
  let (forged, _) = store.get_or_create_prehashed(&recipe, Determinism::Recipe, move |dir| {
    Ok(vec![write_file(dir, REPORT_JSON, &bytes)?])
  })?;
  store.pin(&Pin::Report.name(&run), &forged.manifest.key)?;

  let report = the_runs::verify(&store, &run.to_hex())?;
  let found = report
    .breaks
    .iter()
    .find(|found| matches!(found.broken, Broken::Report { .. }))
    .ok_or("the report is reported")?;

  assert_eq!(found.ordinal, None, "a report belongs to no segment");
  assert!(matches!(found.broken, Broken::Report { stated, .. } if stated == other));

  Ok(())
}

/// One attempt that writes a line, publishes a state and seals; with `claim`, the attempt says it restored that state
/// at ordinal 0. Returns the ordinal it sealed.
fn seal_once(store: &Store, run: &Key, claim: Option<Key>) -> Result<u64, Box<dyn std::error::Error>> {
  let Opened::Mine(live) = Live::open(store, run)? else {
    return Err("busy".into());
  };

  let found = chain::reconcile(store, &live, testing::EPOCH)?;
  let mut joined = chain::join(&found, None, &live)?;

  if let (Some(state), Some(head)) = (claim, found.head()) {
    joined.attempt.restored = Some(Parent {
      segment: head.key,
      ordinal: head.ordinal,
      state,
      unit: 1,
    });
  }

  let mut sink = EventSink::start(&live, &joined)?;
  let unit = joined.ordinal + 1;
  let values = std::collections::BTreeMap::from([(ScalarName::new("loss/total")?, 1.0)]);
  sink.emit(unit, Event::Scalars { epoch: None, v: values })?;

  let files = vec![("model.bpk".to_owned(), unit.to_le_bytes().to_vec())];
  let (state, _) = publish_state(
    store,
    run,
    unit,
    &joined.attempt,
    StatePart::Full,
    testing::EPOCH,
    files,
    &json!({}),
  )?;
  let stretch = sink.seal(Why::Cadence)?;
  let (segment, _) = publish_segment(store, run, &joined, testing::EPOCH, &stretch, Some(&state), None)?;

  stretch.discard()?;
  sink.close()?;
  the_runs::pins::sealed(store, run, &segment.manifest.key)?;

  Ok(joined.ordinal)
}

#[test]
fn verify_reports_a_selection_that_names_no_score_in_the_journal_and_in_a_segment() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = run_recipe(&json!({ "name": "selection" }), &[], testing::EPOCH)?.key();
  let mut attempt = start_in(&store, &store.without_tier(), &run, testing::EPOCH)?;

  // A score, then a selection that names a `seq` where no score is.
  let of = score(&mut attempt, 1)?;
  let wrong = of + 1;
  select(&mut attempt, 1, wrong)?;

  let report = the_runs::verify(&store, &run.to_hex())?;
  let found = selection_breaks(&report.breaks);

  assert_eq!(found.len(), 1, "{:?}", report.breaks);
  assert_eq!(
    (found[0].ordinal, found[0].key),
    (None, run),
    "a journal line belongs to no segment"
  );
  assert!(
    matches!(found[0].broken, Broken::Selection { of, scorecard } if of == wrong && scorecard == testing::scorecard()),
    "{}",
    found[0]
  );

  // Sealed into ordinal 0, the same break names that segment.
  let (segment, _) = close(&store, &mut attempt, 1)?;
  let report = the_runs::verify(&store, &run.to_hex())?;
  let found = selection_breaks(&report.breaks);

  assert_eq!(found.len(), 1, "{:?}", report.breaks);
  assert_eq!((found[0].ordinal, found[0].key), (Some(0), segment));

  attempt.sink.close()?;

  Ok(())
}

#[test]
fn the_open_stretch_of_an_attempt_that_lost_a_race_reads_back_lost_and_verify_is_clean() -> Checked {
  let (drive, mine, theirs) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
  let (store, other) = (tiered(mine.path(), drive.path())?, tiered(theirs.path(), drive.path())?);
  let run = run_recipe(&json!({ "name": "race" }), &[], testing::EPOCH)?.key();

  // This store's attempt seals ordinal 0 locally. The other machine, whose attempt has the same number, seals
  // ordinals 0 and 1 and pushes them first, so this store's copy loses and the tier's ordinal 1 reads here.
  let mut attempt = start_in(&store, &store.without_tier(), &run, testing::EPOCH)?;
  scalars(&mut attempt, 1)?;
  close(&store, &mut attempt, 1)?;

  let mut winner = start_in(&other, &other.without_tier(), &run, testing::EPOCH)?;
  scalars(&mut winner, 4)?;
  let (zero, _) = close(&other, &mut winner, 4)?;
  scalars(&mut winner, 8)?;
  let (one, head) = close(&other, &mut winner, 8)?;
  winner.sink.close()?;
  other.push_one(&zero)?;
  other.push_one(&one)?;

  // Still live, the losing attempt scores below the winner's head and selects past it.
  let of = score(&mut attempt, 2)?;
  scalars(&mut attempt, 12)?;
  let selected = select(&mut attempt, 12, of)?;

  let reader = RunReader::open(&store, &run, testing::EPOCH)?;
  let journal: Vec<_> = reader
    .lines()
    .iter()
    .filter(|line| line.source == Source::Journal)
    .collect();

  assert_eq!(reader.chain().losers.len(), 1, "this store's copy lost");
  assert_eq!(reader.chain().links.len(), 2, "the winner's two segments");
  assert!(
    of <= head && selected > head,
    "score {of}, selection {selected}, head {head}"
  );
  assert!(
    journal.iter().all(|line| line.lost),
    "every line of the open stretch is lost: {journal:?}"
  );
  assert!(
    journal
      .iter()
      .any(|line| line.line.seq == of && matches!(line.line.event, Event::Score { .. })),
    "the score below the winner's head reads back: {journal:?}"
  );
  assert!(
    journal
      .iter()
      .any(|line| line.line.seq == selected && matches!(line.line.event, Event::Selection { .. })),
    "the selection past it reads back: {journal:?}"
  );

  let report = the_runs::verify(&store, &run.to_hex())?;
  assert!(report.is_clean(), "{:?}", report.breaks);
  assert_eq!(report.losers.len(), 1);

  attempt.sink.close()?;

  Ok(())
}

/// One scalars line for each unit up to `to`.
fn scalars(attempt: &mut Attempting, to: u64) -> Result<(), Box<dyn std::error::Error>> {
  for unit in 1..=to {
    let values = std::collections::BTreeMap::from([(ScalarName::new("loss/total")?, 1.0)]);
    attempt.sink.emit(unit, Event::Scalars { epoch: None, v: values })?;
  }

  Ok(())
}

/// The committed scorecard written as a selection score at `unit`; returns its `seq`.
fn score(attempt: &mut Attempting, unit: u64) -> Result<u64, Box<dyn std::error::Error>> {
  let card = RawValue::from_string(testing::card().to_owned())?;
  let of = attempt
    .sink
    .score(unit, Purpose::Selection, "synthetic", testing::scorecard(), card)?;

  Ok(of)
}

/// A selection at `unit` naming the score at `of` and the committed scorecard; returns its `seq`, flushed.
fn select(attempt: &mut Attempting, unit: u64, of: u64) -> Result<u64, Box<dyn std::error::Error>> {
  let selection = Event::Selection {
    of,
    scorecard: testing::scorecard(),
    value: 0.5,
    best: true,
    metric: None,
  };
  let seq = attempt.sink.emit(unit, selection)?;
  attempt.sink.flush()?;

  Ok(seq)
}

/// Seals the open stretch at `unit`, with no state, into the store's local side; returns the segment's key and the
/// `seq` of its last line.
fn close(store: &Store, attempt: &mut Attempting, unit: u64) -> Result<(Key, u64), Box<dyn std::error::Error>> {
  let seal = Seal {
    why: Why::Cadence,
    unit,
    state: None,
    best: None,
    keep: Keep::Best,
  };
  let sealed = attempt::seal(
    &store.without_tier(),
    &mut attempt.joined,
    &mut attempt.sink,
    testing::EPOCH,
    &seal,
  )?;
  attempt.sink.flush()?;

  Ok((sealed.segment.manifest.key, sealed.upto))
}

/// The selection breaks of a report.
fn selection_breaks(breaks: &[the_runs::list::Break]) -> Vec<&the_runs::list::Break> {
  breaks
    .iter()
    .filter(|found| matches!(found.broken, Broken::Selection { .. }))
    .collect()
}
