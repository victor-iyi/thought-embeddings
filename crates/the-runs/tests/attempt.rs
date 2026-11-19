//! The public synthetic attempt works, seals, answers requests and names itself in `open.json` as a real start does;
//! the reader says how many system samples came from the live folder; one run's summary reads no other run and names
//! its report; and the two synthetic states the pages need are written as they say. The protocol every attempt
//! follows: no `sealed` line after a stop, `open` then `resume` on a later empty chain, the pins moved before the
//! `sealed` line, and `same` read from the two open files.

mod common;

use the_runs::attempt::{self, Seal};
use the_runs::control::Request;
use the_runs::event::{Event, Origin, Same, Why};
use the_runs::list::State;
use the_runs::live::{self, Live, Opened, read_open};
use the_runs::pins::{Keep, Pin};
use the_runs::probe::SystemSample;
use the_runs::reader::Source;
use the_runs::segment::chain::{self, Sides};
use the_runs::testing::{self, Attempt, Ending, Synthetic};
use the_store::{Key, Store};

use common::Checked;

/// A system sample at `t`.
fn sample(t: f64) -> SystemSample {
  SystemSample {
    t,
    cpu: Some(0.5),
    ram: None,
    pressure: None,
    dev: Vec::new(),
    feed: None,
  }
}

#[test]
fn an_attempt_starts_after_a_crash_names_itself_in_open_json_and_follows_the_pins() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let spec = Synthetic {
    seed: 901,
    ..Synthetic::default()
  };

  let mut attempt = Attempt::start(&store, &spec)?;
  let run = attempt.run();
  let started = attempt.last_seq();

  let open = read_open(&live::folder(&store, &run)?)?.ok_or("open.json")?;
  assert_eq!(open.attempt, 2, "the crashed attempt was the first");

  attempt.work(4)?;
  assert_eq!(attempt.last_seq(), started + 4, "one scalars line a unit, flushed");

  attempt.seal(Why::Cadence)?;
  let head = store.pinned(&Pin::Head.name(&run))?;
  let chain = the_runs::open(&store, &run.to_hex())?;
  assert_eq!(
    head,
    chain.chain().head().map(|link| link.key),
    "the head pin moved to the new segment"
  );

  let state = attempt.answer(Request::Pause, Origin::Cli)?;
  assert_eq!(state, State::Paused);
  attempt.live().write_status(&attempt.status(state))?;

  let reader = the_runs::open(&store, &run.to_hex())?;
  let mine: Vec<_> = reader.lines().iter().filter(|line| line.line.seq > started).collect();

  assert!(
    mine.iter().all(|line| !line.lost && line.attempt == 2),
    "none of its lines is lost"
  );
  assert!(
    mine.iter().any(|line| matches!(
      line.line.event,
      Event::Control {
        state: State::Paused,
        ..
      }
    )),
    "the pause is answered in the journal"
  );
  assert!(
    mine
      .iter()
      .any(|line| matches!(line.line.event, Event::State { why: Why::Pause, .. })),
    "after a full state"
  );
  assert_eq!(the_runs::list(&store)?[0].state, State::Paused);

  Ok(())
}

#[test]
fn the_reader_says_how_many_system_samples_came_from_the_live_folder() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let mut attempt = Attempt::start(
    &store,
    &Synthetic {
      seed: 902,
      ..Synthetic::default()
    },
  )?;

  for t in 0..3 {
    attempt.sample(&sample(f64::from(t)))?;
  }

  attempt.work(1)?;
  attempt.seal(Why::Cadence)?;

  for t in 3..8 {
    attempt.sample(&sample(f64::from(t)))?;
  }

  let reader = the_runs::open(&store, &attempt.run().to_hex())?;
  let live_files = std::fs::read_dir(live::folder(&store, &attempt.run())?)?
    .filter_map(Result::ok)
    .filter(|entry| entry.file_name().to_string_lossy().starts_with("system-"))
    .map(|entry| std::fs::read_to_string(entry.path()))
    .collect::<Result<Vec<_>, _>>()?;
  let in_files = live_files.iter().map(|text| text.lines().count()).sum::<usize>();

  assert_eq!(reader.system().len(), 8);
  assert_eq!(reader.live_samples(), 5, "the samples after the seal");
  assert_eq!(reader.live_samples(), in_files, "as many as the live files hold");
  assert!(
    reader.system()[reader.system().len() - reader.live_samples()..]
      .iter()
      .all(|sample| sample.t >= 3.0),
    "and they are the last ones"
  );

  Ok(())
}

#[test]
fn one_runs_summary_reads_no_other_run_and_names_its_report() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let finished = testing::run(
    &store,
    &Synthetic {
      seed: 903,
      ..Synthetic::default()
    },
  )?;
  let broken = testing::run(
    &store,
    &Synthetic {
      seed: 904,
      ending: Ending::Stopped,
      ..Synthetic::default()
    },
  )?;
  let pending_spec = Synthetic {
    seed: 905,
    ending: Ending::Pending,
    ..Synthetic::default()
  };
  testing::plan(&store, std::slice::from_ref(&pending_spec))?;

  let listed = the_runs::list(&store)?;
  let from_list = listed.iter().find(|summary| summary.key == finished).ok_or("listed")?;
  let alone = the_runs::list::summary(&store, &finished)?.ok_or("summarised")?;

  assert_eq!(serde_json::to_value(&alone)?, serde_json::to_value(from_list)?);
  assert_eq!(
    alone.report,
    store.pinned(&Pin::Report.name(&finished))?,
    "the report the headline came from"
  );
  assert!(alone.headline.is_some() && alone.report.is_some());

  let pending = the_runs::list::summary(&store, &testing::key(&pending_spec)?)?.ok_or("planned")?;
  assert_eq!(pending.state, State::Pending);
  assert!(
    the_runs::list::summary(&store, &"77".repeat(32).parse()?)?.is_none(),
    "an unknown run"
  );

  // Another run's heartbeat no longer reads: a listing fails on it, one run's summary never reads it.
  std::fs::write(live::folder(&store, &broken)?.join("status.json"), b"{ not json")?;

  assert!(the_runs::list(&store).is_err(), "a listing reads every run");
  assert_eq!(
    the_runs::list::summary(&store, &finished)?.ok_or("summarised")?.key,
    finished
  );

  Ok(())
}

#[test]
fn a_synthetic_run_can_name_an_unverified_encoder_and_a_changed_tuning_state() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let spec = Synthetic {
    seed: 906,
    unverified_text: true,
    retuned: true,
    stepped_back: true,
    ..Synthetic::default()
  };

  let run = testing::run(&store, &spec)?;
  let reader = the_runs::open(&store, &run.to_hex())?;

  let open = reader
    .lines()
    .iter()
    .find_map(|line| match &line.line.event {
      Event::Open(open) => Some(open.clone()),
      _ => None,
    })
    .ok_or("an open line")?;
  assert_eq!(open.text["name"], "synthetic-text");
  assert!(open.text["parity"].is_null(), "its parity gate has not passed");

  let card: serde_json::Value =
    serde_json::from_slice(&std::fs::read(store.get(&run)?.ok_or("a record")?.path("card.json")?)?)?;
  assert_eq!(card["text"], open.text, "the record's card says the same");

  let resumed: Vec<bool> = reader
    .lines()
    .iter()
    .filter_map(|line| match &line.line.event {
      Event::Resume { same, .. } => Some(same.tuning),
      _ => None,
    })
    .collect();
  assert_eq!(resumed, [false], "the second attempt's tuning state changed");

  let plain = testing::run(
    &store,
    &Synthetic {
      seed: 907,
      ..Synthetic::default()
    },
  )?;
  let reader = the_runs::open(&store, &plain.to_hex())?;
  let selection = reader
    .lines()
    .iter()
    .find_map(|line| match &line.line.event {
      Event::Selection { metric, .. } => metric.clone(),
      _ => None,
    })
    .ok_or("a selection that names its metric")?;
  assert_eq!(selection, serde_json::json!({ "metric": testing::SELECTION_METRIC }));

  Ok(())
}

/// The lock of `run` in `store`.
fn lock(store: &Store, run: &Key) -> Result<Live, Box<dyn std::error::Error>> {
  match Live::open(store, run)? {
    Opened::Mine(live) => Ok(live),
    Opened::Busy(_) => Err("the run is busy".into()),
  }
}

#[test]
fn a_run_stopped_by_a_request_ends_its_last_segment_with_no_sealed_line_and_leaves_no_tail() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let spec = Synthetic {
    seed: 908,
    ..Synthetic::default()
  };

  // `Attempt::start` writes a first attempt that crashed and begins a second; a request stops the second.
  let mut stopped = Attempt::start(&store, &spec)?;
  let run = stopped.run();
  stopped.work(2)?;
  stopped.answer(Request::Stop, Origin::Cli)?;
  drop(stopped);

  let reader = the_runs::open(&store, &run.to_hex())?;
  let head = reader.chain().head().ok_or("a head")?.key;
  let last = reader
    .lines()
    .iter()
    .filter(|line| line.source == Source::Artifact(head))
    .max_by_key(|line| line.line.seq)
    .ok_or("the last segment's lines")?;

  assert!(
    matches!(last.line.event, Event::State { why: Why::Stop, .. }),
    "the stop's state is its last line: {last:?}"
  );
  assert!(
    reader.lines().iter().all(|line| line.source != Source::Journal),
    "nothing is left in the journal"
  );

  // The next attempt keeps no tail, and its first segment names no lost work.
  let live = lock(&store, &run)?;
  let before = read_open(live.dir())?.ok_or("open.json")?;
  let mut begun = attempt::begin(&store, &store, &live, testing::EPOCH, |_| before.clone())?;
  assert_eq!(begun.joined.lost_units, 0);

  let seal = Seal {
    why: Why::Cadence,
    unit: begun.unit,
    state: None,
    best: None,
    keep: Keep::Best,
  };
  let sealed = attempt::seal(&store, &mut begun.joined, &mut begun.sink, testing::EPOCH, &seal)?;

  assert_eq!(sealed.lost, Vec::<u32>::new(), "no attempt's tail is kept");
  assert!(
    the_runs::open(&store, &run.to_hex())?
      .lines()
      .iter()
      .all(|line| line.attempt < 2 || !line.lost),
    "no line of the stopped attempt or after it is lost"
  );

  Ok(())
}

#[test]
fn a_later_attempt_on_an_empty_chain_writes_open_then_resume_with_what_the_open_files_say() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run: Key = "c1".repeat(32).parse()?;

  // The first attempt seals nothing and goes.
  let live = lock(&store, &run)?;
  let first = attempt::begin(&store, &store, &live, "epoch", |_| {
    testing::open_file(run, "protocol", "gpu:0", "epoch")
  })?;
  first.sink.close()?;
  drop(live);

  let live = lock(&store, &run)?;
  let second = attempt::begin(&store, &store, &live, "epoch", |_| {
    testing::open_file(run, "protocol", "gpu:1", "epoch")
  })?;
  second.sink.close()?;

  assert_eq!(
    (second.joined.after, second.joined.attempt.number),
    (None, 2),
    "an empty chain, a later attempt"
  );
  assert_eq!(read_open(live.dir())?.ok_or("open.json")?.attempt, 2);

  let reader = the_runs::RunReader::open(&store, &run, "epoch")?;
  let mine: Vec<&Event> = reader
    .lines()
    .iter()
    .filter(|line| line.attempt == 2 && !line.lost)
    .map(|line| &line.line.event)
    .collect();
  let same = Same {
    machine: true,
    build: true,
    device: false,
    tuning: true,
  };

  assert!(
    matches!(mine.as_slice(), [Event::Open(open), Event::Resume { attempt: 2, same: said, .. }]
      if open.attempt == 2 && *said == same),
    "{mine:?}"
  );

  Ok(())
}

#[test]
fn the_pins_have_moved_by_the_time_a_sealed_line_can_be_read() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run: Key = "c2".repeat(32).parse()?;
  let live = lock(&store, &run)?;
  let mut begun = attempt::begin(&store, &store, &live, "epoch", |_| {
    testing::open_file(run, "protocol", "gpu:0", "epoch")
  })?;

  let writer = {
    let store = store.clone();

    std::thread::spawn(move || -> Result<u64, the_runs::RunsError> {
      for unit in 1..=30 {
        begun.sink.emit(
          unit,
          Event::Note {
            text: format!("{unit}"),
          },
        )?;

        let seal = Seal {
          why: Why::Cadence,
          unit,
          state: None,
          best: None,
          keep: Keep::Best,
        };
        attempt::seal(&store, &mut begun.joined, &mut begun.sink, "epoch", &seal)?;
        begun.sink.flush()?;
      }

      let next = begun.joined.ordinal;
      begun.sink.close()?;

      Ok(next)
    })
  };

  let mut checked = 0;

  while !writer.is_finished() || checked == 0 {
    let reader = the_runs::RunReader::open(&store, &run, "epoch")?;
    let newest = reader
      .lines()
      .iter()
      .filter_map(|line| match line.line.event {
        Event::Sealed { ordinal, .. } => Some(ordinal),
        _ => None,
      })
      .max();

    if let Some(ordinal) = newest {
      // The head pin names that segment or a later one.
      let head = store.pinned(&Pin::Head.name(&run))?.ok_or("a head pin")?;
      let chain = chain::read(&store, &run, "epoch", Sides::Local)?;
      let pinned = chain
        .links
        .iter()
        .find(|link| link.key == head)
        .ok_or("the pinned segment")?;

      assert!(pinned.ordinal >= ordinal, "line {ordinal}, pin {}", pinned.ordinal);
      checked += 1;
    }
  }

  let next = writer.join().map_err(|_| "the writer panicked")??;
  assert_eq!(next, 30);
  assert!(checked > 0);

  Ok(())
}

#[test]
fn a_retuned_synthetic_runs_resume_line_says_its_tuning_changed_as_its_open_files_say() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  for (seed, retuned) in [(909, true), (910, false)] {
    let attempt = Attempt::start(
      &store,
      &Synthetic {
        seed,
        retuned,
        ..Synthetic::default()
      },
    )?;
    let run = attempt.run();

    let reader = the_runs::open(&store, &run.to_hex())?;
    let said: Vec<Same> = reader
      .lines()
      .iter()
      .filter_map(|line| match line.line.event {
        Event::Resume { same, .. } => Some(same),
        _ => None,
      })
      .collect();
    let now = read_open(&live::folder(&store, &run)?)?.ok_or("open.json")?;

    assert_eq!(
      said,
      [Same {
        machine: true,
        build: true,
        device: true,
        tuning: !retuned,
      }],
      "retuned: {retuned}"
    );
    assert_eq!(now.device["tuning"].is_string(), retuned, "the open file says it");
  }

  Ok(())
}

#[test]
fn a_sealed_stretchs_samples_are_read_once_when_its_live_files_were_not_yet_removed() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let mut attempt = Attempt::start(
    &store,
    &Synthetic {
      seed: 903,
      ..Synthetic::default()
    },
  )?;

  for t in 0..3 {
    attempt.sample(&sample(f64::from(t)))?;
  }

  attempt.work(1)?;

  // A crash between publishing the segment and removing its stretch: the stretch's files are still there.
  let dir = live::folder(&store, &attempt.run())?;
  let stretch: Vec<(std::path::PathBuf, Vec<u8>)> = std::fs::read_dir(&dir)?
    .filter_map(Result::ok)
    .map(|entry| entry.path())
    .filter(|path| {
      path
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with("events-") || name.starts_with("system-"))
    })
    .map(|path| std::fs::read(&path).map(|bytes| (path, bytes)))
    .collect::<Result<_, _>>()?;

  attempt.seal(Why::Cadence)?;

  for (path, bytes) in &stretch {
    std::fs::write(path, bytes)?;
  }

  let reader = the_runs::open(&store, &attempt.run().to_hex())?;

  assert_eq!(reader.system().len(), 3, "each sample once");
  assert_eq!(reader.live_samples(), 0, "all of them sealed");
  Ok(())
}
