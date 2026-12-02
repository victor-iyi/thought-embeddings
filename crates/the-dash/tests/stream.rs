//! A subscriber gets every line once across a seal and a reconnect, a new run and a heartbeat arrive with no second
//! request, and the kept columns of a run a stream tails miss no line written while they were built.

mod support;

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use support::{Checked, Events, Message, PATIENCE, Trainer, options, serve};
use the_dash::http::{DashOptions, Limits};
use the_runs::event::{Event, Why};
use the_runs::list::State;
use the_runs::testing::{self, Ending, Synthetic};
use the_store::{Key, Store};

/// The `seq` of a `line` message of `run`, with what it says of the line.
fn line_of(message: &Message, run: &Key) -> Option<(u64, serde_json::Value)> {
  if message.event != "line" {
    return None;
  }

  let data = message.json().ok()?;

  (data["run"] == run.to_hex()).then(|| (data["seq"].as_u64().unwrap_or(u64::MAX), data))
}

#[test]
fn a_subscriber_gets_every_line_once_across_a_seal_and_a_reconnect() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let spec = Synthetic {
    seed: 601,
    ..Synthetic::default()
  };

  let mut trainer = Trainer::start(&store, &spec)?;
  let run = trainer.run();
  let start = trainer.last_seq();
  let (dashboard, address) = serve(&store, &options())?;
  let short = &run.to_hex()[..16];

  let mut seen: BTreeMap<u64, usize> = BTreeMap::new();
  let mut count = |seq: u64| *seen.entry(seq).or_default() += 1;

  // The first connection resumes after the trainer's newest line, then sees a stretch written, sealed and removed.
  let mut first = Events::open(&address, &format!("runs={short}&after={short}:{start}"), None)?;
  std::thread::sleep(Duration::from_millis(1200));

  trainer.work(5)?;
  trainer.seal(Why::Cadence)?;
  trainer.work(2)?;
  let middle = trainer.last_seq();

  let mut last_id = None;
  let received = first.until(Instant::now() + PATIENCE, |message| {
    line_of(message, &run).is_some_and(|(seq, _)| seq >= middle)
  });

  for message in &received {
    if let Some((seq, data)) = line_of(message, &run) {
      assert!(data["source"].is_object(), "every line names its source: {data}");
      assert!(
        data["line"]["k"].is_string(),
        "the line as the journal holds it: {data}"
      );
      count(seq);
      last_id.clone_from(&message.id);
    }
  }

  drop(first);

  // While no one listens: more lines, another seal, more lines.
  trainer.work(3)?;
  trainer.seal(Why::Cadence)?;
  trainer.work(4)?;
  let end = trainer.last_seq();

  let last_id = last_id.ok_or("the first connection received lines with an id")?;
  assert!(
    last_id.starts_with(&format!("{short}:")),
    "the id names the run and its seq: {last_id}"
  );

  let mut second = Events::open(&address, &format!("runs={short}"), Some(&last_id))?;
  let received = second.until(Instant::now() + PATIENCE, |message| {
    line_of(message, &run).is_some_and(|(seq, _)| seq >= end)
  });

  let mut from_segments = 0;

  for message in &received {
    if let Some((seq, data)) = line_of(message, &run) {
      count(seq);
      from_segments += usize::from(data["source"]["artifact"].is_string());
    }
  }

  assert!(
    from_segments > 0,
    "what was sealed while no one listened is read back from its segment"
  );

  let expected: Vec<u64> = (start + 1..=end).collect();
  let got: Vec<u64> = seen.keys().copied().collect();

  assert_eq!(got, expected, "every line after the start");
  assert!(
    seen.values().all(|times| *times == 1),
    "each line once: {:?}",
    seen.iter().filter(|(_, times)| **times > 1).collect::<Vec<_>>()
  );

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_new_run_and_a_heartbeat_arrive_on_the_stream_with_no_second_request() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let first = Synthetic {
    seed: 611,
    ..Synthetic::default()
  };

  let trainer = Trainer::start(&store, &first)?;
  let (dashboard, address) = serve(&store, &options())?;
  let mut events = Events::open(&address, "runs=", None)?;

  // A run that did not exist when the stream opened.
  let later = Synthetic {
    seed: 612,
    ending: Ending::Stopped,
    ..Synthetic::default()
  };
  let added = testing::run(&store, &later)?;

  let arrived = events.until(Instant::now() + PATIENCE, |message| {
    message.event == "runs"
      && message.json().is_ok_and(|data| {
        data["changed"].as_array().is_some_and(|rows| {
          rows
            .iter()
            .any(|row| row["key"] == added.to_hex() && row["state"] == "stopped")
        })
      })
  });
  assert!(
    arrived.last().is_some_and(|message| message.event == "runs"),
    "the new run arrived: {:?}",
    arrived.iter().map(|message| &message.event).collect::<Vec<_>>()
  );

  // A heartbeat, and nothing else, from the live run.
  std::thread::sleep(Duration::from_millis(20));
  let beat = trainer.heartbeat(State::Running)?;

  let arrived = events.until(Instant::now() + PATIENCE, |message| {
    message.event == "now"
      && message
        .json()
        .is_ok_and(|data| data["heartbeat_unix_ms"].as_u64() == Some(beat))
  });
  assert!(
    arrived.last().is_some_and(|message| message.event == "now"),
    "the heartbeat arrived in a now message"
  );

  dashboard.stop()?;

  Ok(())
}

/// The `seq` of each point of `run`'s `loss/total` that was not lost, from a series reply.
fn kept_seqs(address: &str, run: &Key) -> Result<Vec<u64>, String> {
  let path = format!("/api/runs/{}/series?names=loss/total&px=100000", run.to_hex());
  let reply = support::get(address, &path).map_err(|error| error.to_string())?;
  let data = reply.json().map_err(|error| error.to_string())?;
  let points = data["series"]["loss/total"]
    .as_array()
    .ok_or_else(|| format!("a series: {}", reply.text()))?;

  Ok(
    points
      .iter()
      .filter(|point| point["lost"] == false)
      .filter_map(|point| point["source"]["seq"].as_u64())
      .collect(),
  )
}

#[test]
fn kept_columns_of_a_streamed_live_run_hold_every_line_written_while_they_were_built() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let other = testing::run(
    &store,
    &Synthetic {
      seed: 622,
      ..Synthetic::default()
    },
  )?;
  let spec = Synthetic {
    seed: 621,
    ..Synthetic::default()
  };

  let mut trainer = Trainer::start(&store, &spec)?;
  let run = trainer.run();

  // One run's columns kept: each request for the other run lets them go, and the next builds them again.
  let options = DashOptions {
    limits: Limits {
      column_runs: 1,
      ..options().limits
    },
    ..options()
  };
  let (dashboard, address) = serve(&store, &options)?;
  let _events = Events::open(&address, &format!("runs={}", &run.to_hex()[..16]), None)?;
  std::thread::sleep(Duration::from_millis(1200));

  // The trainer writes while the columns are built again and again, under a stream that already tails the run.
  std::thread::scope(|scope| -> Checked {
    let requests = scope.spawn(|| -> Result<(), String> {
      for _ in 0..40 {
        kept_seqs(&address, &other)?;
        kept_seqs(&address, &run)?;
      }

      Ok(())
    });

    while !requests.is_finished() {
      trainer.work(1)?;
      std::thread::sleep(Duration::from_millis(2));
    }

    requests.join().map_err(|_| "the requests panicked")??;

    Ok(())
  })?;

  let reader = the_runs::open(&store, &run.to_hex())?;
  let expected: Vec<u64> = reader
    .lines()
    .iter()
    .filter(|line| !line.lost)
    .filter(|line| match &line.line.event {
      Event::Scalars { v, .. } => v.keys().any(|name| name.as_str() == "loss/total"),
      _ => false,
    })
    .map(|line| line.line.seq)
    .collect();
  let newest = expected.last().copied().ok_or("the run has scalars")?;

  // The last request kept the run's columns; once the tailer reads the newest line they hold every one.
  let deadline = Instant::now() + PATIENCE;
  let mut kept = kept_seqs(&address, &run)?;

  while kept.last() != Some(&newest) && Instant::now() < deadline {
    std::thread::sleep(Duration::from_millis(100));
    kept = kept_seqs(&address, &run)?;
  }

  assert_eq!(kept, expected, "the kept columns hold every scalars line once");

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_stream_of_more_runs_than_the_bound_is_refused() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let options = DashOptions {
    limits: Limits {
      stream_runs: 2,
      ..options().limits
    },
    ..options()
  };
  let (dashboard, address) = serve(&store, &options)?;
  let keys: Vec<String> = (0..3).map(|index| format!("{index:064x}")).collect();

  let refused = support::get(&address, &format!("/api/stream?runs={}", keys.join(",")))?;
  assert_eq!(refused.status, 400, "{}", refused.text());

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_stream_whose_client_left_gives_its_connection_back_at_once() -> Checked {
  /// Connections the server keeps open at once.
  const CONNECTIONS: usize = 4;

  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let options = DashOptions {
    limits: Limits {
      connections: CONNECTIONS,
      ..options().limits
    },
    ..options()
  };
  let (dashboard, address) = serve(&store, &options)?;
  let started = Instant::now();

  // Three times as many streams as connections, each opened and left: none sends a byte after its opening, so only
  // the end of its socket can give its connection back, well before the first keep-alive.
  for opened in 0..3 * CONNECTIONS {
    let deadline = Instant::now() + PATIENCE;

    loop {
      match Events::open(&address, "runs=", None) {
        Ok(events) => {
          drop(events);
          break;
        }
        Err(error) if Instant::now() < deadline => {
          println!("stream {opened}: {error}; trying again");
          std::thread::sleep(Duration::from_millis(20));
        }
        Err(error) => return Err(format!("stream {opened} never opened: {error}").into()),
      }
    }
  }

  let answered = support::get(&address, "/api/meta")?;

  assert_eq!(answered.status, 200, "{}", answered.text());
  assert!(
    started.elapsed() < Duration::from_secs(10),
    "every stream gave its connection back before a keep-alive: {:?}",
    started.elapsed()
  );

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_stream_carries_every_change_of_the_jobs_and_their_output() -> Checked {
  let (root, bin) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(root.path())?;
  let options = DashOptions {
    exe: Some(support::fake_the(bin.path())?),
    ..options()
  };
  let (dashboard, address) = serve(&store, &options)?;
  let mut events = Events::open(&address, "", None)?;

  let reply = support::post_own(&dashboard, "/api/jobs", r#"{"action": {"kind": "store_status"}}"#)?;
  assert_eq!(reply.status, 202, "{}", reply.text());

  let deadline = Instant::now() + PATIENCE;
  let mut output = String::new();
  let mut announced = 0;
  let mut states = Vec::new();

  while let Some(message) = events.next(deadline) {
    let data = message.json()?;

    match message.event.as_str() {
      "jobs" => {
        let state = data["jobs"][0]["state"].as_str().unwrap_or_default().to_owned();

        if states.last() != Some(&state) {
          states.push(state);
        }
      }
      "job-log" => {
        assert_eq!(data["id"], "j1");
        assert_eq!(
          data.as_object().map(serde_json::Map::len),
          Some(2),
          "only the id and the end: {data}"
        );

        let to = data["to"].as_u64().ok_or("the end offset")?;
        assert!(to > announced, "each announcement moves the end on");
        announced = to;

        let read = support::get(&address, &format!("/api/jobs/j1/log?from={}", output.len()))?.json()?;
        output.push_str(read["text"].as_str().unwrap_or_default());
      }
      _ => {}
    }

    if states.last().is_some_and(|state| state == "succeeded") && output.contains("status: done") {
      break;
    }
  }

  assert_eq!(states.first().map(String::as_str), Some("running"));
  assert_eq!(states.last().map(String::as_str), Some("succeeded"), "{states:?}");
  assert!(output.contains("status: done"), "{output}");

  // A stream that opens later gets the newest list at once.
  let mut late = Events::open(&address, "", None)?;
  let first = late
    .until(Instant::now() + PATIENCE, |message| message.event == "jobs")
    .pop()
    .ok_or("a jobs message")?;
  assert_eq!(first.json()?["jobs"][0]["state"], "succeeded");

  dashboard.stop()?;

  Ok(())
}
