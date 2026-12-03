//! Serves synthetic runs on the dashboard, all written by `the_runs::testing` in a scratch store under the
//! workspace's `res/tmp`: a plan with finished runs and runs left running, paused, stopped, stale, failed and pending;
//! a finished plan of two arms over three folds and two seeds; a scratch run with no report; a run of another
//! numerics epoch; a run whose text encoder has not passed its parity gate (`unverified/base/demo/loso/S01/s1`); a
//! run resumed with a changed tuning state (`retuned/base/demo/loso/S01/s1`); and two runs whose attempts crashed past
//! their last seal, so a later attempt did that work again: `ghosts/base/demo/loso/S01/s1`, finished after two
//! crashes, and `ghosts/base/demo/loso/S01/s2`, live after one. Beside them, for the pages that read THE-IR and the
//! lens: a dataset of two continuous recordings on a 105-channel cap (Signals), and the spaces of two finished runs of
//! plan `berger`, each with its PCA and its report (Space, the run's Properties and Probes, Compare).
//!
//! Run it with `cargo run -p the-dash --example serve_synthetic`. With no argument it prints the address, asks itself
//! for `/api/meta` once, prints the answer's first line and leaves, removing its scratch store. With `--serve` it
//! stays up on port 7878 (`--port N` for another; `THE_DASH_BIND` names another address) until interrupted, and
//! leaves the scratch store behind; the live run works a unit every two seconds, and with `--crash-after SECONDS` it
//! crashes once after that long and the next attempt resumes it. With `--snapshot FILE` it writes a snapshot of the
//! finished plan `berger` to FILE and leaves.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::json;
use the_dash::http::{DEFAULT_PORT, DashOptions, HostInfo, serve};
use the_dash::testing::{SignalsSpec, SpaceSpec, signals, space};
use the_dash::{Selection, snapshot};
use the_runs::event::Why;
use the_runs::live::State;
use the_runs::testing::{self, Attempt, Ending, Synthetic};
use the_store::{Cancel, Store};

/// How often the live run works one more unit while the example serves.
const WORK_EVERY: Duration = Duration::from_secs(2);

/// The most units the live run works past where it started, so a page left open stays bounded.
const MOST_UNITS: u64 = 120;

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let arguments: Vec<String> = std::env::args().collect();
  let stay = arguments.iter().any(|argument| argument == "--serve");
  let port = match arguments.iter().position(|argument| argument == "--port") {
    Some(at) => arguments.get(at + 1).ok_or("--port takes a number")?.parse()?,
    None => DEFAULT_PORT,
  };

  let root = tempfile::tempdir_in(the_store::scratch_root()?)?;
  let store = Store::open(root.path())?;

  let specs = synthetic();
  let plan = testing::plan(&store, &specs)?;
  let finished = finished_plan();
  testing::plan(&store, &finished)?;

  understood(&store, &finished)?;

  let alone = [
    Synthetic {
      experiment: "scratch".to_owned(),
      scratch: true,
      report: false,
      ..Synthetic::default()
    },
    Synthetic {
      experiment: "older".to_owned(),
      epoch: "an-older-epoch".to_owned(),
      ..Synthetic::default()
    },
    Synthetic {
      experiment: "unverified".to_owned(),
      unverified_text: true,
      ..Synthetic::default()
    },
    Synthetic {
      experiment: "retuned".to_owned(),
      stepped_back: true,
      retuned: true,
      ..Synthetic::default()
    },
  ];

  for spec in &alone {
    testing::run(&store, spec)?;
  }

  let live = ghosts(&store, stay, &arguments)?;

  let options = DashOptions {
    port: if stay { port } else { 0 },
    // The Models page lists the fixture registry, not the workspace's.
    registry: Some(the_hub::testing::registry()),
    ..DashOptions::from_env()?
  };
  let host = HostInfo {
    version: env!("CARGO_PKG_VERSION").to_owned(),
    built: json!(["synthetic"]),
    devices: json!([{
      "id": "synthetic:0",
      "backend": "synthetic",
      "tuning": {
        "bytes": 18_432,
        "written_unix_ms": the_store::now_unix_ms().saturating_sub(3_600_000),
        "digest": blake3::hash(b"synthetic tuning state").to_hex().to_string(),
      },
    }]),
    parts: parts(),
    // The synthetic runs' epoch, so none shows as foreign; a real host passes `the_compute::NUMERICS_EPOCH`.
    numerics: Some(testing::EPOCH.to_owned()),
  };

  if let Some(at) = arguments.iter().position(|argument| argument == "--snapshot") {
    let file = std::path::PathBuf::from(arguments.get(at + 1).ok_or("--snapshot takes a file")?);
    let selection = Selection::Plan("plan.berger.demo.loso".to_owned());
    let made = snapshot(&store, host, &options, &selection, &file, &Cancel::new())?;

    println!(
      "wrote {}: {} bytes, {} answers about {} runs, artifact {}",
      file.display(),
      made.bytes,
      made.answers,
      made.runs.len(),
      made.key.to_hex()
    );

    return Ok(());
  }

  let dashboard = serve(&store, host, &options)?;

  println!(
    "serving {} synthetic runs (plan {}, plan berger and {} more) at {}",
    specs.len() + finished.len() + alone.len() + 2,
    &plan.to_hex()[..16],
    alone.len() + 2,
    dashboard.url()
  );

  if stay {
    println!("the store is {}; stop with Ctrl-C", root.keep().display());

    loop {
      std::thread::sleep(Duration::from_secs(3600));
    }
  }

  let answer = ask(&dashboard.address().to_string(), "/api/meta")?;
  println!("{}", answer.lines().next().unwrap_or_default());

  dashboard.stop()?;
  live.stop()?;

  for spec in &specs {
    testing::release(&testing::key(spec)?);
  }

  Ok(())
}

/// What the pages that read THE-IR and the lens show: one dataset (Signals), and the spaces of the first two runs of
/// `finished` (Space, a run's Properties and Probes, Compare).
fn understood(store: &Store, finished: &[Synthetic]) -> Result<(), Box<dyn std::error::Error>> {
  signals(store, &SignalsSpec::default())?;

  for (seed, spec) in (1..).zip(finished.iter().take(2)) {
    let shape = SpaceSpec {
      epoch: testing::EPOCH.to_owned(),
      seed,
      ..SpaceSpec::default()
    };

    space(store, &testing::key(spec)?, &shape)?;
  }

  Ok(())
}

/// The two runs with work done again: the finished one, and the live one, which works while `stay` and crashes once
/// after `--crash-after SECONDS` when `arguments` name it.
fn ghosts(store: &Store, stay: bool, arguments: &[String]) -> Result<LiveGhost, Box<dyn std::error::Error>> {
  crashed_twice(store)?;

  let crash_after = match arguments.iter().position(|argument| argument == "--crash-after") {
    Some(at) => Some(Duration::from_secs(
      arguments.get(at + 1).ok_or("--crash-after takes seconds")?.parse()?,
    )),
    None => None,
  };

  LiveGhost::start(store, stay, crash_after)
}

/// The spec of the runs whose attempts crash past their last seal, seed `seed`.
fn ghost(seed: u64) -> Synthetic {
  Synthetic {
    experiment: "ghosts".to_owned(),
    seed,
    ..Synthetic::default()
  }
}

/// `ghosts/base/demo/loso/S01/s1`: attempt 2 works five units and crashes; attempt 3 does two of them again, seals,
/// works four more and crashes; attempt 4 does the rest again and finishes. Its record keeps two lost tails.
fn crashed_twice(store: &Store) -> Result<(), Box<dyn std::error::Error>> {
  let spec = ghost(1);

  let mut attempt = Attempt::start(store, &spec)?;
  attempt.work(5)?;
  drop(attempt);

  let mut attempt = Attempt::resume(store, &spec)?;
  attempt.work(2)?;
  attempt.seal(Why::Cadence)?;
  attempt.work(4)?;
  drop(attempt);

  let mut attempt = Attempt::resume(store, &spec)?;
  attempt.work(8)?;
  attempt.finish()?;

  Ok(())
}

/// `ghosts/base/demo/loso/S01/s2`, live: attempt 2 works four units and crashes, attempt 3 does one again and keeps
/// running in a thread of its own, which owns it (an attempt holds the run's lock until it is dropped).
struct LiveGhost {
  /// Set to stop the thread.
  stop: Arc<AtomicBool>,
  /// The thread.
  thread: JoinHandle<Result<(), String>>,
}

impl LiveGhost {
  /// Starts the run and returns once its attempt 3 is running. With `work`, the thread works a unit every
  /// [`WORK_EVERY`] and, after `crash_after`, crashes once and resumes; without, it only holds the attempt.
  fn start(store: &Store, work: bool, crash_after: Option<Duration>) -> Result<Self, Box<dyn std::error::Error>> {
    let stop = Arc::new(AtomicBool::new(false));
    let (ready, started) = mpsc::channel();
    let thread = {
      let store = store.clone();
      let stop = Arc::clone(&stop);

      std::thread::spawn(move || {
        live_ghost(&store, &stop, work, crash_after, &ready).map_err(|error| error.to_string())
      })
    };

    match started.recv() {
      Ok(Ok(())) => Ok(Self { stop, thread }),
      Ok(Err(error)) => Err(error.into()),
      Err(_) => Err(
        thread
          .join()
          .map_or_else(
            |_| "the live run's thread panicked".to_owned(),
            |result| format!("{result:?}"),
          )
          .into(),
      ),
    }
  }

  /// Stops the thread, which drops the attempt.
  fn stop(self) -> Result<(), Box<dyn std::error::Error>> {
    self.stop.store(true, Ordering::SeqCst);

    self
      .thread
      .join()
      .map_err(|_| "the live run's thread panicked")?
      .map_err(Into::into)
  }
}

/// The live run's thread: see [`LiveGhost::start`]. Says on `ready` when attempt 3 runs, or why it could not start.
fn live_ghost(
  store: &Store,
  stop: &AtomicBool,
  work: bool,
  crash_after: Option<Duration>,
  ready: &mpsc::Sender<Result<(), String>>,
) -> Result<(), Box<dyn std::error::Error>> {
  let spec = ghost(2);
  let begun = (|| -> Result<Attempt, Box<dyn std::error::Error>> {
    let mut attempt = Attempt::start(store, &spec)?;
    attempt.work(4)?;
    drop(attempt);

    let mut attempt = Attempt::resume(store, &spec)?;
    attempt.work(1)?;
    attempt.live().write_status(&attempt.status(State::Running))?;

    Ok(attempt)
  })();

  let mut attempt = match begun {
    Ok(attempt) => {
      let _ = ready.send(Ok(()));
      attempt
    }
    Err(error) => {
      let _ = ready.send(Err(error.to_string()));
      return Err(error);
    }
  };

  let started = Instant::now();
  let mut next = started + WORK_EVERY;
  let mut worked = 0;
  let mut crash = crash_after;

  while !stop.load(Ordering::SeqCst) {
    std::thread::sleep(Duration::from_millis(100));

    if !work || Instant::now() < next {
      continue;
    }

    next += WORK_EVERY;

    // The crash: the attempt goes without a seal, and the next one does its unsealed work again.
    if crash.is_some_and(|after| started.elapsed() >= after) {
      crash = None;
      drop(attempt);
      attempt = Attempt::resume(store, &spec)?;
    }

    if worked < MOST_UNITS {
      attempt.work(1)?;
      worked += 1;
    }

    attempt.live().write_status(&attempt.status(State::Running))?;
  }

  Ok(())
}

/// The parts, datasets and experiments the Library page lists, in the shape it reads.
fn parts() -> serde_json::Value {
  json!({
    "slots": [
      { "slot": "encoder", "parts": [
        { "name": "transformer", "version": "1",
          "fields": [{ "name": "layers", "default": 4 }, { "name": "width", "default": 128 }, { "name": "dropout", "default": 0.1 }],
          "needs": ["readings", "montage"] },
        { "name": "perceiver", "version": "2", "fields": [{ "name": "latents", "default": 32 }, { "name": "width" }],
          "needs": ["readings"] },
      ] },
      { "slot": "objective", "parts": [
        { "name": "contrastive", "version": "1", "fields": [{ "name": "temperature", "default": 0.07 }], "needs": ["text targets"] },
      ] },
    ],
    "datasets": [
      { "id": "demo", "built": true, "capabilities": ["readings", "text targets", "montage"] },
      { "id": "planned", "built": false, "capabilities": ["readings", "class labels"] },
    ],
    "experiments": [
      { "id": "berger", "dataset": "demo", "arms": 2, "folds": 3, "seeds": 2 },
      { "id": "catalogued", "dataset": "demo", "arms": 3, "folds": 4, "seeds": 3 },
    ],
  })
}

/// The runs of the plan: two arms over two folds, finished with reports, and one run left in each other state.
fn synthetic() -> Vec<Synthetic> {
  let mut specs = Vec::new();

  for (arm, held_out, seed) in [
    ("base", "S01", 1),
    ("base", "S02", 1),
    ("wide", "S01", 1),
    ("wide", "S02", 1),
  ] {
    specs.push(Synthetic {
      arm: arm.to_owned(),
      held_out: held_out.to_owned(),
      seed,
      ..Synthetic::default()
    });
  }

  for (index, ending) in [
    Ending::Running,
    Ending::Paused,
    Ending::Stopped,
    Ending::Stale,
    Ending::Failed,
    Ending::Pending,
  ]
  .into_iter()
  .enumerate()
  {
    specs.push(Synthetic {
      arm: "deep".to_owned(),
      seed: 10 + index as u64,
      ending,
      stepped_back: ending == Ending::Stopped,
      ..Synthetic::default()
    });
  }

  specs
}

/// A finished plan of experiment `berger`: arms `base` and `fixed`, three folds, two seeds, each with its report.
fn finished_plan() -> Vec<Synthetic> {
  let subjects = ["S01", "S02", "S03", "S04", "S05"];
  let mut specs = Vec::new();

  for arm in ["base", "fixed"] {
    for (fold, held_out) in subjects[..3].iter().enumerate() {
      for seed in [1, 2] {
        let others: Vec<String> = subjects
          .iter()
          .filter(|subject| *subject != held_out)
          .map(|subject| (*subject).to_owned())
          .collect();
        let validation = others[fold % others.len()].clone();

        specs.push(Synthetic {
          experiment: "berger".to_owned(),
          arm: arm.to_owned(),
          held_out: (*held_out).to_owned(),
          train: others
            .iter()
            .filter(|subject| **subject != validation)
            .cloned()
            .collect(),
          validation: vec![validation],
          seed,
          ..Synthetic::default()
        });
      }
    }
  }

  specs
}

/// The whole answer to `GET path` on `address`, head and body.
fn ask(address: &str, path: &str) -> std::io::Result<String> {
  let mut stream = TcpStream::connect(address)?;
  stream.set_read_timeout(Some(Duration::from_secs(10)))?;
  write!(
    stream,
    "GET {path} HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\n\r\n"
  )?;

  let mut answer = String::new();
  stream.read_to_string(&mut answer)?;

  Ok(answer)
}
