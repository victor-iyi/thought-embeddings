//! What a run writes: its states, its scalars and the order of its journal, held equal across lags, threads and
//! prefetch.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::time::Duration;

use the_compute::{Compute, NUMERICS_EPOCH};
use the_runs::RunReader;
use the_runs::event::{Event, Line};
use the_store::{Cancel, Key, Store};
use the_view::testing;

use crate::contrastive::{run_key, run_with};
use crate::keys::RunSpec;
use crate::lifecycle::{Outcome, Point};
use crate::recipe::{Exec, Recipe};
use crate::testing::{
  DEMO_RECIPE, DEMO_TRIALS_RECIPE, HashedText, demo_stores, pause_once_at, scratch_spec, test_compute, with_lag,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// Units between two cadence states: a scratch run then seals several segments.
const CADENCE_UNITS: u64 = 2;

/// How long a paused run stays paused before it is resumed.
const PAUSE_GAP: Duration = Duration::from_millis(50);

/// The lines a scalar line of unit `u` must come before, when their unit is at least `u`.
const AFTER_SCALARS: [&str; 5] = ["state", "sealed", "score", "control", "end"];

/// The scalar whose value is a time: compared by name and unit only.
const TIMED: &str = "time/";

/// A scratch run of the demo catalogue: its label, dataset, tasks, recipe and `GradCache` chunk.
#[derive(Clone, Copy, Debug)]
struct Scratch {
  /// The label a line of the digests carries.
  label: &'static str,
  /// The dataset.
  dataset: &'static str,
  /// Its tasks.
  tasks: &'static [&'static str],
  /// The recipe's text.
  recipe: &'static str,
  /// `GradCache`'s chunk; 0 is off.
  chunk: u32,
}

/// The smallest scratch runs: the cued trials, the sentences, and the sentences under `GradCache`.
const SCRATCH: [Scratch; 3] = [
  Scratch {
    label: "trials",
    dataset: "demo-trials",
    tasks: &["cued"],
    recipe: DEMO_TRIALS_RECIPE,
    chunk: 0,
  },
  Scratch {
    label: "sentences",
    dataset: "demo",
    tasks: &["listen", "read"],
    recipe: DEMO_RECIPE,
    chunk: 0,
  },
  Scratch {
    label: "sentences-chunked",
    dataset: "demo",
    tasks: &["listen", "read"],
    recipe: DEMO_RECIPE,
    chunk: 2,
  },
];

/// A trained scratch run: its store (kept alive with its folder) and its key.
struct Trained {
  /// Keeps the store's folder alive.
  _root: tempfile::TempDir,
  /// The store.
  store: Store,
  /// The run's key.
  key: Key,
}

/// The spec of `scratch` in a fresh store holding both demo datasets.
fn spec(scratch: Scratch) -> Result<(tempfile::TempDir, Store, RunSpec)> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  demo_stores(&store)?;

  let recipe = Recipe::parse(scratch.recipe)?.with("optim.grad_cache.chunk", serde_json::json!(scratch.chunk))?;
  let spec = scratch_spec(&store, scratch.dataset, scratch.tasks, recipe, 0, 1)?;

  Ok((root, store, spec))
}

/// How a scratch run is interrupted on its way to its end.
#[derive(Clone, Copy, Debug, Default)]
struct Interrupts<'a> {
  /// A stop once a cadence state at each of these units or later is published, each answered by a new call.
  stops: &'a [u64],
  /// A pause (and a resume from another thread) once the state of this unit is published.
  pause: Option<u64>,
}

/// Trains `scratch` to its end under `exec`, a state every [`CADENCE_UNITS`] units, interrupted as `interrupts` says.
fn train(scratch: Scratch, compute: &Compute, exec: &Exec, interrupts: Interrupts<'_>) -> Result<Trained> {
  let (root, store, spec) = spec(scratch)?;

  for &at in interrupts.stops {
    let cancel = Cancel::new();
    let stop = cancel.clone();
    let outcome = run_with(&store, &spec, compute, exec, &HashedText, &cancel, |lifecycle| {
      lifecycle
        .with_unit_cadence(CADENCE_UNITS)
        .with_hook(Box::new(move |point| {
          if let Point::StatePublished { unit, .. } = point
            && unit >= at
          {
            stop.cancel();
          }

          Ok(())
        }))
    })?;

    if !matches!(outcome, Outcome::Stopped { .. }) {
      return Err(format!("{}: a stop at {at} ended {outcome:?}", scratch.label).into());
    }
  }

  let cancel = Cancel::new();
  let pause = match interrupts.pause {
    Some(unit) => {
      let key = run_key(&store, &spec, &HashedText, &cancel)?;

      Some(pause_once_at(&store, key, unit, PAUSE_GAP))
    }
    None => None,
  };
  let (hook, answers) = pause.unzip();
  let outcome = run_with(&store, &spec, compute, exec, &HashedText, &cancel, |lifecycle| {
    let lifecycle = lifecycle.with_unit_cadence(CADENCE_UNITS);

    match hook {
      Some(hook) => lifecycle.with_hook(hook),
      None => lifecycle,
    }
  })?;
  let Outcome::Finished(run) = outcome else {
    return Err(format!("{}: the run ended {outcome:?}", scratch.label).into());
  };

  if let Some(answers) = answers {
    let (paused, resumed) = answers.recv_timeout(PAUSE_GAP * 100)?;

    if paused.is_err() || resumed.is_err() {
      return Err(
        format!(
          "{}: the pause was answered {paused:?}, the resume {resumed:?}",
          scratch.label
        )
        .into(),
      );
    }
  }

  Ok(Trained {
    _root: root,
    store,
    key: run.key(),
  })
}

/// Every line of `trained`'s journal that no later attempt redid, in `seq` order.
fn lines(trained: &Trained) -> Result<Vec<Line>> {
  let reader = RunReader::open(&trained.store, &trained.key, NUMERICS_EPOCH)?;
  let mut lines: Vec<Line> = reader
    .lines()
    .iter()
    .filter(|read| !read.lost)
    .map(|read| read.line.clone())
    .collect();
  lines.sort_by_key(|line| line.seq);

  Ok(lines)
}

/// The digests of `trained`, one line each: every state's weights and the BLAKE3 of each of its files, and every
/// scalar `(unit, name, value bits)`, a time by name and unit only.
fn digests(label: &str, trained: &Trained) -> Result<String> {
  let mut out = String::new();

  for line in lines(trained)? {
    match &line.event {
      Event::State {
        state,
        weights,
        unit,
        part,
        ..
      } => {
        let artifact = trained
          .store
          .get(state)?
          .ok_or_else(|| format!("{label}: state {state} is not in the store"))?;
        let mut files: Vec<_> = artifact.manifest.files.iter().collect();
        files.sort_by(|a, b| a.path.cmp(&b.path));

        for file in files {
          let bytes = std::fs::read(artifact.path(&file.path)?)?;
          let digest = if std::path::Path::new(&file.path)
            .extension()
            .is_some_and(|ext| ext == "json")
          {
            let mut value: serde_json::Value = serde_json::from_slice(&bytes)?;
            stable(&mut value);
            serde_json::to_string(&value)?
          } else {
            blake3::hash(&bytes).to_string()
          };

          writeln!(
            out,
            "state\t{label}\t{unit}\t{part:?}\t{weights}\t{}\t{digest}",
            file.path
          )?;
        }
      }
      Event::Scalars { v, .. } => {
        for (name, value) in v {
          if name.as_str().starts_with(TIMED) {
            writeln!(out, "scalar\t{label}\t{}\t{}", line.u, name.as_str())?;
          } else {
            writeln!(
              out,
              "scalar\t{label}\t{}\t{}\t{:016x}",
              line.u,
              name.as_str(),
              value.to_bits()
            )?;
          }
        }
      }
      _ => {}
    }
  }

  Ok(out)
}

// An attempt's id is drawn afresh by each process, and a best state's key holds the card that names it.
/// Removes from `value` every field that differs from one identical run to the next: a time, the attempt, and the
/// key of a state whose card names the attempt.
fn stable(value: &mut serde_json::Value) {
  match value {
    serde_json::Value::Object(map) => {
      map.retain(|key, _| {
        !(key.ends_with("_ms")
          || key.contains("unix")
          || key.contains("time")
          || key == "attempt"
          || key == "best_state")
      });
      map.values_mut().for_each(stable);
    }
    serde_json::Value::Array(items) => items.iter_mut().for_each(stable),
    _ => {}
  }
}

/// A line as two runs are compared by: its kind and unit, and for a state the weights it holds.
type Shape = (&'static str, u64, Option<Key>);

/// A scalar line's values: its unit, and each value's name and bits (a time's bits left out).
type Values = (u64, Vec<(String, Option<u64>)>);

/// What a sealed segment holds: its non-scalar lines in order, and its scalar lines sorted.
#[derive(Debug, PartialEq, Eq)]
struct Segment {
  /// Every line but the scalars', in order.
  shapes: Vec<Shape>,
  /// Every scalar line, sorted: the multiset.
  scalars: Vec<Values>,
}

/// A scalar line's values.
fn values(line: &Line) -> Option<Values> {
  let Event::Scalars { v, .. } = &line.event else {
    return None;
  };

  let values = v
    .iter()
    .map(|(name, value)| {
      let bits = (!name.as_str().starts_with(TIMED)).then(|| value.to_bits());

      (name.as_str().to_owned(), bits)
    })
    .collect();

  Some((line.u, values))
}

/// `lines` cut into sealed segments (each ending at its `sealed` line; the lines after the last one form the last).
fn segments(lines: &[Line]) -> Vec<Segment> {
  let mut out = Vec::new();
  let mut current = Segment {
    shapes: Vec::new(),
    scalars: Vec::new(),
  };

  for line in lines {
    if let Some(values) = values(line) {
      current.scalars.push(values);
    } else {
      let weights = match &line.event {
        Event::State { weights, .. } => Some(*weights),
        _ => None,
      };

      current.shapes.push((line.event.kind().name(), line.u, weights));
    }

    if matches!(line.event, Event::Sealed { .. }) {
      current.scalars.sort();
      out.push(std::mem::replace(
        &mut current,
        Segment {
          shapes: Vec::new(),
          scalars: Vec::new(),
        },
      ));
    }
  }

  current.scalars.sort();
  out.push(current);

  out
}

/// Every scalar name's `(unit, bits)` sequence, in journal order.
fn series(lines: &[Line]) -> BTreeMap<String, Vec<(u64, Option<u64>)>> {
  let mut out: BTreeMap<String, Vec<(u64, Option<u64>)>> = BTreeMap::new();

  for (unit, values) in lines.iter().filter_map(values) {
    for (name, bits) in values {
      out.entry(name).or_default().push((unit, bits));
    }
  }

  out
}

/// Checks the journal's order: `seq` strictly rising, and every scalar line of unit `u` written before any state,
/// sealed, score, control or end line of a unit at least `u`.
fn check_order(label: &str, lines: &[Line]) {
  assert!(
    lines.windows(2).all(|pair| pair[0].seq < pair[1].seq),
    "{label}: seq rises strictly"
  );

  let mut highest: Option<(u64, &'static str)> = None;

  for line in lines {
    let kind = line.event.kind().name();

    if matches!(line.event, Event::Scalars { .. })
      && let Some((unit, after)) = highest
    {
      assert!(
        line.u > unit,
        "{label}: a scalar line of unit {} comes after a {after} line of unit {unit}",
        line.u
      );
    }

    if AFTER_SCALARS.contains(&kind) && highest.is_none_or(|(unit, _)| line.u >= unit) {
      highest = Some((line.u, kind));
    }
  }
}

/// Exec settings that drain the scalars every update, so a lag of 2 leaves lines to cross slices.
fn every_update() -> Exec {
  Exec {
    log_every: 1,
    ..Exec::default()
  }
}

#[test]
fn every_sealed_segment_holds_the_same_lines_at_lag_two_as_at_lag_zero() -> Result<()> {
  let compute = test_compute()?;
  let exec = every_update();

  for scratch in SCRATCH {
    let today = with_lag(0, || train(scratch, &compute, &exec, Interrupts::default()))?;
    let lagged = with_lag(2, || train(scratch, &compute, &exec, Interrupts::default()))?;
    let (today, lagged) = (lines(&today)?, lines(&lagged)?);

    check_order(&format!("{} at lag 0", scratch.label), &today);
    check_order(&format!("{} at lag 2", scratch.label), &lagged);

    let (before, after) = (segments(&today), segments(&lagged));

    println!("{}: {} segments, {} lines", scratch.label, after.len(), lagged.len());
    assert!(before.len() >= 3, "{}: the run seals several segments", scratch.label);
    assert_eq!(
      before, after,
      "{}: every sealed segment holds the same lines",
      scratch.label
    );
    assert_eq!(
      series(&today),
      series(&lagged),
      "{}: every scalar's series",
      scratch.label
    );
  }

  Ok(())
}

/// One way to run the trainings: threads, prefetch and lag.
#[derive(Clone, Copy, Debug)]
struct Config {
  /// Threads of the pool the run is driven from and of the feed; 0 is every core.
  threads: usize,
  /// Batches packed ahead.
  prefetch: u32,
  /// Updates a lagged drain leaves queued.
  lag: usize,
}

/// The digests of `scratch` trained under `config`.
fn digests_of(scratch: Scratch, compute: &Compute, config: Config) -> Result<String> {
  let exec = Exec {
    feed_threads: u32::try_from(config.threads)?,
    prefetch: config.prefetch,
    ..every_update()
  };
  let pool = rayon::ThreadPoolBuilder::new().num_threads(config.threads).build()?;

  let digests = pool.install(|| {
    with_lag(config.lag, || {
      let trained = train(scratch, compute, &exec, Interrupts::default())?;

      digests(scratch.label, &trained)
    })
  })?;

  // A state's card records the exec settings it ran with, which differ here by design: they are left out.
  digests
    .lines()
    .map(|line| match line.rsplit_once('\t') {
      Some((head, json)) if json.starts_with('{') => {
        let mut value: serde_json::Value = serde_json::from_str(json)?;
        without(&mut value, "exec");

        Ok(format!("{head}\t{value}\n"))
      }
      _ => Ok(format!("{line}\n")),
    })
    .collect()
}

/// Removes every field named `name` from `value`.
fn without(value: &mut serde_json::Value, name: &str) {
  match value {
    serde_json::Value::Object(map) => {
      map.remove(name);
      map.values_mut().for_each(|value| without(value, name));
    }
    serde_json::Value::Array(items) => items.iter_mut().for_each(|value| without(value, name)),
    _ => {}
  }
}

#[test]
fn digests_hold_across_threads_prefetch_and_lag() -> Result<()> {
  let compute = test_compute()?;
  let mut configs = Vec::new();

  for threads in [1, 0] {
    for prefetch in [1, 2, 4] {
      for lag in [0, 2] {
        configs.push(Config { threads, prefetch, lag });
      }
    }
  }

  for scratch in SCRATCH {
    // Every configuration for the cued trials; the two ends of the matrix for the sentences, whole and chunked.
    let chosen: Vec<Config> = if scratch.label == "trials" {
      configs.clone()
    } else {
      vec![configs[0], configs[configs.len() - 1]]
    };
    let first = digests_of(scratch, &compute, chosen[0])?;

    for &config in &chosen[1..] {
      let found = digests_of(scratch, &compute, config)?;
      let differs = first.lines().zip(found.lines()).find(|(a, b)| a != b);

      assert!(
        found == first,
        "{}: {config:?} writes the states and scalars of {:?}; first difference {differs:?}",
        scratch.label,
        chosen[0]
      );
    }
  }

  Ok(())
}

/// A finished run's last full state's weights, and every scalar by unit and name.
type Summary = (Option<Key>, BTreeMap<(u64, String), Option<u64>>);

/// What a finished run is compared by: its last full state's weights, and every scalar by unit and name.
fn summary(trained: &Trained) -> Result<Summary> {
  let lines = lines(trained)?;
  let end = lines.iter().rev().find_map(|line| match &line.event {
    Event::State {
      weights,
      part: the_runs::artifacts::StatePart::Full,
      ..
    } => Some(*weights),
    _ => None,
  });
  let scalars = lines
    .iter()
    .filter_map(values)
    .flat_map(|(unit, values)| values.into_iter().map(move |(name, bits)| ((unit, name), bits)))
    .collect();

  Ok((end, scalars))
}

#[test]
fn a_stopped_and_resumed_run_equals_an_uninterrupted_one_at_lag_two() -> Result<()> {
  let compute = test_compute()?;
  let exec = every_update();
  let scratch = SCRATCH[1];

  with_lag(2, || -> Result<()> {
    let straight = summary(&train(scratch, &compute, &exec, Interrupts::default())?)?;
    let stopped = summary(&train(
      scratch,
      &compute,
      &exec,
      Interrupts {
        stops: &[3],
        pause: None,
      },
    )?)?;
    let paused = summary(&train(
      scratch,
      &compute,
      &exec,
      Interrupts {
        stops: &[],
        pause: Some(CADENCE_UNITS * 2),
      },
    )?)?;

    assert!(straight.0.is_some(), "the run ends with a full state");
    assert_eq!(
      straight, stopped,
      "a stopped and resumed run ends as the uninterrupted one"
    );
    assert_eq!(
      straight, paused,
      "a paused and resumed run ends as the uninterrupted one"
    );

    Ok(())
  })
}
