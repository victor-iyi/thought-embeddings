//! A stopped run resumes to the same final result: stopped at a drawn update and resumed (once, and twice), a run
//! ends with the same weights digest, selection history and scalar series as an uninterrupted one. With `AdamW`,
//! warm-up and cosine, dropout 0.1, the sampler, `GradCache` off and on, at one thread and at all cores.
//!
//! On Flex every comparison must be equal. On another device (`THE_DEVICE=metal`) replay is only tolerant, so the
//! test prints whether each comparison is equal and the largest scalar difference instead of failing.
//!
//! A run started without the held-out evaluation, stopped and resumed from what its newest state records, is never
//! evaluated; one started with it is evaluated on resume.
//!
//! # Examples
//!
//! ```text
//! cargo test -p the-train --test resume
//! ```

#![expect(
  clippy::result_large_err,
  reason = "a lifecycle hook returns the crate's `TrainError`, as `Lifecycle::with_hook` takes it"
)]

use std::collections::BTreeMap;
use std::error::Error;

use the_compute::{Backend, Compute, NUMERICS_EPOCH};
use the_runs::RunReader;
use the_runs::artifacts::{SelectionRecord, StatePart, read_json, report_recipe};
use the_runs::event::Event;
use the_store::counter::draw;
use the_store::{Cancel, Key, Store};
use the_train::error::TrainError;
use the_train::host::{Resumable, resumable};
use the_train::keys::RunSpec;
use the_train::lifecycle::{Outcome, Point};
use the_train::recipe::{Exec, MaskSource, Recipe};
use the_train::testing::{DEMO_RECIPE, HashedText, scratch_spec, test_compute};
use the_view::testing;

type TestResult = Result<(), Sent>;

/// An error that crosses the pool's threads.
type Sent = Box<dyn Error + Send + Sync>;

/// The seed the stopping updates are drawn with; printed, so a failure can be replayed.
const STOPS: u64 = 0x5eed_2026;

/// What a finished run is compared by.
#[derive(Debug, PartialEq)]
struct Summary {
  /// The weights digest of the full state at the last update.
  end: Key,
  /// The selected model's bytes, hashed.
  selected: Key,
  /// Every evaluation's unit, value (as bits) and scorecard key, then the winner's unit.
  selection: (Vec<(u64, u64, Key)>, Option<u64>),
  /// Every training scalar by (unit, name), as bits; timings left out.
  scalars: BTreeMap<(u64, String), u64>,
  /// The `frozen` line's readings packed by role before selection, over every attempt.
  packed: [u64; 4],
}

/// How a variant runs.
#[derive(Clone, Copy, Debug)]
struct Variant {
  /// `GradCache` chunk; 0 is off.
  chunk: u32,
  /// Threads of the pool the run is driven from, and of the feed; 0 is all cores.
  threads: usize,
}

/// A fresh store holding `cap_readers` as `demo`, the device, and the scratch spec of `variant`.
fn setup(variant: Variant) -> Result<(tempfile::TempDir, Store, Compute, RunSpec), Box<dyn Error>> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_readers(&store, "demo")?;

  let compute = test_compute()?;
  let recipe = Recipe::parse(DEMO_RECIPE)?.with("optim.grad_cache.chunk", serde_json::json!(variant.chunk))?;
  let spec = scratch_spec(&store, "demo", &["listen", "read"], recipe, 0, 1)?;

  Ok((root, store, compute, spec))
}

/// The exec settings of `variant`.
fn exec(variant: Variant) -> Exec {
  Exec {
    feed_threads: u32::try_from(variant.threads).unwrap_or(0),
    ..Exec::default()
  }
}

/// One call of the run, a state at every update, stopped once a cadence state at `stop_at` or later is published.
fn call(
  store: &Store,
  spec: &RunSpec,
  compute: &Compute,
  exec: &Exec,
  stop_at: Option<u64>,
) -> Result<Outcome, TrainError> {
  call_evaluating(store, spec, compute, exec, stop_at, true)
}

/// [`call`], its states recording whether the host evaluates the finished run.
///
/// # Examples
///
/// [`call`] is `call_evaluating(.., true)`; [`host_resume`] passes what the newest state recorded.
fn call_evaluating(
  store: &Store,
  spec: &RunSpec,
  compute: &Compute,
  exec: &Exec,
  stop_at: Option<u64>,
  evaluate: bool,
) -> Result<Outcome, TrainError> {
  let cancel = Cancel::new();
  let stop = cancel.clone();

  the_train::contrastive::run_with(store, spec, compute, exec, &HashedText, &cancel, |lifecycle| {
    lifecycle
      .with_unit_cadence(1)
      .with_evaluate(evaluate)
      .with_hook(Box::new(move |point| {
        if let (Point::StatePublished { unit, .. }, Some(at)) = (point, stop_at)
          && unit >= at
        {
          stop.cancel();
        }

        Ok(())
      }))
  })
}

/// Runs `variant` to its end, stopping first at each of `stops`, on a pool of the variant's threads.
fn finish(variant: Variant, stops: &[u64]) -> Result<(Summary, Vec<u64>), Sent> {
  let (_root, store, compute, spec) = setup(variant).map_err(|error| error.to_string())?;
  let exec = exec(variant);
  let pool = rayon::ThreadPoolBuilder::new().num_threads(variant.threads).build()?;

  pool.install(|| -> Result<(Summary, Vec<u64>), Sent> {
    let mut stopped = Vec::new();

    for &at in stops {
      match call(&store, &spec, &compute, &exec, Some(at))? {
        Outcome::Stopped { unit, .. } => stopped.push(unit),
        other => return Err(format!("a stop at update {at} ended {other:?}").into()),
      }
    }

    let Outcome::Finished(run) = call(&store, &spec, &compute, &exec, None)? else {
      return Err("the last call did not finish the run".into());
    };

    Ok((
      summary(&store, run.key(), run.artifact()).map_err(|error| error.to_string())?,
      stopped,
    ))
  })
}

/// What `run`'s record and log say.
fn summary(store: &Store, run: Key, record: &the_store::Artifact) -> Result<Summary, Box<dyn Error>> {
  let selection: SelectionRecord = read_json(record, "selection.json")?;
  let bytes = std::fs::read(record.path("selected/model.bpk")?)?;
  let reader = RunReader::open(store, &run, NUMERICS_EPOCH)?;

  let total = selection.evaluations.last().map_or(0, |evaluation| evaluation.unit);
  let mut end = None;
  let mut scalars = BTreeMap::new();
  let mut packed = None;

  for read in reader.lines().iter().filter(|read| !read.lost) {
    match &read.line.event {
      Event::State {
        weights,
        unit,
        part: StatePart::Full,
        ..
      } if *unit == total => end = Some(*weights),
      Event::Scalars { v, .. } => {
        for (name, value) in v {
          if !name.as_str().starts_with("time/") {
            scalars.insert((read.line.u, name.as_str().to_owned()), value.to_bits());
          }
        }
      }
      Event::Frozen {
        packed_before_selection,
        ..
      } => packed = Some(*packed_before_selection),
      _ => {}
    }
  }

  Ok(Summary {
    end: end.ok_or("the run has a full state at its last update")?,
    selected: Key::from(blake3::hash(&bytes)),
    selection: (
      selection
        .evaluations
        .iter()
        .map(|evaluation| (evaluation.unit, evaluation.value.to_bits(), evaluation.scorecard))
        .collect(),
      selection.winner.map(|winner| winner.unit),
    ),
    scalars,
    packed: packed.ok_or("the log has a frozen line")?,
  })
}

/// The largest difference between two runs' scalars of one name and unit.
fn largest_difference(a: &Summary, b: &Summary) -> f64 {
  a.scalars
    .iter()
    .filter_map(|(at, bits)| {
      b.scalars
        .get(at)
        .map(|other| (f64::from_bits(*bits) - f64::from_bits(*other)).abs())
    })
    .fold(0.0, f64::max)
}

/// `count` stopping updates drawn in `[1, total - 2]`, rising and distinct.
fn draws(total: u64, count: u64, salt: u64) -> Vec<u64> {
  let mut stops: Vec<u64> = (0..count)
    .map(|index| 1 + draw(STOPS, salt, index) % total.saturating_sub(2).max(1))
    .collect();
  stops.sort_unstable();
  stops.dedup();

  stops
}

/// Compares `resumed` with `straight`: equal on Flex, reported elsewhere.
fn compare(what: &str, straight: &Summary, resumed: &Summary, exact: bool) {
  let difference = largest_difference(straight, resumed);

  println!(
    "{what}: weights {}, selected {}, selection {}, scalars {} (largest scalar difference {difference:.3e})",
    straight.end == resumed.end,
    straight.selected == resumed.selected,
    straight.selection == resumed.selection,
    straight.scalars == resumed.scalars,
  );

  if exact {
    assert_eq!(straight, resumed, "{what}: a resumed run ends as the uninterrupted one");
  }
}

#[test]
fn a_run_stopped_and_resumed_ends_as_an_uninterrupted_one() -> TestResult {
  let probe = setup(Variant { chunk: 0, threads: 0 }).map_err(|error| error.to_string())?;
  let exact = probe.2.identity().id.backend == Backend::Flex;
  println!("device {}; stops drawn with seed {STOPS:#x}", probe.2.identity().id);
  drop(probe);

  let mut straights = Vec::new();

  for chunk in [0, 4] {
    let (straight, _) = finish(Variant { chunk, threads: 0 }, &[])?;
    let total = straight.selection.0.last().map_or(0, |evaluation| evaluation.0);

    assert!(total > 2, "the run has updates to stop between");
    assert_eq!(
      straight.scalars.keys().filter(|(_, name)| name == "loss/total").count() as u64,
      total
    );

    for threads in [1, 0] {
      let once = draws(total, 1, u64::from(chunk) * 2 + threads as u64);
      let (resumed, stopped) = finish(Variant { chunk, threads }, &once)?;

      assert!(
        stopped.iter().all(|&unit| unit < total),
        "the stop came before the end: {stopped:?}"
      );
      compare(
        &format!("GradCache chunk {chunk}, {threads} threads (0 is all cores), stopped at {stopped:?}"),
        &straight,
        &resumed,
        exact,
      );
    }

    let twice = draws(total, 2, 10 + u64::from(chunk));
    let (resumed, stopped) = finish(Variant { chunk, threads: 0 }, &twice)?;

    assert!(stopped.len() >= 2 || twice.len() < 2, "two stops: {stopped:?}");
    compare(
      &format!("GradCache chunk {chunk}, all cores, stopped twice at {stopped:?}"),
      &straight,
      &resumed,
      exact,
    );

    straights.push(straight);
  }

  // GradCache is a different path to the same gradient: its scalars are near the full batch's, not the same run.
  println!(
    "GradCache chunk 4 against the full batch: largest scalar difference {:.3e}",
    largest_difference(&straights[0], &straights[1])
  );

  Ok(())
}

/// What a host does to resume `run`: reads what its newest state records, trains it to the end, and evaluates it once
/// finished when the record says so. Returns what the state recorded and the outcome.
///
/// # Examples
///
/// `a_resumed_run_is_evaluated_on_its_held_out_subject_only_when_its_start_asked` resumes each run through it.
fn host_resume(store: &Store, run: &Key, compute: &Compute) -> Result<(bool, Outcome), Sent> {
  let Resumable { spec, evaluate } = resumable(store, run)?.ok_or("the stopped run has a state to resume from")?;
  let outcome = call_evaluating(store, &spec, compute, &spec.recipe.exec, None, evaluate)?;

  if evaluate && let Outcome::Finished(done) = &outcome {
    the_train::evaluate(store, done, compute, &Cancel::new())?;
  }

  Ok((evaluate, outcome))
}

/// Whether `store` holds a held-out report of `run`.
///
/// # Examples
///
/// `a_resumed_run_is_evaluated_on_its_held_out_subject_only_when_its_start_asked` asks it after each resume.
fn reported(store: &Store, run: &Key) -> Result<bool, Sent> {
  Ok(store.manifest(&report_recipe(run, NUMERICS_EPOCH)?.key())?.is_some())
}

#[test]
fn a_resumed_run_is_evaluated_on_its_held_out_subject_only_when_its_start_asked() -> TestResult {
  for evaluate in [false, true] {
    let (_root, store, compute, spec) = setup(Variant { chunk: 0, threads: 0 }).map_err(|error| error.to_string())?;
    let exec = exec(Variant { chunk: 0, threads: 0 });
    let run = the_train::contrastive::run_key(&store, &spec, &HashedText, &Cancel::new())?;

    let Outcome::Stopped { .. } = call_evaluating(&store, &spec, &compute, &exec, Some(1), evaluate)? else {
      return Err("the first start was stopped".into());
    };

    let (recorded, finished) = host_resume(&store, &run, &compute)?;
    let Outcome::Finished(_) = finished else {
      return Err(format!("the resume finished: {finished:?}").into());
    };

    assert_eq!(recorded, evaluate, "the state records what the start chose");
    assert_eq!(
      reported(&store, &run)?,
      evaluate,
      "evaluated on resume only when the start asked"
    );
  }

  Ok(())
}

#[test]
fn a_runs_open_line_records_where_its_masks_are_drawn_resolved_for_its_backend() -> TestResult {
  let (_root, store, compute, spec) = setup(Variant { chunk: 0, threads: 0 }).map_err(|error| error.to_string())?;
  let exec = exec(Variant { chunk: 0, threads: 0 });
  let backend = compute.identity().id.backend;
  let run = the_train::contrastive::run_key(&store, &spec, &HashedText, &Cancel::new())?;

  assert_eq!(exec.masks, MaskSource::Auto, "the run is started with `auto`");

  let Outcome::Stopped { .. } = call(&store, &spec, &compute, &exec, Some(1))? else {
    return Err("the run was stopped".into());
  };

  let reader = RunReader::open(&store, &run, NUMERICS_EPOCH)?;
  let masks = reader
    .lines()
    .iter()
    .find_map(|read| match &read.line.event {
      Event::Open(open) => Some(open.numerics["masks"].clone()),
      _ => None,
    })
    .ok_or("the log has an open line")?;

  assert_eq!(masks, MaskSource::Auto.on(backend).name(), "on {backend:?}");

  if backend == Backend::Flex {
    assert_eq!(masks, "host", "a Flex run draws its masks on the host");
  }

  Ok(())
}
