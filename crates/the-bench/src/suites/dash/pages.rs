//! The page rows: a run's page asked of a cold server, the live strip, and a snapshot.

use the::dash::{Selection, snapshot};
use the::runs::testing::{Attempt, Synthetic, run};
use the::store::{Cancel, Store};

use super::client::get;
use super::{
  DASH_RUNS, LINES, LIVE_RUNS, QUICK_LINES, QUICK_LIVE_RUNS, QUICK_RUNS, QUICK_SNAPSHOT_RUNS, SEGMENTS, SNAPSHOT_RUNS,
  host, id_of, options, run_of, start,
};
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::reads::Reads;

/// The requests of a run's page, in the order the page sends them, each answered; returns the lines of the run the
/// events pages carried. `finished` says whether the run has score cards and a report to ask for.
///
/// # Errors
///
/// [`BenchError::Check`] when the server refuses a request or an events page does not read.
pub(crate) fn load_page(address: &str, id: &str, finished: bool) -> Result<u64, BenchError> {
  Ok(page_seqs(address, id, finished)?.len() as u64)
}

/// [`load_page`], returning the `seq` of each line the events pages carried, in the order they came.
///
/// # Errors
///
/// As [`load_page`].
pub(crate) fn page_seqs(address: &str, id: &str, finished: bool) -> Result<Vec<u64>, BenchError> {
  check(
    get(address, &format!("/api/runs/{id}"))?.status == 200,
    "the run's page is served",
  )?;

  let mut seqs = Vec::new();
  let mut after = None;

  // The events come a page at a time; each reply names where the next page starts.
  loop {
    let path = match after {
      Some(seq) => format!("/api/runs/{id}/events?after={seq}"),
      None => format!("/api/runs/{id}/events"),
    };

    let reply = get(address, &path)?;

    check(reply.status == 200, "an events page is served")?;

    let page: serde_json::Value = serde_json::from_slice(&reply.body)?;

    if let Some(rows) = page["lines"].as_array() {
      seqs.extend(rows.iter().filter_map(|row| row["seq"].as_u64()));
    }

    after = page["next"].as_u64();

    if after.is_none() {
      break;
    }
  }

  // A run that is still going has no score cards and no held-out report yet: its page does not ask for them.
  let mut rest = vec![format!("/api/runs/{id}/series?names=loss/total")];

  if finished {
    rest.splice(
      0..0,
      [format!("/api/runs/{id}/cards"), format!("/api/runs/{id}/report")],
    );
  }

  for path in rest {
    check(get(address, &path)?.status == 200, "the rest of the page is served")?;
  }

  Ok(seqs)
}

/// The benchmarks `dash/run-page/cold`, `dash/now/10-runs` and `dash/snapshot/8-runs`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a run cannot be written, a server cannot start or a request is refused.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let lines = suite.sized(LINES, QUICK_LINES);
  let runs = suite.sized(DASH_RUNS, QUICK_RUNS);
  let live = suite.sized(LIVE_RUNS, QUICK_LIVE_RUNS);
  let snapshots = suite.sized(SNAPSHOT_RUNS, QUICK_SNAPSHOT_RUNS);

  suite.bench("dash/run-page/cold", |b| {
    let outer = b.scratch_dir()?;
    let store = Store::open(outer.path().join("store"))?;
    let key = run(&store, &run_of(30, SEGMENTS, lines)).map_err(BenchError::other)?;
    let id = id_of(&key);
    let reads = Reads::under(outer.path())?;

    b.throughput_items(lines);
    b.ops("read events", reads.counter());

    b.try_iter_with_setup(
      || start(&store),
      |dashboard| {
        let address = dashboard.address().to_string();
        let carried = load_page(&address, &id, true)?;

        check(carried >= lines, "the events pages carry every line of the run")?;

        Ok(dashboard)
      },
    )?;

    Reads::room()
  })?;

  suite.bench("dash/now/10-runs", |b| {
    let outer = b.scratch_dir()?;
    let store = Store::open(outer.path().join("store"))?;
    let mut attempts = Vec::new();

    for index in 0..runs {
      let spec = Synthetic {
        seed: 40 + index as u64,
        ..Synthetic::default()
      };

      // The first runs stay live: their lock is held and their journal open.
      if index < live {
        attempts.push(Attempt::start(&store, &spec).map_err(BenchError::other)?);
      } else {
        run(&store, &spec).map_err(BenchError::other)?;
      }
    }

    let dashboard = start(&store)?;
    let address = dashboard.address().to_string();
    let reads = Reads::under(outer.path())?;

    b.throughput_items(runs as u64);
    b.ops("read events", reads.counter());

    let measured = b.try_iter(|| {
      let reply = get(&address, "/api/now")?;

      check(reply.status == 200, "the live strip is served")?;

      Ok(reply)
    });

    drop(attempts);
    dashboard.stop().map_err(BenchError::other)?;
    measured?;

    Reads::room()
  })?;

  suite.bench("dash/snapshot/8-runs", |b| {
    let outer = b.scratch_dir()?;
    let reads = Reads::under(outer.path())?;
    let mut turn = 0;

    b.samples(5);
    b.throughput_items(snapshots as u64);
    b.ops("read events", reads.counter());

    let measured = b.try_iter_with_setup(
      || {
        // A snapshot is keyed by what it holds, so a second one of the same runs is the first one copied: every
        // iteration gets a store of its own.
        turn += 1;

        let store = Store::open(outer.path().join(format!("store-{turn}")))?;
        let mut ids = Vec::new();

        for index in 0..snapshots {
          let key = run(&store, &run_of(60 + index as u64, 2, 20)).map_err(BenchError::other)?;

          ids.push(id_of(&key));
        }

        Ok((store, ids, outer.path().join(format!("snapshot-{turn}.html"))))
      },
      |(store, ids, out)| {
        let made = snapshot(&store, host(), &options(), &Selection::Runs(ids), &out, &Cancel::new())
          .map_err(BenchError::other)?;

        check(made.created && made.bytes > 0, "the snapshot is made, not copied")?;
        check(made.runs.len() == snapshots, "it holds every run")?;

        Ok(made)
      },
    );

    measured?;

    Reads::room()
  })
}
