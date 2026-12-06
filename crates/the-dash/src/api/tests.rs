//! The API's reads counted: a run page opens its run once, concurrent requests of a cold run build its view once, a
//! held view serves the stream's backfill with no file read, and the answers stay those of a fresh read.

use std::net::SocketAddr;
use std::sync::Arc;

use the_runs::testing::{self, Synthetic};
use the_store::{Cancel, Key, Store};

use super::counts;
use crate::http::request::{Request, parse_head};
use crate::http::response::Response;
use crate::http::{DashOptions, Limits, Shared};

mod scan;

/// What a test returns.
type Checked = Result<(), Box<dyn std::error::Error>>;

/// Lines of the run a run page reads: three events pages.
const RUN_PAGE_LINES: u64 = 12_000;

/// What a server over `store` with `limits` shares, with no listener and no scan thread behind it.
fn shared_over(store: &Store, limits: Limits) -> Result<Arc<Shared>, Box<dyn std::error::Error>> {
  let options = DashOptions {
    limits,
    ..DashOptions::default()
  };

  Ok(Arc::new(crate::http::shared(
    store,
    crate::http::HostInfo::default(),
    &options,
    SocketAddr::from(([127, 0, 0, 1], 0)),
  )?))
}

/// `GET /api/{target}` parsed as a page's request would be.
fn request(target: &str) -> Result<Request, Box<dyn std::error::Error>> {
  Ok(parse_head(
    format!("GET /api/{target} HTTP/1.1\r\nHost: test\r\n\r\n").as_bytes(),
  )?)
}

/// The answer the API gives `GET /api/{target}`, asked as the router asks it.
fn ask(shared: &Arc<Shared>, target: &str) -> Result<Response, Box<dyn std::error::Error>> {
  let request = request(target)?;
  let path = request.path()[1..]
    .iter()
    .map(|segment| (*segment).to_owned())
    .collect();

  Ok(the_io::block_on(
    super::get_async(Arc::clone(shared), path, request),
    &Cancel::new(),
  )?)
}

/// The answer [`super::get`] gives `GET /api/{target}` on this thread, building views here.
fn ask_here(shared: &Arc<Shared>, target: &str) -> Result<Response, Box<dyn std::error::Error>> {
  let request = request(target)?;
  let path = request.path();

  Ok(super::get(shared, &path[1..], &request))
}

/// A finished run of about `lines` lines in `store`.
fn long_run(store: &Store, seed: u64, lines: u64) -> Result<Key, Box<dyn std::error::Error>> {
  Ok(testing::run(
    store,
    &Synthetic {
      seed,
      segments: 4,
      units: lines / 4,
      ..Synthetic::default()
    },
  )?)
}

/// The requests a run page makes of `run`, cold: the run, every events page, its cards, its report and its loss.
fn run_page(shared: &Arc<Shared>, run: &Key) -> Result<Vec<Response>, Box<dyn std::error::Error>> {
  let id = run.to_hex();
  let mut answers = vec![ask(shared, &format!("runs/{id}"))?];
  let mut after: Option<u64> = None;

  loop {
    let target = match after {
      Some(after) => format!("runs/{id}/events?after={after}"),
      None => format!("runs/{id}/events"),
    };
    let page = ask(shared, &target)?;
    let next = serde_json::from_slice::<serde_json::Value>(&page.body)?["next"].as_u64();
    answers.push(page);

    match next {
      Some(next) => after = Some(next),
      None => break,
    }
  }

  for target in ["cards", "report", "series?names=loss/total"] {
    answers.push(ask(shared, &format!("runs/{id}/{target}"))?);
  }

  Ok(answers)
}

#[test]
fn a_run_page_opens_its_run_once() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = long_run(&store, 2101, RUN_PAGE_LINES)?;
  let shared = shared_over(&store, Limits::default())?;
  let before = counts::of(store.root());

  let answers = run_page(&shared, &run)?;
  let counted = counts::of(store.root());
  let pages = answers.len() - 4;

  println!(
    "a run page of {} answers ({pages} events pages): {} opens, {} builds",
    answers.len(),
    counted.opens - before.opens,
    counted.builds - before.builds
  );
  assert!(
    answers.iter().all(|answer| answer.status == 200),
    "every answer is a 200"
  );
  assert_eq!(pages, 3, "the run is three events pages");
  assert_eq!(counted.opens - before.opens, 1, "one open for the whole page");
  assert_eq!(counted.builds - before.builds, 1);

  Ok(())
}

/// Requests of one series asked at once of a cold run.
const CONCURRENT_SERIES: usize = 16;

/// Lines a tail adds to a held view.
const TAILED_LINES: u64 = 1_000;

/// Units in each first segment of the tailed run: past one events page with the tailed lines.
const TAILED_RUN_UNITS: u64 = 2_500;

/// Answers as their statuses and bytes.
type Answers = Vec<(u16, Vec<u8>)>;

/// The answers `GET /api/{target}` gets for each target, as bytes with their status.
fn answers(shared: &Arc<Shared>, targets: &[String]) -> Result<Answers, Box<dyn std::error::Error>> {
  targets
    .iter()
    .map(|target| ask(shared, target).map(|answer| (answer.status, answer.body)))
    .collect()
}

/// The targets a run page reads of `run`, every events page by the `next` the held answers name.
fn run_targets(shared: &Arc<Shared>, run: &Key) -> Result<Vec<String>, Box<dyn std::error::Error>> {
  let id = run.to_hex();
  let mut targets = vec![format!("runs/{id}"), format!("runs/{id}/events")];

  loop {
    let last = targets.last().cloned().unwrap_or_default();
    let page: serde_json::Value = serde_json::from_slice(&ask(shared, &last)?.body)?;

    match page["next"].as_u64() {
      Some(next) => targets.push(format!("runs/{id}/events?after={next}")),
      None => break,
    }
  }

  for target in [
    "cards",
    "lineage",
    "series?names=loss/total",
    "series?names=loss/total&x=time",
  ] {
    targets.push(format!("runs/{id}/{target}"));
  }

  Ok(targets)
}

/// A live run of `seed` in a store of its own, `units` units in each of its two first segments.
fn live_run(seed: u64, units: u64) -> Result<(tempfile::TempDir, Store, testing::Attempt), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let attempt = testing::Attempt::start(
    &store,
    &Synthetic {
      seed,
      units,
      ..Synthetic::default()
    },
  )?;

  Ok((root, store, attempt))
}

/// Gives `run`'s kept view every line a fresh reader holds now, as the tailer's follow path gives them.
fn tail_into(shared: &Shared, run: &Key) -> Checked {
  let reader = the_runs::open(&shared.store, &run.to_hex())?;
  let mut columns = crate::locked(&shared.columns);
  let generation = columns
    .growing_one(run)
    .ok_or("the view is kept and growing")?
    .generation;

  for line in reader.lines().iter().filter(|line| !line.lost) {
    columns.extend_kept(run, generation, &line.line);
  }

  Ok(())
}

#[test]
fn sixteen_concurrent_series_requests_build_once() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = long_run(&store, 2111, RUN_PAGE_LINES)?;
  let shared = shared_over(&store, Limits::default())?;
  let before = counts::of(store.root());

  let asked = (0..CONCURRENT_SERIES)
    .map(|_| {
      let request = request(&format!("runs/{}/series?names=loss/total", run.to_hex()))?;
      let path = request.path()[1..]
        .iter()
        .map(|segment| (*segment).to_owned())
        .collect();

      Ok(super::get_async(Arc::clone(&shared), path, request))
    })
    .collect::<Result<Vec<_>, Box<dyn std::error::Error>>>()?;
  let answered = the_io::block_on(futures_util::future::join_all(asked), &Cancel::new())?;
  let counted = counts::of(store.root());

  assert!(answered.iter().all(|answer| answer.status == 200));
  assert!(
    answered.windows(2).all(|pair| pair[0].body == pair[1].body),
    "one answer"
  );
  assert_eq!(
    counted.builds - before.builds,
    1,
    "one build for {CONCURRENT_SERIES} requests"
  );
  assert_eq!(shared.views.in_flight(), 0, "nothing kept in flight");

  Ok(())
}

#[test]
fn a_cancelled_first_caller_leaves_the_view_built_for_the_next() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = long_run(&store, 2121, RUN_PAGE_LINES)?;
  let shared = shared_over(&store, Limits::default())?;
  let before = counts::of(store.root());
  let (first, next) = (Cancel::new(), Cancel::new());

  let waits = {
    let (shared, first, next) = (Arc::clone(&shared), first.clone(), next.clone());

    async move {
      let leader = super::view::view(&shared, run, super::view::Needs::Lines, &first, |view| {
        view.lines().len()
      });
      let follower = super::view::view(&shared, run, super::view::Needs::Lines, &next, |view| {
        view.lines().len()
      });
      let cancel = async {
        tokio::task::yield_now().await;
        first.cancel();
      };

      let (leader, follower, ()) = futures_util::future::join3(leader, follower, cancel).await;

      (
        leader.map_err(|error| error.is_cancelled()),
        follower.map_err(|error| error.to_string()),
      )
    }
  };
  let (leader, follower) = the_io::block_on(waits, &Cancel::new())?;

  assert_eq!(leader, Err(true), "the first caller was cancelled");
  assert!(follower? > 0, "the next caller got the view");
  assert_eq!(counts::of(store.root()).builds - before.builds, 1);
  assert!(crate::locked(&shared.columns).holds(&run), "kept for the next");

  Ok(())
}

#[test]
fn a_failed_build_reaches_every_waiter_with_todays_status() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = long_run(&store, 2131, 400)?;

  // The record's files go: the run resolves, and its reader cannot read what the record holds.
  let record = store.get(&run)?.ok_or("a record")?;
  for entry in std::fs::read_dir(&record.dir)? {
    let path = entry?.path();

    if path.is_file() {
      std::fs::remove_file(&path)?;
    }
  }

  let today = super::open_run(&store, &run.to_hex(), the_runs::ReadOptions::default())
    .map_or_else(|error| super::refusal(&error).status, |_| 200);
  let shared = shared_over(&store, Limits::default())?;

  let asked = ["", "/events", "/cards", "/lineage"]
    .iter()
    .map(|tail| {
      let request = request(&format!("runs/{}{tail}", run.to_hex()))?;
      let path = request.path()[1..]
        .iter()
        .map(|segment| (*segment).to_owned())
        .collect();

      Ok(super::get_async(Arc::clone(&shared), path, request))
    })
    .collect::<Result<Vec<_>, Box<dyn std::error::Error>>>()?;
  let answered = the_io::block_on(futures_util::future::join_all(asked), &Cancel::new())?;

  assert_ne!(today, 200, "the run does not read");
  assert!(
    answered.iter().all(|answer| answer.status == today),
    "every waiter: {:?}, today {today}",
    answered.iter().map(|answer| answer.status).collect::<Vec<_>>()
  );

  Ok(())
}

#[test]
fn a_backfill_from_a_held_view_opens_no_run() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = long_run(&store, 2141, 400)?;
  let shared = shared_over(&store, Limits::default())?;

  let backfill = |after: u64| {
    let shared = Arc::clone(&shared);

    the_io::block_on(
      async move { super::lines_after(&shared, run, after, u64::MAX, &Cancel::new()).await },
      &Cancel::new(),
    )
  };

  let first = backfill(0)??;
  let opened = counts::of(store.root());
  let again = backfill(0)??;
  let slice = backfill(first.len() as u64 / 2)??;

  assert!(!first.is_empty());
  assert_eq!(
    first
      .iter()
      .map(|(seq, _, text)| (*seq, text.get()))
      .collect::<Vec<_>>(),
    again
      .iter()
      .map(|(seq, _, text)| (*seq, text.get()))
      .collect::<Vec<_>>()
  );
  assert!(slice.len() < first.len(), "a slice");
  assert_eq!(counts::of(store.root()).opens, opened.opens, "a held view opens no run");

  // The lines a fresh reader holds, as the stream sent them before views.
  let fresh: Vec<u64> = the_runs::open(&store, &run.to_hex())?
    .lines()
    .iter()
    .filter(|line| !line.lost && line.line.seq > 0)
    .map(|line| line.line.seq)
    .collect();
  assert_eq!(first.iter().map(|(seq, _, _)| *seq).collect::<Vec<_>>(), fresh);

  Ok(())
}

#[test]
#[cfg(debug_assertions)]
fn a_view_build_never_runs_on_a_runtime_worker() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = long_run(&store, 2151, 40)?;

  let built = the_io::block_on(
    async move {
      std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        super::view::build(&store, &run).is_ok()
      }))
      .is_err()
    },
    &Cancel::new(),
  )?;

  assert!(built, "a build on a runtime thread panics in a debug build");

  Ok(())
}

#[test]
fn a_view_build_runs_on_the_global_pool_not_the_call_lane() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = long_run(&store, 2161, 40)?;
  let shared = shared_over(&store, Limits::default())?;

  let answer = ask(&shared, &format!("runs/{}/series?names=loss/total", run.to_hex()))?;
  let counted = counts::of(store.root());

  assert_eq!(answer.status, 200);
  assert_eq!(counted.builds, 1);
  assert_eq!(counted.builds_on_call_lane, 0, "no build on the call lane");
  assert_eq!(counted.builds_on_pool, 1, "built on the global pool");

  Ok(())
}

#[test]
fn a_tailed_view_answers_like_a_fresh_one() -> Checked {
  let (_root, store, mut attempt) = live_run(2171, TAILED_RUN_UNITS)?;
  let run = attempt.run();
  let held = shared_over(&store, Limits::default())?;

  // The view is built, then the run writes on and a tail gives the view every line.
  let _ = run_targets(&held, &run)?;
  attempt.work(TAILED_LINES)?;
  tail_into(&held, &run)?;

  let targets = run_targets(&held, &run)?;
  let opened = counts::of(store.root()).opens;
  let from_view = answers(&held, &targets)?;
  assert_eq!(counts::of(store.root()).opens, opened, "served from the held view");

  let fresh = answers(&shared_over(&store, Limits::default())?, &targets)?;

  assert!(
    targets.iter().any(|target| target.contains("after=")),
    "more than one events page"
  );
  for ((target, held), fresh) in targets.iter().zip(&from_view).zip(&fresh) {
    assert_eq!(held.0, 200, "{target}");
    assert_eq!(
      String::from_utf8_lossy(&held.1),
      String::from_utf8_lossy(&fresh.1),
      "{target}: the tailed view answers as a fresh one"
    );
  }

  Ok(())
}

#[test]
fn a_seal_keeps_the_series_and_drops_lines_and_the_chain() -> Checked {
  let (_root, store, mut attempt) = live_run(2181, 10)?;
  let run = attempt.run();
  let held = shared_over(&store, Limits::default())?;

  let _ = run_targets(&held, &run)?;
  attempt.work(20)?;
  attempt.seal(the_runs::event::Why::Cadence)?;
  attempt.work(5)?;
  tail_into(&held, &run)?;

  {
    let mut columns = crate::locked(&held.columns);
    let view = columns.read(&run).ok_or("kept")?;

    assert!(!view.has_lines(), "the seal let the lines go");
    assert!(view.chain().is_none(), "and the chain");
    assert!(!view.series("loss/total").is_empty(), "the series stay");
  }

  let series = format!("runs/{}/series?names=loss/total", run.to_hex());
  let opened = counts::of(store.root()).opens;
  let kept_series = answers(&held, std::slice::from_ref(&series))?;
  assert_eq!(counts::of(store.root()).opens, opened, "the series are served as kept");

  let targets = run_targets(&held, &run)?;
  let from_view = answers(&held, &targets)?;
  assert!(
    crate::locked(&held.columns)
      .read(&run)
      .is_some_and(super::RunColumns::has_lines),
    "rebuilt"
  );

  let fresh_shared = shared_over(&store, Limits::default())?;
  let fresh = answers(&fresh_shared, &targets)?;
  let fresh_series = answers(&fresh_shared, std::slice::from_ref(&series))?;

  assert_eq!(kept_series, fresh_series, "the kept series answer as a fresh read");
  for ((target, held), fresh) in targets.iter().zip(&from_view).zip(&fresh) {
    assert_eq!(
      String::from_utf8_lossy(&held.1),
      String::from_utf8_lossy(&fresh.1),
      "{target}: rebuilt, as a fresh read"
    );
  }

  Ok(())
}

#[test]
fn a_later_attempts_resume_drops_the_view() -> Checked {
  let (_root, store, mut attempt) = live_run(2191, 10)?;
  let run = attempt.run();
  let spec = attempt.spec().clone();
  let held = shared_over(&store, Limits::default())?;

  let _ = run_targets(&held, &run)?;
  attempt.work(5)?;
  drop(attempt);
  let _ = testing::release(&run);
  let mut again = testing::Attempt::resume(&store, &spec)?;
  again.work(3)?;

  let reader = the_runs::open(&store, &run.to_hex())?;
  let mut columns = crate::locked(&held.columns);
  let generation = columns.growing_one(&run).ok_or("kept")?.generation;

  for line in reader.lines().iter().filter(|line| !line.lost) {
    columns.extend_kept(&run, generation, &line.line);
  }

  assert!(!columns.holds(&run), "the later attempt's resume let the whole view go");

  Ok(())
}

#[test]
fn the_view_store_keeps_both_bounds_with_lines_counted() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let built: Vec<(Key, super::RunColumns)> = (0..4)
    .map(|at| {
      let run = long_run(&store, 2201 + at, 200)?;
      let reader = the_runs::open(&store, &run.to_hex())?;

      Ok((run, super::RunColumns::from_reader(&reader)?))
    })
    .collect::<Result<_, Box<dyn std::error::Error>>>()?;

  let (lines, series) = (
    built[0].1.bytes(),
    super::RunColumns::from_lines(
      built[0]
        .1
        .lines()
        .iter()
        .map(|line| line.line.clone())
        .collect::<Vec<_>>()
        .as_slice(),
    )
    .bytes(),
  );
  let texts: usize = built[0].1.lines().iter().map(|line| 2 * line.text.get().len()).sum();
  assert!(
    lines >= series + texts,
    "each line counts twice its text beside the series"
  );

  let bound = lines + lines / 2;
  let mut columns = super::Columns::new(64, bound);

  for (run, view) in built {
    let _ = columns.insert(run, view);
    assert!(columns.bytes() <= bound, "{} bytes past {bound}", columns.bytes());
    assert!(columns.len() <= 1, "one view and a half fits one");
  }

  Ok(())
}

#[test]
fn now_carries_each_live_runs_trail_as_the_events_reply_would() -> Checked {
  let (_root, store, mut attempt) = live_run(2301, 10)?;
  let run = attempt.run();
  attempt.work(6)?;
  let shared = shared_over(&store, Limits::default())?;

  let now: serde_json::Value = serde_json::from_slice(&ask(&shared, "now")?.body)?;
  let events: serde_json::Value = serde_json::from_slice(
    &ask(
      &shared,
      &format!("runs/{}/events?kinds=score,selection,state", run.to_hex()),
    )?
    .body,
  )?;
  let trails = now["trails"].as_array().ok_or("trails")?;
  let live: Vec<&serde_json::Value> = now["live"]
    .as_array()
    .ok_or("live")?
    .iter()
    .map(|row| &row["key"])
    .collect();

  assert_eq!(
    trails.iter().map(|trail| &trail["run"]).collect::<Vec<_>>(),
    live,
    "one per live row, in its order"
  );
  assert_eq!(trails[0]["lines"], events["lines"], "as the events reply sends them");
  assert_ne!(events["lines"].as_array().ok_or("lines")?.len(), 0);

  let here: serde_json::Value = serde_json::from_slice(&ask_here(&shared, "now")?.body)?;
  assert_eq!(here, now, "the same answer asked on this thread");

  Ok(())
}

#[test]
fn now_equals_todays_reply_but_trails() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let stale = Synthetic {
    seed: 2311,
    ending: testing::Ending::Stale,
    retuned: true,
    stepped_back: true,
    ..Synthetic::default()
  };
  let _ = testing::run(&store, &stale)?;
  let _ = testing::run(
    &store,
    &Synthetic {
      seed: 2312,
      ending: testing::Ending::Failed,
      ..Synthetic::default()
    },
  )?;
  let _ = long_run(&store, 2313, 40)?;
  let shared = shared_over(&store, Limits::default())?;

  let now: serde_json::Value = serde_json::from_slice(&ask(&shared, "now")?.body)?;

  // Today's attention: what the summaries say, then each open, failed or stale run's own events, read fresh.
  let mut summaries = super::list_runs(&store)?;
  super::settle(&shared, &mut summaries);
  let mut today = serde_json::to_value(super::now::attention_of(&store, &summaries))?;
  let from_events: Vec<serde_json::Value> = summaries
    .iter()
    .filter(|summary| {
      super::now::is_live(summary.state)
        || matches!(
          summary.state,
          the_runs::list::State::Failed | the_runs::list::State::Stale
        )
    })
    .map(|summary| super::now::attention_in_events(&store, summary).map(serde_json::to_value))
    .collect::<Result<Result<_, _>, _>>()??;
  if let Some(items) = today.as_array_mut() {
    for found in from_events {
      items.extend(found.as_array().cloned().unwrap_or_default());
    }
  }

  assert_eq!(now["attention"], today, "item for item, in order");
  assert!(
    now["attention"]
      .as_array()
      .is_some_and(|items| items.iter().any(|item| item["code"] == "since_state"))
  );

  Ok(())
}

#[test]
fn each_plan_is_read_once_across_now_library_and_the_scan() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let specs: Vec<Synthetic> = (0..3)
    .map(|at| Synthetic {
      seed: 2401 + at,
      held_out: format!("S0{}", at + 1),
      ..Synthetic::default()
    })
    .collect();
  let _ = testing::plan(&store, &specs)?;
  let shared = shared_over(&store, Limits::default())?;
  let before = counts::of(store.root());

  for target in ["now", "library", "now", "library"] {
    assert_eq!(ask(&shared, target)?.status, 200, "{target}");
  }

  // The scan reads the plans through the same memo.
  let mut plans = crate::locked(&shared.plans);
  let pinned = plans.pinned(&store)?.len();
  drop(plans);

  assert_eq!(pinned, 1);
  assert_eq!(
    counts::of(store.root()).plans - before.plans,
    1,
    "one read of the one plan"
  );

  Ok(())
}

#[test]
fn matrix_reads_each_report_once() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let specs: Vec<Synthetic> = (0..4)
    .map(|at| Synthetic {
      seed: 2501 + at,
      held_out: format!("S0{}", at + 1),
      report: at != 3,
      ..Synthetic::default()
    })
    .collect();
  let plan = testing::plan(&store, &specs)?;
  let shared = shared_over(&store, Limits::default())?;

  for role in ["held_out", "validation"] {
    let before = counts::of(store.root()).reports;
    let answer = ask(&shared, &format!("matrix?plan={plan}&role={role}"))?;
    let reply: serde_json::Value = serde_json::from_slice(&answer.body)?;
    let with_report = reply["cells"]
      .as_array()
      .ok_or("cells")?
      .iter()
      .filter(|cell| !cell["report"].is_null())
      .count();

    assert_eq!(answer.status, 200, "{role}");
    assert_eq!(with_report, 3);
    assert_eq!(
      counts::of(store.root()).reports - before,
      with_report,
      "{role}: each report read once"
    );
    assert!(
      reply["summary"].is_object(),
      "{role}: the summary row from the same reads"
    );

    let here = ask_here(&shared, &format!("matrix?plan={plan}&role={role}"))?;
    assert_eq!(here.body, answer.body, "{role}: the same bytes asked on this thread");
  }

  Ok(())
}

#[test]
fn a_reply_after_a_write_sees_the_write() -> Checked {
  let (_root, store, mut attempt) = live_run(2601, 10)?;
  let shared = shared_over(&store, Limits::default())?;
  let _ = ask(&shared, "now")?;

  // A seal writes a state line, which the trail holds; once the tail has given the view what was written, the reply
  // equals a fresh server's.
  attempt.work(3)?;
  attempt.seal(the_runs::event::Why::Cadence)?;
  tail_into(&shared, &attempt.run())?;
  let now = ask(&shared, "now")?;
  let fresh = ask(&shared_over(&store, Limits::default())?, "now")?;

  assert_eq!(String::from_utf8_lossy(&now.body), String::from_utf8_lossy(&fresh.body));

  Ok(())
}

#[test]
fn the_now_page_asks_no_run_events() -> Checked {
  let (_, bytes) = crate::assets::FILES
    .iter()
    .find(|(path, _)| *path == "views/now.js")
    .ok_or("the Now page's module")?;
  let text = std::str::from_utf8(bytes)?;
  let asking: Vec<&str> = text.lines().filter(|line| line.contains("events?kinds=")).collect();

  assert!(
    text.contains("context.now?.trails"),
    "the first trails come with `/api/now`"
  );
  assert_eq!(asking.len(), 1, "one request of a run's lines: {asking:?}");
  assert!(
    asking[0].contains("first ? { lines: first } :"),
    "asked only where no trail came: a re-read after a resume, or a run that went live since"
  );

  Ok(())
}
