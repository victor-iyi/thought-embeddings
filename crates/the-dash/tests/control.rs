//! A `POST` needs control, a matching `Origin` and the start-up token, and a run paused through the API writes a state.
//! A job runs its command on the dashboard's store, waits for a slot past the limit, and pauses, resumes and cancels
//! through its run's own control when it trains a known run, else through its process group's signals.
//! A request waiting for its acknowledgement holds no thread, ends at once when the server stops, and two clients of
//! one trainer, of this server or of another process, are each answered for the request they sent.

mod support;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use support::{Checked, Trainer, exchange, get, in_child, job_until, options, post, post_own, segment, serve};
use the_dash::http::{CONTROL_HEADER, CONTROL_TOKEN_PLACEHOLDER, DashOptions, Limits};
use the_runs::control::{Request, Sent};
use the_runs::list::State;
use the_runs::testing::Synthetic;
use the_store::Store;

/// The body of a pause.
const PAUSE: &str = r#"{"request":"pause"}"#;

/// The variable that tells a child process of this binary which test it runs.
const CHILD: &str = "THE_DASH_CONTROL_CHILD";

/// The body of a stop.
const STOP: &str = r#"{"request":"stop"}"#;

/// `body` for `path`'s run posted on a thread of its own: the reply's status, its text, and when it came.
fn post_on_thread(
  address: &str,
  path: &str,
  body: &'static str,
  token: &str,
) -> std::thread::JoinHandle<Result<(u16, String, Instant), String>> {
  let (address, path, token) = (address.to_owned(), path.to_owned(), token.to_owned());

  std::thread::spawn(move || {
    let origin = format!("http://{address}");
    let reply = post(&address, &path, body, Some(&origin), Some(&token)).map_err(|error| error.to_string())?;

    Ok((reply.status, reply.text(), Instant::now()))
  })
}

#[test]
fn a_post_without_control_is_403() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let options = DashOptions {
    control: false,
    ..options()
  };
  let (dashboard, address) = serve(&store, &options)?;
  let origin = format!("http://{address}");

  let reply = post(
    &address,
    "/api/runs/x/control",
    PAUSE,
    Some(&origin),
    Some(dashboard.control_token()),
  )?;

  assert_eq!(reply.status, 403);
  assert!(reply.text().contains("control is off"), "{}", reply.text());

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_post_with_a_missing_or_foreign_origin_is_403() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (dashboard, address) = serve(&store, &options())?;
  let token = dashboard.control_token().to_owned();
  let port = dashboard.address().port();

  for origin in [
    None,
    Some("http://evil.example".to_owned()),
    Some(format!("http://evil.example:{port}")),
    Some(format!("https://{address}")),
    Some("null".to_owned()),
  ] {
    let reply = post(&address, "/api/runs/x/control", PAUSE, origin.as_deref(), Some(&token))?;
    assert_eq!(reply.status, 403, "Origin {origin:?}");
  }

  // The server's own origin passes the checks; the run then does not exist.
  let own = post(
    &address,
    "/api/runs/x/control",
    PAUSE,
    Some(&format!("http://{address}")),
    Some(&token),
  )?;
  assert_eq!(own.status, 404, "{}", own.text());

  let named = post(
    &address,
    "/api/runs/x/control",
    PAUSE,
    Some(&format!("http://localhost:{port}")),
    Some(&token),
  )?;
  assert_eq!(
    named.status, 404,
    "localhost with the port is the server's own origin too"
  );

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_post_without_the_start_up_control_token_is_403() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (dashboard, address) = serve(&store, &options())?;
  let origin = format!("http://{address}");
  let token = dashboard.control_token().to_owned();

  assert_eq!(token.len(), 32, "128 bits as hex");

  for given in [None, Some(""), Some("0".repeat(32)).as_deref(), Some(&token[..31])] {
    let reply = post(&address, "/api/runs/x/control", PAUSE, Some(&origin), given)?;
    assert_eq!(reply.status, 403, "token {given:?}");
  }

  let other = support::serve(&store, &options())?;
  assert_ne!(other.0.control_token(), token, "each start makes its own");
  other.0.stop()?;

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_request_whose_host_is_not_the_bound_address_is_403_even_with_every_post_check_passed() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (dashboard, address) = serve(&store, &options())?;
  let token = dashboard.control_token().to_owned();

  let raw = format!(
    "POST /api/runs/x/control HTTP/1.1\r\nHost: rebound.example\r\nOrigin: http://rebound.example\r\n\
     {CONTROL_HEADER}: {token}\r\nContent-Length: {}\r\n\r\n{PAUSE}",
    PAUSE.len()
  );
  assert_eq!(exchange(&address, raw.as_bytes())?.status, 403);

  dashboard.stop()?;

  Ok(())
}

#[test]
fn the_page_is_served_with_the_token_in_place_of_its_placeholder_and_no_cross_origin_permission() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (dashboard, address) = serve(&store, &options())?;

  let page = get(&address, "/")?;

  assert_eq!(page.status, 200);
  assert!(
    !page.text().contains(CONTROL_TOKEN_PLACEHOLDER),
    "no placeholder is left"
  );
  assert!(
    page
      .headers
      .iter()
      .all(|(name, _)| !name.starts_with("access-control-allow"))
  );
  assert_eq!(
    page.header("x-frame-options"),
    Some("DENY"),
    "no other site frames the buttons"
  );

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_run_paused_through_the_api_writes_a_state() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let spec = Synthetic {
    seed: 501,
    ..Synthetic::default()
  };

  let mut trainer = Trainer::start(&store, &spec)?;
  trainer.work(3)?;
  let run = trainer.run();

  // The trainer works and answers requests on its own thread, as a real one polls between updates.
  let stop = Arc::new(AtomicBool::new(false));
  let working = {
    let stop = Arc::clone(&stop);

    std::thread::spawn(move || -> Result<Vec<String>, String> {
      let mut answered = Vec::new();

      while !stop.load(Ordering::SeqCst) {
        if let Some(request) = trainer.answer().map_err(|error| error.to_string())? {
          answered.push(format!("{request:?}"));
        }

        std::thread::sleep(Duration::from_millis(20));
      }

      Ok(answered)
    })
  };

  let (dashboard, address) = serve(&store, &options())?;
  let origin = format!("http://{address}");
  let path = format!("/api/runs/{}/control", segment(&spec.name()));

  let started = Instant::now();
  let reply = post(&address, &path, PAUSE, Some(&origin), Some(dashboard.control_token()))?;
  let answer = reply.json()?;

  assert_eq!(reply.status, 200, "{answer}");
  assert_eq!(answer["did"], "acknowledged");
  assert_eq!(answer["state"], "paused");
  assert!(
    started.elapsed() < Duration::from_secs(20),
    "acknowledged while the request waited"
  );

  let shown = get(&address, &format!("/api/runs/{run}"))?.json()?;
  let states = shown["states"].as_array().ok_or("states")?;

  assert!(
    states
      .iter()
      .any(|state| state["why"] == "pause" && state["part"] == "full"),
    "a full state written for the pause: {states:?}"
  );
  assert_eq!(shown["run"]["state"], "paused");

  let listed = the_runs::list(&store)?;
  let summary = listed.iter().find(|summary| summary.key == run).ok_or("listed")?;
  assert_eq!(summary.state, State::Paused);

  let resumed = post(
    &address,
    &path,
    r#"{"request":"resume"}"#,
    Some(&origin),
    Some(dashboard.control_token()),
  )?;
  assert_eq!(resumed.json()?["state"], "running", "{}", resumed.text());

  stop.store(true, Ordering::SeqCst);
  let answered = working.join().map_err(|_| "the trainer panicked")??;
  assert_eq!(answered, ["Pause", "Resume"]);

  let bad = post(
    &address,
    &path,
    r#"{"request":"delete"}"#,
    Some(&origin),
    Some(dashboard.control_token()),
  )?;
  assert_eq!(bad.status, 400, "no other request exists");

  dashboard.stop()?;

  Ok(())
}

#[test]
fn two_posts_to_one_trainer_are_each_answered_for_the_request_they_sent() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let spec = Synthetic {
    seed: 523,
    ..Synthetic::default()
  };

  let mut trainer = Trainer::start(&store, &spec)?;

  // A slow trainer: both requests reach the dashboard before it first looks at its request file.
  let stop = Arc::new(AtomicBool::new(false));
  let working = {
    let stop = Arc::clone(&stop);

    std::thread::spawn(move || -> Result<Vec<String>, String> {
      let mut answered = Vec::new();

      while !stop.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(400));

        if let Some(request) = trainer.answer().map_err(|error| error.to_string())? {
          answered.push(format!("{request:?}"));
        }
      }

      Ok(answered)
    })
  };

  let (dashboard, address) = serve(&store, &options())?;
  let path = format!("/api/runs/{}/control", segment(&spec.name()));

  let pausing = post_on_thread(&address, &path, PAUSE, dashboard.control_token());
  std::thread::sleep(Duration::from_millis(100));
  let stopping = post_on_thread(&address, &path, STOP, dashboard.control_token());

  let (paused, paused_text, _) = pausing.join().map_err(|_| "the first client panicked")??;
  let (stopped, stopped_text, _) = stopping.join().map_err(|_| "the second client panicked")??;

  stop.store(true, Ordering::SeqCst);
  let answered = working.join().map_err(|_| "the trainer panicked")??;

  let paused: (u16, serde_json::Value) = (paused, serde_json::from_str(&paused_text)?);
  let stopped: (u16, serde_json::Value) = (stopped, serde_json::from_str(&stopped_text)?);

  assert_eq!(answered, ["Pause", "Stop"], "the trainer ran both requests, in order");
  assert_eq!(paused.0, 200, "{paused_text}");
  assert_eq!(stopped.0, 200, "{stopped_text}");
  assert_eq!(
    paused.1["state"], "paused",
    "the pause is answered with the pause's state"
  );
  assert_eq!(
    stopped.1["state"], "stopped",
    "the stop is answered with the stop's state"
  );

  let (paused_id, stopped_id) = (
    paused.1["id"].as_u64().ok_or("the pause's id")?,
    stopped.1["id"].as_u64().ok_or("the stop's id")?,
  );
  assert_eq!(
    stopped_id,
    paused_id + 1,
    "two requests, two ids, the stop's after the pause's"
  );

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_client_of_another_process_cannot_replace_a_posted_request_before_it_is_answered() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let spec = Synthetic {
    seed: 524,
    ..Synthetic::default()
  };

  let mut trainer = Trainer::start(&store, &spec)?;
  let run = trainer.run();

  // A slow trainer: both requests are made before it first looks at its request file.
  let stop = Arc::new(AtomicBool::new(false));
  let working = {
    let stop = Arc::clone(&stop);

    std::thread::spawn(move || -> Result<Vec<String>, String> {
      let mut answered = Vec::new();

      while !stop.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(400));

        if let Some(request) = trainer.answer().map_err(|error| error.to_string())? {
          answered.push(format!("{request:?}"));
        }
      }

      Ok(answered)
    })
  };

  let (dashboard, address) = serve(&store, &options())?;
  let path = format!("/api/runs/{}/control", segment(&spec.name()));

  let pausing = post_on_thread(&address, &path, PAUSE, dashboard.control_token());

  // A request on file is written under its client's turn, held until the trainer answers it: once the pause is
  // there, the dashboard holds the turn and the stop below must wait for it.
  let requests = the_runs::live::folder(&store, &run)?.join("control.json");
  let deadline = Instant::now() + Duration::from_secs(20);

  loop {
    let pause_on_file = std::fs::read(&requests)
      .ok()
      .and_then(|bytes| serde_json::from_slice::<Sent>(&bytes).ok())
      .is_some_and(|sent| sent.request == Request::Pause);

    if pause_on_file {
      break;
    }

    if Instant::now() > deadline {
      return Err("the dashboard's pause never reached the request file".into());
    }

    std::thread::sleep(Duration::from_millis(5));
  }

  // Not this server's client: the library call the command line makes, which takes the trainer's turn file itself.
  let stopped = the_runs::control::request(&store, &run, Request::Stop, Duration::from_secs(20));

  let (paused, paused_text, _) = pausing.join().map_err(|_| "the dashboard's client panicked")??;

  stop.store(true, Ordering::SeqCst);
  let answered = working.join().map_err(|_| "the trainer panicked")??;

  let paused: (u16, serde_json::Value) = (paused, serde_json::from_str(&paused_text)?);
  let stopped = stopped?;

  assert_eq!(answered, ["Pause", "Stop"], "the trainer ran both requests, in order");
  assert_eq!(paused.0, 200, "{paused_text}");
  assert_eq!(
    paused.1["state"], "paused",
    "the pause is answered with the pause's state"
  );
  assert_eq!(
    stopped.state,
    State::Stopped,
    "the stop is answered with the stop's state"
  );
  assert_eq!(
    stopped.id,
    paused.1["id"].as_u64().ok_or("the pause's id")? + 1,
    "two requests, two ids, the stop's after the pause's"
  );

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_control_post_holds_no_thread_while_it_waits() -> Checked {
  in_child(
    CHILD,
    "a_control_post_holds_no_thread_while_it_waits",
    &[("THE_IO_CALLS", "1")],
    || {
      /// How long the request waits for an acknowledgement that never comes.
      const WAIT: Duration = Duration::from_secs(4);

      let root = tempfile::tempdir()?;
      let store = Store::open(root.path())?;
      let spec = Synthetic {
        seed: 521,
        ..Synthetic::default()
      };

      // A live trainer that never answers.
      let trainer = Trainer::start(&store, &spec)?;
      let options = DashOptions {
        limits: Limits {
          control_wait: WAIT,
          ..options().limits
        },
        ..options()
      };
      let (dashboard, address) = serve(&store, &options)?;
      let path = format!("/api/runs/{}/control", segment(&spec.name()));

      let started = Instant::now();
      let waiting = post_on_thread(&address, &path, PAUSE, dashboard.control_token());
      std::thread::sleep(Duration::from_millis(300));

      // The call lane's one thread is free between the wait's reads of the trainer's status.
      let runs = get(&address, "/api/runs")?;
      let runs_done = Instant::now();

      let (status, text, posted) = waiting.join().map_err(|_| "the client panicked")??;

      assert_eq!(runs.status, 200);
      assert!(runs_done < posted, "the run list came while the request waited");
      assert_eq!(status, 504, "{text}");
      assert!(text.contains("did not acknowledge"), "{text}");
      assert!(started.elapsed() >= WAIT, "it waited its whole wait");

      drop(trainer);
      dashboard.stop()?;

      Ok(())
    },
  )
}

#[test]
fn a_waiting_control_post_ends_at_once_when_the_server_stops() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let spec = Synthetic {
    seed: 522,
    ..Synthetic::default()
  };

  let trainer = Trainer::start(&store, &spec)?;
  let (dashboard, address) = serve(&store, &options())?;
  let path = format!("/api/runs/{}/control", segment(&spec.name()));

  let waiting = post_on_thread(&address, &path, PAUSE, dashboard.control_token());
  std::thread::sleep(Duration::from_millis(300));

  let stopping = Instant::now();
  dashboard.stop()?;
  let stopped = stopping.elapsed();

  let (status, text, _) = waiting.join().map_err(|_| "the client panicked")??;

  assert_eq!(status, 503, "{text}");
  assert!(text.contains("stopping"), "{text}");
  assert!(
    stopped < options().limits.control_wait / 4,
    "the stop did not wait out the control wait: {stopped:?}"
  );

  drop(trainer);

  Ok(())
}

/// Serves `store` with the stand-in binary in `bin` running every job, and `jobs` that train nothing at once.
fn serve_jobs(
  store: &Store,
  bin: &std::path::Path,
  jobs: usize,
) -> Result<(the_dash::Dashboard, String), support::Failure> {
  serve_with(
    store,
    bin,
    Limits {
      jobs,
      ..options().limits
    },
  )
}

/// Serves `store` with the stand-in binary in `bin` running every job, under `limits`.
fn serve_with(
  store: &Store,
  bin: &std::path::Path,
  limits: Limits,
) -> Result<(the_dash::Dashboard, String), support::Failure> {
  let options = DashOptions {
    exe: Some(support::fake_the(bin)?),
    limits,
    ..options()
  };

  serve(store, &options)
}

/// `text` with every byte but a letter or a digit percent-encoded, for a query.
fn encode(text: &str) -> String {
  text
    .bytes()
    .map(|byte| {
      if byte.is_ascii_alphanumeric() {
        char::from(byte).to_string()
      } else {
        format!("%{byte:02X}")
      }
    })
    .collect()
}

/// Whether process `pid` is still there, by `kill -0`.
fn alive(pid: u64) -> bool {
  std::process::Command::new("kill")
    .args(["-0", &pid.to_string()])
    .stderr(std::process::Stdio::null())
    .status()
    .is_ok_and(|status| status.success())
}

/// The id of the job a `POST /api/jobs` of `action` made, its status checked.
fn submitted(dashboard: &the_dash::Dashboard, action: &str) -> Result<String, support::Failure> {
  let reply = post_own(dashboard, "/api/jobs", &format!(r#"{{"action": {action}}}"#))?;
  let job = reply.json()?;

  assert_eq!(reply.status, 202, "{job}");

  Ok(job["job"]["id"].as_str().ok_or("an id")?.to_owned())
}

#[test]
fn a_job_runs_its_command_on_the_store_and_its_output_is_read_back() -> Checked {
  let (root, bin) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(root.path())?;
  let (dashboard, address) = serve_jobs(&store, bin.path(), 2)?;

  let id = submitted(&dashboard, r#"{"kind": "store_status"}"#)?;
  let job = job_until(&address, &id, |job| job["state"] == "succeeded")?;

  assert_eq!(job["kind"], "store_status");
  assert_eq!(job["group"], "sync");
  assert_eq!(
    job["argv"],
    serde_json::json!(["the", "--store", store.root().display().to_string(), "store", "status"]),
    "the command as it runs, on the dashboard's store"
  );
  assert_eq!(job["exit_code"], 0);
  assert!(job["pid"].is_null() && job["ended_unix_ms"].is_u64());

  let log = get(&address, &format!("/api/jobs/{id}/log?from=0"))?.json()?;
  let text = log["text"].as_str().ok_or("text")?;

  assert!(
    text.contains(&format!("argv: --store {} store status", store.root().display())),
    "the job works on the dashboard's store: {text}"
  );
  assert!(text.contains("status: done"), "{text}");
  assert_eq!(log["to"], job["log_bytes"]);

  let listed = get(&address, "/api/jobs")?.json()?;
  assert_eq!(
    listed["limit"], 3,
    "two that train nothing, and one trainer for the one device"
  );
  assert_eq!(listed["jobs"][0]["id"], id.as_str());

  assert_eq!(get(&address, "/api/jobs/j999")?.status, 404);

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_failing_job_ends_failed_with_its_status_and_its_errors_in_the_log() -> Checked {
  let (root, bin) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(root.path())?;
  let (dashboard, address) = serve_jobs(&store, bin.path(), 2)?;

  let id = submitted(&dashboard, r#"{"kind": "runs_verify", "plan": "plan.demo.demo.loso"}"#)?;
  let job = job_until(&address, &id, |job| job["state"] == "failed")?;

  assert_eq!(job["exit_code"], 3);
  assert_eq!(job["group"], "validate");

  let log = get(&address, &format!("/api/jobs/{id}/log"))?.json()?;
  assert!(
    log["text"].as_str().is_some_and(|text| text.contains("oops")),
    "stderr is kept: {log}"
  );

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_bad_action_is_400_and_without_control_no_job_starts() -> Checked {
  let (root, bin) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(root.path())?;
  let (dashboard, _) = serve_jobs(&store, bin.path(), 2)?;

  for body in [
    "not json",
    r#"{"action": {"kind": "rm_rf"}}"#,
    r#"{"action": {"kind": "ingest_build", "dataset": "--source=/"}}"#,
    r#"{"action": {"kind": "train_resume", "run": "nothing"}}"#,
    r#"{"action": {"kind": "store_status", "bogus": 1}}"#,
    r#"{"action": {"kind": "store_status"}, "extra": true}"#,
  ] {
    let reply = post_own(&dashboard, "/api/jobs", body)?;
    assert_eq!(reply.status, 400, "{body}: {}", reply.text());
  }

  dashboard.stop()?;

  let off = DashOptions {
    control: false,
    exe: Some(support::fake_the(bin.path())?),
    ..options()
  };
  let (dashboard, address) = serve(&store, &off)?;
  let reply = post_own(&dashboard, "/api/jobs", r#"{"action": {"kind": "store_status"}}"#)?;

  assert_eq!(reply.status, 403, "{}", reply.text());
  assert_eq!(get(&address, "/api/jobs")?.json()?["jobs"], serde_json::json!([]));

  // The command to copy is served all the same, as the server would run it.
  let action = r#"{"kind":"verdict_floors","dataset":"demo","fold":1}"#;
  let command = get(&address, &format!("/api/ops/command?action={}", encode(action)))?.json()?;
  assert_eq!(
    command["argv"],
    serde_json::json!([
      "the",
      "--store",
      store.root().display().to_string(),
      "verdict",
      "floors",
      "--dataset",
      "demo",
      "--fold",
      "1"
    ])
  );
  assert_eq!(command["label"], "Brain-free floors of demo, fold 1");

  let refused = get(
    &address,
    &format!(
      "/api/ops/command?action={}",
      encode(r#"{"kind":"store_push","remote":"/"}"#)
    ),
  )?;
  assert_eq!(refused.status, 400, "{}", refused.text());

  // The free space where a push writes is read only when the confirmation asks for it.
  let tier = tempfile::tempdir()?;
  let push = encode(&format!(
    r#"{{"kind":"store_push","remote":"{}"}}"#,
    tier.path().display()
  ));
  let previewed = get(&address, &format!("/api/ops/command?action={push}"))?.json()?;
  let confirmed = get(&address, &format!("/api/ops/command?action={push}&free=true"))?.json()?;
  assert!(previewed["free_bytes"].is_null(), "{previewed}");
  assert!(confirmed["free_bytes"].is_u64(), "{confirmed}");

  dashboard.stop()?;

  Ok(())
}

#[cfg(unix)]
#[test]
fn a_job_pauses_resumes_and_cancels_through_its_process_group() -> Checked {
  let (root, bin) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(root.path())?;
  let (dashboard, address) = serve_jobs(&store, bin.path(), 2)?;

  let id = submitted(&dashboard, r#"{"kind": "ingest_build", "dataset": "demo"}"#)?;
  job_until(&address, &id, |job| {
    job["log_bytes"].as_u64().is_some_and(|bytes| bytes > 20)
  })?;

  let paused = post_own(&dashboard, &format!("/api/jobs/{id}/pause"), "")?;
  assert_eq!(paused.status, 200, "{}", paused.text());
  assert_eq!(paused.json()?["job"]["state"], "paused");

  // Stopped: no tick comes while it is paused.
  std::thread::sleep(Duration::from_millis(300));
  let before = get(&address, &format!("/api/jobs/{id}"))?.json()?["job"]["log_bytes"].clone();
  std::thread::sleep(Duration::from_millis(500));
  let after = get(&address, &format!("/api/jobs/{id}"))?.json()?["job"]["log_bytes"].clone();
  assert_eq!(before, after, "a paused job writes nothing");

  assert_eq!(
    post_own(&dashboard, &format!("/api/jobs/{id}/pause"), "")?.status,
    409,
    "paused already"
  );

  let resumed = post_own(&dashboard, &format!("/api/jobs/{id}/resume"), "")?;
  assert_eq!(resumed.json()?["job"]["state"], "running");
  job_until(&address, &id, |job| job["log_bytes"].as_u64() > after.as_u64())?;

  let cancelled = post_own(&dashboard, &format!("/api/jobs/{id}/cancel"), "")?;
  assert_eq!(cancelled.status, 200, "{}", cancelled.text());

  let job = job_until(&address, &id, |job| job["state"] == "cancelled")?;
  assert!(job["exit_code"].is_null(), "ended by SIGTERM: {job}");
  assert_eq!(post_own(&dashboard, &format!("/api/jobs/{id}/resume"), "")?.status, 409);

  dashboard.stop()?;

  Ok(())
}

#[test]
fn jobs_past_the_limit_wait_and_start_when_a_slot_frees() -> Checked {
  let (root, bin) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(root.path())?;
  let (dashboard, address) = serve_jobs(&store, bin.path(), 1)?;

  let first = submitted(&dashboard, r#"{"kind": "ingest_build", "dataset": "demo"}"#)?;
  let second = submitted(
    &dashboard,
    r#"{"kind": "ingest_build", "dataset": "demo", "fetch": true}"#,
  )?;
  let third = submitted(&dashboard, r#"{"kind": "store_status"}"#)?;

  assert_eq!(
    get(&address, &format!("/api/jobs/{second}"))?.json()?["job"]["state"],
    "queued"
  );

  let options = get(&address, "/api/ops/options?parts=limits")?.json()?;
  assert_eq!(options["limits"]["other"], 1);

  // A queued job is cancelled at once and never starts.
  post_own(&dashboard, &format!("/api/jobs/{second}/cancel"), "")?;
  assert_eq!(
    get(&address, &format!("/api/jobs/{second}"))?.json()?["job"]["state"],
    "cancelled"
  );

  post_own(&dashboard, &format!("/api/jobs/{first}/cancel"), "")?;
  job_until(&address, &third, |job| job["state"] == "succeeded")?;

  let never = get(&address, &format!("/api/jobs/{second}"))?.json()?["job"].clone();
  assert!(never["pid"].is_null() && never["started_unix_ms"] == 0, "{never}");

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_training_job_of_a_known_run_pauses_and_stops_through_the_run_itself() -> Checked {
  let (root, bin) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(root.path())?;
  let spec = Synthetic {
    seed: 531,
    ..Synthetic::default()
  };

  let mut trainer = Trainer::start(&store, &spec)?;
  let run = trainer.run();
  let stop = Arc::new(AtomicBool::new(false));
  let working = {
    let stop = Arc::clone(&stop);

    std::thread::spawn(move || -> Result<Vec<String>, String> {
      let mut answered = Vec::new();

      while !stop.load(Ordering::SeqCst) {
        if let Some(request) = trainer.answer().map_err(|error| error.to_string())? {
          answered.push(format!("{request:?}"));
        }

        std::thread::sleep(Duration::from_millis(20));
      }

      Ok(answered)
    })
  };

  let (dashboard, address) = serve_jobs(&store, bin.path(), 2)?;
  let id = submitted(
    &dashboard,
    &format!(r#"{{"kind": "train_resume", "run": "{}"}}"#, spec.name()),
  )?;
  let job = job_until(&address, &id, |job| job["pid"].is_u64())?;

  assert_eq!(job["run"], run.to_string(), "a resume knows its run before it starts");

  let paused = post_own(&dashboard, &format!("/api/jobs/{id}/pause"), "")?;
  assert_eq!(paused.json()?["job"]["state"], "paused", "{}", paused.text());

  let resumed = post_own(&dashboard, &format!("/api/jobs/{id}/resume"), "")?;
  assert_eq!(resumed.json()?["job"]["state"], "running", "{}", resumed.text());

  post_own(&dashboard, &format!("/api/jobs/{id}/cancel"), "")?;

  // The stand-in is no trainer and never stops; a second cancel kills it.
  post_own(&dashboard, &format!("/api/jobs/{id}/cancel"), "")?;
  job_until(&address, &id, |job| job["state"] == "cancelled")?;

  stop.store(true, Ordering::SeqCst);
  let answered = working.join().map_err(|_| "the trainer panicked")??;
  assert_eq!(
    answered,
    ["Pause", "Resume", "Stop"],
    "each went through the run's own control"
  );

  dashboard.stop()?;

  Ok(())
}

#[cfg(unix)]
#[test]
fn the_server_s_stop_admits_no_job_and_ends_every_job_s_processes() -> Checked {
  let (root, bin) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(root.path())?;
  let (dashboard, address) = serve_jobs(&store, bin.path(), 2)?;

  let id = submitted(&dashboard, r#"{"kind": "ingest_build", "dataset": "demo"}"#)?;
  let job = job_until(&address, &id, |job| job["pid"].is_u64())?;
  let pid = job["pid"].as_u64().ok_or("a pid")?;
  assert!(alive(pid));

  let started = Instant::now();
  dashboard.stop()?;

  assert!(!alive(pid), "the job's process ended with the server");
  assert!(
    started.elapsed() < options().limits.job_grace,
    "a job that honours SIGTERM is not waited out: {:?}",
    started.elapsed()
  );

  Ok(())
}

#[cfg(unix)]
#[test]
fn a_job_deaf_to_sigterm_is_killed_after_its_grace_by_a_cancel_and_by_the_server_s_stop() -> Checked {
  let (root, bin) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(root.path())?;
  let grace = Duration::from_millis(600);
  let (dashboard, address) = serve_with(
    &store,
    bin.path(),
    Limits {
      job_grace: grace,
      trainers: Some(2),
      ..options().limits
    },
  )?;
  let warm = r#"{"kind": "devices_warm", "experiment": "demo", "dataset": "demo"}"#;

  let cancelled = submitted(&dashboard, warm)?;
  let job = job_until(&address, &cancelled, |job| {
    job["log_bytes"].as_u64().is_some_and(|bytes| bytes > 20)
  })?;
  let first = job["pid"].as_u64().ok_or("a pid")?;
  let asked = Instant::now();
  post_own(&dashboard, &format!("/api/jobs/{cancelled}/cancel"), "")?;
  job_until(&address, &cancelled, |job| job["state"] == "cancelled")?;

  assert!(
    asked.elapsed() >= grace,
    "killed only once its grace ran out: {:?}",
    asked.elapsed()
  );
  assert!(!alive(first));

  let stopped = submitted(&dashboard, warm)?;
  let job = job_until(&address, &stopped, |job| {
    job["log_bytes"].as_u64().is_some_and(|bytes| bytes > 20)
  })?;
  let second = job["pid"].as_u64().ok_or("a pid")?;
  let started = Instant::now();
  dashboard.stop()?;

  assert!(
    started.elapsed() >= grace,
    "the stop waited the grace: {:?}",
    started.elapsed()
  );
  assert!(!alive(second), "then killed it");

  Ok(())
}

#[test]
fn a_resume_of_a_stopped_run_from_its_page_is_a_job_like_any_other() -> Checked {
  let (root, bin) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(root.path())?;
  let spec = Synthetic {
    ending: the_runs::testing::Ending::Stopped,
    seed: 551,
    ..Synthetic::default()
  };
  let run = the_runs::testing::run(&store, &spec)?;
  let (dashboard, address) = serve_jobs(&store, bin.path(), 2)?;

  let reply = post_own(
    &dashboard,
    &format!("/api/runs/{}/control", run.to_hex()),
    r#"{"request":"resume"}"#,
  )?;
  let answer = reply.json()?;

  assert_eq!(reply.status, 202, "{answer}");
  assert_eq!(answer["did"], "started");
  assert_eq!(answer["state"], "running", "a training slot was free");
  assert!(
    answer["command"]
      .as_str()
      .is_some_and(|command| command.ends_with(&format!("train resume {}", run.to_hex()))),
    "{answer}"
  );

  let id = answer["job"].as_str().ok_or("a job")?;
  let job = job_until(&address, id, |job| job["pid"].is_u64())?;

  assert_eq!(job["kind"], "train_resume");
  assert_eq!(
    job["run"],
    run.to_string(),
    "controlled through its run like the Train tab's resume"
  );

  let again = post_own(
    &dashboard,
    &format!("/api/runs/{}/control", run.to_hex()),
    r#"{"request":"resume"}"#,
  )?;
  assert_eq!(again.status, 409, "the job holds the run: no second resume");
  assert!(again.json()?["error"].as_str().is_some_and(|error| error.contains(id)));

  post_own(&dashboard, &format!("/api/jobs/{id}/cancel"), "")?;
  post_own(&dashboard, &format!("/api/jobs/{id}/cancel"), "")?;
  job_until(&address, id, |job| job["state"] == "cancelled")?;

  dashboard.stop()?;

  Ok(())
}
