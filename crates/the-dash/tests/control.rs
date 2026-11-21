//! A `POST` needs control, a matching `Origin` and the start-up token, and a run paused through the API writes a state.
//! A request waiting for its acknowledgement holds no thread, ends at once when the server stops, and two clients of
//! one trainer, of this server or of another process, are each answered for the request they sent.

mod support;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use support::{Checked, Trainer, exchange, get, in_child, options, post, segment, serve};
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
