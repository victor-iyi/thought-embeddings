//! A `POST` needs control, a matching `Origin` and the start-up token, and a run paused through the API writes a state.

mod support;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use support::{Checked, Trainer, exchange, get, options, post, segment, serve};
use the_dash::http::{CONTROL_HEADER, CONTROL_TOKEN_PLACEHOLDER, DashOptions};
use the_runs::list::State;
use the_runs::testing::Synthetic;
use the_store::Store;

/// The body of a pause.
const PAUSE: &str = r#"{"request":"pause"}"#;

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
