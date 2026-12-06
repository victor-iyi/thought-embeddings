//! The `the dash` command: the server the plain binary starts (`--port 0`), what it answers and what it refuses, and
//! the snapshot it writes. The server is a child process, stopped with a real SIGINT.
#![cfg(unix)]

mod common;

use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::net::TcpStream;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use common::{TestResult, demo, in_demo, json_in, refused_in, text, trained};
use serde_json::Value;

/// How long a line, a connection or an exit may take before the test gives up.
const PATIENCE: Duration = Duration::from_secs(60);

/// A `the dash` child in a demo workspace: its address, and the means to stop it.
struct Server {
  /// The process.
  child: Child,
  /// Where it listens, `127.0.0.1:PORT`.
  address: String,
  /// What it printed after the address, one line each.
  lines: mpsc::Receiver<String>,
}

impl Server {
  /// Starts `the dash <args>` in `made` and waits for the line that names its address.
  fn start(made: &the::testing::DemoWorkspace, args: &[&str]) -> Result<Self, Box<dyn std::error::Error>> {
    let mut command = in_demo(made, &[&["dash", "--port", "0"][..], args].concat());
    let mut child = command
      .stdin(Stdio::null())
      .stdout(Stdio::piped())
      .stderr(Stdio::piped())
      .spawn()?;

    let (sender, lines) = mpsc::channel();
    let stdout = child.stdout.take().ok_or("stdout")?;

    std::thread::spawn(move || {
      for line in BufReader::new(stdout).lines().map_while(Result::ok) {
        if sender.send(line).is_err() {
          break;
        }
      }
    });

    let first = lines
      .recv_timeout(PATIENCE)
      .map_err(|_| "the server printed no address")?;
    let url = first.rsplit(' ').next().ok_or("an address")?;
    let address = url.trim_start_matches("http://").trim_end_matches('/').to_owned();

    Ok(Self { child, address, lines })
  }

  /// One request over a fresh connection, answered in full: the status line, then headers and body.
  fn ask(&self, request: &str) -> Result<(u16, String), Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(&self.address)?;
    stream.set_read_timeout(Some(PATIENCE))?;
    stream.write_all(request.as_bytes())?;

    let mut answer = String::new();
    stream.read_to_string(&mut answer)?;

    let status = answer.split(' ').nth(1).ok_or("a status")?.parse()?;

    Ok((status, answer))
  }

  /// Stops the server with SIGINT and returns its exit code.
  fn interrupt(mut self) -> Result<Option<i32>, Box<dyn std::error::Error>> {
    let sent = Command::new("kill")
      .args(["-INT", &self.child.id().to_string()])
      .status()?;
    assert!(sent.success());

    let started = Instant::now();

    loop {
      if let Some(status) = self.child.try_wait()? {
        return Ok(status.code());
      }

      if started.elapsed() > PATIENCE {
        self.child.kill()?;
        return Err("the server did not stop after SIGINT".into());
      }

      std::thread::sleep(Duration::from_millis(10));
    }
  }
}

impl Drop for Server {
  fn drop(&mut self) {
    let _ = self.child.kill();
    let _ = self.child.wait();
  }
}

#[expect(
  unused_imports,
  reason = "the module is empty for now; naming it proves its feature is on"
)]
use the_hub::testing as _;
#[expect(
  unused_imports,
  reason = "the module is empty for now; naming it proves its feature is on"
)]
use the_runs::testing as _;

#[test]
fn the_helpers_this_binary_needs_resolve() {
  // Naming one item of each helper proves that the crate's dev-dependencies list it.
  let _ = std::hint::black_box(tempfile::tempdir);
  let _ = std::hint::black_box(proptest::prelude::any::<u8>());
  let _ = std::hint::black_box(the::testing::scratch_workspace);
  let _ = std::hint::black_box(the_view::testing::tempdir);
}

#[test]
fn the_server_answers_meta_serves_the_page_and_stops_on_sigint_with_130() -> TestResult {
  let (_dir, made) = demo()?;
  let server = Server::start(&made, &[])?;

  assert!(server.address.starts_with("127.0.0.1:"), "{}", server.address);

  let host = &server.address;
  let (status, answer) = server.ask(&format!(
    "GET /api/meta HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n"
  ))?;
  assert_eq!(status, 200, "{answer}");

  let body: Value = serde_json::from_str(answer.split("\r\n\r\n").nth(1).ok_or("a body")?)?;

  assert_eq!(body["control"], true, "loopback serves run control by default: {body}");
  assert_eq!(body["host"]["version"], env!("CARGO_PKG_VERSION"), "{body}");
  assert!(
    body["host"]["built"]
      .as_array()
      .is_some_and(|built| built.iter().any(|name| name == "flex")),
    "{body}"
  );
  assert!(
    !answer.to_lowercase().contains("access-control-allow"),
    "no cross-origin permission is ever sent"
  );

  let (status, page) = server.ask(&format!("GET / HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n"))?;
  assert_eq!(status, 200);
  assert!(
    page.contains("<html") || page.contains("<!doctype") || page.contains("<!DOCTYPE"),
    "{page}"
  );
  assert!(
    !page.to_lowercase().contains("access-control-allow"),
    "no cross-origin permission is ever sent"
  );

  assert_eq!(server.interrupt()?, Some(130));

  Ok(())
}

#[test]
fn every_device_the_host_lists_carries_the_tuning_state_of_its_build() -> TestResult {
  let (_dir, made) = demo()?;
  let server = Server::start(&made, &[])?;
  let host = &server.address;
  let (status, answer) = server.ask(&format!(
    "GET /api/meta HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n"
  ))?;
  assert_eq!(status, 200, "{answer}");

  let body: Value = serde_json::from_str(answer.split("\r\n\r\n").nth(1).ok_or("a body")?)?;
  let devices = body["host"]["devices"].as_array().ok_or("the devices")?;

  assert!(!devices.is_empty(), "the Flex backend is always built: {body}");

  for device in devices {
    let tuning = &device["tuning"];

    assert!(tuning["files"].as_u64().is_some(), "{device}");
    assert!(tuning["bytes"].as_u64().is_some(), "{device}");
    assert!(
      tuning["folder"].as_str().is_some_and(|folder| !folder.is_empty()),
      "{device}"
    );
    assert_eq!(
      tuning["digest"].as_str().map(str::len),
      Some(64),
      "a key in hex: {device}"
    );
    assert_eq!(
      tuning, &devices[0]["tuning"],
      "one build keeps every device's state in one folder"
    );
  }

  assert_eq!(server.interrupt()?, Some(130));

  Ok(())
}

#[test]
fn every_part_the_host_lists_carries_the_capabilities_it_needs_under_the_name_the_page_reads() -> TestResult {
  let (_dir, made) = demo()?;
  let server = Server::start(&made, &[])?;
  let host = &server.address;
  let (status, answer) = server.ask(&format!(
    "GET /api/meta HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n"
  ))?;
  assert_eq!(status, 200, "{answer}");

  let body: Value = serde_json::from_str(answer.split("\r\n\r\n").nth(1).ok_or("a body")?)?;
  let slots = body["host"]["parts"]["slots"].as_array().ok_or("the slots")?;
  let mut listed = 0;

  for slot in slots {
    for part in slot["parts"].as_array().ok_or("a slot's parts")? {
      let info = the::train::parts::PARTS
        .iter()
        .find(|info| slot["slot"] == info.slot.name() && info.kind == part["name"])
        .ok_or("every listed part is a library part")?;

      assert_eq!(part["needs"], serde_json::json!(info.requires), "{part}");
      listed += 1;
    }
  }

  assert_eq!(listed, the::train::parts::PARTS.len());
  assert!(
    the::train::parts::PARTS.iter().any(|info| !info.requires.is_empty()),
    "some part needs a capability, so the check above compares something"
  );
  assert_eq!(server.interrupt()?, Some(130));

  Ok(())
}

#[test]
fn a_post_without_the_control_token_a_foreign_origin_or_a_foreign_host_is_refused() -> TestResult {
  let (_dir, made) = demo()?;
  let server = Server::start(&made, &[])?;
  let host = server.address.clone();

  let body = r#"{"request":"pause"}"#;
  let post = |headers: &str| {
    format!(
      "POST /api/runs/0000/control HTTP/1.1\r\nHost: {host}\r\n{headers}Content-Type: application/json\r\n\
       Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
      body.len()
    )
  };

  // Its own origin, but no token: only the page the server serves holds the token.
  let (status, answer) = server.ask(&post(&format!("Origin: http://{host}\r\n")))?;
  assert_eq!(status, 403, "{answer}");

  // A token-less post with no origin at all, and one from another site.
  assert_eq!(server.ask(&post(""))?.0, 403);
  assert_eq!(
    server
      .ask(&post("Origin: http://evil.example\r\nX-The-Control: 0\r\n"))?
      .0,
    403
  );

  // A name that resolves to loopback is not the address the server bound.
  let (status, _) = server.ask("GET /api/meta HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n")?;
  assert_eq!(status, 403);

  server.interrupt()?;

  Ok(())
}

#[test]
fn no_control_turns_every_post_off_and_says_so() -> TestResult {
  let (_dir, made) = demo()?;
  let server = Server::start(&made, &["--no-control"])?;
  let host = server.address.clone();

  let (_, answer) = server.ask(&format!(
    "GET /api/meta HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n"
  ))?;
  let body: Value = serde_json::from_str(answer.split("\r\n\r\n").nth(1).ok_or("a body")?)?;

  assert_eq!(body["control"], false, "{body}");

  let line = server.lines.recv_timeout(PATIENCE)?;
  assert!(line.contains("run control is off"), "{line}");

  server.interrupt()?;

  Ok(())
}

#[test]
fn flags_that_cannot_hold_together_or_name_no_address_are_refused() -> TestResult {
  let (_dir, made) = demo()?;

  let stderr = refused_in(&made, &["dash", "--control", "--no-control"], 2)?;
  assert!(stderr.contains("--no-control"), "{stderr}");

  let stderr = refused_in(&made, &["dash", "--bind", "not-an-address"], 2)?;
  assert!(stderr.contains("--bind"), "{stderr}");

  let stderr = refused_in(&made, &["dash", "snapshot", "--out", "x.html"], 2)?;
  assert!(stderr.contains("--run") || stderr.contains("--plan"), "{stderr}");

  Ok(())
}

#[test]
fn a_snapshot_of_a_plan_is_one_html_file_and_a_second_one_is_a_store_hit() -> TestResult {
  let (dir, made) = demo()?;
  let run = trained(&made, "S1")?;
  let out = dir.path().join("snapshot.html");
  let out = out.to_str().ok_or("a path")?;

  let first = json_in(&made, &["dash", "snapshot", "--run", &run, "--out", out])?;
  let html = std::fs::read_to_string(out)?;

  assert_eq!(first["created"], true, "{first}");
  assert_eq!(first["runs"].as_array().map(Vec::len), Some(1), "{first}");
  assert_eq!(first["bytes"].as_u64(), Some(html.len() as u64));
  assert!(html.contains("<html") || html.contains("<!doctype") || html.contains("<!DOCTYPE"));

  let again = json_in(&made, &["dash", "snapshot", "--run", &run, "--out", out])?;
  assert_eq!(again["created"], false, "the same answers are a store hit: {again}");
  assert_eq!(again["key"], first["key"]);

  let output = common::run_in(&made, &["dash", "snapshot", "--run", &run, "--out", out])?;
  assert!(
    text(&output.stdout).contains("answers about 1 run(s)"),
    "{}",
    text(&output.stdout)
  );

  Ok(())
}

#[test]
fn a_snapshot_names_the_run_or_plan_it_cannot_find() -> TestResult {
  let (dir, made) = demo()?;
  let out = dir.path().join("nothing.html");
  let out = out.to_str().ok_or("a path")?;

  let stderr = refused_in(&made, &["dash", "snapshot", "--run", "nope", "--out", out], 1)?;
  assert!(stderr.contains("nope"), "{stderr}");

  let stderr = refused_in(&made, &["dash", "snapshot", "--plan", "nope", "--out", out], 1)?;
  assert!(stderr.contains("nope"), "{stderr}");

  assert!(!std::path::Path::new(out).exists(), "a refused snapshot writes no file");

  Ok(())
}
