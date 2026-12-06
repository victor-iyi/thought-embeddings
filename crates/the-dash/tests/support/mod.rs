//! What the dashboard's test binaries share: a server over a scratch store, a plain HTTP client, an event-stream
//! reader, and a trainer: the synthetic attempt of `the_runs::testing`, polling for control requests.

#![allow(
  dead_code,
  reason = "compiled into several test binaries, each of which uses a part of it"
)]

use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

use serde_json::json;
use the_dash::http::{DashOptions, Dashboard, HostInfo};
use the_runs::control::{Control, Request};
use the_runs::event::Why;
use the_runs::list::State;
use the_runs::live::Status;
use the_runs::testing::{self, Attempt, Ending, Synthetic};
use the_store::{Cancel, Key, Store};

/// What every test returns.
pub type Checked = Result<(), Box<dyn std::error::Error>>;

/// Any error a helper meets.
pub type Failure = Box<dyn std::error::Error>;

/// How long a test waits for something the server does on its own timer.
pub const PATIENCE: Duration = Duration::from_secs(15);

/// Runs `body` in a child process of this test binary, as the test `test` alone, with `env` added and `var` naming the
/// test; in that child it runs `body` itself. The runtime and the store's lanes are sized once per process, and a
/// thread count needs a process no other test shares.
///
/// # Errors
///
/// When the child cannot start, fails, or does not run exactly the one test; in the child, as `body` fails.
pub fn in_child(var: &str, test: &str, env: &[(&str, &str)], body: impl FnOnce() -> Checked) -> Checked {
  if std::env::var(var).is_ok_and(|child| child == test) {
    return body();
  }

  let output = std::process::Command::new(std::env::current_exe()?)
    .args([test, "--exact", "--test-threads", "1", "--nocapture"])
    .env(var, test)
    .env("THE_NO_DOTENV", "1")
    .envs(env.iter().copied())
    .output()?;
  let (out, err) = (
    String::from_utf8_lossy(&output.stdout),
    String::from_utf8_lossy(&output.stderr),
  );

  if !output.status.success() || !out.contains("1 passed") {
    return Err(format!("{test} failed in its child process:\n{out}\n{err}").into());
  }

  Ok(())
}

/// The options the tests serve with: a free port on loopback, the fixture registry, and the store's disk never read.
#[must_use]
pub fn options() -> DashOptions {
  let defaults = DashOptions::default();

  DashOptions {
    port: 0,
    registry: Some(the_hub::testing::registry()),
    limits: the_dash::http::Limits {
      disk_every: None,
      ..defaults.limits
    },
    ..defaults
  }
}

/// A host description for tests.
#[must_use]
pub fn host() -> HostInfo {
  HostInfo {
    version: "test".to_owned(),
    built: json!(["synthetic"]),
    devices: json!([]),
    parts: json!({ "slots": [] }),
    numerics: Some(testing::EPOCH.to_owned()),
  }
}

/// Serves `store` with `options`; returns the server and its `host:port`.
///
/// # Errors
///
/// The server's errors.
pub fn serve(store: &Store, options: &DashOptions) -> Result<(Dashboard, String), Failure> {
  let dashboard = the_dash::http::serve(store, host(), options)?;
  let address = dashboard.address().to_string();

  Ok((dashboard, address))
}

/// One answer: its status, headers and body.
#[derive(Debug)]
pub struct Reply {
  /// The status.
  pub status: u16,
  /// The headers, names lower-cased.
  pub headers: Vec<(String, String)>,
  /// The body.
  pub body: Vec<u8>,
}

impl Reply {
  /// The body as JSON.
  ///
  /// # Errors
  ///
  /// When it is not JSON.
  pub fn json(&self) -> Result<serde_json::Value, Failure> {
    serde_json::from_slice(&self.body).map_err(|error| format!("{error}: {}", self.text()).into())
  }

  /// The body as text.
  #[must_use]
  pub fn text(&self) -> String {
    String::from_utf8_lossy(&self.body).into_owned()
  }

  /// A header's value.
  #[must_use]
  pub fn header(&self, name: &str) -> Option<&str> {
    self
      .headers
      .iter()
      .find(|(key, _)| key == name)
      .map(|(_, value)| value.as_str())
  }
}

/// Sends `raw` to `address` and reads one answer: its head, then as many bytes as its length says (none for a
/// `HEAD` request or a 1xx, 204 or 304 status), and to the close only when it states no length. The server keeps
/// the connection open, so reading to the close would wait for it to close an idle connection.
///
/// # Errors
///
/// I/O errors, and an answer that is not HTTP.
pub fn exchange(address: &str, raw: &[u8]) -> Result<Reply, Failure> {
  let mut stream = TcpStream::connect(address)?;
  stream.set_read_timeout(Some(PATIENCE))?;
  stream.write_all(raw)?;

  let mut bytes = Vec::new();
  let mut chunk = [0_u8; 4096];

  let end = loop {
    if let Some(end) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
      break end + 4;
    }

    let read = stream.read(&mut chunk)?;

    if read == 0 {
      return parse_reply(&bytes);
    }

    bytes.extend_from_slice(&chunk[..read]);
  };

  let head = parse_reply(&bytes[..end])?;
  let bodiless = raw.starts_with(b"HEAD ") || head.status < 200 || head.status == 204 || head.status == 304;
  let length = match head.header("content-length") {
    _ if bodiless => Some(0),
    Some(length) => Some(length.parse::<usize>()?),
    None => None,
  };

  match length {
    Some(length) => {
      while bytes.len() < end + length {
        let read = stream.read(&mut chunk)?;

        if read == 0 {
          break;
        }

        bytes.extend_from_slice(&chunk[..read]);
      }

      bytes.truncate(end + length);
    }
    None => {
      stream.read_to_end(&mut bytes)?;
    }
  }

  parse_reply(&bytes)
}

/// An answer's status, headers and body.
///
/// # Errors
///
/// When it is not an HTTP answer.
pub fn parse_reply(bytes: &[u8]) -> Result<Reply, Failure> {
  let end = bytes
    .windows(4)
    .position(|window| window == b"\r\n\r\n")
    .ok_or("no end of head")?;
  let head = std::str::from_utf8(&bytes[..end])?;
  let mut lines = head.split("\r\n");
  let status = lines
    .next()
    .and_then(|line| line.split(' ').nth(1))
    .ok_or("no status")?
    .parse()?;
  let headers = lines
    .filter_map(|line| line.split_once(':'))
    .map(|(name, value)| (name.trim().to_ascii_lowercase(), value.trim().to_owned()))
    .collect();

  Ok(Reply {
    status,
    headers,
    body: bytes[end + 4..].to_vec(),
  })
}

/// `GET path` with the server's own `Host`.
///
/// # Errors
///
/// As [`exchange`].
pub fn get(address: &str, path: &str) -> Result<Reply, Failure> {
  exchange(
    address,
    format!("GET {path} HTTP/1.1\r\nHost: {address}\r\n\r\n").as_bytes(),
  )
}

/// `POST path` with `body`, the given `Origin` and control token, if any.
///
/// # Errors
///
/// As [`exchange`].
pub fn post(
  address: &str,
  path: &str,
  body: &str,
  origin: Option<&str>,
  token: Option<&str>,
) -> Result<Reply, Failure> {
  let mut raw = format!(
    "POST {path} HTTP/1.1\r\nHost: {address}\r\nContent-Length: {}\r\n",
    body.len()
  );

  if let Some(origin) = origin {
    let _ = write!(raw, "Origin: {origin}\r\n");
  }

  if let Some(token) = token {
    let _ = write!(raw, "X-The-Control: {token}\r\n");
  }

  raw.push_str("\r\n");
  raw.push_str(body);

  exchange(address, raw.as_bytes())
}

/// A run's name or id made safe for a path segment.
#[must_use]
pub fn segment(id: &str) -> String {
  id.replace('%', "%25").replace('/', "%2F").replace('#', "%23")
}

/// One message of an event stream.
#[derive(Clone, Debug, Default)]
pub struct Message {
  /// Its id.
  pub id: Option<String>,
  /// Its kind.
  pub event: String,
  /// Its data, lines joined.
  pub data: String,
}

impl Message {
  /// The data as JSON.
  ///
  /// # Errors
  ///
  /// When it is not JSON.
  pub fn json(&self) -> Result<serde_json::Value, Failure> {
    Ok(serde_json::from_str(&self.data)?)
  }
}

/// An open event stream.
pub struct Events {
  /// The connection.
  reader: BufReader<TcpStream>,
  /// A line read in part.
  partial: Vec<u8>,
}

impl Events {
  /// Opens `GET /api/stream?query` with `Last-Event-ID` when given, and reads past the head.
  ///
  /// # Errors
  ///
  /// I/O errors, and a refusal.
  pub fn open(address: &str, query: &str, last: Option<&str>) -> Result<Self, Failure> {
    let mut stream = TcpStream::connect(address)?;
    stream.set_read_timeout(Some(Duration::from_millis(200)))?;

    let mut raw = format!("GET /api/stream?{query} HTTP/1.1\r\nHost: {address}\r\n");

    if let Some(last) = last {
      let _ = write!(raw, "Last-Event-ID: {last}\r\n");
    }

    raw.push_str("\r\n");
    stream.write_all(raw.as_bytes())?;

    let mut reader = BufReader::new(stream);
    let mut status = String::new();
    let deadline = Instant::now() + PATIENCE;

    while status.is_empty() && Instant::now() < deadline {
      let _ = reader.read_line(&mut status);
    }

    if !status.contains(" 200 ") {
      return Err(format!("the stream was refused: {status}").into());
    }

    loop {
      let mut line = String::new();
      let _ = reader.read_line(&mut line);

      if line == "\r\n" {
        break;
      }

      if Instant::now() > deadline {
        return Err("no end of head".into());
      }
    }

    Ok(Self {
      reader,
      partial: Vec::new(),
    })
  }

  /// The next message, waiting until `deadline`; `None` when none came in time or the stream ended.
  pub fn next(&mut self, deadline: Instant) -> Option<Message> {
    let mut message = Message::default();
    let mut data: Vec<String> = Vec::new();

    while Instant::now() < deadline {
      // A read that times out keeps what it read in `partial`; the line is taken once it is whole.
      match self.reader.read_until(b'\n', &mut self.partial) {
        Ok(0) => return None,
        Ok(_) if self.partial.ends_with(b"\n") => {}
        Ok(_) => continue,
        Err(error)
          if matches!(
            error.kind(),
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
          ) =>
        {
          continue;
        }
        Err(_) => return None,
      }

      let bytes = std::mem::take(&mut self.partial);
      let text = String::from_utf8_lossy(&bytes);
      let line = text.trim_end_matches(['\r', '\n']);

      if line.is_empty() {
        if data.is_empty() && message.event.is_empty() {
          continue;
        }

        message.data = data.join("\n");
        return Some(message);
      }

      if let Some(value) = line.strip_prefix("data: ") {
        data.push(value.to_owned());
      } else if let Some(value) = line.strip_prefix("event: ") {
        value.clone_into(&mut message.event);
      } else if let Some(value) = line.strip_prefix("id: ") {
        message.id = Some(value.to_owned());
      }
    }

    None
  }

  /// Messages until `until` holds for one or `deadline` passes; all of them, in order.
  pub fn until(&mut self, deadline: Instant, mut until: impl FnMut(&Message) -> bool) -> Vec<Message> {
    let mut seen = Vec::new();

    while let Some(message) = self.next(deadline) {
      let done = until(&message);
      seen.push(message);

      if done {
        break;
      }
    }

    seen
  }
}

/// A trainer for tests: the synthetic [`Attempt`] of `the_runs::testing`, which writes scalars, seals segments with
/// states and moves the pins through the same writers a real trainer uses, plus the control polling a trainer does
/// between updates.
pub struct Trainer {
  /// The attempt.
  attempt: Attempt,
  /// The control file.
  control: Control,
}

impl Trainer {
  /// Writes `spec` as a run that crashed, then starts a new attempt of it, as `the train resume` would, and writes
  /// its first heartbeat.
  ///
  /// # Errors
  ///
  /// The writers' errors.
  pub fn start(store: &Store, spec: &Synthetic) -> Result<Self, Failure> {
    let attempt = Attempt::start(store, spec)?;
    let control = Control::new(attempt.live(), Cancel::new())?;
    let trainer = Self { attempt, control };
    trainer.heartbeat(State::Running)?;

    Ok(trainer)
  }

  /// The run.
  #[must_use]
  pub fn run(&self) -> Key {
    self.attempt.run()
  }

  /// The `seq` of the newest line.
  #[must_use]
  pub fn last_seq(&self) -> u64 {
    self.attempt.last_seq()
  }

  /// Works `units` more units: one scalars line each, flushed.
  ///
  /// # Errors
  ///
  /// The journal's errors.
  pub fn work(&mut self, units: u64) -> Result<(), Failure> {
    Ok(self.attempt.work(units)?)
  }

  /// Publishes a full state, seals the open stretch into a segment, and moves the pins.
  ///
  /// # Errors
  ///
  /// The writers' errors.
  pub fn seal(&mut self, why: Why) -> Result<(), Failure> {
    Ok(self.attempt.seal(why)?)
  }

  /// Rewrites the heartbeat in `state`, acknowledging every request answered so far; returns its time.
  ///
  /// # Errors
  ///
  /// The live folder's errors.
  pub fn heartbeat(&self, state: State) -> Result<u64, Failure> {
    let status = Status {
      control_ack: self.control.seen(),
      ..self.attempt.status(state)
    };
    self.attempt.live().write_status(&status)?;

    Ok(status.heartbeat)
  }

  /// Answers a pending control request, if any, as the attempt answers it, and acknowledges it in the heartbeat.
  ///
  /// # Errors
  ///
  /// The writers' errors.
  pub fn answer(&mut self) -> Result<Option<Request>, Failure> {
    let Some(request) = self.control.poll() else {
      return Ok(None);
    };

    let state = self.attempt.answer(request, self.control.from())?;
    self.heartbeat(state)?;

    Ok(Some(request))
  }
}

/// One run in every state a store can show without a tier, told apart from other tests' by `base`.
pub fn every_state(base: u64) -> Vec<Synthetic> {
  [
    Ending::Pending,
    Ending::Running,
    Ending::Paused,
    Ending::Stopped,
    Ending::Stale,
    Ending::Failed,
    Ending::Finished,
  ]
  .into_iter()
  .enumerate()
  .map(|(index, ending)| Synthetic {
    ending,
    seed: base + index as u64,
    stepped_back: ending == Ending::Stopped,
    ..Synthetic::default()
  })
  .collect()
}

/// Lets go of every held lock of `specs`.
pub fn release(specs: &[Synthetic]) -> Checked {
  for spec in specs {
    testing::release(&testing::key(spec)?);
  }

  Ok(())
}

/// Whether `value` carries a live source naming `what`, read at a time.
pub fn live_source(value: &serde_json::Value, what: &str) -> bool {
  value["source"]["live"] == what && value["source"]["read_unix_ms"].is_u64()
}

/// A stand-in for the `the` binary, so a job never trains for real: it prints its arguments, then by its command
/// fails at once (`verify`), ends at once (`status`), or prints a tick every tenth of a second for a minute, deaf to
/// SIGTERM for `warm`.
pub const FAKE_THE: &str = r#"#!/bin/sh
echo "argv: $*"
case "$*" in
  *verify*) echo "oops" >&2; exit 3 ;;
  *status*) echo "status: done"; exit 0 ;;
  *warm*) trap '' TERM ;;
esac
i=0
while [ "$i" -lt 600 ]; do
  echo "tick $i"
  i=$((i + 1))
  sleep 0.1
done
"#;

/// Writes [`FAKE_THE`] into `dir`, executable, and returns its path.
///
/// # Errors
///
/// When it cannot be written.
pub fn fake_the(dir: &std::path::Path) -> Result<std::path::PathBuf, Failure> {
  let path = dir.join("the");
  std::fs::write(&path, FAKE_THE)?;

  #[cfg(unix)]
  {
    use std::os::unix::fs::PermissionsExt as _;

    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))?;
  }

  Ok(path)
}

/// `POST path` with `body` from the server's own origin with its control token.
///
/// # Errors
///
/// As [`exchange`].
pub fn post_own(dashboard: &Dashboard, path: &str, body: &str) -> Result<Reply, Failure> {
  let address = dashboard.address().to_string();
  let origin = format!("http://{address}");

  post(&address, path, body, Some(&origin), Some(dashboard.control_token()))
}

/// Job `id` once `until` holds for it, read every 50 ms for at most [`PATIENCE`].
///
/// # Errors
///
/// When it does not hold in time, or the job cannot be read.
pub fn job_until(
  address: &str,
  id: &str,
  until: impl Fn(&serde_json::Value) -> bool,
) -> Result<serde_json::Value, Failure> {
  let deadline = Instant::now() + PATIENCE;

  loop {
    let job = get(address, &format!("/api/jobs/{id}"))?.json()?["job"].clone();

    if until(&job) {
      return Ok(job);
    }

    if Instant::now() > deadline {
      return Err(format!("job {id} never got there: {job}").into());
    }

    std::thread::sleep(Duration::from_millis(50));
  }
}
