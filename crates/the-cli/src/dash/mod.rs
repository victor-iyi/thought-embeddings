//! `the dash ...`: the dashboard, and snapshots of it.
//!
//! `the dash` serves the store's runs on `127.0.0.1:7878` (a free port with `--port 0`) and prints the address. It
//! only reads the store itself. On loopback it can pause, resume, stop and seal runs, and start jobs (training,
//! checks, store sync, models, datasets) as children of this binary; every `POST` must carry the token the served page
//! holds, and no other site can make one. `--bind` to another address turns control off (unless
//! `--control` is given too) and puts a random token in the address it prints. `--no-control` turns every `POST` off.
//! An interrupt stops it and exits with status 130, after its jobs: it starts no new one, stops each training job
//! through its run's own control, sends every other job SIGTERM, and kills whatever still runs after the grace
//! (`the_dash::ops::GRACE`).
//!
//! `the dash snapshot` writes one self-contained HTML file of the chosen runs or plan, which needs no server, and
//! publishes it as an artifact.
//!
//! ```sh
//! the dash --open
//! the dash --port 0 --no-control
//! the dash snapshot --plan demo.demo.loso --out demo.html
//! ```

mod host;

use std::net::IpAddr;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Subcommand;
use color_eyre::eyre::{Result, WrapErr as _};
use serde::Serialize;
use the::dash::{Selection, serve, snapshot};
use the::store::{Cancel, Key};

use crate::Cli;
use crate::host::open_store;
use crate::output::{emit, human_bytes};

/// The arguments of `the dash`: how to serve, or a snapshot.
#[derive(Debug, clap::Args)]
#[command(args_conflicts_with_subcommands = true)]
pub struct Args {
  /// The address to bind [default: `THE_DASH_BIND`, else 127.0.0.1]. Off loopback a token is required in the address.
  #[arg(long, value_name = "ADDR")]
  bind: Option<IpAddr>,
  /// The port; 0 for a free one [default: 7878].
  #[arg(long, value_name = "PORT")]
  port: Option<u16>,
  /// Serve control even off loopback: whoever holds the printed address can then pause, resume and stop runs and
  /// start jobs (training, store pushes, downloads) as children of this binary.
  #[arg(long, conflicts_with = "no_control")]
  control: bool,
  /// Serve no run control: every `POST` is refused, and the page shows the command to copy instead.
  #[arg(long)]
  no_control: bool,
  /// Open the address in the system's browser.
  #[arg(long)]
  open: bool,
  /// A snapshot instead of a server.
  #[command(subcommand)]
  action: Option<Action>,
}

/// The `the dash` actions besides serving.
#[derive(Debug, Subcommand)]
enum Action {
  /// Write one self-contained HTML file of some runs or a plan.
  #[command(after_long_help = examples!(
    "the dash snapshot --run 3f2a9c1e --out run.html",
    "the dash snapshot --plan plan.demo.zuco1.loso --out plan.html",
  ))]
  Snapshot {
    /// The runs, each a key, a unique prefix, a name, `PLAN#index` or a `keep.<name>` pin.
    #[arg(long, value_name = "RUN", num_args = 1.., required_unless_present = "plan", conflicts_with = "plan")]
    run: Vec<String>,
    /// Every run of this plan: a plan pin's name, or a prefix of its key.
    #[arg(long, value_name = "PLAN")]
    plan: Option<String>,
    /// The file to write.
    #[arg(long, value_name = "FILE")]
    out: PathBuf,
  },
}

/// What `dash snapshot --json` prints.
#[derive(Debug, Serialize)]
struct Written {
  /// The file.
  out: PathBuf,
  /// The `runs.export` artifact that holds it.
  key: Key,
  /// Whether this call made the artifact.
  created: bool,
  /// The file's size in bytes.
  bytes: u64,
  /// The runs it holds.
  runs: Vec<String>,
  /// How many answers of the API it holds.
  answers: usize,
}

/// Serves the dashboard until interrupted, or writes a snapshot.
///
/// # Errors
///
/// The store, the address or the tier cannot be opened; a selection names nothing; a file cannot be written.
pub fn run(cli: &Cli, args: &Args, cancel: &Cancel) -> Result<ExitCode> {
  let store = open_store(cli)?;
  let host = host::info(&store, cancel)?;

  if let Some(Action::Snapshot { run, plan, out }) = &args.action {
    let options = host::options(cli)?;
    let selection = match plan {
      Some(plan) => Selection::Plan(plan.clone()),
      None => Selection::Runs(run.clone()),
    };

    let made = snapshot(&store, host, &options, &selection, out, cancel)?;

    if cli.json {
      emit(&Written {
        out: out.clone(),
        key: made.key,
        created: made.created,
        bytes: made.bytes,
        runs: made.runs,
        answers: made.answers,
      })?;
    } else {
      anstream::println!(
        "{}: {} ({} answers about {} run(s)), artifact {}",
        out.display(),
        human_bytes(made.bytes),
        made.answers,
        made.runs.len(),
        made.key
      );
    }

    return Ok(ExitCode::SUCCESS);
  }

  let mut options = host::options(cli)?;

  if let Some(bind) = args.bind {
    options.bind = bind;
    options.control = bind.is_loopback();
  }

  if let Some(port) = args.port {
    options.port = port;
  }

  if args.control {
    options.control = true;
  }

  if args.no_control {
    options.control = false;
  }

  let dashboard = serve(&store, host, &options)?;

  if cli.json {
    emit(&serde_json::json!({
      "url": dashboard.url(),
      "address": dashboard.address().to_string(),
      "control": options.control,
    }))?;
  } else {
    anstream::println!("serving {} at {}", store.root().display(), dashboard.url());
    anstream::println!(
      "{}; stop with Ctrl-C",
      if options.control {
        "run control is on"
      } else {
        "run control is off"
      }
    );
  }

  if args.open {
    opened(dashboard.url());
  }

  serve_until_cancelled(cancel);

  dashboard.stop().wrap_err("the server did not stop cleanly")?;

  Ok(ExitCode::SUCCESS)
}

/// Returns once `cancel` has fired; the thread sleeps on the token and wakes the moment it is set.
fn serve_until_cancelled(cancel: &Cancel) {
  cancel.wait();
}

/// Asks the system to open `url` in a browser; a failure is said on stderr and never stops the server.
fn opened(url: &str) {
  let program = if cfg!(target_os = "macos") {
    "open"
  } else if cfg!(windows) {
    "explorer"
  } else {
    "xdg-open"
  };

  if let Err(error) = std::process::Command::new(program).arg(url).spawn() {
    anstream::eprintln!("cannot open {url} with {program}: {error}");
  }
}

#[cfg(test)]
mod tests {
  use std::sync::mpsc;
  use std::time::Duration;

  use super::*;

  /// More than any wake needs: the tests assert that the call answers, not how fast.
  const PATIENCE: Duration = Duration::from_secs(30);

  #[test]
  fn serving_stops_at_once_when_already_cancelled() {
    let cancel = Cancel::new();
    cancel.cancel();

    serve_until_cancelled(&cancel);
  }

  #[test]
  fn serving_wakes_when_cancelled_from_another_thread() {
    let cancel = Cancel::new();
    let (sender, answered) = mpsc::channel();

    let waiting = cancel.clone();
    let thread = std::thread::spawn(move || {
      serve_until_cancelled(&waiting);

      sender.send(()).ok();
    });

    assert!(
      answered.recv_timeout(Duration::from_millis(50)).is_err(),
      "nothing has fired the token yet"
    );

    cancel.cancel();

    assert!(
      answered.recv_timeout(PATIENCE).is_ok(),
      "the wait ended when the token fired"
    );

    thread.join().ok();
  }
}
