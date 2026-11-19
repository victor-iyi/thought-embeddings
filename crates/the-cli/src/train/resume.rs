//! `the train resume RUN`: starts a stopped or stale run again, as a new attempt that joins its chain, from the spec
//! its newest state records. With `--detach` it starts itself in the background and returns at once: what the
//! dashboard runs to resume a stopped run.

use std::process::{Command, ExitCode, Stdio};

use color_eyre::eyre::{Result, WrapErr as _, bail};
use the::store::{Cancel, Key, Store};
use the::train::RunSpec;

use super::run::train;
use crate::Cli;
use crate::output::emit;

/// `the train resume RUN [--device D] [--detach]`.
#[derive(Debug, clap::Args)]
pub struct Args {
  /// The run: a key, a unique prefix, a name, `PLAN#index` or a `keep.<name>` pin.
  run: String,
  /// The device [default: the one the run was started on, else `THE_DEVICE`, else the first that answers].
  #[arg(long)]
  device: Option<String>,
  /// Start in the background and return at once.
  #[arg(long)]
  detach: bool,
  /// Skip the held-out evaluation after the run finishes.
  #[arg(long)]
  no_eval: bool,
}

/// Resumes the run `args.run` names, here or detached.
///
/// # Errors
///
/// A run this store holds no state of or one that is finished (detached or not), a state whose card holds no spec,
/// and the errors of the run.
pub fn run(cli: &Cli, args: &Args, cancel: &Cancel) -> Result<ExitCode> {
  let store = super::store(cli)?;
  let key = the::runs::list::resolve(&store, &args.run)?;

  // A run that cannot resume is refused here, not by a child whose output nobody reads.
  let spec = recorded(&store, &key)?;

  if args.detach {
    return detach(cli, &store, &key, args);
  }

  train(&store, spec, args.device.as_deref(), !args.no_eval, cli.json, cancel)
}

/// The spec the newest state of `run` records in its card.
///
/// # Errors
///
/// A finished run, a run with no state pinned here, and the library's errors for a state the store lacks or a card
/// with no spec.
fn recorded(store: &Store, run: &Key) -> Result<RunSpec> {
  if store.contains(run) {
    bail!("run {run} is finished: its record is in the store, so there is nothing to resume");
  }

  let Some(spec) = the::train::stopped_spec(store, run)? else {
    bail!(
      "run {run} has no state in this store to resume from: start it with the command that started it, which \
       finds its segments by their keys"
    );
  };

  Ok(spec)
}

/// Starts `the train resume RUN` again in the background, on the same store and tier, and prints its process id.
///
/// # Errors
///
/// The executable cannot be found or started.
fn detach(cli: &Cli, store: &Store, run: &Key, args: &Args) -> Result<ExitCode> {
  let exe = std::env::current_exe().wrap_err("cannot find this executable to start it again")?;
  let mut command = Command::new(exe);

  command
    .arg("--store")
    .arg(store.root())
    .args(["-q", "train", "resume", &run.to_hex()])
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null());

  if let Some(device) = &args.device {
    command.args(["--device", device]);
  }

  if args.no_eval {
    command.arg("--no-eval");
  }

  if cli.remote_asked
    && let Some(tier) = &cli.remote
  {
    command.arg("--remote").arg(tier);
  }

  // The child's stderr is closed, so its log file is the one place a later failure can be read. A Chrome trace is not
  // passed on: the child would overwrite the parent's file.
  if let Some(log) = &cli.log_json {
    command.arg("--log-json").arg(log);
  }

  let child = command.spawn().wrap_err("cannot start the resumed run")?;

  if cli.json {
    emit(&serde_json::json!({ "run": run, "pid": child.id() }))?;
  } else {
    anstream::println!("resuming run {} in process {}", the::runs::pins::id(run), child.id());
  }

  Ok(ExitCode::SUCCESS)
}
