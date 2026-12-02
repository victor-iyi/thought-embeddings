//! `the train resume RUN`: starts a stopped or stale run again, as a new attempt that joins its chain, from the spec
//! its newest state records, and evaluates it on its held-out subject once it finishes only when its start asked for
//! that. With `--detach` it starts itself in the background and returns at once: what the dashboard runs to resume a
//! stopped run.
//!
//! # Examples
//!
//! [`run`] shows the command lines.

use std::process::{Command, ExitCode, Stdio};

use color_eyre::eyre::{Result, WrapErr as _, bail, eyre};
use the::store::{Cancel, Key, Store};
use the::train::host::Resumable;
use the::train::recipe::DeviceName;

use super::run::{Eval, Headline, train};
use crate::Cli;
use crate::closed::device;
use crate::output::emit;
use crate::report::Hint as _;

/// `the train resume RUN [--device D] [--detach]`.
#[derive(Debug, clap::Args)]
pub struct Args {
  /// The run: a key, a unique prefix, a name, `PLAN#index` or a `keep.<name>` pin.
  run: String,
  /// The device, as `the devices ls` names it [default: the one the run was started on, else `THE_DEVICE`, else the
  /// first that answers].
  #[arg(long, value_parser = device::<DeviceName>())]
  device: Option<DeviceName>,
  /// Start in the background and return at once.
  #[arg(long)]
  detach: bool,
  /// Skip the held-out evaluation after the run finishes, and record that for later resumes [default: evaluate only
  /// when the run's start did, as its newest state records].
  #[arg(long)]
  no_eval: bool,
  /// How the printed headline reads a reader gallery.
  #[command(flatten)]
  headline: Headline,
}

/// Resumes the run `args.run` names, here or detached.
///
/// The run is evaluated on its held-out subject once it finishes when its newest state records that its start asked
/// for it and `--no-eval` is not given: the flag can only skip an evaluation, and the new attempt's states record the
/// skip. Without the flag nobody (the dashboard included) needs to know what the start chose.
///
/// # Errors
///
/// A run this store holds no state of or one that is finished (detached or not), a state whose card holds no spec,
/// and the errors of the run.
///
/// # Examples
///
/// ```text
/// the train resume demo-run                  # evaluated once finished only if its start was
/// the train resume demo-run --no-eval        # never evaluated, and later resumes skip it too
/// the train resume demo-run --detach         # in the background, as the dashboard starts it
/// ```
pub fn run(cli: &Cli, args: &Args, cancel: &Cancel) -> Result<ExitCode> {
  let store = super::store(cli)?;
  let key = the::runs::list::resolve(&store, &args.run)?;

  // A run that cannot resume is refused here, not by a child whose output nobody reads.
  let resumable = recorded(&store, &key)?;

  if args.detach {
    return detach(cli, &store, &key, args);
  }

  let evaluate = resumable.evaluates(args.no_eval);

  train(
    &store,
    resumable.spec,
    args.device.as_ref(),
    Eval::of(evaluate, args.headline.gallery_readings),
    cli.json,
    cancel,
  )
}

/// The spec and the evaluation choice the newest state of `run` records in its card.
///
/// # Errors
///
/// A finished run, a run with no state pinned here, and the library's errors for a state the store lacks or a card
/// with no spec.
///
/// # Examples
///
/// [`run`] refuses through it before anything trains; the test
/// `train_resume_of_a_run_started_with_no_eval_does_not_evaluate_it` in `tests/train.rs` resumes a run whose state
/// records `--no-eval`.
fn recorded(store: &Store, run: &Key) -> Result<Resumable> {
  if store.contains(run) {
    let id = the::runs::pins::id(run);

    return Err(eyre!(
      "run {run} is finished: its record is in the store, so there is nothing to resume"
    ))
    .hint(format!(
      "`the embed {id}` embeds with it, and `the weights export {id}` writes its weights"
    ));
  }

  let Some(resumable) = the::train::host::resumable(store, run)? else {
    bail!(
      "run {run} has no state in this store to resume from: start it with the command that started it, which \
       finds its segments by their keys"
    );
  };

  Ok(resumable)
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
    command.arg("--device").arg(device.as_str());
  }

  if args.no_eval {
    command.arg("--no-eval");
  }

  // The child's headline goes to its log: it reads the gallery as this command was asked to.
  command
    .arg("--gallery-readings")
    .arg(args.headline.gallery_readings.name());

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
