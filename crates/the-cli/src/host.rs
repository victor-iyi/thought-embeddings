//! What the process needs around a command: the exit statuses, the telemetry guard and its release, the interrupt
//! handler, the error report, and the store the command line names.

use std::io::IsTerminal as _;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use color_eyre::config::{HookBuilder, Theme};
use color_eyre::eyre::{Result, WrapErr as _};
use the::store::{Cancel, DirTier, Store};
use the::telemetry;

use crate::{Cli, ColorArg};

/// The exit status of a run stopped by Ctrl-C (SIGINT) or SIGTERM, as shells report a SIGINT death (128 + 2).
pub(super) const INTERRUPTED: u8 = 130;

// Distinct from 1 (a command that ran and failed), so a script can tell "not yet" from "broken".
/// The exit status of a subcommand whose phase is not built yet.
pub(super) const NOT_BUILT: u8 = 2;

/// The variable naming the remote tier when `--remote` is not given; read through [`the::store::env_var`], so the
/// workspace's `.env` can set it.
pub(super) const REMOTE_ENV: &str = "THE_STORE_REMOTE";

// Long enough for a busy disk to take the last block of the log, short enough that "exits at once" stays true.
/// The longest a second interrupt waits for the log files before the process exits.
pub(super) const LAST_FLUSH: Duration = Duration::from_secs(2);

/// The telemetry guard, where the interrupt handler can reach it: a hard exit drops it first, flushing the files.
pub(super) static TELEMETRY: Mutex<Option<telemetry::Guard>> = Mutex::new(None);

/// Takes the telemetry guard out of [`TELEMETRY`]; dropping what it returns flushes the JSON log and the trace.
///
/// Returns `None` once the guard has been taken. So the files are flushed once, by whichever path gets there first:
/// the end of `main`, or a second interrupt. A poisoned lock is recovered, not propagated: flushing must not panic.
fn release_telemetry() -> Option<telemetry::Guard> {
  TELEMETRY.lock().unwrap_or_else(PoisonError::into_inner).take()
}

/// Releases the telemetry guard when `main` returns, by any path; it holds nothing itself.
pub(super) struct ReleaseTelemetry;

impl Drop for ReleaseTelemetry {
  fn drop(&mut self) {
    drop(release_telemetry());
  }
}

// A second interrupt flushes the JSON log and closes the Chrome trace (milliseconds) before it exits, so the events
// that explain the interrupt are not lost; an event emitted while that flush runs may still be. The flush is given
// `LAST_FLUSH` and no longer: a log whose sink has stalled must not keep the process from exiting.
/// What one interrupt does: the first asks running jobs to stop at their next checkpoint, a later one exits at once.
///
/// The first cancels `cancel`, the token every job of this run polls, and logs a warning. A later one releases the
/// telemetry guard, waiting at most [`LAST_FLUSH`] for the files, and exits with [`INTERRUPTED`].
fn interrupted(cancel: &Cancel) {
  if cancel.is_cancelled() {
    if let Some(guard) = release_telemetry() {
      let _flushed = guard.release_within(LAST_FLUSH);
    }

    std::process::exit(i32::from(INTERRUPTED));
  }

  cancel.cancel();

  // Named for what happened, not for this module: a log line and a `THE_LOG` filter both say `the::interrupt`.
  tracing::warn!(
    target: "the::interrupt",
    "interrupted: stopping at the next checkpoint (interrupt again to exit now)"
  );
}

// SIGHUP is left alone on purpose. `nohup` starts a program with SIGHUP ignored, and a handler would replace that, so
// a run the user asked to survive a hangup would be cancelled by one. Without `nohup` a hangup ends the process at
// once, as it does any program; the store recovers from that as from any crash, and a rerun does only the rest.
/// Ctrl-C (SIGINT) or SIGTERM once asks running jobs to stop at their next checkpoint; a second time exits at once.
///
/// One thread waits for the two signals for the life of the process and runs [`interrupted`] for each. It keeps a
/// clone of `cancel`, the token every job of this run polls. No other signal is touched: SIGHUP keeps the disposition
/// the process was started with.
///
/// # Errors
///
/// An error naming the handler if the OS refuses a signal or the thread cannot be started.
#[cfg(unix)]
pub(super) fn install_interrupt(cancel: &Cancel) -> Result<()> {
  use signal_hook::consts::{SIGINT, SIGTERM};
  use signal_hook::iterator::Signals;

  let cancel = cancel.clone();
  let mut signals = Signals::new([SIGINT, SIGTERM]).wrap_err("cannot install the interrupt handler")?;

  std::thread::Builder::new()
    .name("the interrupt".to_owned())
    .spawn(move || {
      for _ in signals.forever() {
        interrupted(&cancel);
      }
    })
    .wrap_err("cannot start the interrupt handler's thread")?;

  Ok(())
}

/// Ctrl-C (or a console close) once asks running jobs to stop at their next checkpoint; a second time exits at once.
///
/// The handler keeps a clone of `cancel`, the token every job of this run polls, and runs [`interrupted`] each time.
///
/// # Errors
///
/// An error naming the handler if one is already installed in this process or the OS refuses it.
#[cfg(not(unix))]
pub(super) fn install_interrupt(cancel: &Cancel) -> Result<()> {
  let cancel = cancel.clone();

  ctrlc::set_handler(move || interrupted(&cancel)).wrap_err("cannot install the interrupt handler")
}

/// Installs `color-eyre`'s report for errors that end `main`, coloured as `--color` asks for stderr.
///
/// `auto` colours the report only when stderr is a terminal and `NO_COLOR` is unset.
///
/// # Errors
///
/// An error if a report hook is already installed in this process.
pub(super) fn install_error_report(color: ColorArg) -> Result<()> {
  let colored = telemetry::Color::from(color).resolve(std::io::stderr().is_terminal());

  HookBuilder::default()
    .theme(if colored { Theme::dark() } else { Theme::new() })
    .display_env_section(false)
    .install()
}

/// Opens the store the command line names (`--store`, else [`default_root`]), with `--remote` as its remote tier.
///
/// # Errors
///
/// An error if no default root can be found (a relative `THE_STORE`, say), the store cannot be opened or created, or
/// the remote is not an existing directory given by absolute path.
///
/// [`default_root`]: the::store::default_root
pub(super) fn open_store(cli: &Cli) -> Result<Store> {
  let store = open_local_store(cli)?;

  Ok(match &cli.remote {
    Some(remote) => store.with_remote(DirTier::open(remote)?),
    None => store,
  })
}

/// Opens the local store the command line names (`--store`, else [`default_root`]), with no remote tier whatever
/// `--remote` says.
///
/// # Errors
///
/// An error if no default root can be found (a relative `THE_STORE`, say) or the store cannot be opened or created.
///
/// [`default_root`]: the::store::default_root
pub(super) fn open_local_store(cli: &Cli) -> Result<Store> {
  let root = match &cli.store {
    Some(root) => root.clone(),
    None => the::store::default_root()?,
  };

  Ok(Store::open(root)?)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn the_telemetry_guard_is_released_once() {
    *TELEMETRY.lock().unwrap_or_else(PoisonError::into_inner) = Some(telemetry::Guard::default());

    assert!(
      release_telemetry().is_some(),
      "the interrupt handler can take the guard"
    );

    assert!(release_telemetry().is_none(), "and nothing is dropped twice");
  }
}
