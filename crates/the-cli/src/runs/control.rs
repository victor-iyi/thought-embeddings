//! `the runs pause|resume|stop|seal RUN`: a request written into the run's live folder, answered by its trainer in
//! `status.json`. Each finishes the update in flight first: nothing stops inside one.

use std::process::ExitCode;
use std::time::Duration;

use color_eyre::eyre::Result;
use the::runs::control::Request;
use the::store::Store;

use crate::output::emit;

/// `the runs pause|resume|stop|seal RUN [--wait SECS]`.
#[derive(Debug, clap::Args)]
pub struct Args {
  /// The run: a key, a unique prefix, a name, `PLAN#index` or a `keep.<name>` pin.
  run: String,
  /// Seconds to wait for the trainer to answer; an update in flight is finished first.
  #[arg(long, default_value_t = 120, value_name = "SECS")]
  wait: u64,
}

/// Sends `request` to the run's trainer and prints the state it answered with.
///
/// # Errors
///
/// An unknown run, a run no trainer holds, and a trainer that did not answer in time.
pub fn send(store: &Store, args: &Args, request: Request, json: bool) -> Result<ExitCode> {
  let key = the::runs::list::resolve(store, &args.run)?;
  let answered = the::runs::request(store, &key, request, Duration::from_secs(args.wait))?;

  if json {
    emit(&serde_json::json!({
      "run": key,
      "request": request,
      "id": answered.id,
      "state": answered.state,
    }))?;
  } else {
    anstream::println!(
      "{request:?} of run {}: answered, the run is {}",
      the::runs::pins::id(&key),
      answered.state
    );
  }

  Ok(ExitCode::SUCCESS)
}
