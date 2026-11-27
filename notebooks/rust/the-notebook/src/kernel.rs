//! A Rust notebook's kernel: its one context ([`open`]) and a notebook's deliberate stop ([`stop`], [`must`]).

use std::fmt::Display;
use std::sync::{Mutex, PoisonError};

use the::compute::ComputeError;

use crate::context::Context;
use crate::error::{NbError, NbResult};

// Leaked once, so a cell can keep `&'static Context` for the cells after it. evcxr links its dependencies statically
// into each cell's library, so each cell that calls `open` has its own copy of this static: the context a cell kept
// is the one later cells use, and a cell run again opens an equal one (its own copy of the compute runtime is fresh,
// so that open does not fail). evcxr's `:allow_static_linking 0` would share one copy, but does not build this
// crate's dependency tree.
/// The context [`open`] made, once per loaded copy of this crate.
static OPENED: Mutex<Option<&'static Context>> = Mutex::new(None);

/// The session's context: opened from the environment by the first call, the same one on every later call in the
/// same compiled cell or program.
///
/// Keep it (`let book = nb::must(nb::open());`) and use `book` in later cells. Under evcxr a cell run again opens an
/// equal context on the same store and device without an error. A failed open is not kept, so the next call tries
/// again.
///
/// # Errors
///
/// As [`Context::open`]; a backend this build lacks is [`NbError::Stop`] with the set-up command that builds it in.
pub fn open() -> NbResult<&'static Context> {
  let mut opened = OPENED.lock().unwrap_or_else(PoisonError::into_inner);

  if let Some(context) = *opened {
    return Ok(context);
  }

  let context: &'static Context = Box::leak(Box::new(Context::open().map_err(with_the_kernels_fix)?));
  *opened = Some(context);

  Ok(context)
}

// The library's message names a cargo command for the workspace's own build, which leaves a kernel as it was.
/// `error`, with a backend this build lacks answered by the command that builds the kernel with it.
fn with_the_kernels_fix(error: NbError) -> NbError {
  let NbError::Compute(compute) = &error else {
    return error;
  };
  let ComputeError::NotCompiled { backend, feature } = &**compute else {
    return error;
  };

  NbError::Stop(format!(
    "the `{}` backend is not built into this kernel: run `notebooks/kernel/setup.sh --features {feature}` in a \
     terminal, then restart the kernel",
    backend.name()
  ))
}

/// The exit status of a cell's process that [`stop`] ended.
pub const STOP_STATUS: i32 = 1;

/// The one line [`stop`] writes for `why`.
#[must_use]
pub fn stop_line(why: &str) -> String {
  format!("STOP: {why}")
}

// A kernel prints a failed `?` or a panic and runs the next cell all the same, and a headless run then ends as a
// success. The end of the cell's process is the one thing every front end stops on.
/// Stops the notebook here: writes `why` as one line on the cell's error stream and ends the cell's process, so no
/// later cell runs on what this one did not make.
pub fn stop(why: impl AsRef<str>) -> ! {
  eprintln!("{}", stop_line(why.as_ref()));

  std::process::exit(STOP_STATUS)
}

/// The value of `result`, or the notebook stopped ([`stop`]) with the error's own text:
/// `let book = nb::must(nb::open());`.
pub fn must<T, E: Display>(result: Result<T, E>) -> T {
  result.unwrap_or_else(|error| stop(error.to_string()))
}

#[cfg(test)]
mod tests {
  use the::compute::Backend;

  use super::*;

  #[test]
  fn a_stop_is_one_line_that_opens_with_its_mark_and_a_value_that_is_there_passes_through() {
    assert_eq!(stop_line("stopped on purpose"), "STOP: stopped on purpose");
    assert_eq!(must(Ok::<_, NbError>(7)), 7);
  }

  #[test]
  fn a_backend_the_kernel_lacks_is_answered_by_the_kernels_own_set_up_and_other_errors_pass_through() {
    let lacking = NbError::from(ComputeError::NotCompiled {
      backend: Backend::Cuda,
      feature: "cuda",
    });
    let other = NbError::from(ComputeError::NoDevice("metal:1".to_owned()));

    assert_eq!(
      with_the_kernels_fix(lacking).to_string(),
      "the `cuda` backend is not built into this kernel: run `notebooks/kernel/setup.sh --features cuda` in a \
       terminal, then restart the kernel"
    );
    assert_eq!(with_the_kernels_fix(other).to_string(), "no such device: metal:1");
  }

  #[test]
  fn a_refusal_kept_as_an_error_reads_as_its_sentence_alone_in_both_forms() {
    let refused = NbError::Stop("stopped on purpose".to_owned());

    assert_eq!(refused.to_string(), "stopped on purpose");
    assert_eq!(format!("{refused:?}"), "stopped on purpose");
  }
}
