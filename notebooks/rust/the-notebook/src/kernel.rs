//! A notebook's deliberate stop: [`stop`] ends the cell's process with one line, and [`must`] stops on an error.

use std::fmt::Display;

/// The exit status of a cell's process that [`stop`] ended.
pub const STOP_STATUS: i32 = 1;

/// The one line [`stop`] writes for `why`.
///
/// # Examples
///
/// ```
/// assert_eq!(the_notebook::kernel::stop_line("no such run"), "STOP: no such run");
/// ```
#[must_use]
pub fn stop_line(why: &str) -> String {
  format!("STOP: {why}")
}

// A kernel prints a failed `?` or a panic and runs the next cell all the same, and a headless run then ends as a
// success. The end of the cell's process is the one thing every front end stops on.
/// Stops the notebook here: writes `why` as one line on the cell's error stream and ends the cell's process, so no
/// later cell runs on what this one did not make.
///
/// # Examples
///
/// ```no_run
/// the_notebook::stop("the plan has no such run: change the first cell");
/// ```
pub fn stop(why: impl AsRef<str>) -> ! {
  eprintln!("{}", stop_line(why.as_ref()));
  std::process::exit(STOP_STATUS)
}

/// The value of `result`, or the notebook stopped ([`stop`]) with the error's own text.
///
/// # Examples
///
/// ```
/// let seven = the_notebook::must(Ok::<_, String>(7));
///
/// assert_eq!(seven, 7);
/// ```
pub fn must<T, E: Display>(result: Result<T, E>) -> T {
  result.unwrap_or_else(|error| stop(error.to_string()))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_stop_is_one_line_that_opens_with_its_mark_and_a_value_that_is_there_passes_through() {
    assert_eq!(stop_line("stopped on purpose"), "STOP: stopped on purpose");
    assert_eq!(must(Ok::<_, String>(7)), 7);
  }
}
