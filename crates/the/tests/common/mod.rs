//! One test, run again in a child process of its own test binary.
//!
//! A process has one environment, one working directory and one global `tracing` subscriber. A test that needs its
//! own starts its test binary again with only that test selected, and runs its body there. So no test sets a variable
//! or a directory another test can see, and none needs the unsafe `set_var`.
//!
//! A test that uses it has two halves:
//!
//! ```ignore
//! #[test]
//! fn the_promise_under_test() -> TestResult {
//!   if is_child() {
//!     // The body: runs in the child, with the environment the parent chose.
//!     return Ok(());
//!   }
//!
//!   let mut command = child("the_promise_under_test")?;
//!   command.env("THE_LOG", "warn");
//!
//!   passes(command, "the_promise_under_test")
//! }
//! ```

use std::process::Command;

/// What each test returns: its first error fails it.
pub type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Set in a child process: the test runs its body there instead of starting a child.
const CHILD: &str = "THE_TEST_CHILD";

/// Whether this process is a child started from [`child`], where the calling test runs its body.
pub fn is_child() -> bool {
  std::env::var_os(CHILD).is_some()
}

/// This test binary again, set to run the test `name` alone, as a child.
///
/// `name` is the calling test's function name; the child selects it exactly. The caller adds the environment and the
/// working directory the test needs, then hands the command to [`passes`].
///
/// # Errors
///
/// An I/O error if the path of this test binary cannot be found.
pub fn child(name: &str) -> std::io::Result<Command> {
  let mut command = Command::new(std::env::current_exe()?);

  command
    .args([name, "--exact", "--nocapture", "--test-threads=1"])
    .env(CHILD, "1");

  Ok(command)
}

/// Runs `command`, a [`child`] for the test `name`, and requires that the test ran there and passed.
///
/// # Errors
///
/// An I/O error if the child cannot be started.
///
/// # Panics
///
/// If the child failed, or ran no test named `name`: a mistyped name would otherwise pass by running nothing.
pub fn passes(mut command: Command, name: &str) -> TestResult {
  let output = command.output()?;

  let (stdout, stderr) = (
    String::from_utf8_lossy(&output.stdout),
    String::from_utf8_lossy(&output.stderr),
  );

  assert!(output.status.success(), "child {name} failed:\n{stdout}\n{stderr}");
  assert!(stdout.contains("1 passed"), "the child ran {name}:\n{stdout}");

  Ok(())
}
