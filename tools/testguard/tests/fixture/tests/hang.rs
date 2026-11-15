//! A test that sleeps for ten minutes when `FIXTURE_HANG` is set, to give the kill timeout something to kill.

use std::time::Duration;

#[test]
fn the_hang_sleeps_when_the_environment_says_so() {
  if std::env::var_os("FIXTURE_HANG").is_some() {
    std::thread::sleep(Duration::from_secs(600));
  }
}
