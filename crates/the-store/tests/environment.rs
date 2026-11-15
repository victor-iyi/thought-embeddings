//! The registered defaults sit beneath the process environment: the first registration wins, the process always wins.

use std::ffi::OsString;

use the_store::{env_var, set_env_defaults};

/// A name no environment sets, so only the registered default can answer it.
const ONLY_DEFAULTED: &str = "THE_TEST_ENVIRONMENT_ONLY_DEFAULTED";

#[test]
fn defaults_fill_only_what_the_process_lacks_and_register_once() {
  let path = env_var("PATH").expect("the test process has a PATH");

  assert!(set_env_defaults([
    (ONLY_DEFAULTED.to_owned(), "/from/file".to_owned()),
    ("PATH".to_owned(), "/not/the/path".to_owned()),
  ]));

  assert_eq!(env_var(ONLY_DEFAULTED), Some(OsString::from("/from/file")));
  assert_eq!(env_var("PATH"), Some(path), "the process's value wins");

  assert!(
    !set_env_defaults([(ONLY_DEFAULTED.to_owned(), "/second".to_owned())]),
    "a second registration is refused"
  );

  assert_eq!(env_var(ONLY_DEFAULTED), Some(OsString::from("/from/file")));
}
