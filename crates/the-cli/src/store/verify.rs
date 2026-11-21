//! `the store verify`: checks every named artifact, carrying on past a failure, and gives one row for each.

use serde::Serialize;
use the::store::{Cancel, Key, Store, StoreError, Verification};

/// One artifact's verification result, as `the store verify` prints it.
#[derive(Debug, Serialize)]
pub(super) struct Verified {
  /// The artifact verified.
  pub(super) key: Key,
  /// `ok`, `corrupt` (and quarantined) or `error` (an I/O failure, or no such artifact; nothing is moved).
  pub(super) status: &'static str,
  /// How an `ok` artifact was checked (every file hashed, or stamps trusted); `None` otherwise.
  pub(super) verification: Option<Verification>,
  /// Why a `corrupt` or `error` artifact failed; `None` when it is `ok`.
  pub(super) error: Option<String>,
}

impl Verified {
  /// The row for `key`, from what verifying it returned.
  fn new(key: Key, result: Result<Verification, StoreError>) -> Self {
    match result {
      Ok(how) => Self {
        key,
        status: "ok",
        verification: Some(how),
        error: None,
      },
      Err(error) => Self {
        key,
        status: if matches!(error, StoreError::Corrupt { .. }) {
          "corrupt"
        } else {
          "error"
        },
        verification: None,
        error: Some(error.to_string()),
      },
    }
  }
}

// The store checks the artifacts side by side and takes no lock for it, so a store of many small artifacts is not
// left waiting on one core's system calls.
/// Verifies every key, carrying on past failures, so one corrupt artifact never hides the state of the rest.
///
/// [`Store::verify_many`] does the work: artifacts are verified several at a time, and rows come back in the order of
/// `keys`, whatever the thread count. With `force`, every file is hashed even when its stamp says it is unchanged. A
/// corrupt artifact is quarantined by the store itself.
///
/// Once `cancel` is set, no further artifact is started: the rows of those already verified come back, the others
/// are left out.
pub(super) fn verify_all(store: &Store, keys: &[Key], force: bool, cancel: &Cancel) -> Vec<Verified> {
  store
    .verify_many(keys, force, cancel)
    .into_iter()
    .filter(|(_, result)| !matches!(result, Err(StoreError::Cancelled)))
    .map(|(key, result)| Verified::new(key, result))
    .collect()
}

#[cfg(test)]
mod tests;
