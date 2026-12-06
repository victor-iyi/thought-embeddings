//! The shared body of `Store.verify_many` and its Task twin.
//!
//! # Examples
//!
//! Shown in use by
//! `tests/store/test_native_store.py::test_verify_many_answers_for_every_key_in_order_past_a_corrupt_or_missing_one`.

use the::store::{Cancel, Key, Store, Verification};

use super::PyKey;
use crate::choice::Choice;

/// One row of `Store.verify_many`: the key, how it passed (`hashed` or `stamped`), or why it did not.
pub(super) type VerifiedRow = (PyKey, Option<Choice<Verification>>, Option<String>);

/// The body of `verify_many` and `start_verify_many`: each key verified, one row each, in the order asked.
pub(super) fn verifying(
  store: Store,
  keys: Vec<Key>,
  force: bool,
) -> impl FnOnce(&Cancel) -> Vec<VerifiedRow> + Send + 'static {
  move |cancel: &Cancel| {
    store
      .verify_many(&keys, force, cancel)
      .into_iter()
      .map(|(key, row)| match row {
        Ok(how) => (PyKey(key), Some(Choice(how)), None),
        Err(error) => (PyKey(key), None, Some(crate::error::with_causes(&error))),
      })
      .collect()
  }
}
