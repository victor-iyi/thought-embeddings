//! What a host reads from a stopped run's newest state to start it again: the spec, and whether its start asked for
//! the held-out evaluation.
//!
//! # Examples
//!
//! [`resumable`] reads it and [`Resumable::evaluates`] answers the host; both carry a doctest.

use serde_json::Value;
use the_runs::artifacts::{CARD, read_json};
use the_runs::pins::Pin;
use the_store::{Key, Store};

use crate::contrastive::{ContrastiveError, card_field};
use crate::error::TrainError;
use crate::keys::RunSpec;
use crate::lifecycle::EVALUATE_FIELD;

/// What a stopped run's newest state records for a host that starts it again.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # let root = tempfile::tempdir()?;
/// # let store = the_store::Store::open(root.path())?;
/// # let key: the_store::Key = "0".repeat(64).parse()?;
/// // A host that resumes a run evaluates it as its start asked, unless told not to now.
/// if let Some(resumable) = the_train::host::resumable(&store, &key)? {
///   let _evaluate = resumable.evaluates(false);
/// }
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Resumable {
  /// The spec, its `[exec]` the one the run was started with.
  pub spec: RunSpec,
  /// Whether the host that started the run evaluates it on its held-out subject once it finishes.
  pub evaluate: bool,
}

impl Resumable {
  /// Whether the host that resumes the run evaluates it: as its start asked, unless `no_eval` says not to now.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// # let root = tempfile::tempdir()?;
  /// # let store = the_store::Store::open(root.path())?;
  /// # let key: the_store::Key = "0".repeat(64).parse()?;
  /// if let Some(resumable) = the_train::host::resumable(&store, &key)? {
  ///   assert!(!resumable.evaluates(true), "`--no-eval` on resume skips the evaluation the start asked for");
  /// }
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub const fn evaluates(&self, no_eval: bool) -> bool {
    self.evaluate && !no_eval
  }
}

/// What the newest state of `run` records for starting it again; `None` when this store pins no state of it.
///
/// A host that resumes the run evaluates it when [`Resumable::evaluates`] holds and hands the same value to
/// [`Lifecycle::with_evaluate`](crate::lifecycle::Lifecycle::with_evaluate), so the states the new attempt seals
/// record it too.
///
/// # Errors
///
/// [`ContrastiveError::Record`] for a state that is pinned but not in the store, or whose card holds no spec that
/// reads or an evaluation choice that is not a bool; the errors of reading the card.
///
/// # Examples
///
/// ```
/// use the_store::{Key, Store};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let key: Key = "0".repeat(64).parse()?;
///
/// assert!(the_train::host::resumable(&store, &key)?.is_none(), "an empty store holds no state");
/// # Ok(())
/// # }
/// ```
pub fn resumable(store: &Store, run: &Key) -> Result<Option<Resumable>, TrainError> {
  let Some(state) = store.pinned(&Pin::Last.name(run))? else {
    return Ok(None);
  };

  let artifact = store.get(&state)?.ok_or_else(|| ContrastiveError::Record {
    key: *run,
    reason: format!("its newest state {state} is pinned but not in the store"),
  })?;
  let card: Value = read_json(&artifact, CARD)?;

  Ok(Some(recorded(&card, *run)?))
}

/// The [`Resumable`] a state's `card` records; `run` names the run in the refusal.
///
/// # Errors
///
/// [`ContrastiveError::Record`] naming the field when the card holds no spec that reads, or an evaluation choice that
/// is not a bool.
///
/// # Examples
///
/// The test `a_state_records_the_choice_and_one_written_before_it_was_recorded_evaluates` below shows each case;
/// [`resumable`] reads a card through it.
fn recorded(card: &Value, run: Key) -> Result<Resumable, ContrastiveError> {
  let spec = card_field(card, run, "spec")?;

  // A state written before the choice was recorded holds no field, and those runs were always evaluated.
  let evaluate = match card.get(EVALUATE_FIELD) {
    None => true,
    Some(value) => value.as_bool().ok_or_else(|| ContrastiveError::Record {
      key: run,
      reason: format!("its card's `{EVALUATE_FIELD}` is {value}, not a bool"),
    })?,
  };

  Ok(Resumable { spec, evaluate })
}

#[cfg(test)]
mod tests {
  use serde_json::json;
  use the_store::Key;

  use super::recorded;
  use crate::lifecycle::EVALUATE_FIELD;
  use crate::testing::{DEMO_RECIPE, scratch_spec};

  type TestResult = Result<(), Box<dyn std::error::Error>>;

  /// A state's card for `spec`, with `evaluate` when given.
  ///
  /// # Examples
  ///
  /// `a_state_records_the_choice_and_one_written_before_it_was_recorded_evaluates` reads each case through it.
  fn card(spec: &crate::keys::RunSpec, evaluate: Option<bool>) -> serde_json::Value {
    let mut card = json!({ "name": spec.name(), "spec": spec, "unit": 3 });

    if let Some(evaluate) = evaluate {
      card[EVALUATE_FIELD] = json!(evaluate);
    }

    card
  }

  #[test]
  fn a_state_records_the_choice_and_one_written_before_it_was_recorded_evaluates() -> TestResult {
    let root = the_view::testing::tempdir()?;
    let store = the_store::Store::open(root.path().join("store"))?;
    the_view::testing::cap_readers(&store, "demo")?;
    let spec = scratch_spec(
      &store,
      "demo",
      &["listen", "read"],
      crate::Recipe::parse(DEMO_RECIPE)?,
      0,
      1,
    )?;
    let run = Key::from(blake3::hash(b"run"));

    let old = recorded(&card(&spec, None), run)?;

    assert!(old.evaluate, "a card with no field evaluates, as every run did before");
    assert_eq!(old.spec, spec);
    assert!(!recorded(&card(&spec, Some(false)), run)?.evaluate);

    let evaluated = recorded(&card(&spec, Some(true)), run)?;

    assert!(evaluated.evaluate);
    assert!(evaluated.evaluates(false), "resumed as its start asked");
    assert!(
      !evaluated.evaluates(true),
      "`--no-eval` on resume skips the evaluation its start asked for"
    );

    let refusal = |card: serde_json::Value| recorded(&card, run).err().map(|error| error.to_string());
    let mut no_spec = json!({});
    no_spec[EVALUATE_FIELD] = json!(false);
    let mut wrong = card(&spec, None);
    wrong[EVALUATE_FIELD] = json!("yes");

    assert!(
      refusal(no_spec).is_some_and(|text| text.contains("`spec`")),
      "a card with no spec is refused, naming the field"
    );
    assert!(
      refusal(json!({ "spec": 3 })).is_some_and(|text| text.contains("`spec`")),
      "a spec that does not read is refused, naming the field"
    );
    assert!(
      refusal(wrong).is_some_and(|text| text.contains(&format!("`{EVALUATE_FIELD}`"))),
      "a choice that is not a bool is refused, naming the field"
    );

    Ok(())
  }
}
