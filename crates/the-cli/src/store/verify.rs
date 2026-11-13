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
mod tests {
  use the::store::{BoxError, Cancel, Determinism, Key, Recipe, Store};

  use super::verify_all;

  /// What each test returns: its first error fails it.
  type TestResult = Result<(), Box<dyn std::error::Error>>;

  /// A store holding `count` one-file artifacts, the first one tampered with, and their keys in the order made.
  fn store_with_a_corrupt_artifact(
    count: u32,
  ) -> Result<(tempfile::TempDir, Store, Vec<Key>), Box<dyn std::error::Error>> {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let mut keys = Vec::new();

    for n in 0..count {
      let recipe = Recipe::new("test.verify", the::store::producer!("the-cli/test", 1)).params(&n)?;

      let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| -> Result<(), BoxError> {
        std::fs::write(dir.join("a.txt"), format!("artifact {n}"))?;
        Ok(())
      })?;

      keys.push(artifact.key());

      if n == 0 {
        std::fs::write(artifact.path("a.txt")?, "tampered")?;
      }
    }

    Ok((root, store, keys))
  }

  #[test]
  fn a_cancelled_verify_starts_no_artifact() -> TestResult {
    let (_root, store, keys) = store_with_a_corrupt_artifact(3)?;
    let cancel = Cancel::new();
    cancel.cancel();

    let verified = verify_all(&store, &keys, true, &cancel);

    assert!(
      verified.is_empty(),
      "no artifact is verified once cancelled: {verified:?}"
    );
    assert_eq!(store.status()?.quarantined, 0, "the corrupt artifact was never reached");

    Ok(())
  }

  #[test]
  fn the_rows_are_the_same_on_one_thread_and_on_four() -> TestResult {
    let mut seen = Vec::new();

    for threads in [1, 4] {
      let (_root, store, keys) = store_with_a_corrupt_artifact(6)?;
      let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
      let verified = pool.install(|| verify_all(&store, &keys, true, &Cancel::new()));

      assert_eq!(verified.iter().map(|row| row.key).collect::<Vec<_>>(), keys);

      seen.push(serde_json::to_value(&verified)?);
    }

    assert_eq!(seen[0], seen[1]);
    assert_eq!(seen[0][0]["status"], "corrupt");

    Ok(())
  }

  #[test]
  fn verifying_everything_reports_every_artifact_past_a_corrupt_one() -> TestResult {
    let (_root, store, keys) = store_with_a_corrupt_artifact(3)?;

    let rows = verify_all(&store, &keys, true, &Cancel::new());
    let statuses: Vec<&str> = rows.iter().map(|row| row.status).collect();

    assert_eq!(statuses, ["corrupt", "ok", "ok"]);
    assert_eq!(rows.iter().map(|row| row.key).collect::<Vec<_>>(), keys);

    Ok(())
  }

  #[test]
  fn verifying_everything_quarantines_a_torn_manifest_and_reports_the_rest() -> Result<(), Box<dyn std::error::Error>> {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let mut made = Vec::new();

    for n in 0..2 {
      let recipe = Recipe::new("test.torn", the::store::producer!("the-cli/test", 1)).params(&n)?;

      let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| -> Result<(), BoxError> {
        std::fs::write(dir.join("a.txt"), format!("artifact {n}"))?;
        Ok(())
      })?;

      made.push(artifact);
    }

    let (torn, healthy) = (&made[0], &made[1]);
    let manifest = torn.path("a.txt")?.with_file_name("manifest.json");
    let text = std::fs::read(&manifest)?;
    std::fs::write(&manifest, &text[..50])?;

    let keys = store.keys()?;
    assert_eq!(keys.len(), 2);

    let rows = verify_all(&store, &keys, true, &Cancel::new());
    let status = |key| rows.iter().find(|row| row.key == key).map(|row| row.status);

    assert_eq!(status(torn.key()), Some("corrupt"));
    assert_eq!(status(healthy.key()), Some("ok"));
    assert_eq!(store.status()?.unreadable, 0);
    assert_eq!(store.status()?.quarantined, 1);

    Ok(())
  }
}
