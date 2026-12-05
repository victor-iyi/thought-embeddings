//! `the store push`: it uploads only what the remote tier lacks, then the pins, and is refused without a tier.

use std::fs;

use the::store::Store;

use crate::common::{text, the, the_with};
use crate::{TestResult, publish, the_json};

#[test]
fn push_uploads_only_what_the_remote_lacks() -> TestResult {
  let dir = tempfile::tempdir()?;
  let (root, remote) = (dir.path().join("store"), dir.path().join("remote"));
  fs::create_dir(&remote)?;

  let store = Store::open(&root)?;
  let first_key = publish(&store, 0)?;
  publish(&store, 1)?;
  store.pin("dataset.demo", &first_key.key())?;

  let remote_args = ["--remote", remote.to_str().ok_or("utf-8")?];

  let (ok, first) = the_json(&root, &[&remote_args[..], &["store", "push"]].concat())?;
  assert!(ok);
  assert_eq!(first, serde_json::json!({ "uploaded": 2, "pins": 1 }));
  assert!(
    remote.join("pins").join("dataset.demo").is_file(),
    "a fresh machine finds the dataset by name"
  );

  let again = the(&root, &[&remote_args[..], &["store", "push"]].concat())?;

  assert_eq!(
    text(&again.stdout),
    "uploaded 0 artifacts and 0 pins\n",
    "the remote already holds both, and the pin"
  );

  // The environment variable names the same tier as the flag.
  let output = the_with(&root, &["store", "push"], &[("THE_STORE_REMOTE", remote.as_os_str())])?;
  assert!(output.status.success(), "{}", text(&output.stderr));
  assert_eq!(text(&output.stdout), "uploaded 0 artifacts and 0 pins\n");

  Ok(())
}

#[test]
fn push_without_a_remote_tier_is_refused() -> TestResult {
  let dir = tempfile::tempdir()?;
  let output = the(dir.path(), &["store", "push"])?;

  assert!(!output.status.success(), "pushing nowhere must not read as success");

  assert!(
    text(&output.stderr).contains("THE_STORE_REMOTE"),
    "{}",
    text(&output.stderr)
  );

  Ok(())
}
