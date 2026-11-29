//! Unit tests of the store's errors: what each message says, what it carries, and what building one costs.

use std::error::Error as _;

use super::*;

#[test]
fn io_and_json_errors_name_their_path_and_keep_their_source() {
  let error = io("/some/file")(std::io::Error::new(std::io::ErrorKind::NotFound, "gone"));
  assert_eq!(error.to_string(), "cannot read or write /some/file");
  assert_eq!(WithCauses(&error).to_string(), "cannot read or write /some/file: gone");
  assert!(error.source().is_some_and(|source| source.to_string() == "gone"));

  let parse = serde_json::from_str::<u32>("x").map(|_| ()).map_err(json("/m.json"));
  let Err(error) = parse else { panic!("x is not JSON") };

  assert_eq!(error.to_string(), "cannot read or write /m.json as JSON");
  assert!(error.source().is_some());
}

/// A path that counts how often it is looked at.
struct Watched<'a>(&'a std::cell::Cell<usize>);

impl AsRef<Path> for Watched<'_> {
  fn as_ref(&self) -> &Path {
    self.0.set(self.0.get() + 1);

    Path::new("/watched")
  }
}

#[test]
fn the_path_is_not_touched_until_there_is_an_error_to_carry_it() {
  let looks = std::cell::Cell::new(0);

  let fine: Result<u8, StoreError> = Ok::<u8, std::io::Error>(1).map_err(io(Watched(&looks)));
  assert!(fine.is_ok());

  let parsed: Result<u8, StoreError> = serde_json::from_str::<u8>("1").map_err(json(Watched(&looks)));
  assert!(parsed.is_ok());

  assert_eq!(looks.get(), 0, "success costs no path");

  let failed: Result<u8, StoreError> = Err(std::io::Error::other("no")).map_err(io(Watched(&looks)));

  assert!(matches!(failed, Err(StoreError::Io { path, .. }) if path == Path::new("/watched")));
  assert_eq!(looks.get(), 1, "an error copies it once");
}

#[test]
fn a_store_error_crosses_threads_and_boxes_into_a_producer_error() {
  fn send_sync<T: Send + Sync + 'static>() {}
  send_sync::<StoreError>();

  let boxed: BoxError = StoreError::Cancelled.into();
  assert_eq!(boxed.to_string(), "cancelled");
  assert!(boxed.downcast::<StoreError>().is_ok());
}

#[test]
fn another_manifest_format_is_named_beside_the_one_this_build_reads() {
  let key = Key::from_bytes([0xab; 32]);
  let error = StoreError::ManifestFormat { key, found: 2 };

  assert_eq!(
    error.to_string(),
    format!("artifact {key} has manifest format 2, but this build reads only format {FORMAT}")
  );

  assert!(error.to_string().ends_with("reads only format 1"), "{error}");
}

#[test]
fn a_lost_claim_names_the_owner_the_name_and_who_holds_it_now() {
  let lost = |holder: Option<&str>| StoreError::ClaimLost {
    name: "run.x".to_owned(),
    owner: "worker-a".to_owned(),
    holder: holder.map(str::to_owned),
  };

  assert_eq!(
    lost(Some("worker-b")).to_string(),
    r#"worker-a no longer holds the claim on "run.x": worker-b does"#
  );
  assert!(lost(None).to_string().ends_with(": no one does"));
  assert!(lost(Some("")).to_string().ends_with(": an owner not yet written does"));
  assert!(
    lost(None).source().is_none(),
    "the tier answered: no I/O error lies under it"
  );
}

#[test]
fn a_claim_without_an_owner_names_the_claim_it_was_for() {
  let error = StoreError::EmptyClaimOwner {
    name: "run.x".to_owned(),
  };

  assert_eq!(
    error.to_string(),
    r#"the claim on "run.x" names no owner; give each worker a name of its own, never an empty one"#
  );
}

#[test]
fn a_message_wrapped_in_the_source_reads_as_one_sentence() {
  assert_eq!(
    StoreError::NoDefaultRoot.to_string(),
    concat!(
      "no store folder given: run inside a thought-embeddings workspace (its res/store is the default), ",
      "name a folder, or set THE_STORE to an absolute path"
    )
  );
}
