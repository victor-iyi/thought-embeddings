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

/// A link of an error chain with a message of its own and the link under it.
#[derive(Debug)]
struct Link {
  /// What this link says.
  message: &'static str,
  /// The link under it.
  cause: Option<Box<Link>>,
}

impl std::fmt::Display for Link {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.write_str(self.message)
  }
}

impl std::error::Error for Link {
  fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
    self.cause.as_deref().map(|cause| cause as _)
  }
}

/// A chain of links, outermost first.
fn chain(messages: &[&'static str]) -> Link {
  let mut links = messages.iter().rev();
  let mut chain = Link {
    message: links.next().copied().unwrap_or_default(),
    cause: None,
  };

  for &message in links {
    chain = Link {
      message,
      cause: Some(Box::new(chain)),
    };
  }

  chain
}

#[test]
fn two_causes_are_each_shown_once_in_order() {
  let error = chain(&["cannot score x.npz", "cannot read x.npz", "no such file"]);

  assert_eq!(
    WithCauses(&error).lines().collect::<Vec<_>>(),
    ["cannot score x.npz", "cannot read x.npz", "no such file"]
  );
  assert_eq!(
    WithCauses(&error).to_string(),
    "cannot score x.npz: cannot read x.npz: no such file"
  );
}

#[test]
fn a_cause_the_line_before_ends_with_is_skipped_and_one_inside_it_is_kept() {
  let repeated = chain(&["cannot read x.npz: no such file", "no such file"]);

  assert_eq!(WithCauses(&repeated).to_string(), "cannot read x.npz: no such file");

  // `denied` is a substring of the line before, but not its whole tail: it is a reason of its own.
  let inside = chain(&["the folder denied/ holds no store", "denied"]);

  assert_eq!(
    WithCauses(&inside).lines().collect::<Vec<_>>(),
    ["the folder denied/ holds no store", "denied"]
  );

  // A tail that is only the end of a word is not the whole cause.
  let partial = chain(&["the disk is not ready", "ready"]);

  assert_eq!(WithCauses(&partial).to_string(), "the disk is not ready: ready");
}

#[test]
fn three_causes_skip_the_repeated_and_the_empty_and_keep_the_rest() {
  let error = chain(&[
    "cannot publish a: cannot copy b: disk full",
    "cannot copy b: disk full",
    "",
    "disk full",
  ]);

  assert_eq!(
    WithCauses(&error).lines().collect::<Vec<_>>(),
    ["cannot publish a: cannot copy b: disk full"]
  );

  let error = chain(&["cannot publish a", "", "cannot copy b", "cannot copy b", "disk full"]);

  assert_eq!(
    WithCauses(&error).to_string(),
    "cannot publish a: cannot copy b: disk full"
  );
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
