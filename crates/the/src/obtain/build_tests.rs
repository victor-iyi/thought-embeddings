//! `fetch_and_build` through the facade, in its awaited and blocking forms.

use std::error::Error;

use the_ingest::testing::{Demo, Server, sha256};
use the_ingest::{Options, RemoteFile};
use the_store::{Cancel, Store};

type TestResult = Result<(), Box<dyn Error>>;

/// The two demo files the server publishes, by name.
const FILES: [(&str, &str); 2] = [("S1.csv", "The cat sat.;1 2 3 4\n"), ("S2.csv", "A dog ran.;5 6 7\n")];

#[test]
fn fetch_and_build_through_the_facade_in_both_forms() -> TestResult {
  let server = Server::files(FILES)?;
  let remote = FILES
    .iter()
    .map(|(name, text)| RemoteFile {
      path: (*name).to_owned(),
      url: format!("{}/{name}", server.address()),
      bytes: Some(text.len() as u64),
      sha256: Some(sha256(text.as_bytes())),
    })
    .collect();

  // A leaked demo is `'static`, as an adapter of `the_data::ADAPTERS` is; tests only.
  let demo: &'static Demo = Box::leak(Box::new(Demo { remote: Some(remote) }));
  let work = tempfile::tempdir()?;
  let (awaited_store, blocking_store) = (
    Store::open(work.path().join("awaited-store"))?,
    Store::open(work.path().join("blocking-store"))?,
  );
  let (awaited_root, blocking_root) = (work.path().join("awaited"), work.path().join("blocking"));
  let cancel = Cancel::new();

  let (fetched, built) = crate::io::block_on(
    crate::ingest::fetch_and_build(
      awaited_store.clone(),
      demo,
      awaited_root,
      Options::new(cancel.clone()),
      None,
    ),
    &cancel,
  )??;

  assert_eq!((fetched.files.len(), built.units.len()), (2, 2));

  let options = Options::default();
  let (fetched_too, built_too) =
    crate::ingest::fetch_and_build_blocking(&blocking_store, demo, &blocking_root, &options)?;

  assert_eq!((fetched_too.files.len(), built_too.units.len()), (2, 2));
  assert_eq!(built.key, built_too.key);
  assert_eq!(built.source_key, built_too.source_key);

  // The files are on disk now: a second call asks the server for nothing.
  let asked = server.seen().len();
  crate::ingest::fetch_and_build_blocking(&blocking_store, demo, &blocking_root, &options)?;

  assert_eq!(server.seen().len(), asked);

  Ok(())
}
