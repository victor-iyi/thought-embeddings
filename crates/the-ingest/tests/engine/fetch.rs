//! Fetches from a local server: downloaded, resumed, checked, fingerprinted once, and refused on a bad checksum.

use std::fs;

use the_ingest::testing::{Demo, Server, sha256};
use the_ingest::{Fetched, IngestError, Options, RemoteFile, build, fetch};
use the_store::{Key, Outcome, Store};

use crate::adapters::{A, B};

#[test]
fn a_fetch_downloads_checks_and_fingerprints_once_and_resumes_a_partial_file() {
  let server = Server::files([("S1.csv", A), ("S2.csv", B)]).unwrap();

  let published = |name: &str, body: &str| RemoteFile {
    path: name.to_owned(),
    url: format!("{}/{name}", server.address()),
    bytes: Some(body.len() as u64),
    sha256: Some(sha256(body.as_bytes())),
  };

  let demo = Demo {
    remote: Some(vec![published("S1.csv", A), published("S2.csv", B)]),
  };

  let work = tempfile::tempdir().unwrap();
  let root = work.path().join("demo");
  let store = Store::open(work.path().join("store")).unwrap();

  // S1 was half downloaded by an interrupted run.
  fs::create_dir_all(&root).unwrap();
  fs::write(root.join("S1.csv.part"), &A.as_bytes()[..10]).unwrap();

  // S2's partial is longer than the published file, so it cannot be a prefix of it: it is dropped and S2 refetched.
  fs::write(root.join("S2.csv.part"), [b'x'; 64]).unwrap();

  let fetched = fetch(&store, &demo, &root, &Options::default()).unwrap();
  let outcomes: Vec<_> = fetched.files.iter().map(|f| (f.path.as_str(), f.outcome)).collect();

  assert_eq!(
    outcomes,
    [("S1.csv", Fetched::Resumed), ("S2.csv", Fetched::Downloaded)]
  );

  assert_eq!(fs::read_to_string(root.join("S1.csv")).unwrap(), A);
  assert!(!root.join("S1.csv.part").exists());

  // Each file's fingerprint came from the download's bytes: the build reads each file once, to lower it.
  for (name, body) in [("S1.csv", A), ("S2.csv", B)] {
    let known = store.cached_fingerprint(root.join(name)).unwrap();
    assert_eq!(known, Some(Key::from(blake3::hash(body.as_bytes()))));
  }

  // A second fetch finds both present and asks the server nothing.
  let before = server.seen().len();
  let again = fetch(&store, &demo, &root, &Options::default()).unwrap();

  assert!(again.files.iter().all(|f| f.outcome == Fetched::Present));
  assert_eq!((again.downloaded, server.seen().len()), (0, before));

  // What was fetched builds: both recordings are lowered.
  let built = build(&store, &demo, &root, &Options::default()).unwrap();

  assert!(built.units.iter().all(|u| u.lowered == Outcome::Created));
}

#[test]
fn a_download_that_does_not_match_its_published_checksum_is_refused_and_removed() {
  let server = Server::files([("S1.csv", A)]).unwrap();

  let demo = Demo {
    remote: Some(vec![RemoteFile {
      path: "S1.csv".to_owned(),
      url: format!("{}/S1.csv", server.address()),
      bytes: Some(A.len() as u64),
      sha256: Some(sha256(b"something else")),
    }]),
  };

  let work = tempfile::tempdir().unwrap();
  let store = Store::open(work.path().join("store")).unwrap();

  let error = fetch(&store, &demo, work.path(), &Options::default()).unwrap_err();

  let IngestError::Files { failures, .. } = &error else {
    panic!("expected the unit's failure, got {error}");
  };

  assert!(failures[0].1.contains("SHA-256"), "{failures:?}");
  assert!(!work.path().join("S1.csv").exists() && !work.path().join("S1.csv.part").exists());

  // A dataset that publishes nothing has nothing to fetch.
  assert!(matches!(
    fetch(&store, &Demo::default(), work.path(), &Options::default()),
    Err(IngestError::NoRemote(_))
  ));
}
