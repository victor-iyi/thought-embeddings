//! How a build reads its sources: a lost fingerprint costs a hash and no parse (with or without an index of the last
//! build), a file that changes under a parse publishes nothing, a unit of several files hashes only the files the
//! store does not know, and a build that changes nothing writes no pin.

use std::fs;
use std::path::Path;

use the_ingest::testing::CheckedDemo;
use the_ingest::{IngestError, Options, build, pinned_source};
use the_store::{Key, Outcome};

use crate::adapters::{A, B, Paired, Rewriting, local};
use crate::support::workspace;

/// Puts `bytes` at `path` as a new file, renamed over the old one: whatever the old file's fingerprint was cached
/// under (its times, its inode) is gone, also where a clock is too coarse to tell two writes apart.
fn replace(path: &Path, bytes: &str) {
  let aside = path.with_extension("aside");
  fs::write(&aside, bytes).unwrap();
  fs::rename(&aside, path).unwrap();
}

/// The fingerprint of a source file holding `text`.
fn hash(text: &str) -> Key {
  Key::from(blake3::hash(text.as_bytes()))
}

#[test]
fn a_source_whose_fingerprint_was_lost_but_not_its_bytes_is_hashed_and_nothing_is_parsed_again() {
  let (_work, root, _references, store) = workspace(&[("S1.csv", A), ("S2.csv", B)]);
  let first = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();

  assert_eq!((first.parsed(), first.lowered(), first.raced()), (2, 2, 0));

  replace(&root.join("S1.csv"), A);

  assert_eq!(
    store.cached_fingerprint(root.join("S1.csv")).unwrap(),
    None,
    "the store no longer knows the file"
  );

  let again = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();

  assert!(again.nothing_done(), "{:?}", again.units);
  assert_eq!((again.parsed(), again.lowered(), again.raced()), (0, 0, 0));
  assert!(again.units.iter().all(|u| u.native == Some(Outcome::Hit)));
  assert_eq!((again.key, again.source_key), (first.key, first.source_key));
  assert_eq!(again.source, first.source);

  assert_eq!(
    again.index, first.index,
    "an index found in the store reads as the one built"
  );

  assert_eq!(
    store.cached_fingerprint(root.join("S1.csv")).unwrap(),
    Some(hash(A)),
    "the hash that stood in for the parse is known again"
  );
}

/// Puts `bytes` at `path` as a restore from a backup does: a new file with the old file's modification time.
fn restore(path: &Path, bytes: &str) {
  let modified = fs::metadata(path).unwrap().modified().unwrap();
  let aside = path.with_extension("aside");
  fs::write(&aside, bytes).unwrap();

  fs::File::options()
    .write(true)
    .open(&aside)
    .unwrap()
    .set_modified(modified)
    .unwrap();

  fs::rename(&aside, path).unwrap();
}

#[test]
fn a_restored_source_is_hashed_and_not_parsed_even_when_no_index_of_the_last_build_is_pinned() {
  let (_work, root, _references, store) = workspace(&[("S1.csv", A), ("S2.csv", B)]);
  let first = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();

  assert_eq!((first.parsed(), first.lowered(), first.raced()), (2, 2, 0));

  // Both pins are gone, so no index says what the files held; the artifacts are still in the store.
  for pin in ["source.demo", "dataset.demo"] {
    fs::remove_file(store.root().join("pins").join(pin)).unwrap();
  }

  assert!(pinned_source(&store, "demo").unwrap().is_none());

  restore(&root.join("S1.csv"), A);

  assert_eq!(
    store.cached_fingerprint(root.join("S1.csv")).unwrap(),
    None,
    "the store no longer vouches for the file"
  );

  let again = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();

  // A parse would have found its artifact already published, and its work dropped as a race.
  assert_eq!((again.parsed(), again.lowered(), again.raced()), (0, 0, 0));
  assert!(again.units.iter().all(|u| u.native == Some(Outcome::Hit)));
  assert_eq!((again.key, again.source.units), (first.key, first.source.units));

  assert_eq!(
    store.cached_fingerprint(root.join("S1.csv")).unwrap(),
    Some(hash(A)),
    "the hash that stood in for the parse is known again"
  );

  // Restored with other bytes of the same size and time: hashed in vain, then parsed as what it is.
  let other = A.replace("cat", "cot");
  restore(&root.join("S1.csv"), &other);

  let changed = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();
  let record = &changed.source.units[0].sources[0];

  assert_eq!((changed.parsed(), changed.raced()), (1, 0));
  assert_eq!((record.blake3, record.bytes), (hash(&other), other.len() as u64));
}

#[test]
fn a_lost_fingerprint_costs_no_lowering_either_when_the_adapter_has_no_native_parse() {
  let (_work, root, _references, store) = workspace(&[("S1.csv", A)]);
  let first = build(&store, &local(), &root, &Options::default()).unwrap();

  assert_eq!(first.lowered(), 1);

  replace(&root.join("S1.csv"), A);

  let again = build(&store, &local(), &root, &Options::default()).unwrap();

  assert!(again.nothing_done(), "{:?}", again.units);
  assert_eq!((again.lowered(), again.raced()), (0, 0));
  assert_eq!(again.key, first.key);
}

#[test]
fn a_source_of_the_same_size_and_other_bytes_is_parsed_once_under_a_new_key() {
  let (_work, root, _references, store) = workspace(&[("S1.csv", A)]);
  let first = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();

  let other = A.replace("cat", "cot");
  assert_eq!(other.len(), A.len());

  replace(&root.join("S1.csv"), &other);

  let changed = build(&store, &CheckedDemo { spec: 1 }, &root, &Options::default()).unwrap();

  assert_eq!((changed.parsed(), changed.lowered(), changed.raced()), (1, 1, 0));
  assert_eq!(changed.units[0].native, Some(Outcome::Created));
  assert_ne!(changed.source.units[0].native, first.source.units[0].native);

  let record = &changed.source.units[0].sources[0];
  assert_eq!((record.blake3, record.bytes), (hash(&other), other.len() as u64));
}

#[test]
fn a_source_that_changes_while_a_known_fingerprint_vouches_for_it_fails_the_unit_and_publishes_nothing() {
  let (_work, root, _references, store) = workspace(&[("S1.csv", A)]);

  // The store knows the file before the build: the unit is looked up by that fingerprint and read without hashing.
  assert_eq!(store.fingerprint(root.join("S1.csv")).unwrap(), hash(A));

  let error = build(&store, &Rewriting { with: B }, &root, &Options::default()).unwrap_err();

  let IngestError::Files { total, failures } = &error else {
    panic!("expected the unit to fail, got {error}");
  };

  assert_eq!((*total, failures.len(), failures[0].0.as_str()), (1, 1, "S1.csv"));
  assert!(failures[0].1.contains("S1.csv changed"), "{failures:?}");

  assert!(pinned_source(&store, "demo").unwrap().is_none());

  assert!(
    store.keys().unwrap().is_empty(),
    "no recording of B is filed under A's fingerprint"
  );

  // What the folder holds now is built as what it is.
  let built = build(&store, &local(), &root, &Options::default()).unwrap();
  assert_eq!(built.source.units[0].sources[0].blake3, hash(B));
}

#[test]
fn a_unit_of_several_files_hashes_only_the_files_the_store_does_not_know() {
  let (_work, root, _references, store) = workspace(&[("S1.csv", A), ("S1.notes", "first")]);
  let paired = Paired::new();

  let first = build(&store, &paired, &root, &Options::default()).unwrap();

  assert_eq!(paired.seen(), [[true, true]], "neither file was known");
  assert_eq!(first.source.units[0].sources.len(), 2);

  // The notes change, in size too; the trials do not.
  fs::write(root.join("S1.notes"), "second, and longer").unwrap();

  let changed = build(&store, &paired, &root, &Options::default()).unwrap();

  assert_eq!(paired.seen(), [[false, true]], "the trials are read without hashing");

  assert_eq!((changed.lowered(), changed.raced()), (1, 0));

  let records: Vec<_> = changed.source.units[0]
    .sources
    .iter()
    .map(|s| (s.path.as_str(), s.blake3, s.bytes))
    .collect();

  assert_eq!(
    records,
    [
      ("S1.csv", hash(A), A.len() as u64),
      ("S1.notes", hash("second, and longer"), 18)
    ]
  );

  for record in &changed.source.units[0].sources {
    assert_eq!(
      store.cached_fingerprint(root.join(&record.path)).unwrap(),
      Some(record.blake3)
    );
  }

  // One of the two loses its fingerprint and keeps its bytes: it is hashed, and nothing is lowered.
  replace(&root.join("S1.notes"), "second, and longer");

  let again = build(&store, &paired, &root, &Options::default()).unwrap();

  assert!(again.nothing_done(), "{:?}", again.units);
  assert_eq!(paired.seen(), [] as [Vec<bool>; 0], "no lowering ran");
  assert_eq!(again.source, changed.source);
}

#[cfg(unix)]
#[test]
fn a_build_that_changes_nothing_writes_no_pin() {
  use std::os::unix::fs::MetadataExt as _;

  let (_work, root, _references, store) = workspace(&[("S1.csv", A)]);
  build(&store, &local(), &root, &Options::default()).unwrap();

  // A pin is replaced by a rename, so a pin written again is another file.
  let files = |store: &the_store::Store| -> Vec<(String, u64)> {
    ["source.demo", "dataset.demo"]
      .iter()
      .map(|name| {
        let meta = fs::metadata(store.root().join("pins").join(name)).unwrap();
        ((*name).to_owned(), meta.ino())
      })
      .collect()
  };

  let before = files(&store);
  let again = build(&store, &local(), &root, &Options::default()).unwrap();

  assert!(again.nothing_done());
  assert_eq!(files(&store), before);

  // A pin that moved is written.
  fs::write(root.join("S1.csv"), B).unwrap();

  let changed = build(&store, &local(), &root, &Options::default()).unwrap();
  assert_eq!(pinned_source(&store, "demo").unwrap().unwrap().0, changed.source_key);
  assert_ne!(files(&store), before);
}
