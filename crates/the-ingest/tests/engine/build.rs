//! Builds: each source read once, a rerun that does nothing, early cutoff, and the errors a build refuses with.

use std::fs;

use the_ingest::{IngestError, Options, build, pinned_dataset, pinned_source};
use the_store::Key;

use crate::adapters::{A, B, Doubled, Grouped, local};
use crate::support::workspace;

#[test]
fn an_adapter_without_a_native_parse_is_built_once_reading_each_source_once() {
  let (_work, root, _references, store) = workspace(&[("S1.csv", A), ("S2.csv", B)]);

  let first = build(&store, &local(), &root, &Options::default()).unwrap();

  assert_eq!(
    (first.parsed(), first.lowered()),
    (0, 2),
    "no native stage, two recordings"
  );

  assert_eq!(first.index.recordings.len(), 2);
  assert_eq!(first.index.shared_texts, 1, "both subjects read the cat sentence");
  assert!(!first.index.verified);

  assert!(
    first.index.verification.contains("no independent reader"),
    "{}",
    first.index.verification
  );

  // The lowering hashed each file in the same pass that read it, and recorded what it found.
  let source = &first.source;
  assert_eq!(source.native, None);

  for unit in &source.units {
    let path = root.join(&unit.sources[0].path);
    let bytes = fs::read(&path).unwrap();

    assert_eq!(unit.sources[0].blake3, Key::from(blake3::hash(&bytes)));
    assert_eq!(store.cached_fingerprint(&path).unwrap(), Some(unit.sources[0].blake3));
  }

  // Nothing changed: the second build does nothing, and the pins name what the first one published.
  let again = build(&store, &local(), &root, &Options::default()).unwrap();

  assert!(again.nothing_done(), "{again:?}");
  assert_eq!((again.key, again.source_key), (first.key, first.source_key));
  assert_eq!(pinned_dataset(&store, "demo").unwrap().unwrap().0, first.key);
  assert_eq!(pinned_source(&store, "demo").unwrap().unwrap().0, first.source_key);

  // A changed file re-lowers that unit only.
  fs::write(root.join("S2.csv"), "Another one.;1 1\n").unwrap();

  let changed = build(&store, &local(), &root, &Options::default()).unwrap();

  assert_eq!(changed.lowered(), 1);
  assert_ne!(changed.key, first.key);
}

#[test]
fn an_empty_source_folder_and_a_cancelled_build_are_typed_errors() {
  let (_work, root, _references, store) = workspace(&[]);

  let error = build(&store, &local(), &root, &Options::default()).unwrap_err();

  assert!(
    matches!(&error, IngestError::NoUnits { dataset, .. } if dataset == "demo"),
    "{error}"
  );

  // With a unit to build, a run whose flag is already set stops before any work.
  fs::write(root.join("S1.csv"), A).unwrap();

  let options = Options::default();
  options.cancel.cancel();

  let cancelled = build(&store, &local(), &root, &options).unwrap_err();

  assert!(cancelled.is_cancelled(), "{cancelled}");
  assert!(pinned_source(&store, "demo").unwrap().is_none());
}

#[test]
fn two_units_with_one_name_are_refused_before_any_work() {
  let (_work, root, _references, store) = workspace(&[("S1.csv", A)]);

  let error = build(&store, &Doubled, &root, &Options::default()).unwrap_err();

  assert!(
    matches!(&error, IngestError::Unrecognised { reason, .. } if reason.contains("two units are named \"S1.csv\"")),
    "{error}"
  );

  assert!(pinned_source(&store, "demo").unwrap().is_none());
}

#[test]
fn a_source_change_outside_the_groups_the_lowering_reads_parses_again_but_does_not_lower_again() {
  let (_work, root, _references, store) = workspace(&[("S1.csv", A)]);
  let first = build(&store, &Grouped, &root, &Options::default()).unwrap();

  assert_eq!((first.parsed(), first.lowered()), (1, 1));

  let unit = &first.source.units[0];
  assert_eq!(unit.groups.keys().collect::<Vec<_>>(), ["text/"]);

  // A comment changes the source and so the native artifact, but not the trials the lowering reads.
  fs::write(root.join("S1.csv"), format!("# a comment\n{A}")).unwrap();

  let commented = build(&store, &Grouped, &root, &Options::default()).unwrap();

  assert_eq!((commented.parsed(), commented.lowered()), (1, 0));
  assert_eq!(commented.units[0].recording, first.units[0].recording);
  assert_ne!(commented.source.units[0].native, first.source.units[0].native);
  assert_eq!(commented.source.units[0].groups, first.source.units[0].groups);

  assert_eq!(
    commented.source.units[0].bytes.get("text/"),
    Some(&(A.len() as u64)),
    "a group's bytes are its own files', not the raw copy's"
  );

  // Other trials change the group the lowering reads: the unit is parsed and lowered again.
  fs::write(root.join("S1.csv"), B).unwrap();

  let changed = build(&store, &Grouped, &root, &Options::default()).unwrap();

  assert_eq!((changed.parsed(), changed.lowered()), (1, 1));
}

#[test]
fn a_build_says_where_the_store_holds_everything_it_built_or_found() {
  let (_work, root, _references, store) = crate::support::workspace(&[("S1.csv", crate::adapters::A)]);

  for run in ["built", "found"] {
    let summary = build(
      &store,
      &the_ingest::testing::CheckedDemo { spec: 1 },
      &root,
      &Options::default(),
    )
    .unwrap();

    assert_eq!(summary.dir, store.get(&summary.key).unwrap().unwrap().dir, "{run}");

    for (unit, record) in summary.units.iter().zip(&summary.source.units) {
      let native = record.native.expect("the checked demo parses natively");

      assert_eq!(
        unit.native_dir.as_deref(),
        Some(store.get(&native).unwrap().unwrap().dir.as_path()),
        "{run}: {}",
        unit.name
      );

      assert_eq!(
        unit.recording_dir,
        store.get(&unit.recording).unwrap().unwrap().dir,
        "{run}: {}",
        unit.name
      );
    }
  }

  // An adapter with no native parse has no native artifact to point at.
  let (_work, root, _references, store) = crate::support::workspace(&[("S1.csv", crate::adapters::A)]);
  let plain = build(&store, &crate::adapters::local(), &root, &Options::default()).unwrap();

  assert_eq!(plain.units[0].native_dir, None);
  assert!(plain.units[0].recording_dir.join("recording.json").is_file());
}
