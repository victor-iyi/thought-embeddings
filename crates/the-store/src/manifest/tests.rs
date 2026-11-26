//! Unit tests of the manifest: what is written is what is read, a manifest is checked against its key, and the output
//! hash covers every entry.

use std::fs;

use super::*;
use crate::testing::TestResult;

#[test]
fn write_hashed_returns_the_hash_of_the_bytes_on_disk() -> TestResult {
  let dir = tempfile::tempdir()?;
  let recipe = Recipe::new("test.kind", crate::Producer::built_in("test", "1"));

  let manifest = Manifest {
    format: FORMAT,
    key: recipe.key(),
    recipe,
    determinism: Determinism::Exact,
    output: output_hash(&[]),
    files: Vec::new(),
    wall_ms: 0,
    created_unix_ms: 0,
  };

  let hash = manifest.write_hashed(dir.path())?;
  assert_eq!(hash, Key::from(blake3::hash(&fs::read(dir.path().join(MANIFEST))?)));

  manifest.write(dir.path())?;
  assert_eq!(Manifest::read_hashed_for(dir.path(), &manifest.key)?.1, hash);

  Ok(())
}

fn manifest_for(recipe: Recipe, files: Vec<FileEntry>) -> Manifest {
  Manifest {
    format: FORMAT,
    key: recipe.key(),
    recipe,
    determinism: Determinism::Recipe,
    output: output_hash(&files),
    files,
    wall_ms: 1,
    created_unix_ms: 2,
  }
}

fn entry(path: &str, bytes: u64) -> FileEntry {
  FileEntry {
    path: path.to_owned(),
    bytes,
    blake3: Key::from(blake3::hash(path.as_bytes())),
  }
}

#[test]
fn validate_refuses_another_key_a_tampered_recipe_and_an_escaping_path() -> TestResult {
  let recipe = Recipe::new("test.validate", crate::Producer::built_in("test", "1"));
  let good = manifest_for(recipe.clone(), vec![entry("a.bin", 1)]);
  good.validate(&recipe.key())?;

  let other = Key::from_bytes([9; 32]);

  assert!(matches!(good.validate(&other), Err(StoreError::Corrupt { key, path }) if key == other && path == MANIFEST));

  let mut tampered = good.clone();
  tampered.recipe.kind = "test.other".into();

  assert!(
    matches!(tampered.validate(&recipe.key()), Err(StoreError::Corrupt { .. })),
    "the recipe must hash to the key"
  );

  let mut escaping = good.clone();
  escaping.files.push(entry("../outside", 1));

  assert!(matches!(
    escaping.validate(&recipe.key()),
    Err(StoreError::InvalidPath(_))
  ));

  Ok(())
}

#[test]
fn validate_refuses_another_format_files_out_of_order_or_repeated_and_a_wrong_output() -> TestResult {
  let recipe = Recipe::new("test.validate", crate::Producer::built_in("test", "1"));
  let key = recipe.key();
  let good = manifest_for(recipe, vec![entry("a.bin", 1), entry("b/c.bin", 2), entry("b0", 3)]);
  good.validate(&key)?;

  let corrupt = |manifest: &Manifest, what: &str| {
    let result = manifest.validate(&key);

    assert!(
      matches!(&result, Err(StoreError::Corrupt { key: blamed, path }) if *blamed == key && path == MANIFEST),
      "{what}: {result:?}"
    );
  };

  for format in [0, FORMAT + 1] {
    let other = Manifest { format, ..good.clone() };

    let refused = other.validate(&key);

    assert!(
      matches!(&refused, Err(StoreError::ManifestFormat { key: named, found }) if *named == key && *found == format),
      "format {format}: {refused:?}"
    );

    // The format is judged first: under another one, a key that does not match proves nothing.
    assert!(matches!(
      other.validate(&Key::from_bytes([9; 32])),
      Err(StoreError::ManifestFormat { .. })
    ));
  }

  // Each list below carries the output hash of exactly that list, so only its order or its repeat is wrong.
  let listed = |files: Vec<FileEntry>| Manifest {
    output: output_hash(&files),
    files,
    ..good.clone()
  };

  corrupt(&listed(vec![entry("b/c.bin", 2), entry("a.bin", 1)]), "out of order");

  corrupt(
    &listed(vec![entry("a.bin", 1), entry("a.bin", 1)]),
    "a path listed twice",
  );

  let mut wrong_output = good.clone();
  wrong_output.output = output_hash(&good.files[..2]);
  corrupt(&wrong_output, "an output hash of another list");

  let mut changed_size = good.clone();
  changed_size.files[0].bytes += 1;
  corrupt(&changed_size, "a size the output hash does not cover");

  Ok(())
}

#[test]
fn a_manifest_that_does_not_parse_says_so_unless_it_names_another_format() -> TestResult {
  let dir = tempfile::tempdir()?;
  let key = Key::from_bytes([4; 32]);
  let path = dir.path().join(MANIFEST);

  fs::write(&path, br#"{ "format": 7, "shape": "nothing this build knows" }"#)?;

  assert!(matches!(
    Manifest::read_for(dir.path(), &key),
    Err(StoreError::ManifestFormat { key: named, found: 7 }) if named == key
  ));

  assert!(
    matches!(Manifest::read(dir.path()), Err(StoreError::Json { .. })),
    "the unchecked read has no key to report against"
  );

  // This build's format number on something that is not this build's manifest: unparseable, as before.
  for text in [
    &br#"{ "format": 1, "shape": "x" }"#[..],
    br#"{ "shape": "x" }"#,
    b"{ \"format\": 7,",
    b"7",
  ] {
    fs::write(&path, text)?;

    assert!(
      matches!(Manifest::read_for(dir.path(), &key), Err(StoreError::Json { .. })),
      "{}",
      String::from_utf8_lossy(text)
    );
  }

  Ok(())
}

#[test]
fn a_manifest_round_trips_through_disk_and_bad_ones_are_typed_errors() -> TestResult {
  let dir = tempfile::tempdir()?;
  assert!(matches!(Manifest::read(dir.path()), Err(StoreError::Io { .. })));

  let recipe = Recipe::new("test.disk", crate::Producer::built_in("test", "1"));
  let manifest = manifest_for(recipe.clone(), vec![entry("a.bin", 3), entry("b/c.bin", 4)]);
  manifest.write(dir.path())?;

  assert_eq!(Manifest::read(dir.path())?, manifest);
  assert_eq!(Manifest::read_for(dir.path(), &recipe.key())?, manifest);
  assert_eq!(manifest.total_bytes(), 7);

  // The on-disk spelling of the determinism is part of the format.
  let text = fs::read_to_string(dir.path().join(MANIFEST))?;
  assert!(text.contains("\"determinism\": \"recipe\""), "{text}");
  assert_eq!(serde_json::to_string(&Determinism::Exact)?, "\"exact\"");

  fs::write(dir.path().join(MANIFEST), &text[..text.len() / 2])?;
  assert!(matches!(Manifest::read(dir.path()), Err(StoreError::Json { .. })));

  assert!(matches!(
    Manifest::read_for(dir.path(), &recipe.key()),
    Err(StoreError::Json { .. })
  ));

  Ok(())
}

#[test]
fn the_output_hash_covers_every_field_of_every_entry_in_order() {
  let base = vec![entry("a", 1), entry("b", 2)];
  let reference = output_hash(&base);
  let mut changed_bytes = base.clone();
  changed_bytes[0].bytes = 9;

  let mut changed_hash = base.clone();
  changed_hash[1].blake3 = Key::from_bytes([0; 32]);

  let mut changed_path = base.clone();
  changed_path[1].path = "c".into();

  let reversed: Vec<FileEntry> = base.iter().rev().cloned().collect();

  for (name, files) in [
    ("bytes", changed_bytes),
    ("hash", changed_hash),
    ("path", changed_path),
    ("order", reversed),
  ] {
    assert_ne!(output_hash(&files), reference, "{name}");
  }

  assert_ne!(output_hash(&[]), reference);
}

#[test]
fn a_long_file_list_hashes_to_what_its_entries_hash_to_one_by_one() {
  // Paths of growing length, so the gathered blocks end at different places within an entry's fields.
  let files: Vec<FileEntry> = (0..1000_u64)
    .map(|n| {
      entry(
        &format!(
          "streams/{}/part-{n}.npy",
          "x".repeat(usize::try_from(n % 97).unwrap_or(0))
        ),
        n,
      )
    })
    .collect();

  // Every count around the one where gathering starts, a few that fill several blocks, and the whole list.
  for count in (0..=GATHER_FROM + 2).chain([100, 333, 1000]) {
    let mut one_by_one = blake3::Hasher::new_derive_key(OUTPUT_CONTEXT);

    for file in &files[..count] {
      absorb(&mut one_by_one, file);
    }

    assert_eq!(
      output_hash(&files[..count]),
      one_by_one.finalize().into(),
      "{count} files"
    );
  }
}

// Golden: a manifest records its determinism by name, and build logs and Python report outcomes by name.
#[test]
fn determinism_and_outcome_names_are_pinned() -> serde_json::Result<()> {
  assert_eq!(serde_json::to_string(&Determinism::ALL)?, r#"["exact","recipe"]"#);
  assert_eq!(Determinism::NAMES, ["exact", "recipe"]);

  let outcomes = crate::Outcome::ALL;
  assert_eq!(
    serde_json::to_string(&outcomes)?,
    r#"["hit","fetched","created","raced"]"#
  );
  assert_eq!(
    outcomes.map(crate::Outcome::name),
    ["hit", "fetched", "created", "raced"]
  );

  Ok(())
}
