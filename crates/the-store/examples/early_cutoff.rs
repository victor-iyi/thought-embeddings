//! Early cutoff: work that reads one part of an artifact is not done again when only another part changes.
//!
//! `cargo run -p the-store --example early_cutoff`
//!
//! A parse writes two groups of files: an index of sentences and the samples. A statistic reads the index only.
//! Keyed on the parse's key, the statistic would be computed again for every new parser version. Keyed on a hash of
//! the index files alone ([`the_store::Manifest::group_hash`]), it is computed again only when the index changes.

use std::path::Path;

use the_store::{Artifact, BoxError, Determinism, Outcome, Recipe, Store, StoreError, producer};

/// Parses with two parser versions and asks for the statistic after each.
fn main() -> Result<(), Box<dyn std::error::Error>> {
  let scratch = scratch()?;
  let store = Store::open(scratch.path().join("store"))?;

  // 1. Version 1 of the parser, and the statistic computed from its index.
  let first = parse(&store, 1)?;
  let (_, outcome) = sentence_count(&store, &first)?;

  assert_eq!(outcome, Outcome::Created);

  println!("1. parser version 1: sentence count {outcome:?}");

  // 2. Version 2 writes other samples and the same index. It is a new artifact, under a new key.
  let second = parse(&store, 2)?;
  let (old, new) = (&first.manifest, &second.manifest);

  assert_ne!(first.key(), second.key());
  assert_ne!(old.group_hash("samples/"), new.group_hash("samples/"));
  assert_eq!(old.group_hash("index/"), new.group_hash("index/"));

  println!("2. parser version 2: a new artifact, with the same index files");

  // 3. The statistic's recipe has not changed, because the bytes it reads have not. It is a hit.
  let (_, outcome) = sentence_count(&store, &second)?;

  assert_eq!(outcome, Outcome::Hit);

  println!("3. sentence count after the new parse: {outcome:?}, nothing computed again");

  // 4. A group hash names no artifact, so garbage collection cannot follow it back to the parse. Pin the parse too.
  store.pin("parse", &second.key())?;

  println!("4. pinned the parse the statistic reads from");

  Ok(())
}

/// The parse artifact of parser `version`: an index that no version changes, and samples that each version writes
/// its own way.
fn parse(store: &Store, version: u8) -> Result<Artifact, StoreError> {
  let recipe = Recipe::new("cutoff.parse", producer!("the-store/early_cutoff", version));

  let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
    std::fs::create_dir(dir.join("index"))?;
    std::fs::create_dir(dir.join("samples"))?;
    std::fs::write(dir.join("index/sentences.txt"), "one\ntwo\nthree\n")?;
    std::fs::write(dir.join("samples/eeg.bin"), [version; 64])?;

    Ok(())
  })?;

  Ok(artifact)
}

/// The number of sentences in a parse, keyed on the parse's index files and on nothing else of it.
fn sentence_count(store: &Store, parse: &Artifact) -> Result<(Artifact, Outcome), StoreError> {
  // The trailing `/` names the directory: a bare "index" would also match a file called `index2.txt`.
  let recipe = Recipe::new("cutoff.sentence_count", producer!("the-store/early_cutoff", 1))
    .input(parse.manifest.group_hash("index/"));

  let index = parse.path("index/sentences.txt")?;

  store.get_or_create(&recipe, Determinism::Exact, |dir| count_lines(&index, dir))
}

/// Writes the number of lines of `index` into `count.txt` under `dir`.
fn count_lines(index: &Path, dir: &Path) -> Result<(), BoxError> {
  let sentences = std::fs::read_to_string(index)?.lines().count();
  std::fs::write(dir.join("count.txt"), sentences.to_string())?;

  Ok(())
}

/// A temporary directory under the workspace's `res/tmp`, removed when dropped.
fn scratch() -> Result<tempfile::TempDir, Box<dyn std::error::Error>> {
  let tmp = the_store::workspace_res()?
    .ok_or("run inside the thought-embeddings workspace, whose res/tmp holds the scratch")?
    .join("tmp");

  std::fs::create_dir_all(&tmp)?;

  Ok(tempfile::tempdir_in(&tmp)?)
}
