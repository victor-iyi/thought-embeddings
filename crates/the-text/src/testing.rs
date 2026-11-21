//! The tiny BERT every test and demo of the text targets shares, built from the committed fixture files.
//!
//! [`tiny_bert`] is its registry entry and [`store_with_tiny_bert`] a scratch store holding its files; nothing is
//! downloaded.

use std::path::{Path, PathBuf};

use the_hub::source::SourceFile;
use the_hub::{ModelEntry, Registry};
use the_store::Store;

/// The error every helper returns.
pub type TestResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// The folder of the tiny BERT's committed files: its entry, config, tokeniser and weights.
#[must_use]
pub fn tiny_bert_dir() -> PathBuf {
  Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bert")
}

/// The tiny BERT's registry entry: `entry.toml` with a file line measured from each of its three files' bytes.
///
/// # Errors
///
/// When the entry does not parse or a file cannot be measured.
pub fn tiny_bert() -> TestResult<ModelEntry> {
  let dir = tiny_bert_dir();
  let text = std::fs::read_to_string(dir.join("entry.toml"))?;
  let registry = Registry::parse(&format!("schema = 1\n\n{text}"), &dir.join("entry.toml"))?;
  let mut entry = registry.get("tiny-bert")?.clone();

  for path in ["model.safetensors", "config.json", "tokenizer.json"] {
    entry
      .source
      .files
      .push(SourceFile::measure(&dir, path, &the_store::Cancel::new())?);
  }

  Ok(entry)
}

/// A store in a scratch folder with the tiny BERT's files added under their registry keys.
///
/// # Errors
///
/// When the store cannot be made or a file cannot be added.
pub fn store_with_tiny_bert() -> TestResult<(tempfile::TempDir, Store, ModelEntry)> {
  let root = the_view::testing::tempdir()?;
  let store = Store::open(root.path())?;
  let entry = tiny_bert()?;

  the_hub::add(&store, &entry, &tiny_bert_dir(), &the_store::Cancel::new())?;

  Ok((root, store, entry))
}
