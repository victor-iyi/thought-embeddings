//! The tiny BERT of the text crate's tests, found by a path under the workspace root, and the sentences it reads.

use std::path::PathBuf;

use the::compute::{Compute, FloatKind};
use the::hub::source::SourceFile;
use the::hub::{ModelEntry, Registry};
use the::store::counter::draw;
use the::text::{TextEncoder, TextTokenizer, Texts};

use crate::error::BenchError;
use crate::scratch::{Scratch, ScratchStore};

/// Where the fixture's folder is, below the workspace root.
const FOLDER: &str = "crates/the-text/tests/fixtures/bert";

/// The files of the model, each measured into its registry entry.
const FILES: [&str; 3] = ["model.safetensors", "config.json", "tokenizer.json"];

/// The tokeniser's pad id and the longest text the entry's tokeniser keeps.
const PAD_ID: u32 = 0;

/// The longest text, in tokens, the tiny BERT keeps (its registry entry's `max_length`).
const MAX_LENGTH: usize = 32;

/// The words the made-up sentences are drawn from.
const WORDS: [&str; 24] = [
  "the", "brain", "reads", "a", "sentence", "word", "by", "word", "and", "each", "look", "leaves", "its", "trace",
  "on", "the", "scalp", "while", "people", "read", "quietly", "at", "their", "own",
];

/// The tiny BERT's folder and registry entry.
pub(super) struct Fixture {
  /// The folder of the committed files.
  dir: PathBuf,
  /// The registry entry, with a file line measured from each of its files.
  entry: ModelEntry,
  /// What goes in front of every text.
  prefix: String,
}

impl Fixture {
  /// The fixture in the workspace this process runs in; `None` outside one, or without the files.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] if the entry does not parse or a file cannot be measured.
  pub(super) fn locate() -> Result<Option<Self>, BenchError> {
    let Some(res) = the::store::workspace_res().map_err(BenchError::other)? else {
      return Ok(None);
    };
    let Some(root) = res.parent() else {
      return Ok(None);
    };

    let dir = root.join(FOLDER);
    let file = dir.join("entry.toml");

    if !file.is_file() || FILES.iter().any(|name| !dir.join(name).is_file()) {
      return Ok(None);
    }

    let text = std::fs::read_to_string(&file).map_err(BenchError::other)?;
    let registry = Registry::parse(&format!("schema = 1\n\n{text}"), &file).map_err(BenchError::other)?;
    let mut entry = registry.get("tiny-bert").map_err(BenchError::other)?.clone();

    for name in FILES {
      entry
        .source
        .files
        .push(SourceFile::measure(&dir, name, &the::store::Cancel::new()).map_err(BenchError::other)?);
    }

    let prefix = the::text::encoder::prefix(&entry);

    Ok(Some(Self { dir, entry, prefix }))
  }

  /// The registry entry.
  pub(super) fn entry(&self) -> &ModelEntry {
    &self.entry
  }

  /// What goes in front of every text.
  pub(super) fn prefix(&self) -> &str {
    &self.prefix
  }

  /// The model's tokeniser, read from its file.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] if the file does not read.
  pub(super) fn tokenizer(&self) -> Result<TextTokenizer, BenchError> {
    TextTokenizer::open(&self.dir.join("tokenizer.json"), Some(MAX_LENGTH), PAD_ID, true).map_err(BenchError::other)
  }

  /// A fresh store holding the model's files under their registry keys.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] if a file cannot be added.
  pub(super) fn store(&self, scratch: &Scratch) -> Result<ScratchStore, BenchError> {
    let store = scratch.store()?;

    the::hub::add(&store, &self.entry, &self.dir, &the::store::Cancel::new()).map_err(BenchError::other)?;

    Ok(store)
  }

  /// The model, built from the files in `store` on `compute`.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] if the files are missing or do not fit the model.
  pub(super) fn encoder(&self, store: &ScratchStore, compute: &Compute) -> Result<TextEncoder, BenchError> {
    TextEncoder::open(store, &self.entry, compute, FloatKind::F32).map_err(BenchError::other)
  }

  /// `sentences` as the table of texts a dataset gives: content ids, non-zero and rising.
  pub(super) fn texts(sentences: &[String]) -> Texts {
    Texts {
      ids: (1..=sentences.len() as u64).collect(),
      texts: sentences.to_vec(),
    }
  }
}

/// `count` made-up sentences of 5 to 16 words, the same list every time.
pub(super) fn sentences(count: usize) -> Vec<String> {
  (0..count)
    .map(|index| {
      let length = 5 + usize::try_from(draw(1, 1, index as u64) % 12).unwrap_or(0);

      (0..length)
        .map(|at| WORDS[usize::try_from(draw(2, index as u64, at as u64) % WORDS.len() as u64).unwrap_or(0)])
        .collect::<Vec<_>>()
        .join(" ")
    })
    .collect()
}
