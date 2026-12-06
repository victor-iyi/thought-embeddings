//! `GloVe` text files converted once into the store's one static layout, the `text.static` artifact.
//!
//! The artifact holds `embeddings.safetensors` (`[V, D]` f32, tensor `embeddings`), `vocab.json` (the words, in row
//! order), `config.json` (the width and the normalise flag) and `card.json` (the name, the licence and its class).
//! A word is everything before a line's last `D` fields, so a key with spaces (`new york`, `. . .`) stays one word.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use serde_json::json;
use the_compute::NUMERICS_EPOCH;
use the_hub::licence::classify;
use the_store::{Artifact, Cancel, Determinism, FileWriter, Outcome, Producer, Recipe, Store, write_file};
use tracing::info;

use super::{Lookup, Static, read_table};
use crate::TextError;
use crate::load::STATIC_TENSOR;

/// The version of the `text.static` producer; bumped when the conversion writes other bytes for the same file.
pub const STATIC_VERSION: u32 = 1;

/// The table's file in the artifact.
const EMBEDDINGS: &str = "embeddings.safetensors";

/// The words, in row order, as a JSON array.
const VOCAB: &str = "vocab.json";

/// How many leading lines are read to find the width: the fewest trailing numbers on any of them.
const WIDTH_LINES: usize = 1000;

/// How many lines are read between two looks at the cancel flag.
const CANCEL_EVERY: usize = 4096;

/// A `text.static` artifact in the store.
#[derive(Debug)]
pub struct StoredStatic {
  /// The artifact.
  pub artifact: Artifact,
  /// Whether it was made now or found.
  pub outcome: Outcome,
}

impl StoredStatic {
  /// The table it holds.
  ///
  /// # Errors
  ///
  /// As [`Static::from_stored`].
  pub fn open(&self) -> Result<Static, TextError> {
    open(&self.artifact)
  }
}

/// Lowercases `text` and splits it: each run of alphanumerics is a word, and every other character that is not
/// whitespace is a word of its own.
///
/// # Examples
///
/// ```
/// assert_eq!(the_text::statics::glove_tokens("New York, 2026!"), ["new", "york", ",", "2026", "!"]);
/// ```
#[must_use]
pub fn glove_tokens(text: &str) -> Vec<String> {
  let mut words = Vec::new();
  let mut word = String::new();

  for character in text.to_lowercase().chars() {
    if character.is_alphanumeric() {
      word.push(character);
      continue;
    }

    if !word.is_empty() {
      words.push(std::mem::take(&mut word));
    }

    if !character.is_whitespace() {
      words.push(character.to_string());
    }
  }

  if !word.is_empty() {
    words.push(word);
  }

  words
}

/// Converts the `GloVe` text file `file` into a `text.static` artifact named `name`, licensed `license`.
///
/// The file is read twice and never held whole: once for the width and the vocabulary (a repeated word keeps its
/// first line), once to write the rows. The artifact is keyed by the numerics epoch, the file's BLAKE3, the name and
/// the licence, so converting the same file again is a hit.
///
/// # Errors
///
/// [`TextError::Io`] when the file cannot be read, [`TextError::Shape`] when a line has fewer numbers than the
/// width or a number does not parse, [`TextError::Store`] when the artifact cannot be written, and
/// [`TextError::Cancelled`] when `cancel` fires.
pub fn glove(
  store: &Store,
  name: &str,
  file: &Path,
  license: &str,
  cancel: &Cancel,
) -> Result<StoredStatic, TextError> {
  let recipe = Recipe::new(
    "text.static",
    Producer::with_closure("the-text/static", STATIC_VERSION.to_string(), NUMERICS_EPOCH),
  )
  .input(store.fingerprint(file)?)
  .params(&json!({"name": name, "license": license, "format": "glove"}))?;

  let (artifact, outcome) = store.get_or_create_prehashed(&recipe, Determinism::Recipe, |dir| {
    let dim = width(file)?;
    let (words, keep) = vocabulary(file, dim, cancel)?;
    let mut entries = vec![write_rows(dir, file, dim, &keep, words.len(), cancel)?];

    let config = json!({"model_type": "glove", "hidden_dim": dim, "normalize": true});
    let card = json!({"name": name, "license": license, "license_class": classify(license).name()});

    entries.push(write_file(dir, VOCAB, &serde_json::to_vec(&words)?)?);
    entries.push(write_file(dir, "config.json", &serde_json::to_vec_pretty(&config)?)?);
    entries.push(write_file(dir, "card.json", &serde_json::to_vec_pretty(&card)?)?);

    Ok(entries)
  })?;

  info!(%name, ?outcome, key = %artifact.key().to_hex(), "static table");

  Ok(StoredStatic { artifact, outcome })
}

/// The table stored in `artifact`.
pub(super) fn open(artifact: &Artifact) -> Result<Static, TextError> {
  let (table, rows, dim) = read_table(&artifact.path(EMBEDDINGS)?)?;
  let vocab_path = artifact.path(VOCAB)?;
  let bytes = std::fs::read(&vocab_path).map_err(|source| TextError::io(&vocab_path, source))?;
  let words: Vec<String> = serde_json::from_slice(&bytes).map_err(|source| TextError::Json {
    path: vocab_path,
    source,
  })?;

  if words.len() != rows {
    return Err(TextError::Shape(format!("{} words for {rows} rows", words.len())));
  }

  let words = words.into_iter().zip(0_u32..).collect::<HashMap<String, u32>>();

  Ok(Static {
    table,
    rows,
    dim,
    normalize: true,
    lookup: Lookup::Words(words),
  })
}

/// Splits a line into its word and its last `dim` fields, or `None` when it has no more than `dim` fields.
fn split(line: &str, dim: usize) -> Option<(&str, Vec<&str>)> {
  let fields: Vec<&str> = line.trim_end_matches(['\n', '\r']).split(' ').collect();

  if fields.len() <= dim {
    return None;
  }

  let at = fields.len() - dim;
  let word_end = fields[..at]
    .iter()
    .map(|field| field.len() + 1)
    .sum::<usize>()
    .saturating_sub(1);

  Some((&line[..word_end], fields[at..].to_vec()))
}

/// The width: the fewest trailing numbers on any of the first lines, since a word may itself be a number.
fn width(file: &Path) -> Result<usize, TextError> {
  let reader = BufReader::new(File::open(file).map_err(|source| TextError::io(file, source))?);
  let mut dim = usize::MAX;

  for line in reader.lines().take(WIDTH_LINES) {
    let line = line.map_err(|source| TextError::io(file, source))?;
    let numbers = line
      .split(' ')
      .rev()
      .take_while(|field| field.parse::<f32>().is_ok())
      .count();

    dim = dim.min(numbers);
  }

  if dim == 0 || dim == usize::MAX {
    return Err(TextError::Shape(format!("{}: no line ends in numbers", file.display())));
  }

  Ok(dim)
}

/// The words in row order, and for each line whether it is a word's first.
fn vocabulary(file: &Path, dim: usize, cancel: &Cancel) -> Result<(Vec<String>, Vec<bool>), TextError> {
  let reader = BufReader::new(File::open(file).map_err(|source| TextError::io(file, source))?);
  let (mut words, mut keep, mut seen) = (Vec::new(), Vec::new(), HashSet::new());

  // Sequential: the file is streamed so that a table of gigabytes is never held, and the first line of a repeated
  // word must win.
  for (number, line) in reader.lines().enumerate() {
    if number % CANCEL_EVERY == 0 {
      cancel.check()?;
    }

    let line = line.map_err(|source| TextError::io(file, source))?;
    let (word, _) = split(&line, dim).ok_or_else(|| short(file, number, dim))?;
    let first = seen.insert(word.to_owned());

    if first {
      words.push(word.to_owned());
    }

    keep.push(first);
  }

  Ok((words, keep))
}

/// The error for line `number` of `file`, which has too few fields.
fn short(file: &Path, number: usize, dim: usize) -> TextError {
  TextError::Shape(format!(
    "{} line {}: not a word and {dim} numbers",
    file.display(),
    number + 1
  ))
}

/// Writes `embeddings.safetensors`: the header, then the kept lines' numbers as f32, streamed.
fn write_rows(
  dir: &Path,
  file: &Path,
  dim: usize,
  keep: &[bool],
  rows: usize,
  cancel: &Cancel,
) -> Result<the_store::FileEntry, TextError> {
  let bytes = rows * dim * 4;
  let header = json!({STATIC_TENSOR: {"dtype": "F32", "shape": [rows, dim], "data_offsets": [0, bytes]}}).to_string();
  // The header is padded with spaces to a multiple of eight bytes, as the format allows, so the data is aligned.
  let padded = header.len().div_ceil(8) * 8;

  let mut out = BufWriter::new(FileWriter::create(dir, EMBEDDINGS)?);
  let io = |source| TextError::io(dir.join(EMBEDDINGS), source);

  out.write_all(&(padded as u64).to_le_bytes()).map_err(io)?;
  out.write_all(header.as_bytes()).map_err(io)?;
  out.write_all(&b" ".repeat(padded - header.len())).map_err(io)?;

  let reader = BufReader::new(File::open(file).map_err(|source| TextError::io(file, source))?);

  // Sequential, as the vocabulary pass: rows are written in file order.
  for ((number, line), &kept) in reader.lines().enumerate().zip(keep) {
    if number % CANCEL_EVERY == 0 {
      cancel.check()?;
    }

    if !kept {
      continue;
    }

    let line = line.map_err(|source| TextError::io(file, source))?;
    let (_, numbers) = split(&line, dim).ok_or_else(|| short(file, number, dim))?;

    for field in numbers {
      let value: f32 = field.parse().map_err(|_| {
        TextError::Shape(format!(
          "{} line {}: {field:?} is not a number",
          file.display(),
          number + 1
        ))
      })?;

      out.write_all(&value.to_le_bytes()).map_err(io)?;
    }
  }

  let writer = out.into_inner().map_err(|error| io(error.into_error()))?;

  Ok(writer.finish()?)
}
