//! The `text.pieces` artifact: how many sub-word pieces each word of each text is, under one tokeniser.
//!
//! Verdict's signature floors compare texts by these counts. A word is a run between whitespace; a piece belongs
//! to the word its byte span overlaps first. No prefix and no special token is added, and nothing is truncated.
//! The artifact is exact and keyed by the tokeniser file's key and the digest of the texts.
//!
//! Files: `ids.npy` and `pieces/pieces.npy`, written by [`the_verdict::artifacts::text`].

use rayon::prelude::*;
use serde_json::json;
use the_hub::ModelEntry;
use the_store::{Artifact, Cancel, Determinism, Key, Outcome, Recipe, Store, producer};
use the_verdict::PieceCounts;
use the_verdict::artifacts::text::{TextLevel, read_pieces, write_pieces};

use crate::TextError;
use crate::load::ModelFiles;
use crate::tokenize::TextTokenizer;
use crate::tokens::Texts;

/// The version of the `text.pieces` producer; bumped when it writes other counts for the same inputs.
pub const PIECES_VERSION: u32 = 1;

/// What reads an entry's tokeniser here, for the error when it is missing.
const PIECES_NEED: &str = "piece counts need";

/// A `text.pieces` artifact in the store.
#[derive(Debug)]
pub struct StoredPieces {
  /// The artifact.
  pub artifact: Artifact,
  /// Whether it was made now or found.
  pub outcome: Outcome,
}

impl StoredPieces {
  /// The counts, by content id.
  ///
  /// # Errors
  ///
  /// [`TextError::Verdict`] when the files do not read.
  pub fn read(&self) -> Result<PieceCounts, TextError> {
    Ok(read_pieces(&self.artifact)?)
  }
}

/// Builds (or finds) the piece counts of `texts`, a view's texts at `level` ([`Texts::of_view`]), under the
/// tokeniser of `entry`.
///
/// Any entry with a `tokenizer.json` serves: a text encoder, a static table or a tokeniser alone.
///
/// # Errors
///
/// [`TextError::NotFetched`] when the tokeniser is not in the store, [`TextError::Spec`] when the entry lists none,
/// [`TextError::Tokenizer`] when a text does not encode, and [`TextError::Cancelled`] when `cancel` fires.
pub fn pieces(
  store: &Store,
  entry: &ModelEntry,
  texts: &Texts,
  level: TextLevel,
  cancel: &Cancel,
) -> Result<StoredPieces, TextError> {
  pieces_keyed(store, entry, texts, texts.digest()?, level, cancel)
}

/// [`pieces`] for a caller that already holds `digest`, the [`Texts::digest`] of `texts`.
///
/// # Errors
///
/// The errors of [`pieces`], less the digest's.
pub(crate) fn pieces_keyed(
  store: &Store,
  entry: &ModelEntry,
  texts: &Texts,
  digest: Key,
  level: TextLevel,
  cancel: &Cancel,
) -> Result<StoredPieces, TextError> {
  // The tokeniser's file is looked for only when the counts are made: found counts (here or on the tier) need none.
  let key = ModelFiles::key_of(entry, "tokenizer.json", PIECES_NEED)?;

  let recipe = Recipe::new("text.pieces", producer!("the-text/pieces", PIECES_VERSION))
    .input(key)
    .params(&json!({"level": level, "texts": digest.to_hex()}))?;

  let (artifact, outcome) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    let (_, path) = ModelFiles::one(store, entry, "tokenizer.json", PIECES_NEED)?;
    let tokenizer = TextTokenizer::open(&path, None, 0, false)?;
    let counts = texts
      .texts
      .par_iter()
      .map(|text| {
        cancel.check()?;

        tokenizer.pieces(text)
      })
      .collect::<Result<Vec<_>, TextError>>()?;

    let width = counts.iter().map(Vec::len).max().unwrap_or(0).max(1);
    let mut table = Vec::with_capacity(counts.len() * width);

    for row in &counts {
      table.extend_from_slice(row);
      table.extend(std::iter::repeat_n(0, width - row.len()));
    }

    Ok(write_pieces(dir, &texts.ids, &table, width)?)
  })?;

  Ok(StoredPieces { artifact, outcome })
}
