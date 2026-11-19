//! The `text.tokens` artifact: the token ids of a dataset's texts at one level, under one tokeniser and spec.
//!
//! It is exact and cheap, and keyed by its crate's closure: a tokeniser upgrade rebuilds it in milliseconds. The
//! targets take its *content* hash, not its key, so a rebuild that changes no id leaves the targets' key alone.
//!
//! Files: `ids.npy` (u64 content ids, rising), `tokens/ids.npy` (u32 `[n, width]`, each row padded with the pad id)
//! and `tokens/mask.npy` (u8 `[n, width]`, 1 for a real token).

use std::borrow::Borrow;

use serde::Serialize;
use serde_json::json;
use the_store::{Artifact, Cancel, Determinism, Key, NpyWriter, Outcome, Producer, Recipe, Store, producer};
use the_verdict::artifacts::text::{TEXT_IDS, TextLevel};
use the_view::View;

use crate::TextError;
use crate::tokenize::TextTokenizer;

/// The version of the `text.tokens` producer; bumped when it writes other bytes for the same inputs.
pub const TOKENS_VERSION: u32 = 1;

/// The token ids, `[n, width]`, padded with the pad id.
pub const TOKEN_IDS: &str = "tokens/ids.npy";

/// The mask of the real tokens, `[n, width]`.
pub const TOKEN_MASK: &str = "tokens/mask.npy";

/// The texts of a dataset at one level: content ids, rising, and each id's normalised text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Texts {
  /// The content ids, strictly rising.
  pub ids: Vec<u64>,
  /// The text of each id.
  pub texts: Vec<String>,
}

impl Texts {
  /// Every text of the view's dataset at `level`, in id order.
  ///
  /// The whole dataset's texts are taken, not only the selected tasks', so that every view of one dataset shares
  /// one set of targets.
  #[must_use]
  pub fn of_view(view: &View, level: TextLevel) -> Self {
    let name = level_name(level);
    let (ids, texts) = view
      .dataset()
      .texts()
      .iter()
      .filter(|(_, unit, _)| unit.name() == name)
      .map(|(id, _, text)| (id.0, text.to_owned()))
      .unzip();

    Self { ids, texts }
  }

  /// The number of texts.
  #[must_use]
  pub fn len(&self) -> usize {
    self.ids.len()
  }

  /// Whether there is none.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.ids.is_empty()
  }

  /// A digest of the `(content id, text)` pairs: what a recipe names the texts by.
  ///
  /// # Errors
  ///
  /// [`TextError::Store`] if the pairs cannot be written as the parameters of a recipe.
  pub fn digest(&self) -> Result<Key, TextError> {
    let pairs: Vec<(u64, &str)> = self
      .ids
      .iter()
      .copied()
      .zip(self.texts.iter().map(String::as_str))
      .collect();
    let recipe = Recipe::new("text.texts", Producer::with_closure("the-text/texts", "1", "content")).params(&pairs)?;

    Ok(recipe.key())
  }
}

/// The name THE-IR gives a text level.
#[must_use]
pub const fn level_name(level: TextLevel) -> &'static str {
  match level {
    TextLevel::Sentence => "sentence",
    TextLevel::Label => "label",
  }
}

/// How texts are tokenised: the keyed tokenisation fields of a spec.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TokenSpec {
  /// What goes in front of every text.
  pub prefix: String,
  /// The longest row, in tokens, special tokens included.
  pub max_length: u32,
  /// Whether the special tokens are added.
  pub special: bool,
}

/// A `text.tokens` artifact in the store.
#[derive(Debug)]
pub struct StoredTokens {
  /// The artifact.
  pub artifact: Artifact,
  /// Whether it was made now or found.
  pub outcome: Outcome,
}

impl StoredTokens {
  /// The content hash of the files: what the targets' key takes.
  #[must_use]
  pub fn content(&self) -> Key {
    self.artifact.manifest.output
  }

  /// The content ids and each one's token ids, without the padding.
  ///
  /// # Errors
  ///
  /// [`TextError::Store`] when a file is missing or of another dtype, and [`TextError::Shape`] when the tables do
  /// not agree.
  pub fn rows(&self) -> Result<(Vec<u64>, Vec<Vec<u32>>), TextError> {
    let ids = self.artifact.npy(TEXT_IDS)?.as_slice::<u64>()?.to_vec();
    let tokens = self.artifact.npy(TOKEN_IDS)?;
    let mask = self.artifact.npy(TOKEN_MASK)?;

    let shape = || TextError::Shape(format!("{TOKEN_IDS} is {:?} for {} ids", tokens.shape(), ids.len()));
    let width = match tokens.shape() {
      &[rows, width] if usize::try_from(rows).ok() == Some(ids.len()) && mask.shape() == tokens.shape() => {
        usize::try_from(width).map_err(|_| shape())?
      }
      _ => return Err(shape()),
    };

    let (tokens, mask) = (tokens.as_slice::<u32>()?, mask.as_slice::<u8>()?);
    let rows = tokens
      .chunks_exact(width.max(1))
      .zip(mask.chunks_exact(width.max(1)))
      .map(|(row, real)| {
        row
          .iter()
          .zip(real)
          .filter(|&(_, &on)| on != 0)
          .map(|(&id, _)| id)
          .collect()
      })
      .take(ids.len())
      .collect();

    Ok((ids, rows))
  }
}

/// The producer of `text.tokens`, keyed by this crate's closure.
#[must_use]
pub fn tokens_producer() -> Producer {
  producer!("the-text/tokens", TOKENS_VERSION)
}

/// The recipe of `text.tokens`: the tokeniser file's key, the spec's tokenisation fields, the level and the digest
/// of the texts, under `producer`.
///
/// # Errors
///
/// [`TextError::Store`] if the parameters cannot be written.
pub fn tokens_recipe(
  tokenizer: Key,
  spec: &TokenSpec,
  level: TextLevel,
  texts: Key,
  producer: Producer,
) -> Result<Recipe, TextError> {
  Ok(
    Recipe::new("text.tokens", producer)
      .input(tokenizer)
      .params(&json!({"spec": spec, "level": level, "texts": texts.to_hex()}))?,
  )
}

/// Tokenises `texts` with the tokeniser `open` gives (whose file is the `hub.file` `tokenizer_key`) into a
/// `text.tokens` artifact, or finds it; `open` runs only when the artifact is made. `producer` is
/// [`tokens_producer`] everywhere but in the test that rebuilds the artifact under another closure.
///
/// # Errors
///
/// The errors of `open`, [`TextError::Tokenizer`] when a text does not encode, [`TextError::Store`] when the
/// artifact cannot be written, and [`TextError::Cancelled`] when `cancel` fires.
#[expect(
  clippy::too_many_arguments,
  reason = "each argument is a distinct input of the recipe or the work"
)]
pub fn tokens<T: Borrow<TextTokenizer>>(
  store: &Store,
  tokenizer_key: Key,
  open: impl FnOnce() -> Result<T, TextError> + Send,
  spec: &TokenSpec,
  level: TextLevel,
  texts: &Texts,
  producer: Producer,
  cancel: &Cancel,
) -> Result<StoredTokens, TextError> {
  tokens_keyed(
    store,
    tokenizer_key,
    open,
    spec,
    level,
    texts,
    texts.digest()?,
    producer,
    cancel,
  )
}

/// [`tokens`] for a caller that already holds `digest`, the [`Texts::digest`] of `texts`.
///
/// # Errors
///
/// The errors of [`tokens`], less the digest's.
#[expect(
  clippy::too_many_arguments,
  reason = "each argument is a distinct input of the recipe or the work"
)]
pub(crate) fn tokens_keyed<T: Borrow<TextTokenizer>>(
  store: &Store,
  tokenizer_key: Key,
  open: impl FnOnce() -> Result<T, TextError> + Send,
  spec: &TokenSpec,
  level: TextLevel,
  texts: &Texts,
  digest: Key,
  producer: Producer,
  cancel: &Cancel,
) -> Result<StoredTokens, TextError> {
  let recipe = tokens_recipe(tokenizer_key, spec, level, digest, producer)?;

  let (artifact, outcome) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    let opened = open()?;
    let tokenizer: &TextTokenizer = opened.borrow();
    let rows = tokenizer.encode_all(&spec.prefix, &texts.texts, cancel)?;
    let width = rows.iter().map(Vec::len).max().unwrap_or(0).max(1);
    let mut ids = Vec::with_capacity(rows.len() * width);
    let mut mask = Vec::with_capacity(rows.len() * width);

    for row in &rows {
      ids.extend_from_slice(row);
      ids.extend(std::iter::repeat_n(tokenizer.pad_id(), width - row.len()));
      mask.extend(std::iter::repeat_n(1_u8, row.len()));
      mask.extend(std::iter::repeat_n(0_u8, width - row.len()));
    }

    let shape = [rows.len() as u64, width as u64];

    Ok(vec![
      NpyWriter::write_vec(dir, TEXT_IDS, &texts.ids)?,
      NpyWriter::write_array(dir, TOKEN_IDS, &shape, &ids)?,
      NpyWriter::write_array(dir, TOKEN_MASK, &shape, &mask)?,
    ])
  })?;

  Ok(StoredTokens { artifact, outcome })
}
