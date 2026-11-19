//! The `text.targets` artifact: one unit-length vector per text of a dataset at one level, under one encoder.
//!
//! Targets are computed once per (dataset texts, encoder) on Flex in f32, independent of folds and subjects: their
//! key leaves the device out, so another backend is refused. They are not bit-reproducible across machines, so they
//! are keyed by the numerics epoch, never by this crate's closure, and their key moves only with the epoch, the
//! model's files, the spec, the level or the token ids: the recipe takes the content hash of `text.tokens`, so a
//! rebuilt tokeniser that changes no id leaves it alone.
//!
//! Files: `ids.npy` and `vectors/vectors.npy`, written by [`the_verdict::artifacts::text`], and `card.json` (the
//! model's name, commit, licence, the load report, the parity record or `null`).

use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use the_compute::{Backend, Compute, FloatKind, NUMERICS_EPOCH};
use the_hub::ModelEntry;
use the_hub::source::ModelSpec;
use the_store::{Artifact, Cancel, Determinism, Key, Outcome, Producer, Recipe, Store, write_file};
use the_verdict::TextVectors;
use the_verdict::artifacts::text::{TextLevel, read_text_vectors, write_text_vectors};
use tracing::info;

use crate::TextError;
use crate::bert::BertFamilyConfig;
use crate::encoder::{STATIC_MAX_LENGTH, TextEncoder, bert_tokenizer, prefix, spec};
use crate::load::ModelFiles;
use crate::tokenize::TextTokenizer;
use crate::tokens::{StoredTokens, Texts, TokenSpec, tokens_keyed, tokens_producer};

/// The version of the `text.targets` producer; bumped when it writes other vectors for the same inputs.
pub const TARGETS_VERSION: u32 = 1;

/// The card of a targets artifact.
pub const CARD: &str = "card.json";

/// The prefix of the files whose group hash a run's bill records.
pub const VECTORS_PREFIX: &str = "vectors/";

/// Every level a dataset's texts are embedded at, as [`targets`] and [`crate::pieces::pieces`] take it.
pub const TEXT_LEVELS: [TextLevel; 2] = [TextLevel::Sentence, TextLevel::Label];

/// A level as a recipe and a host spell it: `sentence` or `label`.
#[must_use]
pub const fn level_name(level: TextLevel) -> &'static str {
  match level {
    TextLevel::Sentence => "sentence",
    TextLevel::Label => "label",
  }
}

/// A `text.targets` artifact in the store.
#[derive(Debug)]
pub struct StoredTargets {
  /// The artifact.
  pub artifact: Artifact,
  /// Whether it was made now or found.
  pub outcome: Outcome,
  /// The token ids it was computed from.
  pub tokens: StoredTokens,
  /// The vectors' width.
  pub dim: usize,
}

impl StoredTargets {
  /// The key a run keys on.
  #[must_use]
  pub fn key(&self) -> Key {
    self.artifact.key()
  }

  /// The group hash of `vectors/`: what a run's bill records and a worker checks.
  #[must_use]
  pub fn vectors(&self) -> Key {
    self.artifact.manifest.group_hash(VECTORS_PREFIX)
  }

  /// The card: name, commit, licence, load report, parity.
  ///
  /// # Errors
  ///
  /// [`TextError::Store`], [`TextError::Io`] or [`TextError::Json`] when the card does not read.
  pub fn card(&self) -> Result<Value, TextError> {
    let path = self.artifact.path(CARD)?;
    let bytes = std::fs::read(&path).map_err(|source| TextError::io(&path, source))?;

    serde_json::from_slice(&bytes).map_err(|source| TextError::Json { path, source })
  }

  /// The ids and vectors, widened to f64.
  ///
  /// # Errors
  ///
  /// [`TextError::Verdict`] when the files do not read.
  pub fn read(&self) -> Result<TextVectors, TextError> {
    Ok(read_text_vectors(&self.artifact)?)
  }
}

/// The producer of `text.targets`: keyed by the numerics epoch, not by a closure.
#[must_use]
pub fn targets_producer() -> Producer {
  Producer::with_closure("the-text/targets", TARGETS_VERSION.to_string(), NUMERICS_EPOCH)
}

/// The recipe of `text.targets`: the model files' keys (sorted by path), the keyed spec, the level and the content
/// hash of the `text.tokens` the vectors are computed from.
///
/// # Errors
///
/// [`TextError::Store`] if the parameters cannot be written.
pub fn targets_recipe(
  files: &[(String, Key)],
  spec: &Value,
  level: TextLevel,
  tokens: Key,
) -> Result<Recipe, TextError> {
  Ok(
    Recipe::new("text.targets", targets_producer())
      .inputs(files.iter().map(|(_, key)| *key))
      .input(tokens)
      .params(&json!({"spec": spec, "level": level}))?,
  )
}

/// What the tokeniser of an entry reads.
const TOKENIZER_NEED: &str = "the tokeniser reads";

/// An entry's tokeniser file (its key and where its bytes are) and the tokenisation part of its spec, from the
/// registry and the store's index alone: nothing is parsed.
///
/// # Errors
///
/// [`TextError::NotFetched`] when the file is not in the store, and [`TextError::Unsupported`] for an entry that
/// embeds nothing.
fn token_source(store: &Store, entry: &ModelEntry) -> Result<(Key, PathBuf, TokenSpec), TextError> {
  let (_, spec) = token_spec(entry)?;
  let (key, path) = ModelFiles::one(store, entry, "tokenizer.json", TOKENIZER_NEED)?;

  Ok((key, path, spec))
}

/// An entry's tokeniser key and the tokenisation part of its spec, from the registry alone: no store is read.
///
/// # Errors
///
/// [`TextError::Unsupported`] for an entry that embeds nothing, and the registry's errors for a tokeniser it does
/// not list or has no checksum for.
fn token_spec(entry: &ModelEntry) -> Result<(Key, TokenSpec), TextError> {
  let spec = match &entry.spec {
    ModelSpec::TextEncoder { max_length, .. } => TokenSpec {
      prefix: prefix(entry),
      max_length: *max_length,
      special: true,
    },
    ModelSpec::StaticEmbedding { .. } => TokenSpec {
      prefix: String::new(),
      max_length: STATIC_MAX_LENGTH,
      special: false,
    },
    ModelSpec::Tokenizer | ModelSpec::LanguageModel => {
      return Err(TextError::Unsupported {
        name: entry.name.clone(),
        reason: format!("a {:?} has no encoder", entry.role),
      });
    }
  };

  Ok((ModelFiles::key_of(entry, "tokenizer.json", TOKENIZER_NEED)?, spec))
}

/// Opens the tokeniser at `path` as `entry`'s encoder sets it up; for a transformer, reads `config.json` for the pad
/// id.
///
/// # Errors
///
/// [`TextError::NotFetched`] when `config.json` is not in the store, and the errors of the config and the
/// tokeniser.
fn open_tokenizer(store: &Store, entry: &ModelEntry, path: &Path) -> Result<TextTokenizer, TextError> {
  match &entry.spec {
    ModelSpec::TextEncoder { max_length, .. } => {
      let (_, config) = ModelFiles::one(store, entry, "config.json", TOKENIZER_NEED)?;

      bert_tokenizer(
        entry,
        path,
        *max_length,
        BertFamilyConfig::from_file(&config)?.pad_token_id,
      )
    }
    ModelSpec::StaticEmbedding { .. } => TextTokenizer::open(path, Some(STATIC_MAX_LENGTH as usize), 0, false),
    ModelSpec::Tokenizer | ModelSpec::LanguageModel => Err(TextError::Unsupported {
      name: entry.name.clone(),
      reason: format!("a {:?} has no encoder", entry.role),
    }),
  }
}

/// The tokeniser of an entry as its encoder sets it up, its file's key, and the tokenisation part of its spec.
///
/// Reads `tokenizer.json` and, for a transformer, `config.json` (for the pad id); never the weights.
///
/// # Errors
///
/// [`TextError::NotFetched`] when a file is not in the store, and the errors of the config and the tokeniser.
pub fn tokenizer_of(store: &Store, entry: &ModelEntry) -> Result<(TextTokenizer, Key, TokenSpec), TextError> {
  let (key, path, spec) = token_source(store, entry)?;

  Ok((open_tokenizer(store, entry, &path)?, key, spec))
}

/// Builds (or finds) the targets of `texts`, a view's texts at `level` ([`Texts::of_view`]), under `entry`, on
/// `compute` (Flex) in f32.
///
/// The token ids are found (here or on the store's tier) or built first, then the targets; a model file is looked
/// for only when one of them has to be computed, so a store that holds or can fetch both needs none.
///
/// # Errors
///
/// [`TextError::NotFetched`] when a model file is not in the store (the message is the fetch command),
/// [`TextError::Unsupported`] for an entry that embeds nothing or a `compute` that is not Flex, the errors of the
/// encoder, and [`TextError::Cancelled`] when `cancel` fires.
pub fn targets(
  store: &Store,
  entry: &ModelEntry,
  texts: &Texts,
  level: TextLevel,
  compute: &Compute,
  cancel: &Cancel,
) -> Result<StoredTargets, TextError> {
  targets_keyed(store, entry, texts, texts.digest()?, level, compute, cancel)
}

/// [`targets`] for a caller that already holds `digest`, the [`Texts::digest`] of `texts`.
///
/// # Errors
///
/// The errors of [`targets`], less the digest's.
pub(crate) fn targets_keyed(
  store: &Store,
  entry: &ModelEntry,
  texts: &Texts,
  digest: Key,
  level: TextLevel,
  compute: &Compute,
  cancel: &Cancel,
) -> Result<StoredTargets, TextError> {
  if compute.identity().backend != Backend::Flex {
    return Err(TextError::Unsupported {
      name: entry.name.clone(),
      reason: format!(
        "targets are computed on Flex, since their key names no device; {} was given",
        compute.identity().id
      ),
    });
  }

  let keyed = spec(entry)?;
  let (tokenizer_key, token_spec) = token_spec(entry)?;
  let stored_tokens = tokens_keyed(
    store,
    tokenizer_key,
    || {
      let (_, path) = ModelFiles::one(store, entry, "tokenizer.json", TOKENIZER_NEED)?;

      open_tokenizer(store, entry, &path)
    },
    &token_spec,
    level,
    texts,
    digest,
    tokens_producer(),
    cancel,
  )?;

  let files = ModelFiles::keys_of(entry)?;
  let recipe = targets_recipe(&files, &keyed, level, stored_tokens.content())?;
  let dim = match &entry.spec {
    ModelSpec::TextEncoder { dim, .. } | ModelSpec::StaticEmbedding { dim, .. } => *dim as usize,
    ModelSpec::Tokenizer | ModelSpec::LanguageModel => 0,
  };

  let (artifact, outcome) = store.get_or_create_prehashed(&recipe, Determinism::Recipe, |dir| {
    let encoder = TextEncoder::open(store, entry, compute, FloatKind::F32)?;
    let (ids, rows) = stored_tokens.rows()?;
    let vectors = encoder.encode_ids(&rows, cancel)?;

    let card = json!({
      "name": entry.name,
      "revision": entry.source.revision,
      "license": entry.card.license,
      "license_class": entry.card.license_class,
      "spec": keyed,
      "load": encoder.report(),
      "dtype": "f32",
      "device": compute.identity().id,
      "parity": Value::Null,
    });

    let mut entries = write_text_vectors(dir, &ids, &vectors, dim)?;
    entries.push(write_file(dir, CARD, &serde_json::to_vec_pretty(&card)?)?);

    Ok(entries)
  })?;

  info!(model = %entry.name, texts = texts.len(), ?outcome, key = %artifact.key().to_hex(), "text targets");

  Ok(StoredTargets {
    artifact,
    outcome,
    tokens: stored_tokens,
    dim,
  })
}
