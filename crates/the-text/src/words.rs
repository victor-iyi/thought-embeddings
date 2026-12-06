//! The `text.word_targets` artifact: one vector per word, each word encoded in isolation, read at one hidden layer of
//! a BERT-family encoder, averaged over the word's own pieces, centred on the whole vocabulary and made unit length.
//!
//! d'Ascoli et al. (2025) decode words toward a middle layer of a language model, each word alone. The centring is on
//! every word of the dataset's text table, which carries no brain data, so it is the same for every fold: it is done
//! once here, and the uncentred vectors are kept beside the centred ones (`raw/raw.npy`) with the mean in the card.
//!
//! Files: `ids.npy` and `vectors/vectors.npy` (as `text.targets` writes them, so a run reads either the same way),
//! `raw/raw.npy` and `card.json`.

use burn::tensor::{Int, Tensor, TensorData};
use rayon::prelude::*;
use serde_json::json;
use the_compute::{Backend, Compute, FloatKind, NUMERICS_EPOCH};
use the_hub::ModelEntry;
use the_store::{Artifact, Cancel, Determinism, Key, NpyWriter, Outcome, Producer, Recipe, Store, write_file};
use the_verdict::artifacts::text::write_text_vectors;
use tracing::info;

use crate::TextError;
use crate::bert::{BertFamily, Defect};
use crate::encoder::{BATCH_ROWS, open_bert, spec};
use crate::load::ModelFiles;
use crate::tokenize::{Encoded, TextTokenizer};
use crate::tokens::Texts;

/// The version of the `text.word_targets` producer; bumped when it writes other vectors for the same inputs.
pub const WORD_TARGETS_VERSION: u32 = 1;

/// The hidden layer read by default: the middle of a 12-layer base model.
pub const DEFAULT_LAYER: usize = 6;

/// The uncentred vectors, beside the centred ones.
pub const RAW: &str = "raw/raw.npy";

/// The card of a word-targets artifact.
pub const CARD: &str = "card.json";

/// The prefix of the files whose group hash a run's bill records.
pub const VECTORS_PREFIX: &str = "vectors/";

// Below this a vector is all zeros: dividing by its length would turn rounding noise into a direction.
/// The smallest length a centred vector is divided by.
const NORM_FLOOR: f64 = 1e-12;

/// A `text.word_targets` artifact in the store.
#[derive(Debug)]
pub struct StoredWordTargets {
  /// The artifact.
  pub artifact: Artifact,
  /// Whether it was made now or found.
  pub outcome: Outcome,
  /// The vectors' width.
  pub dim: usize,
  /// The hidden layer read.
  pub layer: usize,
}

impl StoredWordTargets {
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

  /// The card the artifact was written with: the model, the layer, the pooling and the mean it was centred on.
  ///
  /// # Errors
  ///
  /// [`TextError::Io`] or [`TextError::Json`] when the card does not read.
  ///
  /// # Examples
  ///
  /// The test `word_targets_resolve_through_the_provider_at_their_layer` in `tests/words.rs` reads the layer back
  /// from it.
  pub fn card(&self) -> Result<serde_json::Value, TextError> {
    let path = self.artifact.path(CARD)?;
    let bytes = std::fs::read(&path).map_err(|source| TextError::io(&path, source))?;

    serde_json::from_slice(&bytes).map_err(|source| TextError::Json { path, source })
  }
}

/// The producer of `text.word_targets`: keyed by the numerics epoch, as `text.targets` is.
#[must_use]
pub fn word_targets_producer() -> Producer {
  Producer::with_closure(
    "the-text/word_targets",
    WORD_TARGETS_VERSION.to_string(),
    NUMERICS_EPOCH,
  )
}

/// The rows of each word's own pieces: a row of token ids with its first and last tokens (the specials) left out;
/// a row of two tokens or fewer keeps them all, so no word averages nothing.
///
/// # Examples
///
/// ```
/// use the_text::words::own_pieces;
///
/// assert_eq!(own_pieces(&[101, 7, 8, 102]), [false, true, true, false]);
/// assert_eq!(own_pieces(&[101, 102]), [true, true]);
/// ```
#[must_use]
pub fn own_pieces(ids: &[u32]) -> Vec<bool> {
  let count = ids.len();

  (0..count).map(|at| count <= 2 || (at > 0 && at + 1 < count)).collect()
}

/// Centres the rows of `vectors` (`[n, dim]`) on their mean, then makes each unit length, in place; returns the mean.
///
/// Sums run in f64. A row that centres to zeros stays zeros.
///
/// # Examples
///
/// ```
/// use the_text::words::centre_and_normalise;
///
/// let mut vectors = vec![1.0, 0.0, 3.0, 0.0];
/// let mean = centre_and_normalise(&mut vectors, 2);
///
/// assert_eq!(mean, [2.0, 0.0]);
/// assert_eq!(vectors, [-1.0, 0.0, 1.0, 0.0]);
/// ```
pub fn centre_and_normalise(vectors: &mut [f32], dim: usize) -> Vec<f64> {
  if dim == 0 || vectors.is_empty() {
    return vec![0.0; dim];
  }

  let rows = vectors.len() / dim;

  // Summed per column in row order, so the mean does not depend on the thread count.
  let mean: Vec<f64> = (0..dim)
    .into_par_iter()
    .map(|column| {
      #[expect(clippy::cast_precision_loss, reason = "a vocabulary is far below 2^52 words")]
      let count = rows as f64;

      (0..rows).map(|row| f64::from(vectors[row * dim + column])).sum::<f64>() / count
    })
    .collect();

  vectors.par_chunks_exact_mut(dim).for_each(|row| {
    let centred: Vec<f64> = row
      .iter()
      .zip(&mean)
      .map(|(value, mean)| f64::from(*value) - mean)
      .collect();
    let norm = centred.iter().map(|value| value * value).sum::<f64>().sqrt();
    let scale = if norm < NORM_FLOOR { 0.0 } else { 1.0 / norm };

    for (out, value) in row.iter_mut().zip(centred) {
      #[expect(clippy::cast_possible_truncation, reason = "targets are stored as f32")]
      let narrowed = (value * scale) as f32;

      *out = narrowed;
    }
  });

  mean
}

/// `[n, dim]` row-major: each of `words` encoded alone by `module` with `tokenizer` (no prefix, special tokens on),
/// the hidden state after `layer` layers averaged over the word's own pieces ([`own_pieces`]).
///
/// The words run in batches of at most [`BATCH_ROWS`] in parallel on the caller's pool, each row returned in place.
///
/// # Errors
///
/// [`TextError::Tokenizer`] for a word that does not encode, [`TextError::Shape`] when an output does not read back,
/// and [`TextError::Cancelled`] when `cancel` fires.
pub fn word_vectors(
  module: &BertFamily,
  tokenizer: &TextTokenizer,
  words: &[&str],
  layer: usize,
  compute: &Compute,
  cancel: &Cancel,
) -> Result<Vec<f32>, TextError> {
  let rows = tokenizer.encode_all("", words, cancel)?;
  let batches: Vec<Vec<usize>> = (0..rows.len())
    .collect::<Vec<_>>()
    .chunks(BATCH_ROWS)
    .map(<[usize]>::to_vec)
    .collect();
  let device = compute.device();

  let pooled = batches
    .par_iter()
    .map(|batch| {
      cancel.check()?;

      let encoded: Vec<Encoded> = batch
        .iter()
        .map(|&row| Encoded {
          ids: rows[row].clone(),
          types: vec![0; rows[row].len()],
        })
        .collect();
      let padded = tokenizer.pad(&encoded);
      let [count, width] = padded.shape;
      let tensor = |values: &[i64]| Tensor::<2, Int>::from_data(TensorData::new(values.to_vec(), padded.shape), device);
      let hidden = module.forward_upto(tensor(&padded.ids), tensor(&padded.mask), tensor(&padded.types), layer);

      // Each row's own pieces, as weights over the padded width.
      let weights: Vec<f32> = batch
        .iter()
        .flat_map(|&row| {
          let own = own_pieces(&rows[row]);
          let total = own.iter().filter(|keep| **keep).count().max(1);

          #[expect(clippy::cast_precision_loss, reason = "a word has a handful of pieces")]
          let share = 1.0 / total as f32;

          (0..width).map(move |at| {
            if own.get(at).copied().unwrap_or(false) {
              share
            } else {
              0.0
            }
          })
        })
        .collect();
      let weights = Tensor::<2>::from_data(TensorData::new(weights, [count, width]), device).reshape([count, 1, width]);
      let [_, _, dim] = hidden.dims();

      crate::encoder::to_f32(
        weights
          .matmul(hidden.cast(burn::tensor::FloatDType::F32))
          .reshape([count, dim]),
      )
    })
    .collect::<Result<Vec<_>, TextError>>()?;

  Ok(pooled.concat())
}

/// Builds (or finds) the word targets of `texts`, a view's word texts, under `entry` at hidden layer `layer`, on
/// `compute` (Flex) in f32.
///
/// # Errors
///
/// [`TextError::NotFetched`] when a model file is not in the store, [`TextError::Unsupported`] for an entry that is
/// not a BERT-family encoder or a `compute` that is not Flex, the errors of [`word_vectors`], and the store's.
pub fn word_targets(
  store: &Store,
  entry: &ModelEntry,
  texts: &Texts,
  layer: usize,
  compute: &Compute,
  cancel: &Cancel,
) -> Result<StoredWordTargets, TextError> {
  if compute.identity().id.backend != Backend::Flex {
    return Err(TextError::Unsupported {
      name: entry.name.clone(),
      reason: format!(
        "word targets are computed on Flex, since their key names no device; {} was given",
        compute.identity().id
      ),
    });
  }

  let keyed = spec(entry)?;
  let files = ModelFiles::keys_of(entry)?;
  let recipe = Recipe::new("text.word_targets", word_targets_producer())
    .inputs(files.iter().map(|(_, key)| *key))
    .params(&json!({"spec": keyed, "layer": layer, "texts": texts.digest()?}))?;
  let dim = match &entry.spec {
    the_hub::source::ModelSpec::TextEncoder { dim, .. } => *dim as usize,
    _ => {
      return Err(TextError::Unsupported {
        name: entry.name.clone(),
        reason: "word targets read a hidden layer, so they need a BERT-family encoder".to_owned(),
      });
    }
  };

  let (artifact, outcome) = store.get_or_create_prehashed(&recipe, Determinism::Recipe, |dir| {
    let model_files = ModelFiles::open(store, entry)?;
    let (module, tokenizer, report) = open_bert(entry, &model_files, compute, FloatKind::F32, Defect::None)?;
    let words: Vec<&str> = texts.texts.iter().map(String::as_str).collect();
    let mut vectors = word_vectors(&module, &tokenizer, &words, layer, compute, cancel)?;
    let width = vectors.len() / texts.len().max(1);
    let raw = NpyWriter::write_array(dir, RAW, &[texts.len() as u64, width as u64], &vectors)?;
    let mean = centre_and_normalise(&mut vectors, width);

    let card = json!({
      "name": entry.name,
      "revision": entry.source.revision,
      "license": entry.card.license,
      "spec": keyed,
      "layer": layer,
      "depth": module.depth(),
      "pooling": "mean over the word's own pieces, alone, no prefix",
      "centred_on": "every word of the text table",
      "mean": mean,
      "load": report,
      "dtype": "f32",
    });

    let mut entries = write_text_vectors(dir, &texts.ids, &vectors, width)?;
    entries.push(raw);
    entries.push(write_file(dir, CARD, &serde_json::to_vec_pretty(&card)?)?);

    Ok(entries)
  })?;

  info!(model = %entry.name, layer, words = texts.len(), ?outcome, key = %artifact.key().to_hex(), "word targets");

  Ok(StoredWordTargets {
    artifact,
    outcome,
    dim,
    layer,
  })
}
