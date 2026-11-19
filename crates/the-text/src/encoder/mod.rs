//! [`TextEncoder`]: a registry entry built into an encoder from its files in the store, and the encoding of texts in
//! batches bucketed by token count.

mod pool;

use std::path::Path;

use burn::tensor::{Int, Tensor, TensorData};
use rayon::prelude::*;
use serde_json::{Value, json};
use the_compute::{Compute, FloatKind};
use the_hub::ModelEntry;
use the_hub::source::{Family, ModelSpec, Pooling, PoolingKind};
use the_store::{Cancel, Store};

use crate::TextError;
use crate::bert::{BertFamily, BertFamilyConfig, Defect, Positions};
use crate::load::{Cast, LoadReport, ModelFiles, load_bert};
use crate::statics::Static;
use crate::tokenize::{Encoded, TextTokenizer};

pub use pool::{pool, to_f32, to_f64};

// model2vec's own default; a static entry records no maximum length.
/// The longest text, in tokens, a static table reads.
pub const STATIC_MAX_LENGTH: u32 = 512;

// A batch's attention scores take rows x heads x seq^2 values; at the longest inputs this keeps one batch's scores
// near a hundred megabytes in f32 while short texts still fill a batch.
/// The most tokens a batch holds, padding included.
pub const BATCH_TOKENS: usize = 4096;

/// The most rows a batch holds.
pub const BATCH_ROWS: usize = 64;

/// What an encoder is built from: a transformer or a static table.
#[derive(Debug)]
enum Kind {
  /// A BERT-family transformer and its tokeniser.
  Bert {
    /// The module, loaded.
    module: Box<BertFamily>,
    /// The tokeniser, truncating at the entry's length.
    tokenizer: Box<TextTokenizer>,
  },
  /// A static table.
  Static(Static),
}

/// A registry entry built into an encoder: tokenise, encode, pool, normalise.
#[derive(Debug)]
pub struct TextEncoder {
  /// The entry's name.
  name: String,
  /// The module or the table.
  kind: Kind,
  /// What goes in front of every text.
  prefix: String,
  /// How tokens become one vector.
  pooling: Pooling,
  /// The device the module runs on.
  compute: Compute,
  /// The vector width.
  dim: usize,
  /// What the load applied, for a transformer.
  report: Option<LoadReport>,
}

/// The keyed spec of an entry: the family, the pooling, the prefix and the maximum length; no file and no work.
///
/// # Errors
///
/// [`TextError::Unsupported`] for a tokeniser or a language model, which embed nothing.
pub fn spec(entry: &ModelEntry) -> Result<Value, TextError> {
  match &entry.spec {
    ModelSpec::TextEncoder {
      family,
      pooling,
      max_length,
      ..
    } => Ok(json!({
      "family": family,
      "pooling": pooling,
      "prefix": prefix(entry),
      "max_length": max_length,
    })),
    ModelSpec::StaticEmbedding { normalize, .. } => Ok(json!({
      "family": Family::Static,
      "pooling": Pooling { kind: PoolingKind::MaskedMean, normalize: *normalize },
      "prefix": "",
      "max_length": STATIC_MAX_LENGTH,
    })),
    ModelSpec::Tokenizer | ModelSpec::LanguageModel => Err(unsupported(entry)),
  }
}

/// The prefix the entry's `use_prefix` names, or none.
#[must_use]
pub fn prefix(entry: &ModelEntry) -> String {
  match &entry.spec {
    ModelSpec::TextEncoder {
      prefixes, use_prefix, ..
    } => match use_prefix.as_deref() {
      Some("query") => prefixes.query.clone(),
      Some("passage") => prefixes.passage.clone(),
      _ => String::new(),
    },
    _ => String::new(),
  }
}

/// The error for an entry that embeds nothing.
fn unsupported(entry: &ModelEntry) -> TextError {
  TextError::Unsupported {
    name: entry.name.clone(),
    reason: format!("a {:?} has no encoder", entry.role),
  }
}

/// Opens the BERT-family module of an entry's files: the config checked against the entry, the weights loaded.
///
/// # Errors
///
/// [`TextError::Spec`] when the files disagree with the entry, and the errors of the config, the tokeniser and the
/// load.
pub fn open_bert(
  entry: &ModelEntry,
  files: &ModelFiles,
  compute: &Compute,
  dtype: FloatKind,
  defect: Defect,
) -> Result<(BertFamily, TextTokenizer, LoadReport), TextError> {
  let ModelSpec::TextEncoder {
    family,
    dim,
    max_length,
    ..
  } = &entry.spec
  else {
    return Err(unsupported(entry));
  };
  let disagree = |reason: String| TextError::Spec {
    name: entry.name.clone(),
    reason,
  };

  files.check_pooling(entry)?;

  let config = BertFamilyConfig::from_file(&files.path("config.json")?)?;
  let model_family = match config.positions {
    Positions::Absolute => Family::Bert,
    Positions::PaddingOffset { .. } => Family::XlmRoberta,
  };

  if model_family != *family {
    return Err(disagree(format!(
      "config.json is a {}, the registry says {family:?}",
      config.model_type
    )));
  }

  if *dim as usize != config.hidden_size {
    return Err(disagree(format!(
      "the width is {}, the registry says dim = {dim}",
      config.hidden_size
    )));
  }

  // The RoBERTa family's positions start after the pad id, so they reach `pad + 1 + max_length`.
  let positions = match config.positions {
    Positions::Absolute => config.max_position_embeddings,
    Positions::PaddingOffset { pad } => config
      .max_position_embeddings
      .saturating_sub(usize::try_from(pad).unwrap_or(usize::MAX).saturating_add(1)),
  };

  if *max_length == 0 || *max_length as usize > positions {
    return Err(disagree(format!(
      "max_length {max_length} is not within the {positions} positions the model has"
    )));
  }

  let tokenizer = bert_tokenizer(entry, &files.path("tokenizer.json")?, *max_length, config.pad_token_id)?;
  let mut module = config.init(compute.device(), defect);
  let report = load_bert(&mut module, &files.path("model.safetensors")?, dtype, Cast::ToRequested)?;

  Ok((module, tokenizer, report))
}

/// A transformer's tokeniser as its encoder runs it: cut at `max_length` pieces, padded with `pad`, special tokens on.
///
/// # Errors
///
/// [`TextError::Spec`] when `pad` is not a token id, and the tokeniser's errors.
pub(crate) fn bert_tokenizer(
  entry: &ModelEntry,
  path: &Path,
  max_length: u32,
  pad: i64,
) -> Result<TextTokenizer, TextError> {
  let pad = u32::try_from(pad).map_err(|_| TextError::Spec {
    name: entry.name.clone(),
    reason: format!("the pad id {pad} is out of range"),
  })?;

  TextTokenizer::open(path, Some(max_length as usize), pad, true)
}

impl TextEncoder {
  /// Builds `entry` from its files in `store` on `compute`, its parameters in `dtype`.
  ///
  /// A static table ignores `dtype`: it sums on the host in f64 and stores f32.
  ///
  /// # Errors
  ///
  /// [`TextError::NotFetched`] when a file is not in the store (the message is the fetch command),
  /// [`TextError::Unsupported`] for an entry that embeds nothing, and the errors of [`open_bert`].
  pub fn open(store: &Store, entry: &ModelEntry, compute: &Compute, dtype: FloatKind) -> Result<Self, TextError> {
    let files = ModelFiles::open(store, entry)?;
    let pooling = crate::load::pooling_of(&entry.spec).ok_or_else(|| unsupported(entry))?;

    let (kind, dim, report) = match &entry.spec {
      ModelSpec::TextEncoder { dim, .. } => {
        let (module, tokenizer, report) = open_bert(entry, &files, compute, dtype, Defect::None)?;

        (
          Kind::Bert {
            module: Box::new(module),
            tokenizer: Box::new(tokenizer),
          },
          *dim as usize,
          Some(report),
        )
      }
      ModelSpec::StaticEmbedding { normalize, dim } => {
        let table = Static::model2vec(
          &files.path("model.safetensors")?,
          &files.path("tokenizer.json")?,
          *normalize,
          STATIC_MAX_LENGTH as usize,
        )?;

        if table.dim() != *dim as usize {
          return Err(TextError::Spec {
            name: entry.name.clone(),
            reason: format!("the table is {} wide, the registry says dim = {dim}", table.dim()),
          });
        }

        (Kind::Static(table), *dim as usize, None)
      }
      ModelSpec::Tokenizer | ModelSpec::LanguageModel => return Err(unsupported(entry)),
    };

    Ok(Self {
      name: entry.name.clone(),
      kind,
      prefix: prefix(entry),
      pooling,
      compute: compute.clone(),
      dim,
      report,
    })
  }

  /// The entry's name.
  #[must_use]
  pub fn name(&self) -> &str {
    &self.name
  }

  /// The vector width.
  #[must_use]
  pub const fn dim(&self) -> usize {
    self.dim
  }

  /// What the load applied, for a transformer.
  #[must_use]
  pub const fn report(&self) -> Option<&LoadReport> {
    self.report.as_ref()
  }

  /// The prefix put in front of every text.
  #[must_use]
  pub fn prefix(&self) -> &str {
    &self.prefix
  }

  /// The tokeniser the encoder reads its texts with.
  #[must_use]
  pub fn tokenizer(&self) -> Option<&TextTokenizer> {
    match &self.kind {
      Kind::Bert { tokenizer, .. } => Some(tokenizer),
      Kind::Static(table) => table.tokenizer(),
    }
  }

  /// Prefixes, tokenises, truncates, encodes in batches bucketed by token count, pools and normalises: one vector
  /// per text, row-major `[texts, dim]`, in the order of `texts`.
  ///
  /// # Errors
  ///
  /// [`TextError::Tokenizer`] when a text does not encode, and [`TextError::Cancelled`] when `cancel` fires.
  pub fn encode(&self, texts: &[&str], cancel: &Cancel) -> Result<Vec<f32>, TextError> {
    match &self.kind {
      Kind::Bert { tokenizer, .. } => self.encode_ids(&tokenizer.encode_all(&self.prefix, texts, cancel)?, cancel),
      Kind::Static(table) => {
        let prefixed: Vec<String> = texts.iter().map(|text| format!("{}{text}", self.prefix)).collect();

        table.encode(&prefixed, cancel)
      }
    }
  }

  /// One vector per row of token ids (already prefixed, truncated and with their special tokens), row-major.
  ///
  /// Rows are sorted by length and cut into batches of at most [`BATCH_ROWS`] rows and [`BATCH_TOKENS`] tokens, so
  /// little padding is computed; the batches run in parallel on the caller's pool and the vectors return in the
  /// order of `rows`. The batches depend on the lengths alone, never on the number of threads.
  ///
  /// # Errors
  ///
  /// [`TextError::Shape`] when an output cannot be read back, and [`TextError::Cancelled`] when `cancel` fires.
  pub fn encode_ids(&self, rows: &[Vec<u32>], cancel: &Cancel) -> Result<Vec<f32>, TextError> {
    let (module, tokenizer) = match &self.kind {
      Kind::Bert { module, tokenizer } => (module, tokenizer),
      Kind::Static(table) => return table.pool_all(rows, cancel),
    };

    let batches = buckets(rows);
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
        let device = self.compute.device();
        let tensor =
          |values: &[i64]| Tensor::<2, Int>::from_data(TensorData::new(values.to_vec(), padded.shape), device);
        let mask = tensor(&padded.mask);
        let hidden = module.forward(tensor(&padded.ids), mask.clone(), tensor(&padded.types));

        to_f32(pool(hidden, mask, self.pooling))
      })
      .collect::<Result<Vec<_>, TextError>>()?;

    let mut out = vec![0.0_f32; rows.len() * self.dim];

    for (batch, vectors) in batches.iter().zip(&pooled) {
      for (&row, vector) in batch.iter().zip(vectors.chunks_exact(self.dim)) {
        out[row * self.dim..(row + 1) * self.dim].copy_from_slice(vector);
      }
    }

    Ok(out)
  }
}

/// The rows of each batch: indices sorted by length, longest first (ties by index), cut greedily.
#[must_use]
pub fn buckets(rows: &[Vec<u32>]) -> Vec<Vec<usize>> {
  let mut order: Vec<usize> = (0..rows.len()).collect();
  order.sort_by_key(|&row| (std::cmp::Reverse(rows[row].len()), row));

  let mut batches: Vec<Vec<usize>> = Vec::new();

  for row in order {
    let fits = batches.last().is_some_and(|batch| {
      // Sorted longest first, so the batch's first row sets its width.
      let width = rows[batch[0]].len().max(1);

      batch.len() < BATCH_ROWS && (batch.len() + 1) * width <= BATCH_TOKENS
    });

    match batches.last_mut() {
      Some(batch) if fits => batch.push(row),
      _ => batches.push(vec![row]),
    }
  }

  batches
}
