//! Static word-vector encoders, [`Static`]: one `[V, D]` table, a tokeniser, the masked mean and an optional unit
//! length.
//!
//! Two sources share the form: a model2vec repository (`model.safetensors` with one `embeddings` tensor beside a
//! `tokenizer.json`), and a `GloVe` text file converted once into a `text.static` artifact by [`glove`], whose
//! vocabulary is whole words found by [`glove_tokens`].
//!
//! The mean is taken on the host in f64, token by token in order, then rounded to f32: there is no batch to pad and
//! no device reduction whose order could change the last bit.

mod glove;

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use rayon::prelude::*;
use the_formats::FormatsError;
use the_formats::safetensors;
use the_store::{Artifact, Cancel};

use crate::TextError;
use crate::load::STATIC_TENSOR;
use crate::tokenize::TextTokenizer;

pub use glove::{STATIC_VERSION, StoredStatic, glove, glove_tokens};

/// The norm below which a vector is left as it is rather than divided, as `F.normalize` does.
pub const NORM_FLOOR: f64 = 1e-12;

/// How a static table finds the rows of a text.
#[derive(Clone, Debug)]
enum Lookup {
  /// A `tokenizer.json`, without special tokens.
  Pieces(Box<TextTokenizer>),
  /// Whole words, as [`glove_tokens`] splits them.
  Words(HashMap<String, u32>),
}

/// A static table and how it reads a text.
#[derive(Clone, Debug)]
pub struct Static {
  /// The vectors, row-major `[rows, dim]`.
  table: Vec<f32>,
  /// The number of rows.
  rows: usize,
  /// The width.
  dim: usize,
  /// Whether a text's vector is scaled to unit length.
  normalize: bool,
  /// How a text becomes rows.
  lookup: Lookup,
}

impl Static {
  /// A model2vec table: the `embeddings` tensor of `weights` and the tokeniser `tokenizer`, truncated at
  /// `max_length` tokens.
  ///
  /// # Errors
  ///
  /// [`TextError::Io`] when a file cannot be read, [`TextError::Shape`] when the weights are not one f32 table, and
  /// [`TextError::Tokenizer`] when the tokeniser does not read.
  pub fn model2vec(weights: &Path, tokenizer: &Path, normalize: bool, max_length: usize) -> Result<Self, TextError> {
    let (table, rows, dim) = read_table(weights)?;
    let lookup = Lookup::Pieces(Box::new(TextTokenizer::open(tokenizer, Some(max_length), 0, false)?));

    Ok(Self {
      table,
      rows,
      dim,
      normalize,
      lookup,
    })
  }

  /// The table a [`glove`] conversion stored.
  ///
  /// # Errors
  ///
  /// [`TextError::Store`] when a file is missing, and the errors of reading the table and the vocabulary.
  pub fn from_stored(artifact: &Artifact) -> Result<Self, TextError> {
    glove::open(artifact)
  }

  /// The vector width.
  #[must_use]
  pub const fn dim(&self) -> usize {
    self.dim
  }

  /// The number of rows of the table.
  #[must_use]
  pub const fn rows(&self) -> usize {
    self.rows
  }

  /// The tokeniser, for a model2vec table.
  #[must_use]
  pub const fn tokenizer(&self) -> Option<&TextTokenizer> {
    match &self.lookup {
      Lookup::Pieces(tokenizer) => Some(tokenizer),
      Lookup::Words(_) => None,
    }
  }

  /// The rows `text` reads.
  ///
  /// # Errors
  ///
  /// [`TextError::Tokenizer`] when the tokeniser fails on the text.
  pub fn ids(&self, text: &str) -> Result<Vec<u32>, TextError> {
    Ok(match &self.lookup {
      Lookup::Pieces(tokenizer) => tokenizer.encode(text)?.ids,
      Lookup::Words(words) => glove_tokens(text)
        .iter()
        .filter_map(|word| words.get(word).copied())
        .collect(),
    })
  }

  /// One vector per text, row-major `[texts, dim]`, computed in parallel on the caller's pool.
  ///
  /// # Errors
  ///
  /// The errors of [`Static::ids`] and [`Static::pool`], and [`TextError::Cancelled`] when `cancel` fires.
  pub fn encode<S: AsRef<str> + Sync>(&self, texts: &[S], cancel: &Cancel) -> Result<Vec<f32>, TextError> {
    let rows = texts
      .par_iter()
      .map(|text| {
        cancel.check()?;

        self.ids(text.as_ref())
      })
      .collect::<Result<Vec<_>, TextError>>()?;

    self.pool_all(&rows, cancel)
  }

  /// One vector per row of ids, row-major `[rows, dim]`.
  ///
  /// # Errors
  ///
  /// As [`Static::pool`], and [`TextError::Cancelled`] when `cancel` fires.
  pub fn pool_all(&self, rows: &[Vec<u32>], cancel: &Cancel) -> Result<Vec<f32>, TextError> {
    let vectors = rows
      .par_iter()
      .map(|ids| {
        cancel.check()?;

        self.pool(ids)
      })
      .collect::<Result<Vec<_>, TextError>>()?;

    Ok(vectors.concat())
  }

  /// The mean of the rows `ids` names, summed in order in f64, scaled to unit length when the table says so; a
  /// text with no row is the zero vector.
  ///
  /// # Errors
  ///
  /// [`TextError::Shape`] for an id beyond the table.
  pub fn pool(&self, ids: &[u32]) -> Result<Vec<f32>, TextError> {
    let mut sum = vec![0.0_f64; self.dim];

    // In token order, on one thread: the order of a float sum is part of its result.
    for &id in ids {
      let row = usize::try_from(id).unwrap_or(usize::MAX);

      if row >= self.rows {
        return Err(TextError::Shape(format!(
          "id {id} is beyond a table of {} rows",
          self.rows
        )));
      }

      for (total, &value) in sum.iter_mut().zip(&self.table[row * self.dim..(row + 1) * self.dim]) {
        *total += f64::from(value);
      }
    }

    #[expect(clippy::cast_precision_loss, reason = "a text has far fewer than 2^52 tokens")]
    let count = ids.len().max(1) as f64;

    for total in &mut sum {
      *total /= count;
    }

    if self.normalize {
      let norm = sum
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt()
        .max(NORM_FLOOR);

      for value in &mut sum {
        *value /= norm;
      }
    }

    #[expect(clippy::cast_possible_truncation, reason = "the vectors are stored in f32")]
    Ok(sum.into_iter().map(|value| value as f32).collect())
  }
}

/// The bytes read from a table's file at a time: a multiple of four, so a chunk holds whole values.
const READ_CHUNK: usize = 1 << 20;

/// Reads the one f32 `embeddings` tensor of a safetensors file: its values, rows and width.
///
/// Only the header and the tensor's own byte range are read, in bounded chunks straight into the result, so the
/// peak is one table, never the file plus a converted copy.
fn read_table(path: &Path) -> Result<(Vec<f32>, usize, usize), TextError> {
  let io = |source| TextError::io(path, source);
  let mut file = File::open(path).map_err(io)?;
  let file_len = file.metadata().map_err(io)?.len();

  // The first eight bytes say how long the header is; the parser reports how many bytes it needs and bounds them.
  let mut head = vec![0_u8; 8];

  file.read_exact(&mut head).map_err(io)?;

  let header = match safetensors::header(&head) {
    Err(FormatsError::Truncated { needed, .. }) if needed <= file_len => {
      head.resize(
        usize::try_from(needed).map_err(|_| TextError::Shape(format!("{needed} does not fit memory")))?,
        0,
      );
      file.read_exact(&mut head[8..]).map_err(io)?;

      safetensors::header(&head)?
    }
    other => other?,
  };

  let [info] = header.tensors.as_slice() else {
    return Err(TextError::Shape(format!(
      "{}: a static table holds one tensor, this file {}",
      path.display(),
      header.tensors.len()
    )));
  };

  let &[rows, dim] = info.shape.as_slice() else {
    return Err(TextError::Shape(format!(
      "{}: {:?} is not [V, D]",
      path.display(),
      info.shape
    )));
  };

  if info.name != STATIC_TENSOR || info.dtype != "f32" {
    return Err(TextError::Shape(format!(
      "{}: the table is {:?} of {:?}, not `embeddings` of f32",
      path.display(),
      info.name,
      info.dtype
    )));
  }

  if file_len < header.file_len() {
    return Err(TextError::Shape(format!(
      "{}: the file ends at {file_len} bytes, its header describes {}",
      path.display(),
      header.file_len()
    )));
  }

  let size = |value: u64| usize::try_from(value).map_err(|_| TextError::Shape(format!("{value} does not fit memory")));
  let (rows, dim) = (size(rows)?, size(dim)?);
  let count = rows
    .checked_mul(dim)
    .ok_or_else(|| TextError::Shape(format!("{}: [{rows}, {dim}] does not fit memory", path.display())))?;

  // The header parser checked the byte range against the shape; the buffer is sized from the checked shape.
  let mut table = Vec::with_capacity(count);
  let mut chunk = vec![0_u8; READ_CHUNK.min(count.saturating_mul(4))];

  file.seek(SeekFrom::Start(info.offset)).map_err(io)?;

  while table.len() < count {
    let want = (count - table.len()).saturating_mul(4).min(chunk.len());

    file.read_exact(&mut chunk[..want]).map_err(io)?;
    table.extend(
      chunk[..want]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes)),
    );
  }

  Ok((table, rows, dim))
}
