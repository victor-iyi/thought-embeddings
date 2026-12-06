//! The reference a parity gate reads: an `.npz` that `tools/reference/text_reference.py` writes with `PyTorch`.
//!
//! | Array | Holds |
//! | --- | --- |
//! | `texts` | the texts, unicode `[T]` |
//! | `revision` | the model's commit, unicode `[1]` |
//! | `max_length` | the truncation length, int `[1]` |
//! | `prefix_names`, `prefix_values` | each prefix the ids were made with (`query`, `passage`) and its text |
//! | `ids_<name>`, `offsets_<name>` | per prefix, every text's ids (special tokens on, truncated), concatenated, and the `T + 1` offsets into them |
//! | `batch_offsets`, `batch_rows` | the texts of each batch, as `B + 1` offsets into indices of `texts` |
//! | `b<i>_ids`, `b<i>_mask` | batch `i` as the reference padded it, int `[n, s]`, with the entry's own prefix |
//! | `b<i>_hidden_f64`, `b<i>_pooled_f64` | the last hidden state `[n, s, W]` and the pooled vectors `[n, W]`, f64 |
//! | `b<i>_hidden_f32`, `b<i>_pooled_f32` | the same in f32 |
//! | `sdpa_f32` | the largest difference of the f32 hidden states between eager and SDPA attention, `[1]` |

use std::path::{Path, PathBuf};

use the_verdict::Npz;

use crate::TextError;

/// One batch of the reference.
#[derive(Clone, Debug)]
pub struct RefBatch {
  /// The indices of its texts.
  pub rows: Vec<usize>,
  /// The ids the reference fed, `[n, s]`.
  pub ids: Vec<i64>,
  /// Its mask, `[n, s]`.
  pub mask: Vec<i64>,
  /// `[n, s]`.
  pub shape: [usize; 2],
  /// The last hidden state in f64.
  pub hidden_f64: Vec<f64>,
  /// The pooled vectors in f64.
  pub pooled_f64: Vec<f64>,
  /// The last hidden state in f32, widened.
  pub hidden_f32: Vec<f64>,
  /// The pooled vectors in f32, widened.
  pub pooled_f32: Vec<f64>,
}

/// The ids of every text under one prefix.
#[derive(Clone, Debug)]
pub struct RefPrefix {
  /// `query` or `passage`.
  pub name: String,
  /// Its text.
  pub value: String,
  /// Each text's ids, special tokens on, truncated.
  pub rows: Vec<Vec<i64>>,
}

/// A parity reference, read whole.
#[derive(Clone, Debug)]
pub struct Reference {
  /// The file.
  pub path: PathBuf,
  /// The texts.
  pub texts: Vec<String>,
  /// The commit the reference ran.
  pub revision: String,
  /// The truncation length.
  pub max_length: usize,
  /// Each prefix and every text's ids under it.
  pub prefixes: Vec<RefPrefix>,
  /// The batches.
  pub batches: Vec<RefBatch>,
  /// The eager-against-SDPA difference of the f32 hidden states.
  pub sdpa_f32: f64,
}

impl Reference {
  /// Reads the reference at `path`.
  ///
  /// # Errors
  ///
  /// [`TextError::Reference`] when an array is missing, of the wrong kind, or inconsistent with the others.
  pub fn open(path: &Path) -> Result<Self, TextError> {
    let arrays = Arrays {
      npz: Npz::open(path)?,
      path,
    };

    let texts = arrays.strings("texts")?;
    let revision = arrays
      .strings("revision")?
      .into_iter()
      .next()
      .ok_or_else(|| arrays.bad("`revision` is empty"))?;
    let max_length = *arrays
      .indices("max_length")?
      .first()
      .ok_or_else(|| arrays.bad("`max_length` is empty"))?;
    let sdpa_f32 = *arrays
      .floats("sdpa_f32")?
      .1
      .first()
      .ok_or_else(|| arrays.bad("`sdpa_f32` is empty"))?;

    Ok(Self {
      prefixes: arrays.prefixes(texts.len())?,
      batches: arrays.batches(texts.len())?,
      path: path.to_owned(),
      texts,
      revision,
      max_length,
      sdpa_f32,
    })
  }
}

/// The arrays of an open reference, read by kind.
struct Arrays<'a> {
  /// The archive.
  npz: Npz,
  /// Where it was read from, for errors.
  path: &'a Path,
}

impl Arrays<'_> {
  /// The error for a malformed reference.
  fn bad(&self, reason: impl Into<String>) -> TextError {
    TextError::Reference {
      path: self.path.to_owned(),
      reason: reason.into(),
    }
  }

  /// The strings of array `name`.
  fn strings(&self, name: &str) -> Result<Vec<String>, TextError> {
    self
      .npz
      .array(name)?
      .to_strings()
      .ok_or_else(|| self.bad(format!("`{name}` is not an array of strings")))
  }

  /// The integers of array `name`.
  fn ints(&self, name: &str) -> Result<Vec<i64>, TextError> {
    self
      .npz
      .array(name)?
      .to_i64()
      .ok_or_else(|| self.bad(format!("`{name}` is not an array of integers")))
  }

  /// The non-negative integers of array `name`.
  fn indices(&self, name: &str) -> Result<Vec<usize>, TextError> {
    self
      .ints(name)?
      .into_iter()
      .map(|value| usize::try_from(value).map_err(|_| self.bad(format!("`{name}` holds {value}"))))
      .collect()
  }

  /// The shape and values of float array `name`, widened to f64.
  fn floats(&self, name: &str) -> Result<(Vec<usize>, Vec<f64>), TextError> {
    Ok(self.npz.floats(name)?)
  }

  /// Each prefix's name, text and per-text ids, for `texts` texts.
  fn prefixes(&self, texts: usize) -> Result<Vec<RefPrefix>, TextError> {
    let names = self.strings("prefix_names")?;
    let values = self.strings("prefix_values")?;

    if names.len() != values.len() {
      return Err(self.bad("`prefix_names` and `prefix_values` differ in length"));
    }

    names
      .into_iter()
      .zip(values)
      .map(|(name, value)| {
        let ids = self.ints(&format!("ids_{name}"))?;
        let offsets = self.indices(&format!("offsets_{name}"))?;

        if offsets.len() != texts + 1 || !offsets.is_sorted() || offsets.last() != Some(&ids.len()) {
          return Err(self.bad(format!(
            "`offsets_{name}` do not cut `ids_{name}` into one row per text"
          )));
        }

        let rows = offsets.windows(2).map(|pair| ids[pair[0]..pair[1]].to_vec()).collect();

        Ok(RefPrefix { name, value, rows })
      })
      .collect()
  }

  /// The batches, over `texts` texts.
  fn batches(&self, texts: usize) -> Result<Vec<RefBatch>, TextError> {
    let offsets = self.indices("batch_offsets")?;
    let rows = self.indices("batch_rows")?;

    if offsets.first() != Some(&0)
      || !offsets.is_sorted()
      || offsets.last() != Some(&rows.len())
      || rows.iter().any(|&row| row >= texts)
    {
      return Err(self.bad("`batch_offsets` and `batch_rows` do not name texts"));
    }

    offsets
      .windows(2)
      .enumerate()
      .map(|(number, pair)| {
        let name = |part: &str| format!("b{number}_{part}");
        let rows = rows[pair[0]..pair[1]].to_vec();
        let (shape, pooled_f64) = self.floats(&name("pooled_f64"))?;
        let ids = self.ints(&name("ids"))?;
        let mask = self.ints(&name("mask"))?;
        let seq = ids.len().checked_div(rows.len()).unwrap_or(0);

        if rows.is_empty()
          || ids.len() != rows.len() * seq
          || mask.len() != ids.len()
          || shape.first() != Some(&rows.len())
        {
          return Err(self.bad(format!("batch {number} is not one row per text")));
        }

        Ok(RefBatch {
          shape: [rows.len(), seq],
          rows,
          ids,
          mask,
          hidden_f64: self.floats(&name("hidden_f64"))?.1,
          pooled_f64,
          hidden_f32: self.floats(&name("hidden_f32"))?.1,
          pooled_f32: self.floats(&name("pooled_f32"))?.1,
        })
      })
      .collect()
  }
}
