//! [`NpzReadings`]: readings, embeddings and piece counts from an extract `.npz` (sentence level).

use std::collections::BTreeSet;
use std::path::Path;

use super::{NpyArray, NpyData, Npz};
use crate::{Embeddings, NpzError, PieceCounts, ReadingColumns, Readings, VerdictError};

/// The task name given to every reading when the archive has no task column.
const NO_TASK: &str = "all";

/// What an extract `.npz` holds: one row per reading.
///
/// Columns are looked up as `meta__<name>` (the extract format) and then as `<name>`:
///
/// | Column | Use |
/// | --- | --- |
/// | `embeddings` (`n x d`, float) | required |
/// | `subject` (strings) | required |
/// | `task` (strings) | optional; one task `all` without it |
/// | `content_id` (integers) | required: the stimulus, equal for equal texts |
/// | `n_words` (integers) | the word count; 0 or less is unknown |
/// | `word_pieces` (`n x w`, integers) | sub-word pieces per word, for the signature floors |
/// | `text_content_id` (`t`, integers) and `text_vectors` (`t x d`, float) | the texts of a text gallery; both or neither |
#[derive(Clone, Debug)]
pub struct NpzReadings {
  /// The readings.
  pub readings: Readings,
  /// One embedding per reading.
  pub embeddings: Embeddings,
  /// Piece counts per stimulus, when the archive has `word_pieces`.
  pub pieces: Option<PieceCounts>,
  /// The texts a text gallery ranks, when the archive has `text_content_id` and `text_vectors`.
  pub texts: Option<TextVectors>,
}

/// The texts of a text gallery: each text's stimulus id and one vector.
#[derive(Clone, Debug)]
pub struct TextVectors {
  /// Each text's stimulus id, in the order of `vectors`.
  pub ids: Vec<u64>,
  /// One vector per text.
  pub vectors: Embeddings,
}

impl NpzReadings {
  /// Reads the readings of the archive at `path`.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Npz`] when the archive cannot be read, a required column is missing (without `content_id`,
  /// [`NpzError::NoContentId`]) or a column has the wrong type or length; [`VerdictError::Readings`] or [`VerdictError::Shape`] when the columns disagree.
  pub fn open(path: impl AsRef<Path>) -> Result<Self, VerdictError> {
    Self::from_npz(&Npz::open(path)?)
  }

  /// Reads the readings of an open archive.
  ///
  /// # Errors
  ///
  /// As [`NpzReadings::open`].
  pub fn from_npz(npz: &Npz) -> Result<Self, VerdictError> {
    // Decoded straight to f64 and moved in: the matrix is the biggest thing here, and is held once.
    let (shape, values) = npz.floats("embeddings")?;
    let rows = shape.first().copied().unwrap_or(0);
    let dim = shape.get(1).copied().unwrap_or(0);
    let embeddings = Embeddings::new(values, dim)?;

    let column = |name: &str| -> Result<Option<NpyArray>, VerdictError> {
      let meta = format!("meta__{name}");

      if npz.contains(&meta) {
        return npz.array(&meta).map(Some);
      }

      if npz.contains(name) {
        npz.array(name).map(Some)
      } else {
        Ok(None)
      }
    };

    let length_of = |name: &str, array: &NpyArray| {
      let first = array.shape.first().copied().unwrap_or(0);

      if first == rows {
        Ok(())
      } else {
        Err(bad(npz, name, &format!("has {first} rows, the embeddings {rows}")))
      }
    };

    let subject_names = column("subject")?.ok_or_else(|| npz.error(NpzError::Missing("meta__subject".into())))?;
    length_of("subject", &subject_names)?;
    let subject_names = subject_names
      .to_strings()
      .ok_or_else(|| bad(npz, "subject", "is not text"))?;

    let task_names = match column("task")? {
      Some(array) => {
        length_of("task", &array)?;
        array.to_strings().ok_or_else(|| bad(npz, "task", "is not text"))?
      }
      None => vec![NO_TASK.to_owned(); rows],
    };

    let (subjects, subject) = intern(&subject_names);
    let (tasks, task) = intern(&task_names);

    // Which readings share a text decides the positives, so it is read, never derived from a task and an index.
    let stimulus = column("content_id")?.ok_or_else(|| npz.error(NpzError::NoContentId))?;
    length_of("content_id", &stimulus)?;
    let stimulus = stimuli(npz, &stimulus)?;

    let length = match column("n_words")? {
      Some(array) => {
        length_of("n_words", &array)?;
        let counts = array.to_i64().ok_or_else(|| bad(npz, "n_words", "is not integer"))?;

        counts
          .iter()
          .map(|&count| u32::try_from(count.max(0)).unwrap_or(u32::MAX))
          .collect()
      }
      None => vec![0; rows],
    };

    let pieces = match column("word_pieces")? {
      Some(array) => {
        length_of("word_pieces", &array)?;
        let width = array.shape.get(1).copied().unwrap_or(0);
        let counts = array
          .to_i64()
          .ok_or_else(|| bad(npz, "word_pieces", "is not integer"))?;
        let counts: Vec<u16> = counts
          .iter()
          .map(|&count| u16::try_from(count.max(0)).unwrap_or(u16::MAX))
          .collect();

        Some(PieceCounts::from_rows(&stimulus, &counts, width))
      }
      None => None,
    };

    let texts = text_vectors(npz)?;

    let readings = Readings::new(ReadingColumns {
      subjects,
      tasks,
      subject,
      task,
      stimulus,
      length,
      recording: None,
    })?;

    Ok(Self {
      readings,
      embeddings,
      pieces,
      texts,
    })
  }
}

/// The archive's text table, or `None` when it has neither array.
fn text_vectors(npz: &Npz) -> Result<Option<TextVectors>, VerdictError> {
  match (npz.contains("text_content_id"), npz.contains("text_vectors")) {
    (false, false) => Ok(None),
    (true, true) => {
      let ids = stimuli(npz, &npz.array("text_content_id")?)?;
      let (shape, values) = npz.floats("text_vectors")?;
      let (rows, dim) = (shape.first().copied().unwrap_or(0), shape.get(1).copied().unwrap_or(0));

      if rows != ids.len() {
        return Err(bad(
          npz,
          "text_vectors",
          &format!("has {rows} rows, `text_content_id` {}", ids.len()),
        ));
      }

      Ok(Some(TextVectors {
        ids,
        vectors: Embeddings::new(values, dim)?,
      }))
    }
    (true, false) => Err(npz.error(NpzError::Missing("text_vectors".into()))),
    (false, true) => Err(npz.error(NpzError::Missing("text_content_id".into()))),
  }
}

/// A column error.
fn bad(npz: &Npz, column: &str, reason: &str) -> VerdictError {
  npz.error(NpzError::Npy {
    member: column.to_owned(),
    reason: reason.to_owned(),
  })
}

/// Sorted distinct names and each value's row among them.
fn intern(values: &[String]) -> (Vec<String>, Vec<u32>) {
  let names: Vec<String> = values.iter().cloned().collect::<BTreeSet<_>>().into_iter().collect();
  let rows = values
    .iter()
    .map(|value| {
      names
        .binary_search(value)
        .ok()
        .and_then(|row| u32::try_from(row).ok())
        .unwrap_or(0)
    })
    .collect();

  (names, rows)
}

/// Content ids from an integer column; negative ids are refused.
fn stimuli(npz: &Npz, array: &NpyArray) -> Result<Vec<u64>, VerdictError> {
  match &array.data {
    NpyData::Uint(values) => Ok(values.clone()),
    _ => array
      .to_i64()
      .ok_or_else(|| bad(npz, "content_id", "is not integer"))?
      .iter()
      .map(|&id| u64::try_from(id).map_err(|_| bad(npz, "content_id", "holds a negative id")))
      .collect(),
  }
}
