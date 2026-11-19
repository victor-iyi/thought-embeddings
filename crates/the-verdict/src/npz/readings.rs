//! [`NpzReadings`]: readings, embeddings and piece counts from an extract `.npz` (sentence level).

use std::collections::BTreeSet;
use std::path::Path;

use super::{NpyArray, NpyData, Npz, NpzWriter};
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
  /// The column of the embedding matrix, one row per reading.
  pub const EMBEDDINGS: &str = "embeddings";

  /// The column of each reading's subject name.
  pub const SUBJECT: &str = "subject";

  /// The column of each reading's task name.
  pub const TASK: &str = "task";

  /// The column of each reading's stimulus content id.
  pub const CONTENT_ID: &str = "content_id";

  /// The column of each reading's word count.
  pub const N_WORDS: &str = "n_words";

  /// The column of each reading's sub-word pieces per word.
  pub const WORD_PIECES: &str = "word_pieces";

  /// The column of a text gallery's stimulus ids.
  pub const TEXT_CONTENT_ID: &str = "text_content_id";

  /// The column of a text gallery's vectors.
  pub const TEXT_VECTORS: &str = "text_vectors";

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
    let (shape, values) = npz.floats(NpzReadings::EMBEDDINGS)?;
    let [rows, dim] = table_shape(npz, NpzReadings::EMBEDDINGS, &shape)?;
    let embeddings = Embeddings::new(values, dim)?;

    if embeddings.len() != rows {
      return Err(VerdictError::Shape(format!(
        "`{}` holds {} rows of {dim}, its shape says {rows}",
        NpzReadings::EMBEDDINGS,
        embeddings.len()
      )));
    }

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

    let subject_names =
      column(NpzReadings::SUBJECT)?.ok_or_else(|| npz.error(NpzError::Missing("meta__subject".into())))?;
    length_of(NpzReadings::SUBJECT, &subject_names)?;
    let subject_names = subject_names
      .to_strings()
      .ok_or_else(|| bad(npz, NpzReadings::SUBJECT, "is not text"))?;

    let task_names = match column(NpzReadings::TASK)? {
      Some(array) => {
        length_of(NpzReadings::TASK, &array)?;
        array
          .to_strings()
          .ok_or_else(|| bad(npz, NpzReadings::TASK, "is not text"))?
      }
      None => vec![NO_TASK.to_owned(); rows],
    };

    let (subjects, subject) = intern(&subject_names);
    let (tasks, task) = intern(&task_names);

    // Which readings share a text decides the positives, so it is read, never derived from a task and an index.
    let stimulus = column(NpzReadings::CONTENT_ID)?.ok_or_else(|| npz.error(NpzError::NoContentId))?;
    length_of(NpzReadings::CONTENT_ID, &stimulus)?;
    let stimulus = stimuli(npz, &stimulus)?;

    let length = match column(NpzReadings::N_WORDS)? {
      Some(array) => {
        length_of(NpzReadings::N_WORDS, &array)?;
        let counts = array
          .to_i64()
          .ok_or_else(|| bad(npz, NpzReadings::N_WORDS, "is not integer"))?;

        counts
          .iter()
          .map(|&count| u32::try_from(count.max(0)).unwrap_or(u32::MAX))
          .collect()
      }
      None => vec![0; rows],
    };

    let pieces = match column(NpzReadings::WORD_PIECES)? {
      Some(array) => {
        length_of(NpzReadings::WORD_PIECES, &array)?;
        let [_, width] = table_shape(npz, NpzReadings::WORD_PIECES, &array.shape)?;
        let counts = array
          .to_i64()
          .ok_or_else(|| bad(npz, NpzReadings::WORD_PIECES, "is not integer"))?;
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

  /// These readings as archive columns, in the names [`NpzReadings::open`] reads: `embeddings` (`<f8`), the reading
  /// columns of [`NpzWriter::readings`], `word_pieces` (`<u2`, zero-padded to the longest stimulus) when there are
  /// piece counts, and `text_content_id` with `text_vectors` when there is a text gallery.
  ///
  /// # Errors
  ///
  /// [`NpzError::Npy`] when a column cannot be encoded.
  pub fn to_writer(&self) -> Result<NpzWriter, NpzError> {
    let rows = self.readings.len();
    let mut writer = NpzWriter::new();

    writer.array(
      Self::EMBEDDINGS,
      &[rows as u64, self.embeddings.dim() as u64],
      self.embeddings.as_slice(),
    )?;
    writer.readings(&self.readings)?;

    if let Some(pieces) = &self.pieces {
      let stimulus = &self.readings.columns().stimulus;
      let width = stimulus
        .iter()
        .filter_map(|&id| pieces.counts(id).map(<[u16]>::len))
        .max()
        .unwrap_or(0)
        .max(1);
      let mut table = vec![0_u16; rows * width];

      for (row, &id) in table.chunks_exact_mut(width).zip(stimulus) {
        if let Some(counts) = pieces.counts(id) {
          row[..counts.len()].copy_from_slice(counts);
        }
      }

      writer.array(Self::WORD_PIECES, &[rows as u64, width as u64], &table)?;
    }

    if let Some(texts) = &self.texts {
      writer.array(Self::TEXT_CONTENT_ID, &[texts.ids.len() as u64], &texts.ids)?;
      writer.array(
        Self::TEXT_VECTORS,
        &[texts.ids.len() as u64, texts.vectors.dim() as u64],
        texts.vectors.as_slice(),
      )?;
    }

    Ok(writer)
  }

  /// Writes these readings to `path` as an `.npz` that [`NpzReadings::open`] reads back equal, staged and renamed
  /// into place.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Npz`] when a column cannot be encoded, the archive passes the plain zip format's 4 GiB, or the
  /// file cannot be written.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::{Embeddings, NpzReadings, ReadingColumns, Readings};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let readings = Readings::new(ReadingColumns {
  ///   subjects: vec!["A".into(), "B".into()],
  ///   tasks: vec!["read".into()],
  ///   subject: vec![0, 1],
  ///   task: vec![0, 0],
  ///   stimulus: vec![11, 11],
  ///   length: vec![4, 4],
  ///   recording: None,
  /// })?;
  /// let written = NpzReadings {
  ///   readings,
  ///   embeddings: Embeddings::new(vec![1.0, 0.0, 0.0, 1.0], 2)?,
  ///   pieces: None,
  ///   texts: None,
  /// };
  ///
  /// let dir = tempfile::tempdir()?;
  /// written.write(dir.path().join("readings.npz"))?;
  ///
  /// let read = NpzReadings::open(dir.path().join("readings.npz"))?;
  /// assert_eq!(read.readings, written.readings);
  /// # Ok(())
  /// # }
  /// ```
  pub fn write(&self, path: impl AsRef<Path>) -> Result<(), VerdictError> {
    let path = path.as_ref();

    self
      .to_writer()
      .map_err(|error| super::npz_error(path, error))?
      .write(path)
  }
}

impl NpzWriter {
  /// Adds the reading columns [`NpzReadings::open`] reads, one entry per reading: `subject` and `task` (names),
  /// `content_id` (`<u8`) and `n_words` (`<i8`, 0 for unknown).
  ///
  /// # Errors
  ///
  /// [`NpzError::Npy`] when a column cannot be encoded.
  pub fn readings(&mut self, readings: &Readings) -> Result<&mut Self, NpzError> {
    let columns = readings.columns();
    let rows = [readings.len() as u64];
    let name_of = |table: &[String], row: u32| table.get(row as usize).cloned().unwrap_or_default();

    let subjects: Vec<String> = columns
      .subject
      .iter()
      .map(|&row| name_of(&columns.subjects, row))
      .collect();
    let tasks: Vec<String> = columns.task.iter().map(|&row| name_of(&columns.tasks, row)).collect();
    let words: Vec<i64> = columns.length.iter().map(|&count| i64::from(count)).collect();

    self.strings(NpzReadings::SUBJECT, &subjects)?;
    self.strings(NpzReadings::TASK, &tasks)?;
    self.array(NpzReadings::CONTENT_ID, &rows, &columns.stimulus)?;
    self.array(NpzReadings::N_WORDS, &rows, &words)
  }
}

/// The archive's text table, or `None` when it has neither array.
fn text_vectors(npz: &Npz) -> Result<Option<TextVectors>, VerdictError> {
  match (
    npz.contains(NpzReadings::TEXT_CONTENT_ID),
    npz.contains(NpzReadings::TEXT_VECTORS),
  ) {
    (false, false) => Ok(None),
    (true, true) => {
      let ids = stimuli(npz, &npz.array(NpzReadings::TEXT_CONTENT_ID)?)?;
      let (shape, values) = npz.floats(NpzReadings::TEXT_VECTORS)?;
      let [rows, dim] = table_shape(npz, NpzReadings::TEXT_VECTORS, &shape)?;

      if rows != ids.len() {
        return Err(bad(
          npz,
          NpzReadings::TEXT_VECTORS,
          &format!("has {rows} rows, `text_content_id` {}", ids.len()),
        ));
      }

      Ok(Some(TextVectors {
        ids,
        vectors: Embeddings::new(values, dim)?,
      }))
    }
    (true, false) => Err(npz.error(NpzError::Missing(NpzReadings::TEXT_VECTORS.into()))),
    (false, true) => Err(npz.error(NpzError::Missing(NpzReadings::TEXT_CONTENT_ID.into()))),
  }
}

/// The rows and columns of a column that must be a 2-D table.
fn table_shape(npz: &Npz, column: &str, shape: &[usize]) -> Result<[usize; 2], VerdictError> {
  match *shape {
    [rows, columns] => Ok([rows, columns]),
    _ => Err(bad(npz, column, "is not a 2-D table")),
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
      .ok_or_else(|| bad(npz, NpzReadings::CONTENT_ID, "is not integer"))?
      .iter()
      .map(|&id| u64::try_from(id).map_err(|_| bad(npz, NpzReadings::CONTENT_ID, "holds a negative id")))
      .collect(),
  }
}
