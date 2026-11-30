//! [`PyEmbeddings`]: one vector per reading, with the readings and what the floors and text galleries need.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use the::verdict::{Embeddings, Normalised, NpzReadings, PieceCounts, Readings, TextVectors};

use super::readings::{FrameRows, PyReadings};
use super::to_py_verdict;
use crate::arrays::{ints, matrix, piece_table};
use crate::convert::repr;
use crate::view::{NdArray, array};

/// One vector per reading, with the readings and what the floors and text galleries need.
///
/// The optional sub-word piece counts feed the signature floors; the optional text vectors make text galleries.
/// Load a `savez` archive with `Embeddings.load`, or build one from arrays. The vectors are copied once into the
/// scorer's `f64` layout; `vectors` returns a read-only view of that copy.
///
/// Example:
///     >>> import numpy
///     >>> readings = verdict.Readings.from_names(subject=['A', 'A', 'B', 'B'], stimulus=[1, 2, 1, 2])
///     >>> vectors = numpy.eye(4, 3, dtype=numpy.float32)
///     >>> verdict.Embeddings(vectors, readings).vectors.shape
///     (4, 3)
#[pyclass(name = "Embeddings", module = "thought_embeddings.verdict", frozen)]
pub(crate) struct PyEmbeddings {
  /// The scoring's inputs.
  pub(super) inner: Arc<SourceHandle>,
}

/// The inputs behind an [`PyEmbeddings`], held once and shared with worker threads.
pub(super) struct SourceHandle {
  /// The archive's name.
  pub(super) name: String,
  /// Who read what.
  pub(super) readings: Arc<Readings>,
  /// One vector per reading.
  pub(super) vectors: Embeddings,
  /// Each stimulus's sub-word piece counts.
  pub(super) pieces: Option<PieceCounts>,
  /// The texts' ids and vectors.
  pub(super) texts: Option<TextVectors>,
  /// Where the readings came from when they came from a frame, kept so `readings` returns them whole.
  frame: Option<Arc<FrameRows>>,
  /// The vectors normalised once, on the first scoring, and shared by every fold after.
  normalised: OnceLock<Normalised>,
  /// The text vectors normalised once, on the first text-gallery scoring.
  text_normalised: OnceLock<Normalised>,
}

impl SourceHandle {
  /// A handle over these inputs, nothing normalised yet.
  fn new(
    name: String,
    readings: Arc<Readings>,
    frame: Option<Arc<FrameRows>>,
    vectors: Embeddings,
    pieces: Option<PieceCounts>,
    texts: Option<TextVectors>,
  ) -> Self {
    Self {
      name,
      readings,
      vectors,
      pieces,
      texts,
      frame,
      normalised: OnceLock::new(),
      text_normalised: OnceLock::new(),
    }
  }

  /// The reading vectors, normalised on first use and shared after.
  pub(super) fn normalised(&self) -> &Normalised {
    self.normalised.get_or_init(|| Normalised::new(self.vectors.clone()))
  }

  /// The text vectors, normalised on first use, when the archive holds texts.
  pub(super) fn text_normalised(&self) -> Option<&Normalised> {
    self.texts.as_ref().map(|texts| {
      self
        .text_normalised
        .get_or_init(|| Normalised::new(texts.vectors.clone()))
    })
  }
}

/// Refuses piece counts that disagree between the readings of one stimulus: the counts belong to the text, so two
/// rows with different non-zero counts mean the table is corrupt.
///
/// # Errors
///
/// `ValueError` naming the stimulus.
fn check_pieces(stimulus: &[u64], counts: &[u16], width: usize) -> PyResult<()> {
  let mut seen: HashMap<u64, Vec<u16>> = HashMap::new();

  for (&id, row) in stimulus
    .iter()
    .zip(counts.chunks_exact(width))
    .filter(|&(&id, _)| id != 0)
  {
    let nonzero: Vec<u16> = row.iter().copied().filter(|&count| count > 0).collect();

    if let Some(first) = seen.get(&id) {
      if *first != nonzero {
        return Err(PyValueError::new_err(format!(
          "pieces disagree for stimulus {id}: {first:?} in one reading, {nonzero:?} in another"
        )));
      }
    } else {
      seen.insert(id, nonzero);
    }
  }

  Ok(())
}

impl PyEmbeddings {
  /// Embeddings over vectors already made, with `readings` shared as they are: no piece counts and no text gallery.
  pub(crate) fn from_parts(name: String, readings: &PyReadings, vectors: Embeddings) -> Self {
    Self {
      inner: Arc::new(SourceHandle::new(
        name,
        Arc::clone(&readings.inner),
        readings.frame.clone(),
        vectors,
        None,
        None,
      )),
    }
  }
}

#[pymethods]
impl PyEmbeddings {
  /// Embeddings from arrays.
  ///
  /// Args:
  ///     vectors: One row per reading, `float32` or `float64`, shape `(len(readings), dim)`.
  ///     readings: Who read what, in the same order.
  ///     name: What the scorecards' basis calls the dataset.
  ///     pieces: Sub-word piece counts per word, shape `(len(readings), words)`, for the signature floors; or None.
  ///     text_ids: The ids of the texts of a text gallery, `uint64`; with `text_vectors`, or None.
  ///     text_vectors: One row per text, `(len(text_ids), dim)`; with `text_ids`, or None.
  ///
  /// Raises:
  ///     ValueError: A shape does not match the readings, only one of the text tables was given, or two readings of
  ///         one stimulus have different piece counts.
  ///     TypeError: An array is not numeric.
  #[new]
  #[pyo3(signature = (vectors: "numpy.typing.ArrayLike", readings, *, name = "embeddings".to_owned(), pieces: "numpy.typing.ArrayLike | None" = None, text_ids: "numpy.typing.ArrayLike | None" = None, text_vectors: "numpy.typing.ArrayLike | None" = None))]
  fn new(
    py: Python<'_>,
    vectors: &Bound<'_, PyAny>,
    readings: &PyReadings,
    name: String,
    pieces: Option<&Bound<'_, PyAny>>,
    text_ids: Option<&Bound<'_, PyAny>>,
    text_vectors: Option<&Bound<'_, PyAny>>,
  ) -> PyResult<Self> {
    let bad = |error: the::verdict::VerdictError| PyValueError::new_err(crate::error::with_causes(&error));

    let (values, rows, dim) = matrix(py, "vectors", vectors)?;

    if rows != readings.inner.len() {
      return Err(PyValueError::new_err(format!(
        "vectors has {rows} rows, but there are {} readings",
        readings.inner.len()
      )));
    }

    let vectors = Embeddings::new(values, dim).map_err(bad)?;

    let pieces = match pieces {
      Some(pieces) => {
        let (counts, rows, width) = piece_table(py, pieces)?;

        if rows != readings.inner.len() {
          return Err(PyValueError::new_err(format!(
            "pieces has {rows} rows, but there are {} readings",
            readings.inner.len()
          )));
        }

        check_pieces(&readings.inner.columns().stimulus, &counts, width)?;

        Some(PieceCounts::from_rows(
          &readings.inner.columns().stimulus,
          &counts,
          width,
        ))
      }
      None => None,
    };

    let texts = match (text_ids, text_vectors) {
      (None, None) => None,
      (Some(ids), Some(table)) => {
        let ids: Vec<u64> = ints(py, "text_ids", ids)?;
        let (values, rows, dim) = matrix(py, "text_vectors", table)?;

        if rows != ids.len() {
          return Err(PyValueError::new_err(format!(
            "text_vectors has {rows} rows, but text_ids has {}",
            ids.len()
          )));
        }

        Some(TextVectors {
          ids,
          vectors: Embeddings::new(values, dim).map_err(bad)?,
        })
      }
      _ => {
        return Err(PyValueError::new_err(
          "text_ids and text_vectors go together: a text gallery needs both",
        ));
      }
    };

    Ok(Self {
      inner: Arc::new(SourceHandle::new(
        name,
        Arc::clone(&readings.inner),
        readings.frame.clone(),
        vectors,
        pieces,
        texts,
      )),
    })
  }

  /// Reads a `numpy.savez` or `savez_compressed` archive of embeddings: the readings archive `the embed` writes.
  ///
  /// The archive holds `embeddings` (readings by dimensions) and the columns `subject` and `content_id` (the
  /// stimulus: an archive without it is refused), and optionally `task`, `n_words`, `word_pieces`, and
  /// `text_content_id` with `text_vectors`, each under its plain name. Stored and deflate members are read.
  ///
  /// Args:
  ///     path: The `.npz` file.
  ///     name: What the scorecards' basis calls the dataset; the file's stem when None.
  ///
  /// Raises:
  ///     VerdictError: The file does not read as an archive, `content_id` or another required column is missing,
  ///         or a column is malformed.
  ///
  /// Example:
  ///     >>> embeddings = verdict.Embeddings.load('case-main.npz')
  ///     >>> embeddings.name
  ///     'case-main'
  #[staticmethod]
  #[pyo3(signature = (path, *, name = None))]
  fn load(py: Python<'_>, path: PathBuf, name: Option<String>) -> PyResult<Self> {
    let name = name.unwrap_or_else(|| {
      path.file_stem().map_or_else(
        || path.display().to_string(),
        |stem| stem.to_string_lossy().into_owned(),
      )
    });

    let loaded = py.detach(move || NpzReadings::open(&path)).map_err(to_py_verdict)?;

    Ok(Self {
      inner: Arc::new(SourceHandle::new(
        name,
        Arc::new(loaded.readings),
        None,
        loaded.embeddings,
        loaded.pieces,
        loaded.texts,
      )),
    })
  }

  /// What the scorecards' basis calls the dataset.
  #[getter]
  fn name(&self) -> String {
    self.inner.name.clone()
  }

  /// Who read what.
  #[getter]
  fn readings(&self) -> PyReadings {
    PyReadings {
      inner: Arc::clone(&self.inner.readings),
      frame: self.inner.frame.clone(),
    }
  }

  /// The vectors, shape `(readings, dim)`, as a read-only array of `float64` over the copy the scorer reads.
  #[getter]
  fn vectors<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, f64>> {
    let dim = self.inner.vectors.dim();

    array(py, &self.inner, |source| Ok(source.vectors.as_slice()), &[dim])
  }

  /// The number of dimensions of a vector.
  #[getter]
  fn dim(&self) -> usize {
    self.inner.vectors.dim()
  }

  /// Whether the archive has piece counts, so the signature floors can run.
  #[getter]
  fn has_pieces(&self) -> bool {
    self.inner.pieces.is_some()
  }

  /// The ids of the texts of a text gallery as a read-only array of `uint64`, or None.
  #[getter]
  fn text_ids<'py>(&self, py: Python<'py>) -> PyResult<Option<NdArray<'py, u64>>> {
    self
      .inner
      .texts
      .as_ref()
      .map(|_| {
        array(
          py,
          &self.inner,
          |source| Ok(source.texts.as_ref().map_or(&[][..], |texts| texts.ids.as_slice())),
          &[],
        )
      })
      .transpose()
  }

  /// One vector per text, `(texts, dim)`, as a read-only array of `float64`, or None.
  #[getter]
  fn text_vectors<'py>(&self, py: Python<'py>) -> PyResult<Option<NdArray<'py, f64>>> {
    let Some(texts) = self.inner.texts.as_ref() else {
      return Ok(None);
    };
    let dim = texts.vectors.dim();

    array(
      py,
      &self.inner,
      |source| Ok(source.texts.as_ref().map_or(&[][..], |texts| texts.vectors.as_slice())),
      &[dim],
    )
    .map(Some)
  }

  /// The number of readings.
  fn __len__(&self) -> usize {
    self.inner.vectors.len()
  }

  /// The name, readings and dimensions.
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    Ok(format!(
      "Embeddings({}, {} readings x {} dims, pieces={}, texts={})",
      repr(py, self.inner.name.as_str())?,
      self.inner.vectors.len(),
      self.inner.vectors.dim(),
      repr(py, self.inner.pieces.is_some())?,
      self.inner.texts.as_ref().map_or(0, |texts| texts.ids.len())
    ))
  }
}
