//! What the scoring calls share: their [`Settings`], the declared training set ([`TrainedOn`]), and the helpers that
//! pick queries, build the gallery and make one scorecard.

use std::collections::HashSet;

use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use the::store::{Cancel, Key, Store};
use the::verdict::{
  Bootstrap, Cosine, Fit, FloorInputs, FloorSpec, Gallery, GalleryName, GallerySpec, ModelFit, Normalised, Readings,
  Scorecard, ScorecardRequest, ScoringContext, VerdictError as Error, cached_scorecard, column_readings, evaluate,
};

use crate::arrays::ints;
use crate::convert::quoted;
use crate::store::PyStore;
use crate::verdict::embeddings::{PyEmbeddings, SourceHandle};
use crate::verdict::{floor_spec, gallery_spec};

/// What every scoring call takes besides its queries: the gallery, the floors, the bootstrap and where to cache.
pub(super) struct Settings {
  /// The gallery to rank on.
  pub(super) spec: GallerySpec,
  /// The floors to score beside the metrics; the defaults for the archive when None.
  floors: Option<Vec<FloorSpec>>,
  /// The bootstrap's resamples, level and seed.
  bootstrap: Bootstrap,
  /// What the basis calls the dataset.
  dataset: String,
  /// The store that keeps each floor's ranking and each finished scorecard, if the caller gave one.
  pub(super) store: Option<Store>,
  /// Whether to drop queries and candidates whose vector is not finite (counted in the basis) instead of refusing them.
  pub(super) drop_non_finite: bool,
}

/// What the caller says the model's encoder was trained on.
pub(super) enum TrainedOn {
  /// `'undeclared'`: nothing is claimed, and the basis says so.
  Undeclared,
  /// `'all-but-holdout'`: every subject except the one whose readings are the queries.
  AllButHoldout,
  /// These subjects.
  Subjects(Vec<String>),
}

impl TrainedOn {
  /// The declaration `trained_on` holds: a list of subject names, `'undeclared'` or `'all-but-holdout'`.
  ///
  /// # Errors
  ///
  /// `ValueError` for any other string (a lone subject name would be a guess), `TypeError` for a value that is not
  /// a collection of strings.
  pub(super) fn parse(value: &Bound<'_, PyAny>) -> PyResult<Self> {
    if let Ok(text) = value.extract::<String>() {
      return match text.as_str() {
        "undeclared" => Ok(Self::Undeclared),
        "all-but-holdout" => Ok(Self::AllButHoldout),
        other => Err(PyValueError::new_err(format!(
          "trained_on={}: give the subjects the model was trained on as a list, or 'undeclared', or \
           'all-but-holdout'",
          quoted(other)
        ))),
      };
    }

    value
      .try_iter()?
      .map(|name| name?.extract::<String>())
      .collect::<PyResult<Vec<_>>>()
      .map(Self::Subjects)
  }

  /// The model fit when `held_out` is the subject whose readings are the queries (`None` when others are).
  ///
  /// # Errors
  ///
  /// `ValueError` for `'all-but-holdout'` with no held-out subject; `KeyError` for a trained subject the readings
  /// lack.
  pub(super) fn model_fit(&self, readings: &Readings, held_out: Option<&str>) -> PyResult<ModelFit> {
    match self {
      Self::Undeclared => Ok(ModelFit::Undeclared),
      Self::AllButHoldout => {
        let held_out = held_out.ok_or_else(|| {
          PyValueError::new_err("trained_on='all-but-holdout' needs holdout= (or loso), to know whom to leave out")
        })?;

        Ok(ModelFit::declared(
          readings.subjects().iter().filter(|name| name.as_str() != held_out),
        ))
      }
      Self::Subjects(names) => {
        if let Some(unknown) = names.iter().find(|name| !readings.subjects().contains(name)) {
          return Err(PyKeyError::new_err(format!(
            "trained_on names {}, which the readings lack; they hold {}",
            quoted(unknown),
            readings.subjects().join(", ")
          )));
        }

        Ok(ModelFit::declared(names.iter().cloned()))
      }
    }
  }
}

impl Settings {
  /// The settings the arguments describe.
  ///
  /// # Errors
  ///
  /// `ValueError` for an unknown gallery or floor, a tolerance that does not fit the gallery, no resamples, or a level
  /// outside (0, 1).
  #[expect(
    clippy::too_many_arguments,
    reason = "one parameter per keyword the scoring calls share"
  )]
  pub(super) fn new(
    embeddings: &PyEmbeddings,
    gallery: GalleryName,
    tol: Option<u32>,
    floors: Option<Vec<String>>,
    seed: u64,
    resamples: u32,
    level: f64,
    dataset: Option<String>,
    store: Option<&PyStore>,
    drop_non_finite: bool,
  ) -> PyResult<Self> {
    if resamples == 0 {
      return Err(PyValueError::new_err("resamples must be at least 1"));
    }

    if !(level > 0.0 && level < 1.0) {
      return Err(PyValueError::new_err(format!("level must lie in (0, 1), not {level}")));
    }

    Ok(Self {
      spec: gallery_spec(gallery, tol)?,
      floors: floors
        .map(|names| names.iter().map(|name| floor_spec(name)).collect::<PyResult<Vec<_>>>())
        .transpose()?,
      bootstrap: Bootstrap { resamples, level, seed },
      dataset: dataset.unwrap_or_else(|| embeddings.inner.name.clone()),
      store: store.map(|store| store.inner.clone()),
      drop_non_finite,
    })
  }

  /// The context a scorecard records: the dataset, the bootstrap and the declared model fit; the scorer fits nothing.
  pub(super) fn context(&self, model: ModelFit) -> ScoringContext {
    ScoringContext {
      dataset: self.dataset.clone(),
      bootstrap: self.bootstrap,
      fit: Fit::None,
      model,
    }
  }
}

/// The reading positions a call scores as queries: one subject's, the given positions, or every reading.
///
/// # Errors
///
/// `ValueError` if both a subject and positions were given or a position repeats; `KeyError` for an unknown subject.
pub(super) fn query_rows(
  py: Python<'_>,
  readings: &Readings,
  holdout: Option<&str>,
  queries: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<usize>> {
  match (holdout, queries) {
    (Some(_), Some(_)) => Err(PyValueError::new_err(
      "give holdout (a subject) or queries (reading positions), not both",
    )),
    (Some(name), None) => subject_rows(readings, name),
    (None, Some(queries)) => {
      let rows: Vec<usize> = ints(py, "queries", queries)?;

      distinct("queries", &rows, usize::to_string)?;

      Ok(rows)
    }
    (None, None) => Ok(readings.all_rows()),
  }
}

/// Refuses a repeated value: a repeated query is a dependent row the bootstrap would treat as independent.
///
/// # Errors
///
/// `ValueError` naming the first repeat as `show` writes it (`0`, or a quoted subject `'A'`).
pub(super) fn distinct<T: std::hash::Hash + Eq>(what: &str, values: &[T], show: impl Fn(&T) -> String) -> PyResult<()> {
  let mut seen = HashSet::with_capacity(values.len());

  match values.iter().find(|&value| !seen.insert(value)) {
    Some(repeat) => Err(PyValueError::new_err(format!(
      "{what} names {} twice; give each once",
      show(repeat)
    ))),
    None => Ok(()),
  }
}

/// One subject's reading positions.
///
/// # Errors
///
/// `KeyError` naming the subjects the readings hold.
pub(super) fn subject_rows(readings: &Readings, name: &str) -> PyResult<Vec<usize>> {
  readings
    .subject_index(name)
    .map(|index| readings.rows_of(index))
    .ok_or_else(|| {
      PyKeyError::new_err(format!(
        "no subject {}; the readings hold {}",
        quoted(name),
        readings.subjects().join(", ")
      ))
    })
}

/// The gallery of `spec` over these queries: readings for a cross-reader gallery, the archive's texts for a text one.
///
/// With `drop_non_finite`, queries and candidates whose vector is NaN or infinite are dropped and counted; without
/// it they are refused when the scores are made.
pub(super) fn gallery_for(
  source: &SourceHandle,
  spec: GallerySpec,
  queries: &[usize],
  drop_non_finite: bool,
) -> Result<Gallery, Error> {
  let readings = &source.readings;

  let (gallery, universe) = if spec.is_text() {
    let texts = source.texts.as_ref().ok_or_else(|| {
      Error::Gallery(format!(
        "the {spec} gallery ranks the texts, and {} has no text_ids and text_vectors",
        source.name
      ))
    })?;
    let lengths = Gallery::text_lengths(readings, &texts.ids);

    (
      Gallery::text(spec, readings, queries, &texts.ids, &lengths)?,
      &texts.vectors,
    )
  } else {
    (
      Gallery::cross_reader(spec, readings, queries, &readings.all_rows())?,
      &source.vectors,
    )
  };

  if drop_non_finite {
    gallery.without_non_finite(&source.vectors, universe)
  } else {
    Ok(gallery)
  }
}

/// The normalised vectors a gallery's queries and candidates are drawn from: readings against readings, or readings
/// against texts.
pub(super) fn vectors_for<'a>(source: &'a SourceHandle, gallery: &Gallery) -> (&'a Normalised, &'a Normalised) {
  let queries = source.normalised();

  match (source.text_normalised(), gallery.spec().is_text()) {
    (Some(texts), true) => (queries, texts),
    _ => (queries, queries),
  }
}

/// The floors to score: the ones asked for, else the defaults for what the archive holds, without the floors that
/// are vacuous on the gallery.
pub(super) fn floor_specs(settings: &Settings, inputs: &FloorInputs<'_>) -> Vec<FloorSpec> {
  settings
    .floors
    .clone()
    .unwrap_or_else(|| FloorSpec::defaults_for(settings.spec, inputs))
}

/// One scorecard: the embeddings ranked on the gallery, every floor ranked on the same one, all with their basis.
///
/// With a store the scorecard is made once and found there after, so a stopped sweep resumes at its next fold;
/// `readings_key` is then the key of the readings artifact.
pub(super) fn one_card(
  source: &SourceHandle,
  settings: &Settings,
  readings_key: Option<Key>,
  queries: &[usize],
  model: ModelFit,
  cancel: &Cancel,
) -> Result<Scorecard, Error> {
  let readings = &source.readings;
  let inputs = FloorInputs {
    pieces: source.pieces.as_ref(),
    features: Vec::new(),
  };
  let specs = floor_specs(settings, &inputs);
  let gallery = gallery_for(source, settings.spec, queries, settings.drop_non_finite)?;
  let (query_vectors, universe_vectors) = vectors_for(source, &gallery);
  let context = settings.context(model);
  let cosine = || Cosine::from_normalised(&gallery, query_vectors, universe_vectors);

  let (Some(store), Some(readings_key)) = (&settings.store, readings_key) else {
    return evaluate(&gallery, readings, &cosine()?, &specs, &inputs, &context, cancel);
  };

  let request = ScorecardRequest {
    readings_key,
    gallery: &gallery,
    readings,
    query_vectors: query_vectors.digest(),
    universe_vectors: universe_vectors.digest(),
    floors: &specs,
    inputs: &inputs,
    context: &context,
  };

  cached_scorecard(store, &request, cosine, cancel).map(|cached| cached.card)
}

/// The key of the readings artifact when there is a store to keep scorecards in.
pub(super) fn readings_key(source: &SourceHandle, settings: &Settings) -> Result<Option<Key>, Error> {
  settings
    .store
    .as_ref()
    .map(|store| column_readings(store, &source.readings).map(|(key, _)| key))
    .transpose()
}
