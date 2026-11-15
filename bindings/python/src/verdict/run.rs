//! The scoring calls: [`score`] (one scorecard), [`loso`] (one per held-out subject) and [`floors`] (the brain-free
//! retrievers alone).
//!
//! Each runs on a worker thread while the caller waits, so Ctrl-C cancels it and other Python threads keep running; the
//! ranking, every floor and every bootstrap inside already use all cores.

use std::collections::HashSet;
use std::sync::Arc;

use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use the::store::{Cancel, Key, Store};
use the::verdict::{
  Bootstrap, Cosine, Fit, FloorCache, FloorInputs, FloorSpec, Gallery, GallerySpec, LosoSummary, ModelFit, Normalised,
  Readings, Scorecard, ScorecardRequest, ScoringContext, VerdictError as Error, cached_scorecard, column_readings,
  evaluate, floor_ranking, floor_scorecards,
};

use super::embeddings::{PyEmbeddings, SourceHandle};
use super::{PyLoso, PyScorecard, floor_name, floor_spec, gallery_spec, to_py_verdict};
use crate::arrays::ints;
use crate::cancel::run_cancellable;
use crate::store::PyStore;

/// What every scoring call takes besides its queries: the gallery, the floors, the bootstrap and where to cache.
struct Settings {
  /// The gallery to rank on.
  spec: GallerySpec,
  /// The floors to score beside the metrics; the defaults for the archive when None.
  floors: Option<Vec<FloorSpec>>,
  /// The bootstrap's resamples, level and seed.
  bootstrap: Bootstrap,
  /// What the basis calls the dataset.
  dataset: String,
  /// The store that keeps each floor's ranking and each finished scorecard, if the caller gave one.
  store: Option<Store>,
  /// Whether to drop queries and candidates whose vector is not finite (counted in the basis) instead of refusing them.
  drop_non_finite: bool,
}

/// What the caller says the model's encoder was trained on.
enum TrainedOn {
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
  fn parse(value: &Bound<'_, PyAny>) -> PyResult<Self> {
    if let Ok(text) = value.extract::<String>() {
      return match text.as_str() {
        "undeclared" => Ok(Self::Undeclared),
        "all-but-holdout" => Ok(Self::AllButHoldout),
        other => Err(PyValueError::new_err(format!(
          "trained_on={other:?}: give the subjects the model was trained on as a list, or 'undeclared', or \
           'all-but-holdout'"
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
  fn model_fit(&self, readings: &Readings, held_out: Option<&str>) -> PyResult<ModelFit> {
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
            "trained_on names {unknown:?}, which the readings lack; they hold {}",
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
  fn new(
    embeddings: &PyEmbeddings,
    gallery: &str,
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
  fn context(&self, model: ModelFit) -> ScoringContext {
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
fn query_rows(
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

      distinct("queries", &rows)?;

      Ok(rows)
    }
    (None, None) => Ok(readings.all_rows()),
  }
}

/// Refuses a repeated value: a repeated query is a dependent row the bootstrap would treat as independent.
///
/// # Errors
///
/// `ValueError` naming the first repeat.
fn distinct<T: std::hash::Hash + Eq + std::fmt::Debug>(what: &str, values: &[T]) -> PyResult<()> {
  let mut seen = HashSet::with_capacity(values.len());

  match values.iter().find(|&value| !seen.insert(value)) {
    Some(repeat) => Err(PyValueError::new_err(format!(
      "{what} repeats {repeat:?}; give each once"
    ))),
    None => Ok(()),
  }
}

/// One subject's reading positions.
///
/// # Errors
///
/// `KeyError` naming the subjects the readings hold.
fn subject_rows(readings: &Readings, name: &str) -> PyResult<Vec<usize>> {
  readings
    .subject_index(name)
    .map(|index| readings.rows_of(index))
    .ok_or_else(|| {
      PyKeyError::new_err(format!(
        "no subject {name:?}; the readings hold {}",
        readings.subjects().join(", ")
      ))
    })
}

/// The gallery of `spec` over these queries: readings for a cross-reader gallery, the archive's texts for a text one.
///
/// With `drop_non_finite`, queries and candidates whose vector is NaN or infinite are dropped and counted; without
/// it they are refused when the scores are made.
fn gallery_for(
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
fn vectors_for<'a>(source: &'a SourceHandle, gallery: &Gallery) -> (&'a Normalised, &'a Normalised) {
  let queries = source.normalised();

  match (source.text_normalised(), gallery.spec().is_text()) {
    (Some(texts), true) => (queries, texts),
    _ => (queries, queries),
  }
}

/// The floors to score: the ones asked for, else the defaults for what the archive holds, without the floors that
/// are vacuous on the gallery.
fn floor_specs(settings: &Settings, inputs: &FloorInputs<'_>) -> Vec<FloorSpec> {
  settings
    .floors
    .clone()
    .unwrap_or_else(|| FloorSpec::defaults_for(settings.spec, inputs))
}

/// One scorecard: the embeddings ranked on the gallery, every floor ranked on the same one, all with their basis.
///
/// With a store the scorecard is made once and found there after, so a stopped sweep resumes at its next fold;
/// `readings_key` is then the key of the readings artifact.
fn one_card(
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
fn readings_key(source: &SourceHandle, settings: &Settings) -> Result<Option<Key>, Error> {
  settings
    .store
    .as_ref()
    .map(|store| column_readings(store, &source.readings).map(|(key, _)| key))
    .transpose()
}

/// Scores embeddings on a gallery, with every floor beside every metric.
///
/// Each query is ranked against its candidates by cosine; a query with no positive among them is excluded and counted,
/// never scored zero. The floors are brain-free retrievers (word count, sub-word signature) ranked on the same
/// queries, candidates and positives; a metric clears a floor when the paired bootstrap interval of the per-query
/// difference lies above 0. The scorer fits nothing; what the model was trained on is the caller's to say with
/// `trained_on`, and a declared training set that holds a scored subject is refused.
///
/// An embedding that is NaN or infinite is refused by default; `drop_non_finite=True` drops those queries and
/// candidates instead and the basis counts them. With a `store` the finished scorecard and each floor's ranking are
/// kept, so the same scoring again is read back.
///
/// Args:
///     embeddings: The vectors and readings to score.
///     trained_on: The subjects the model that made the vectors was trained on, as a list of names; `'undeclared'`
///         when that is not known (the basis then says so); or `'all-but-holdout'` for a checkpoint that held out
///         `holdout`. A scored query of a trained subject raises `VerdictError`.
///     gallery: What each query is ranked against: other readers of the same stimulus (`'cross-reader'`), the same
///         within a word-count band (`'cross-reader-band'`), the texts (`'text'`), or the texts in a band
///         (`'text-band'`).
///     tol: The band's half-width in words; required by the banded galleries, refused by the others.
///     holdout: Score only this subject's readings as queries (they are never their own candidates).
///     queries: Score these reading positions as queries instead, each once; not with `holdout`. Every reading when
///         neither.
///     floors: The floors, as `'length:TOL'` or `'signature:total'`, `'signature:multiset'`, `'signature:profile'`;
///         length 0, 1 and 2 (those narrower than a banded gallery's band), plus each signature when the archive
///         has piece counts, when None.
///     seed: The bootstrap's seed; the same seed gives the same intervals on any number of threads.
///     resamples: The bootstrap's resamples.
///     level: The intervals' coverage.
///     dataset: What the basis calls the dataset; the embeddings' name when None.
///     store: A store that keeps the scorecard and each floor's ranking, so the same scoring again finds them.
///     drop_non_finite: Drop queries and candidates whose vector is not finite, and count them in the basis, instead
///         of refusing them.
///
/// Returns:
///     The scorecard: top-1, top-5, top-10, MRR and rank percentile, each with its floors.
///
/// Raises:
///     ValueError: An unknown gallery or floor, a tolerance that does not fit, both `holdout` and `queries`, a
///         repeated query, or a `trained_on` that is not a list, `'undeclared'` or `'all-but-holdout'`.
///     KeyError: An unknown `holdout` subject, or a trained subject the readings lack.
///     VerdictError: A trained subject is a scored query, a vector is not finite, no query could be scored, a floor
///         cannot run on this gallery, or a text gallery has no texts.
///     KeyboardInterrupt: Ctrl-C stopped the scoring.
///
/// Example:
///     >>> card = verdict.score(embeddings, trained_on='all-but-holdout', gallery='cross-reader-band', tol=1,
///     ...                      holdout='ZAB')
///     >>> 'chance' in str(card.top1)
///     True
#[pyfunction]
#[pyo3(signature = (
  embeddings,
  *,
  trained_on: "typing.Sequence[str] | typing.Literal['undeclared', 'all-but-holdout']",
  gallery: "typing.Literal['cross-reader', 'cross-reader-band', 'text', 'text-band']" = "cross-reader",
  tol = None,
  holdout = None,
  queries: "numpy.typing.ArrayLike | None" = None,
  floors = None,
  seed = 0,
  resamples = 2000,
  level = 0.95,
  dataset = None,
  store = None,
  drop_non_finite = false,
) -> "Scorecard")]
#[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
pub(crate) fn score(
  py: Python<'_>,
  embeddings: &PyEmbeddings,
  trained_on: &Bound<'_, PyAny>,
  gallery: &str,
  tol: Option<u32>,
  holdout: Option<&str>,
  queries: Option<&Bound<'_, PyAny>>,
  floors: Option<Vec<String>>,
  seed: u64,
  resamples: u32,
  level: f64,
  dataset: Option<String>,
  store: Option<&PyStore>,
  drop_non_finite: bool,
) -> PyResult<PyScorecard> {
  let settings = Settings::new(
    embeddings,
    gallery,
    tol,
    floors,
    seed,
    resamples,
    level,
    dataset,
    store,
    drop_non_finite,
  )?;
  let rows = query_rows(py, &embeddings.inner.readings, holdout, queries)?;
  let model = TrainedOn::parse(trained_on)?.model_fit(&embeddings.inner.readings, holdout)?;
  let source = Arc::clone(&embeddings.inner);
  let cancel = Cancel::new();
  let token = cancel.clone();

  let card = run_cancellable(py, "score", &cancel, to_py_verdict, move || {
    let key = readings_key(&source, &settings)?;

    one_card(&source, &settings, key, &rows, model, &token)
  })?;

  Ok(PyScorecard { inner: Arc::new(card) })
}

/// Scores each subject in turn as the held-out one, and summarises the folds.
///
/// Every fold ranks that subject's readings against everyone else's, so each scorecard is a held-out result; the
/// summary gives each metric's mean, deviation and range over the folds, and in how many top-1 beats chance. With a
/// `store` each finished fold is kept, so a sweep that is stopped (Ctrl-C, a failure) resumes at its next fold when
/// called again with the same arguments.
///
/// Args:
///     embeddings: The vectors and readings to score.
///     trained_on: As `score`; `'all-but-holdout'` leaves out each fold's own subject, which suits one archive made
///         by a checkpoint per fold only when the archive holds that fold's checkpoint.
///     gallery: As `score`.
///     tol: As `score`.
///     subjects: The subjects to hold out, each once, in order; every subject of the readings when None.
///     floors: As `score`.
///     seed: As `score`.
///     resamples: As `score`.
///     level: As `score`.
///     dataset: As `score`.
///     store: As `score`.
///     drop_non_finite: As `score`.
///
/// Returns:
///     The folds' scorecards by subject, and their summary.
///
/// Raises:
///     ValueError: As `score`, or a repeated subject.
///     KeyError: A subject the readings do not hold.
///     VerdictError: As `score`, or the folds were not scored on one basis.
///     KeyboardInterrupt: Ctrl-C stopped the sweep.
///
/// Example:
///     >>> sweep = verdict.loso(embeddings, trained_on='undeclared')
///     >>> sweep.summary.folds == len(sweep)
///     True
#[pyfunction]
#[pyo3(signature = (
  embeddings,
  *,
  trained_on: "typing.Sequence[str] | typing.Literal['undeclared', 'all-but-holdout']",
  gallery: "typing.Literal['cross-reader', 'cross-reader-band', 'text', 'text-band']" = "cross-reader",
  tol = None,
  subjects = None,
  floors = None,
  seed = 0,
  resamples = 2000,
  level = 0.95,
  dataset = None,
  store = None,
  drop_non_finite = false,
) -> "Loso")]
#[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
pub(crate) fn loso(
  py: Python<'_>,
  embeddings: &PyEmbeddings,
  trained_on: &Bound<'_, PyAny>,
  gallery: &str,
  tol: Option<u32>,
  subjects: Option<Vec<String>>,
  floors: Option<Vec<String>>,
  seed: u64,
  resamples: u32,
  level: f64,
  dataset: Option<String>,
  store: Option<&PyStore>,
  drop_non_finite: bool,
) -> PyResult<PyLoso> {
  let settings = Settings::new(
    embeddings,
    gallery,
    tol,
    floors,
    seed,
    resamples,
    level,
    dataset,
    store,
    drop_non_finite,
  )?;
  let readings = &embeddings.inner.readings;
  let held = subjects.unwrap_or_else(|| readings.subjects().to_vec());
  let declared = TrainedOn::parse(trained_on)?;

  distinct("subjects", &held)?;

  let scopes = held
    .into_iter()
    .map(|name| {
      let rows = subject_rows(readings, &name)?;
      let model = declared.model_fit(readings, Some(&name))?;

      Ok((name, rows, model))
    })
    .collect::<PyResult<Vec<_>>>()?;

  let source = Arc::clone(&embeddings.inner);
  let cancel = Cancel::new();
  let token = cancel.clone();

  let cards = run_cancellable(py, "loso", &cancel, to_py_verdict, move || {
    let key = readings_key(&source, &settings)?;

    // One fold at a time: the ranking, each floor and each bootstrap already run on all cores, and with a store a
    // finished fold is kept, so a rerun skips it.
    scopes
      .into_iter()
      .map(|(name, rows, model)| {
        one_card(&source, &settings, key, &rows, model, &token).map(|card| (name, Arc::new(card)))
      })
      .collect::<Result<Vec<_>, Error>>()
  })?;

  let plain: Vec<Scorecard> = cards.iter().map(|(_, card)| (**card).clone()).collect();

  Ok(PyLoso {
    summary: LosoSummary::from_folds(&plain).map_err(to_py_verdict)?,
    folds: cards,
  })
}

/// Scores the brain-free floors alone, each as a scorecard of its own, on the gallery a scoring would use.
///
/// A floor is a retriever that knows only a word count or a sub-word signature. Its scorecard has the same queries,
/// candidates and positives as `score` on the same arguments, so a model has to beat it on that basis. With a
/// `store` each floor's ranking is kept, and found there by a later `score` or `floors` on the same gallery.
///
/// Args:
///     embeddings: The readings (and piece counts) to build the floors from; the vectors are read only to drop
///         non-finite ones.
///     gallery: As `score`.
///     tol: As `score`.
///     holdout: As `score`.
///     queries: As `score`.
///     floors: As `score`.
///     seed: As `score`.
///     resamples: As `score`.
///     level: As `score`.
///     dataset: As `score`.
///     store: As `score`.
///     drop_non_finite: Build the gallery without the non-finite vectors, as a `score` with the same flag does, so
///         the floors stay on the model's basis.
///
/// Returns:
///     Each floor's scorecard, by the floor's name (`'length:0'`, `'signature:total'`, ...).
///
/// Raises:
///     ValueError: As `score`.
///     VerdictError: Nothing to score, or a floor cannot run on this gallery.
///     KeyboardInterrupt: Ctrl-C stopped the scoring.
///
/// Example:
///     >>> cards = verdict.floors(embeddings, holdout='ZAB')
///     >>> sorted(cards)[0]
///     'length:0'
#[pyfunction]
#[pyo3(signature = (
  embeddings,
  *,
  gallery: "typing.Literal['cross-reader', 'cross-reader-band', 'text', 'text-band']" = "cross-reader",
  tol = None,
  holdout = None,
  queries: "numpy.typing.ArrayLike | None" = None,
  floors = None,
  seed = 0,
  resamples = 2000,
  level = 0.95,
  dataset = None,
  store = None,
  drop_non_finite = false,
) -> "dict[str, Scorecard]")]
#[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
pub(crate) fn floors<'py>(
  py: Python<'py>,
  embeddings: &PyEmbeddings,
  gallery: &str,
  tol: Option<u32>,
  holdout: Option<&str>,
  queries: Option<&Bound<'py, PyAny>>,
  floors: Option<Vec<String>>,
  seed: u64,
  resamples: u32,
  level: f64,
  dataset: Option<String>,
  store: Option<&PyStore>,
  drop_non_finite: bool,
) -> PyResult<Bound<'py, PyDict>> {
  let settings = Settings::new(
    embeddings,
    gallery,
    tol,
    floors,
    seed,
    resamples,
    level,
    dataset,
    store,
    drop_non_finite,
  )?;
  let rows = query_rows(py, &embeddings.inner.readings, holdout, queries)?;
  let source = Arc::clone(&embeddings.inner);
  let cancel = Cancel::new();
  let token = cancel.clone();

  let cards = run_cancellable(py, "floors", &cancel, to_py_verdict, move || {
    let inputs = FloorInputs {
      pieces: source.pieces.as_ref(),
      features: Vec::new(),
    };
    let specs = floor_specs(&settings, &inputs);
    let gallery = gallery_for(&source, settings.spec, &rows, settings.drop_non_finite)?;

    let rankings = match &settings.store {
      Some(store) => {
        FloorCache::new(store)
          .rankings(&specs, &gallery, &inputs, &Fit::None, &token)?
          .rankings
      }
      None => specs
        .into_iter()
        .map(|spec| floor_ranking(&spec, &gallery, &inputs, &Fit::None, &token).map(|ranking| (spec, ranking)))
        .collect::<Result<Vec<_>, Error>>()?,
    };

    floor_scorecards(
      &gallery,
      &source.readings,
      &rankings,
      &settings.context(ModelFit::Undeclared),
      &token,
    )
  })?;

  let out = PyDict::new(py);

  for (spec, card) in cards {
    out.set_item(floor_name(&spec), PyScorecard { inner: Arc::new(card) })?;
  }

  Ok(out)
}
