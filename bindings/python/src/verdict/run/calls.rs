//! The scoring calls parsed before any work, and the body each runs under the call's token.
//!
//! [`ScoreCall`], [`LosoCall`] and [`FloorsCall`] hold everything one call needs, owned, so the same call runs on the
//! calling thread's worker or on a Task thread.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use the::store::Cancel;
use the::verdict::{
  Fit, FloorCache, FloorInputs, FloorSpec, GalleryName, LosoSummary, ModelFit, Scorecard, VerdictError as Error,
  floor_ranking, floor_scorecards,
};

use super::settings::{
  Settings, TrainedOn, distinct, floor_specs, gallery_for, one_card, query_rows, readings_key, subject_rows,
};
use crate::store::PyStore;
use crate::verdict::embeddings::{PyEmbeddings, SourceHandle};
use crate::verdict::{PyScorecard, floor_name};

/// A `score` call: the embeddings, the settings, the queries and the declared model fit.
pub(super) struct ScoreCall {
  /// The embeddings.
  source: Arc<SourceHandle>,
  /// The gallery, floors and bootstrap.
  settings: Settings,
  /// The reading positions scored as queries.
  rows: Vec<usize>,
  /// What the model was trained on.
  model: ModelFit,
}

impl ScoreCall {
  /// The call the arguments describe.
  ///
  /// # Errors
  ///
  /// As `score` refuses its arguments, before any work.
  #[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
  pub(super) fn parse(
    py: Python<'_>,
    embeddings: &PyEmbeddings,
    trained_on: &Bound<'_, PyAny>,
    gallery: GalleryName,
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
  ) -> PyResult<Self> {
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

    Ok(Self {
      rows: query_rows(py, &embeddings.inner.readings, holdout, queries)?,
      model: TrainedOn::parse(trained_on)?.model_fit(&embeddings.inner.readings, holdout)?,
      source: Arc::clone(&embeddings.inner),
      settings,
    })
  }

  /// The scoring, under the call's token.
  pub(super) fn body(self) -> impl FnOnce(&Cancel) -> Result<Scorecard, Error> + Send + 'static {
    move |cancel: &Cancel| {
      let key = readings_key(&self.source, &self.settings)?;

      one_card(&self.source, &self.settings, key, &self.rows, self.model, cancel)
    }
  }
}

/// One fold of a sweep: the held-out subject, its reading positions and the declared model fit.
type Scope = (String, Vec<usize>, ModelFit);

/// The folds of a sweep and the summary over them.
pub(super) type Sweep = (Vec<(String, Arc<Scorecard>)>, LosoSummary);

/// A `loso` call: the embeddings, the settings and each fold's scope.
pub(super) struct LosoCall {
  /// The embeddings.
  source: Arc<SourceHandle>,
  /// The gallery, floors and bootstrap.
  settings: Settings,
  /// The folds, in order.
  scopes: Vec<Scope>,
}

impl LosoCall {
  /// The call the arguments describe.
  ///
  /// # Errors
  ///
  /// As `loso` refuses its arguments, before any work.
  #[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
  pub(super) fn parse(
    embeddings: &PyEmbeddings,
    trained_on: &Bound<'_, PyAny>,
    gallery: GalleryName,
    tol: Option<u32>,
    subjects: Option<Vec<String>>,
    floors: Option<Vec<String>>,
    seed: u64,
    resamples: u32,
    level: f64,
    dataset: Option<String>,
    store: Option<&PyStore>,
    drop_non_finite: bool,
  ) -> PyResult<Self> {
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

    distinct("subjects", &held, |name| crate::convert::quoted(name))?;

    let scopes = held
      .into_iter()
      .map(|name| {
        let rows = subject_rows(readings, &name)?;
        let model = declared.model_fit(readings, Some(&name))?;

        Ok((name, rows, model))
      })
      .collect::<PyResult<Vec<_>>>()?;

    Ok(Self {
      source: Arc::clone(&embeddings.inner),
      settings,
      scopes,
    })
  }

  /// The sweep, under the call's token.
  pub(super) fn body(self) -> impl FnOnce(&Cancel) -> Result<Sweep, Error> + Send + 'static {
    move |cancel: &Cancel| {
      let key = readings_key(&self.source, &self.settings)?;

      // One fold at a time: the ranking, each floor and each bootstrap already run on all cores, and with a store a
      // finished fold is kept, so a rerun skips it.
      let cards = self
        .scopes
        .into_iter()
        .map(|(name, rows, model)| {
          one_card(&self.source, &self.settings, key, &rows, model, cancel).map(|card| (name, card))
        })
        .collect::<Result<Vec<_>, Error>>()?;

      // Summarised here, from the owned scorecards, before each is shared with Python.
      let (names, cards): (Vec<_>, Vec<_>) = cards.into_iter().unzip();
      let summary = LosoSummary::from_folds(&cards)?;
      let folds = names.into_iter().zip(cards.into_iter().map(Arc::new)).collect();

      Ok((folds, summary))
    }
  }
}

/// A `floors` call: the embeddings, the settings and the queries.
pub(super) struct FloorsCall {
  /// The embeddings.
  source: Arc<SourceHandle>,
  /// The gallery, floors and bootstrap.
  settings: Settings,
  /// The reading positions scored as queries.
  rows: Vec<usize>,
}

impl FloorsCall {
  /// The call the arguments describe.
  ///
  /// # Errors
  ///
  /// As `floors` refuses its arguments, before any work.
  #[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
  pub(super) fn parse(
    py: Python<'_>,
    embeddings: &PyEmbeddings,
    gallery: GalleryName,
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
  ) -> PyResult<Self> {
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

    Ok(Self {
      rows: query_rows(py, &embeddings.inner.readings, holdout, queries)?,
      source: Arc::clone(&embeddings.inner),
      settings,
    })
  }

  /// The floors' scorecards, under the call's token.
  pub(super) fn body(self) -> impl FnOnce(&Cancel) -> Result<Vec<(FloorSpec, Scorecard)>, Error> + Send + 'static {
    move |cancel: &Cancel| {
      let inputs = FloorInputs {
        pieces: self.source.pieces.as_ref(),
        features: Vec::new(),
      };
      let specs = floor_specs(&self.settings, &inputs);
      let gallery = gallery_for(
        &self.source,
        self.settings.spec,
        &self.rows,
        self.settings.drop_non_finite,
      )?;

      let rankings = match &self.settings.store {
        Some(store) => {
          FloorCache::new(store)
            .rankings(&specs, &gallery, &inputs, &Fit::None, cancel)?
            .rankings
        }
        None => specs
          .into_iter()
          .map(|spec| floor_ranking(&spec, &gallery, &inputs, &Fit::None, cancel).map(|ranking| (spec, ranking)))
          .collect::<Result<Vec<_>, Error>>()?,
      };

      floor_scorecards(
        &gallery,
        &self.source.readings,
        &rankings,
        &self.settings.context(ModelFit::Undeclared),
        cancel,
      )
    }
  }
}

/// The floors' scorecards as a dict by the floor's name.
///
/// # Errors
///
/// Whatever creating the objects raises.
pub(super) fn cards_dict(py: Python<'_>, cards: Vec<(FloorSpec, Scorecard)>) -> PyResult<Bound<'_, PyDict>> {
  let out = PyDict::new(py);

  for (spec, card) in cards {
    out.set_item(floor_name(&spec), PyScorecard { inner: Arc::new(card) })?;
  }

  Ok(out)
}
