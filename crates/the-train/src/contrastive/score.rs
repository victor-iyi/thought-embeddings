//! Scoring a run's embeddings through Verdict: one gallery, its default floors (the gaze floor among them when the
//! frame has a gaze route), the run's model fit, as a stored `verdict.scorecard` with its key.

use std::sync::Arc;

use the_ir::ContentId;
use the_store::{Artifact, Cancel, Key, Npy, Store};
use the_verdict::artifacts::StoredUnitReadings;
use the_verdict::artifacts::report::GazeNote;
use the_verdict::artifacts::text::{TEXT_VECTORS, read_pieces, read_text_vectors};
use the_verdict::{
  Bootstrap, CachedScorecard, Cosine, Embeddings, Fit, FloorInputs, FloorSpec, Frequencies, GAZE_WIDTH, Gallery,
  GallerySpec, GazeFeatures, ModelFit, NamedFeatures, Normalised, PieceCounts, ScorecardRequest, ScoringContext,
  TextTargets, TextVectors, TooFewTexts, UnitReadings, WordFacts, WordFloor, cached_scorecard, features_to_text_rows,
  has_gaze_route, stored_gaze, stored_word_gaze,
};
use the_view::{Role, View};

use super::ContrastiveError;
use super::inputs::Inputs;
use crate::catalog::ProtocolName;
use crate::error::TrainError;
use crate::parts::FitPart;

/// The name the gaze features go by in every floor that reads them.
pub(crate) const GAZE: &str = "gaze";

/// What scoring reads beside the embeddings: the readings and their stored key, the text vectors, the piece counts,
/// the gaze features, and how the fit was made.
#[derive(Debug)]
pub(crate) struct Scorer {
  /// The dataset, as every card names it.
  pub dataset: String,
  /// One reading per unit the evaluation embeds: every role, and the fold's gallery-only units.
  pub readings: UnitReadings,
  /// The stored readings' key.
  pub readings_key: Key,
  /// The text vectors, by content id, widened to f64 for Verdict's scoring.
  pub vectors: TextVectors,
  /// The stored text targets the vectors were read from: training reads their f32 rows from the file as stored.
  pub targets: Artifact,
  /// The piece counts, when there are any.
  pub pieces: Option<PieceCounts>,
  /// The gaze features, when the frame has a gaze route.
  pub gaze: Option<GazeFeatures>,
  /// Why a gaze floor is not asked for though the frame has a gaze route: a fit that is not on the train split (no
  /// gaze floor at all), or too few training readings with a text (no map from gaze to texts).
  pub unfloored: Option<String>,
  /// What every card declares was fitted before scoring.
  pub fit: Fit,
  /// For word readings, each word's training frequency and length in characters: what a vocabulary gallery is cut
  /// by and the word floors read. `None` for sentence readings.
  pub words: Option<Arc<WordFacts>>,
}

/// One gallery to score: which, its queries and the readings its candidates come from, and how.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ask<'a> {
  /// The gallery.
  pub spec: GallerySpec,
  /// The query rows.
  pub queries: &'a [usize],
  /// The readings whose texts (a text gallery) or selves (a reader gallery) are the candidates.
  pub candidates: &'a [usize],
  /// Who the model was trained on.
  pub model: &'a ModelFit,
  /// Bootstrap resamples.
  pub resamples: u32,
}

/// A gallery built once and scored as often as asked: the gallery, and for a text gallery its candidates' vectors.
#[derive(Clone, Debug)]
pub(crate) struct Built {
  /// The gallery's spec.
  pub spec: GallerySpec,
  /// The gallery.
  pub gallery: Gallery,
  /// The candidate texts' vectors, for a text gallery; a reader gallery ranks the embeddings themselves.
  pub universe: Option<Normalised>,
  /// What its cards declare was fitted: the scorer's, or for validation under a split over stimuli the same without
  /// the validation rows, which are its queries.
  pub fit: Fit,
}

impl Scorer {
  /// The scorer of `inputs`' run over `stored`, the readings of its frame: its text vectors and piece counts read
  /// from the store, and the gaze features of the frame (`verdict.gaze`, made once per fold), the three side by side.
  ///
  /// # Errors
  ///
  /// [`ContrastiveError::Missing`] when the store lacks the text targets or the piece counts; the errors of reading
  /// them and Verdict's.
  pub(crate) fn load(
    store: &Store,
    inputs: &Inputs,
    stored: StoredUnitReadings,
    cancel: &Cancel,
  ) -> Result<Self, TrainError> {
    let handle = &inputs.text;
    let routed = has_gaze_route(&inputs.frame);
    let rows = |role: Role| stored.readings.with_role(role);

    // A z-score is fitted on the training readings; so is the gaze floor. Euclidean alignment reads each subject's
    // own epochs, the held-out subject's calibration units included.
    let fit = match (&inputs.spec.recipe.fit, routed) {
      (FitPart::Euclidean(_), _) => Fit::Enrollment {
        rows: rows(Role::Calibration),
      },
      (FitPart::ZScore(_), _) | (FitPart::NoFit(_), true) => Fit::TrainSplit {
        rows: rows(Role::Train),
      },
      (FitPart::NoFit(_), false) => Fit::None,
    };

    // A split over stimuli trains every subject, so what the model saw is named by its stimuli: the training rows,
    // which the model and any z-score saw, and the validation rows it was selected on.
    let fit = match fit {
      Fit::TrainSplit { .. } | Fit::None if inputs.spec.protocol.name == ProtocolName::HoldOutStimuli => {
        Fit::TrainStimuli {
          rows: rows(Role::Train),
          validated: rows(Role::Validation),
        }
      }
      fit => fit,
    };

    // A floor is compared on the score's basis, and Verdict fits every gaze floor on the train split: a run whose
    // cards declare another fit cannot list one, so none is asked for, its features are never built, and the report
    // says why.
    let floored = routed && fit.train_rows().is_some();

    // The three reads are independent; their errors are taken in the order they were read one after another.
    let (vectors, (pieces, gaze)) = rayon::join(
      || -> Result<(TextVectors, Artifact), TrainError> {
        let targets = store.get(&handle.targets)?.ok_or(ContrastiveError::Missing {
          what: "text targets",
          key: handle.targets,
        })?;
        let vectors = read_text_vectors(&targets)?;

        Ok((vectors, targets))
      },
      || {
        rayon::join(
          || -> Result<Option<PieceCounts>, TrainError> {
            let Some(key) = handle.pieces else {
              return Ok(None);
            };
            let artifact = store.get(&key)?.ok_or(ContrastiveError::Missing {
              what: "piece counts",
              key,
            })?;

            Ok(Some(read_pieces(&artifact)?))
          },
          || -> Result<Option<GazeFeatures>, TrainError> {
            if !floored {
              return Ok(None);
            }

            // A word reading's gaze is its own fixation's; a sentence reading's, every fixation of the sentence.
            let found = if inputs.spec.recipe.view.unit().is_word() {
              stored_word_gaze(store, &inputs.view, &inputs.frame, &stored, cancel)?
            } else {
              stored_gaze(store, &inputs.view, &inputs.frame, &stored, cancel)?
            };

            Ok(found.map(|gaze| gaze.features))
          },
        )
      },
    );
    let ((vectors, targets), pieces, gaze) = (vectors?, pieces?, gaze?);

    let readings = stored.readings;
    let rows = |role: Role| readings.with_role(role);
    let words = inputs
      .spec
      .recipe
      .view
      .unit()
      .is_word()
      .then(|| Arc::new(word_facts(&readings, &rows(Role::Train), &vectors, &inputs.view)));
    let unfloored = if routed && !floored {
      Some(format!(
        "{GAZE}: the gaze floors need a fit on the train split; this run's fit is {}",
        fit_name(&fit)
      ))
    } else {
      // Verdict says whether its map from gaze to texts can fit on this fold's training readings. When it cannot,
      // listing it would fail every card, so it is left out and the report says why.
      gaze
        .as_ref()
        .and_then(|_| features_to_text_rows(&readings.readings, &rows(Role::Train), GAZE_WIDTH).err())
        .map(|TooFewTexts { fitted, dim }| {
          format!("features_to_text:{GAZE}: {fitted} training readings with a text cannot fit {dim} gaze features")
        })
    };

    Ok(Self {
      dataset: inputs.spec.dataset.clone(),
      readings,
      readings_key: stored.key,
      vectors,
      targets,
      pieces,
      gaze,
      unfloored,
      fit,
      words,
    })
  }

  /// What the report says of the gaze floor.
  ///
  /// `unfloored` with no gaze left means the gaze route was dropped for the fit; any other missing gaze is a frame
  /// without a gaze route.
  pub(crate) fn gaze_note(&self) -> GazeNote {
    match (&self.gaze, &self.unfloored) {
      (Some(_), _) => GazeNote::Floored,
      (None, Some(_)) => GazeNote::FitNotOnTrain,
      (None, None) => GazeNote::NoGazeRoute,
    }
  }

  /// The subjects of the readings of `role`, sorted, each once.
  pub(crate) fn subjects(&self, roles: &[Role]) -> Vec<String> {
    let readings = &self.readings.readings;
    let mut names: Vec<String> = roles
      .iter()
      .flat_map(|&role| self.readings.with_role(role))
      .map(|row| readings.subjects()[readings.subject(row) as usize].clone())
      .collect();
    names.sort();
    names.dedup();

    names
  }

  /// The gallery `spec` over `queries` and the readings `candidates` come from: their texts for a text gallery (with
  /// those texts' vectors), the readings themselves for a reader gallery.
  ///
  /// # Errors
  ///
  /// [`ContrastiveError::Text`] for a candidate text without a vector; Verdict's for a gallery it cannot build.
  pub(crate) fn build(&self, spec: GallerySpec, queries: &[usize], candidates: &[usize]) -> Result<Built, TrainError> {
    let readings = &self.readings.readings;

    // A vocabulary of words: the most frequent training words among every word with a vector.
    if let (GallerySpec::Vocab { .. }, Some(words)) = (spec, &self.words) {
      let texts = &self.vectors.ids;
      let gallery = Gallery::vocab(spec, readings, queries, texts, words.frequencies())?;

      return Ok(Built {
        spec,
        gallery: gallery.with_words(Arc::clone(words)),
        universe: Some(Normalised::new(self.text_rows(texts)?)),
        fit: self.fit.clone(),
      });
    }

    if spec.is_text() {
      let texts = texts_of(&self.readings, candidates);
      let lengths = Gallery::text_lengths_of(readings, candidates, &texts);
      let mut gallery = Gallery::text(spec, readings, queries, &texts, &lengths)?;

      if let Some(words) = &self.words {
        gallery = gallery.with_words(Arc::clone(words));
      }

      return Ok(Built {
        spec,
        gallery,
        universe: Some(Normalised::new(self.text_rows(&texts)?)),
        fit: self.fit.clone(),
      });
    }

    Ok(Built {
      spec,
      gallery: Gallery::cross_reader(spec, readings, queries, candidates)?,
      universe: None,
      fit: self.fit.clone(),
    })
  }

  /// Scores `embeddings` (one row per reading; rows no query or candidate reads may be zero) on `ask`'s
  /// gallery, beside its default floors, found in the store or made and stored.
  ///
  /// # Errors
  ///
  /// [`ContrastiveError::Text`] for a candidate text without a vector; Verdict's errors, a model fit that saw a query
  /// among them.
  pub(crate) fn card(
    &self,
    store: &Store,
    ask: Ask<'_>,
    embeddings: &Normalised,
    cancel: &Cancel,
  ) -> Result<CachedScorecard, TrainError> {
    let built = self.build(ask.spec, ask.queries, ask.candidates)?;

    self.score(store, &built, (ask.model, ask.resamples), embeddings, cancel)
  }

  /// Scores `embeddings` on a gallery already `built`, under `(model, resamples)`, beside its default floors.
  ///
  /// # Errors
  ///
  /// As [`card`](Self::card).
  pub(crate) fn score(
    &self,
    store: &Store,
    built: &Built,
    (model, resamples): (&ModelFit, u32),
    embeddings: &Normalised,
    cancel: &Cancel,
  ) -> Result<CachedScorecard, TrainError> {
    let readings = &self.readings.readings;
    let features: Vec<NamedFeatures<'_>> = self
      .gaze
      .iter()
      .map(|gaze| NamedFeatures {
        name: GAZE.to_owned(),
        values: &gaze.values,
        targets: self.unfloored.is_none().then_some(TextTargets {
          readings,
          texts: &self.vectors,
        }),
      })
      .collect();
    let inputs = FloorInputs {
      pieces: self.pieces.as_ref(),
      features,
    };
    let mut floors = FloorSpec::defaults_for(built.spec, &inputs);

    if built.gallery.words().is_some() {
      floors.extend(WordFloor::defaults().map(|word| FloorSpec::Word { word }));
    }

    let context = ScoringContext {
      dataset: self.dataset.clone(),
      fit: built.fit.clone(),
      model: model.clone(),
      bootstrap: Bootstrap {
        resamples,
        ..Bootstrap::default()
      },
    };

    let gallery = &built.gallery;
    let universe = built.universe.as_ref().unwrap_or(embeddings);

    let request = ScorecardRequest {
      readings_key: self.readings_key,
      gallery,
      readings,
      query_vectors: embeddings.digest(),
      universe_vectors: universe.digest(),
      floors: &floors,
      inputs: &inputs,
      context: &context,
    };

    Ok(cached_scorecard(
      store,
      &request,
      || Cosine::from_normalised(gallery, embeddings, universe),
      cancel,
    )?)
  }

  /// The floors of a gallery that could not be computed, with why: a missing control is a printed line.
  pub(crate) fn missing(&self) -> Vec<String> {
    let mut missing = Vec::new();

    if self.pieces.is_none() {
      missing
        .push("signature: no piece counts (the text encoder's piece-count tokeniser has not been fetched)".to_owned());
    }

    missing.extend(self.unfloored.clone());

    missing
  }

  /// The vectors of `texts` (content ids), in that order.
  ///
  /// # Errors
  ///
  /// [`ContrastiveError::Text`] for a text without a vector.
  fn text_rows(&self, texts: &[u64]) -> Result<Embeddings, TrainError> {
    let rows = texts
      .iter()
      .map(|id| self.text_row(*id))
      .collect::<Result<Vec<usize>, _>>()?;

    Ok(self.vectors.vectors.gather(rows)?)
  }

  // Verdict scores in f64, so the scoring copy stays widened; training reads f32, and the stored rows are those exact
  // values, so it maps them rather than narrowing the f64 copy back.
  /// The text vectors as stored, f32 and row-major, mapped from the targets' file: row `i` is text `vectors.ids[i]`.
  ///
  /// [`text_table`](super::text_table) reads its rows from here; its unit test
  /// `the_text_table_holds_the_stored_rows_bit_for_bit` shows they are the scoring copy's values narrowed back.
  ///
  /// # Errors
  ///
  /// The store's error for a file that does not map or is not f32, and [`ContrastiveError::Text`] for a file whose
  /// length is not the scoring copy's.
  pub(crate) fn stored_vectors(&self) -> Result<Npy, TrainError> {
    let file = self.targets.npy(TEXT_VECTORS)?;
    let values = file.as_slice::<f32>()?.len();
    let expected = self.vectors.ids.len() * self.vectors.vectors.dim();

    if values != expected {
      return Err(
        ContrastiveError::Text(format!(
          "the stored text vectors hold {values} values; the scoring copy holds {expected}"
        ))
        .into(),
      );
    }

    Ok(file)
  }

  /// The row of text `id` in the text vectors.
  ///
  /// # Errors
  ///
  /// [`ContrastiveError::Text`] for a text without a vector.
  pub(crate) fn text_row(&self, id: u64) -> Result<usize, TrainError> {
    self
      .vectors
      .ids
      .binary_search(&id)
      .map_err(|_| ContrastiveError::Text(format!("text {id:016x} has no vector among the run's text targets")).into())
  }
}

/// What the word floors and a vocabulary read of each word: its frequency among the training readings `train`, and the
/// length in characters of every word with a vector, read from the dataset's text table.
fn word_facts(readings: &UnitReadings, train: &[usize], vectors: &TextVectors, view: &View) -> WordFacts {
  let texts = view.dataset().texts();
  let words = vectors
    .ids
    .iter()
    .filter_map(|&id| texts.get(ContentId(id)).map(|(_, text)| (id, text)));

  WordFacts::new(Frequencies::of(&readings.readings, train), words)
}

/// How a card declares `fit` was made, in a report's words.
fn fit_name(fit: &Fit) -> &'static str {
  match fit {
    Fit::None => "none",
    Fit::TrainSplit { .. } => "on the train split",
    Fit::TrainStimuli { .. } => "on the training stimuli",
    Fit::Enrollment { .. } => "by enrollment",
  }
}

/// The distinct non-zero stimuli of `rows`, rising: the candidate texts of a text gallery.
fn texts_of(readings: &UnitReadings, rows: &[usize]) -> Vec<u64> {
  let mut texts: Vec<u64> = rows
    .iter()
    .map(|&row| readings.readings.stimulus(row))
    .filter(|&stimulus| stimulus != 0)
    .collect();
  texts.sort_unstable();
  texts.dedup();

  texts
}

/// `values` (`rows` of `dim` f32, row `i` reading `at[i]`) placed in a zero matrix of one row per reading.
///
/// # Errors
///
/// Verdict's error for a matrix that is not whole rows.
pub(crate) fn placed(readings: usize, dim: usize, at: &[usize], values: &[f32]) -> Result<Normalised, TrainError> {
  let mut data = vec![0.0_f64; readings * dim];

  for (&row, chunk) in at.iter().zip(values.chunks_exact(dim)) {
    for (into, &value) in data[row * dim..(row + 1) * dim].iter_mut().zip(chunk) {
      *into = f64::from(value);
    }
  }

  Ok(Normalised::new(Embeddings::new(data, dim)?))
}

#[cfg(all(test, feature = "testing"))]
mod tests;
