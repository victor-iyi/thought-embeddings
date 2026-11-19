//! One validation scoring as a run's selection makes it: the recipe's selection gallery over a fold of a real size,
//! beside its default floors (the gaze floor among them), scored through Verdict into a store.
//!
//! The readings are the `verdict` suite's made-up cohort: every subject reads every text once, each text has a
//! direction and each reading adds noise to it. A fold holds training subjects and validation subjects; the
//! validation readings are the queries, the training and validation readings the candidates, the training subjects the
//! model fit, as a run's validation has them. Gaze features of the width Verdict's gaze floor reads are drawn for every
//! reading, so the floor that maps gaze to texts is fitted and ranked like a run on a dataset with a gaze route.

use the::store::{Cancel, Key, Store};
use the::train::parts::SelectPart;
use the::train::recipe::Recipe;
use the::verdict::{
  Bootstrap, CachedScorecard, Cosine, Embeddings, Fit, FloorInputs, FloorSpec, GAZE_WIDTH, Gallery, GallerySpec,
  ModelFit, NamedFeatures, Normalised, PieceCounts, Readings, ScorecardRequest, ScoringContext, Stream, TextTargets,
  TextVectors, cached_scorecard, column_readings,
};

use super::Shared;
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::lazily;
use crate::suites::verdict::data::{self, Cohort};

/// The name the gaze features go by, as a run's floors name them.
const GAZE: &str = "gaze";

/// How large the fold is.
#[derive(Clone, Copy, Debug)]
struct Shape {
  /// Subjects whose readings the model trains on.
  train: u32,
  /// Subjects whose readings select: the queries.
  validation: u32,
  /// Distinct texts; every subject reads each once.
  texts: u64,
  /// The width of an embedding and of a text vector.
  dim: usize,
}

impl Shape {
  // A real fold: twelve subjects of 400 sentences each, one held out and two validating, so 800 queries among 4,400
  // candidate readings; 768 is the width of a base-size text encoder's vectors.
  /// The size of a real fold's validation.
  const FULL: Self = Self {
    train: 9,
    validation: 2,
    texts: 400,
    dim: 768,
  };

  // The gaze floor's map from gaze to texts needs more training readings than gaze features: 2 x 80 > `GAZE_WIDTH`.
  /// A fold small enough to prove the benchmark runs, the gaze floor included.
  const QUICK: Self = Self {
    train: 2,
    validation: 2,
    texts: 80,
    dim: 8,
  };

  /// Every subject, training ones first.
  const fn subjects(self) -> u32 {
    self.train + self.validation
  }
}

/// What one validation scoring reads: the fold's readings and vectors, and the gallery built from them.
struct Fold {
  /// The readings, subject by subject.
  readings: Readings,
  /// One embedding per reading.
  embeddings: Normalised,
  /// One vector per text, by content id.
  texts: TextVectors,
  /// The text vectors as a gallery of texts ranks them.
  universe: Normalised,
  /// Piece counts per text, for the signature floors.
  pieces: PieceCounts,
  /// Gaze features per reading.
  gaze: Embeddings,
  /// The training readings: what the fit and the gaze floor are fitted on.
  train: Vec<usize>,
  /// The training subjects, by name: the model fit.
  trained_on: Vec<String>,
  /// The selection gallery.
  gallery: Gallery,
  /// The query count.
  queries: usize,
}

impl Fold {
  /// The fold of `shape`, its gallery `spec`.
  ///
  /// # Errors
  ///
  /// [`BenchError::Verdict`] if the columns disagree or the gallery cannot be built.
  fn make(shape: Shape, spec: GallerySpec) -> Result<Self, BenchError> {
    let Cohort {
      readings,
      embeddings,
      pieces,
      directions: text_vectors,
    } = Cohort::make(data::Shape {
      subjects: shape.subjects(),
      texts: shape.texts,
      dim: shape.dim,
    })?;

    let mut looks = Stream::new(5, 0);
    let gaze: Vec<f64> = (0..readings.len() * GAZE_WIDTH).map(|_| looks.unit()).collect();

    let train: Vec<usize> = (0..shape.train).flat_map(|subject| readings.rows_of(subject)).collect();
    let queries: Vec<usize> = (shape.train..shape.subjects())
      .flat_map(|subject| readings.rows_of(subject))
      .collect();
    let candidates = readings.all_rows();

    let ids: Vec<u64> = (1..=shape.texts).collect();

    let gallery = if spec.is_text() {
      let lengths = Gallery::text_lengths(&readings, &ids);

      Gallery::text(spec, &readings, &queries, &ids, &lengths)?
    } else {
      Gallery::cross_reader(spec, &readings, &queries, &candidates)?
    };

    let embeddings = Normalised::new(embeddings);
    let universe = if spec.is_text() {
      Normalised::new(text_vectors.clone())
    } else {
      embeddings.clone()
    };

    Ok(Self {
      gaze: Embeddings::new(gaze, GAZE_WIDTH)?,
      texts: TextVectors {
        ids,
        vectors: text_vectors,
      },
      // The cohort names its subjects `S00`, `S01`, ..., training subjects first.
      trained_on: (0..shape.train).map(|subject| format!("S{subject:02}")).collect(),
      queries: queries.len(),
      readings,
      embeddings,
      universe,
      pieces,
      train,
      gallery,
    })
  }

  /// The floor inputs a run hands Verdict: piece counts, and the gaze features with the texts they map to.
  fn inputs(&self) -> FloorInputs<'_> {
    FloorInputs {
      pieces: Some(&self.pieces),
      features: vec![NamedFeatures {
        name: GAZE.to_owned(),
        values: &self.gaze,
        targets: Some(TextTargets {
          readings: &self.readings,
          texts: &self.texts,
        }),
      }],
    }
  }

  /// One validation scoring into `store`, whose readings artifact is `readings_key`: the card and every floor made
  /// and stored, as at a run's first evaluation.
  ///
  /// # Errors
  ///
  /// Verdict's errors.
  fn score(
    &self,
    store: &Store,
    readings_key: Key,
    floors: &[FloorSpec],
    resamples: u32,
  ) -> Result<CachedScorecard, BenchError> {
    let inputs = self.inputs();
    let context = ScoringContext {
      dataset: "bench-validation".to_owned(),
      fit: Fit::TrainSplit {
        rows: self.train.clone(),
      },
      model: ModelFit::declared(self.trained_on.iter().cloned()),
      bootstrap: Bootstrap {
        resamples,
        ..Bootstrap::default()
      },
    };
    let request = ScorecardRequest {
      readings_key,
      gallery: &self.gallery,
      readings: &self.readings,
      query_vectors: self.embeddings.digest(),
      universe_vectors: self.universe.digest(),
      floors,
      inputs: &inputs,
      context: &context,
    };

    Ok(cached_scorecard(
      store,
      &request,
      || Cosine::from_normalised(&self.gallery, &self.embeddings, &self.universe),
      &Cancel::new(),
    )?)
  }
}

/// The recipe's selection gallery and the resamples of a validation interval.
fn selection(recipe: &Recipe) -> (GallerySpec, u32) {
  let SelectPart::RankPercentile(select) = &recipe.select;

  (select.gallery, recipe.eval.monitor_resamples)
}

/// The benchmark `evaluate/validation`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the fold cannot be made or scored, or if a floor is not made, the gaze floor among
/// them.
pub(super) fn benchmarks(suite: &mut Suite, shared: &mut Shared) -> Result<(), BenchError> {
  let shape = suite.sized(Shape::FULL, Shape::QUICK);
  let mut fold: Option<Fold> = None;

  suite.bench("evaluate/validation", |b| {
    let rig = shared.rig.get(b.scratch())?;
    let (spec, resamples) = selection(&rig.recipe);
    let fold = lazily(&mut fold, || Fold::make(shape, spec))?;
    let scratch = b.scratch();

    let floors = FloorSpec::defaults_for(spec, &fold.inputs());
    let gazed = floors.iter().any(|floor| floor.to_string().contains(GAZE));

    check(gazed, "the validation gallery's default floors include the gaze floor")?;

    // The fold's readings are stored before the clock, as a run stores them when it opens.
    let ready = || -> Result<_, BenchError> {
      let store = scratch.store()?;
      let (key, _) = column_readings(&store, &fold.readings)?;

      Ok((store, key))
    };

    // Once before the clock: every floor is made, so the timed scorings rank every one of them.
    let (store, key) = ready()?;
    let card = fold.score(&store, key, &floors, resamples)?;

    check(
      card.floors_made == floors.len(),
      "a first scoring makes every default floor",
    )?;

    let names: Vec<String> = floors.iter().map(ToString::to_string).collect();

    shared.notes.push(format!(
      "evaluate: one validation scoring of the selection gallery {spec}, {} queries among {} readings, {}-dimensional, \
       {resamples} resamples, beside its default floors [{}]; the gaze floor ran, on drawn gaze features; the model's \
       forward over the validation readings is not in the row",
      fold.queries,
      fold.readings.len(),
      shape.dim,
      names.join(", ")
    ));

    if let Some(run) = &shared.finished {
      shared.notes.push(format!(
        "evaluate: the run of `step/direct` logged its own validation scorings, the forward included, at {:?} ms \
         (`time/evaluate_ms`), on the synthetic fold's validation readings",
        super::composed::evaluation_ms(rig, run)?,
      ));
    }

    b.throughput_items(fold.queries as u64);

    // A fresh store each time, so every floor and the card are made, as at a run's first evaluation.
    b.try_iter_with_setup(ready, |(store, key)| fold.score(&store, key, &floors, resamples))
  })
}
