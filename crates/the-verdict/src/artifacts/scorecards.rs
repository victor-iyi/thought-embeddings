//! The `verdict.scorecard` artifact: one scoring of one gallery, made once, so an interrupted sweep resumes fold by
//! fold.

use std::sync::atomic::{AtomicUsize, Ordering};

use the_store::{Cancel, Key, Outcome, Recipe, Store, producer};

use super::floors::{Batch, Meter, batch, fit_digest, gallery_extras, inputs_digest};
use super::{produce, read_json, write_json};
use crate::rank::RANKED;
use crate::scorecard::scorecard;
use crate::{FloorInputs, FloorSpec, Gallery, Ranking, Readings, ScoreSource, Scorecard, ScoringContext, VerdictError};

/// The version of the scorecard artifact's producer, bumped when a scoring yields other numbers for the same inputs.
pub const SCORECARD_VERSION: u32 = 3;

/// The file of a stored scorecard artifact.
const FILE: &str = "scorecard.json";

/// What one stored scoring is keyed on.
#[derive(Clone, Copy, Debug)]
pub struct ScorecardRequest<'a> {
  /// The key of the readings artifact the gallery was made from (it names the subjects a model fit is checked
  /// against).
  pub readings_key: Key,
  /// The gallery scored.
  pub gallery: &'a Gallery,
  /// The readings behind the gallery.
  pub readings: &'a Readings,
  /// The digest of the vectors the queries are drawn from ([`Normalised::digest`](crate::Normalised::digest)).
  pub query_vectors: &'a str,
  /// The digest of the vectors the candidates are drawn from; the same as `query_vectors` for a reader gallery.
  pub universe_vectors: &'a str,
  /// The floors beside the score.
  pub floors: &'a [FloorSpec],
  /// What the floors beyond length read.
  pub inputs: &'a FloorInputs<'a>,
  /// The dataset, fit, model fit and bootstrap of the scoring.
  pub context: &'a ScoringContext,
}

/// A scorecard found or made, and how its floors were obtained.
#[derive(Clone, Debug)]
pub struct CachedScorecard {
  /// The scorecard.
  pub card: Scorecard,
  /// [`Outcome::Hit`] when the store already held it.
  pub outcome: Outcome,
  /// Floors found in the store while making it; 0 when the scorecard itself was found.
  pub floors_found: usize,
  /// Floors ranked and stored while making it; 0 when the scorecard itself was found.
  pub floors_made: usize,
  /// The `verdict.scorecard` artifact's key: what a run's events, cursor and report name the card by.
  pub key: Key,
}

/// The scorecard of `request`: the stored one, else ranked with the source `source` builds (not built when the
/// store holds the scorecard), scored against every floor, and stored.
///
/// The key is the readings, the gallery, the digests of the vectors, every floor with what it reads, the fit, the
/// model fit, the dataset name, the bootstrap's seed, resamples and level, and the cut-offs ranked. A sweep that is
/// interrupted after some folds finds those folds on its rerun and does the rest.
///
/// # Errors
///
/// The errors of [`rank`](crate::rank) and [`scorecard`], [`VerdictError::Cancelled`] when `cancel` fires (nothing is stored for
/// the fold in progress), and [`VerdictError::Store`] when the store fails.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_store::{Cancel, Outcome, Store};
/// use the_verdict::{
///   Cosine, Embeddings, FloorInputs, FloorSpec, Gallery, GallerySpec, Normalised, ReadingColumns, Readings,
///   ScorecardRequest, ScoringContext, cached_scorecard, column_readings,
/// };
///
/// let root = the_view::testing::tempdir()?;
/// let store = Store::open(root.path())?;
///
/// let readings = Readings::new(ReadingColumns {
///   subjects: vec!["A".into(), "B".into()],
///   tasks: vec!["read".into()],
///   subject: vec![0, 0, 1, 1],
///   task: vec![0; 4],
///   stimulus: vec![1, 2, 1, 2],
///   length: vec![4, 6, 4, 6],
///   recording: None,
/// })?;
/// let vectors = Normalised::new(Embeddings::new(vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.1, 0.1, 1.0], 2)?);
/// let gallery = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &readings.rows_of(0), &readings.all_rows())?;
/// let (readings_key, _) = column_readings(&store, &readings)?;
///
/// let floors = [FloorSpec::Length { tol: 0 }];
/// let inputs = FloorInputs::default();
/// let context = ScoringContext::default();
/// let request = ScorecardRequest {
///   readings_key,
///   gallery: &gallery,
///   readings: &readings,
///   query_vectors: vectors.digest(),
///   universe_vectors: vectors.digest(),
///   floors: &floors,
///   inputs: &inputs,
///   context: &context,
/// };
/// let source = || Cosine::from_normalised(&gallery, &vectors, &vectors);
///
/// let first = cached_scorecard(&store, &request, source, &Cancel::new())?;
/// let again = cached_scorecard(&store, &request, source, &Cancel::new())?;
///
/// assert_eq!((first.outcome, again.outcome), (Outcome::Created, Outcome::Hit));
/// assert_eq!(first.card, again.card);
/// # Ok(())
/// # }
/// ```
pub fn cached_scorecard<S: ScoreSource>(
  store: &Store,
  request: &ScorecardRequest<'_>,
  source: impl FnOnce() -> Result<S, VerdictError> + Send,
  cancel: &Cancel,
) -> Result<CachedScorecard, VerdictError> {
  cached_scorecard_counted(store, request, source, cancel, &AtomicUsize::new(0))
}

/// [`cached_scorecard`], adding one to `passes` for each query whose candidates it lists.
pub(crate) fn cached_scorecard_counted<S: ScoreSource>(
  store: &Store,
  request: &ScorecardRequest<'_>,
  source: impl FnOnce() -> Result<S, VerdictError> + Send,
  cancel: &Cancel,
  passes: &AtomicUsize,
) -> Result<CachedScorecard, VerdictError> {
  let meter = Meter::default();
  let found = cached_scorecard_metered(store, request, source, cancel, &meter);

  passes.fetch_add(meter.passes(), Ordering::Relaxed);

  found
}

/// [`cached_scorecard`], counting what it ranks and publishes into `meter`.
pub(crate) fn cached_scorecard_metered<S: ScoreSource>(
  store: &Store,
  request: &ScorecardRequest<'_>,
  source: impl FnOnce() -> Result<S, VerdictError> + Send,
  cancel: &Cancel,
  meter: &Meter,
) -> Result<CachedScorecard, VerdictError> {
  let ScorecardRequest {
    readings_key,
    gallery,
    readings,
    floors,
    inputs,
    context,
    ..
  } = *request;

  let floor_inputs: Vec<(&FloorSpec, Option<String>)> = floors
    .iter()
    .map(|spec| (spec, inputs_digest(spec, gallery, inputs)))
    .collect();
  let recipe = Recipe::new(
    "verdict.scorecard",
    producer!("the-verdict/scorecard", SCORECARD_VERSION),
  )
  .input(readings_key)
  .params(&(
    gallery.key(),
    gallery_extras(gallery),
    request.query_vectors,
    request.universe_vectors,
    &floor_inputs,
    fit_digest(&context.fit),
    &context.dataset,
    &context.model,
    context.bootstrap,
    RANKED,
  ))?;

  // A made scorecard hands its value back, so it is not parsed again from the file just written.
  let mut made: Option<(Scorecard, usize, usize)> = None;
  let (artifact, outcome) = produce(store, &recipe, |dir| {
    let source = source()?;

    // The model is ranked in the floors' one pass, and the card is scored beside the last floor's publish.
    let card = |floors: &[(FloorSpec, Ranking)], model: Option<&Ranking>| {
      let model = model.ok_or_else(|| VerdictError::Shape("the model was not ranked".into()))?;

      scorecard(gallery, readings, model, floors, context, cancel)
    };
    let Batch {
      floors: cached,
      tail: card,
    } = batch(
      store,
      &floor_inputs,
      gallery,
      inputs,
      &context.fit,
      cancel,
      Some(&source),
      card,
      meter,
    )?;

    write_json(dir, FILE, &card)?;
    made = Some((card, cached.hits, cached.made));

    Ok(())
  })?;

  match made {
    Some((card, floors_found, floors_made)) => Ok(CachedScorecard {
      card,
      outcome,
      floors_found,
      floors_made,
      key: artifact.key(),
    }),
    None => Ok(CachedScorecard {
      card: read_json(&artifact, FILE)?,
      outcome,
      floors_found: 0,
      floors_made: 0,
      key: artifact.key(),
    }),
  }
}
