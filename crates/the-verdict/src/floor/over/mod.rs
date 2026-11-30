//! [`floors_over`]: the floors of a view's folds through the store, a few folds side by side on the caller's pool and
//! reported in fold order.

#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;
use the_store::{Cancel, Key, Outcome, Store};
use the_view::{Frame, Masks, Splits, View};

use crate::{
  Fit, FloorCache, FloorInputs, FloorSpec, Gallery, GallerySpec, LosoSummary, Readings, Scorecard, ScoringContext,
  StoredReadings, VerdictError, floor_scorecards, frame_readings,
};

// Each fold in flight holds its folded frame, its readings, its gallery and its rankings at once, so the bound keeps
// the peak near a few folds' worth while still filling the cores a single held-out subject's queries leave idle.
/// The most folds [`floors_over`] runs side by side; the `floors_over_runs_its_folds_in_windows_of_the_bound` test
/// shows it.
const FOLDS_IN_FLIGHT: usize = 2;

/// What [`floors_over`] ranks: the folds of `base` over `masks` and `splits`, each fold's held-out readings ranked by
/// every floor of `floors` in a `gallery`, scored with `context`.
#[derive(Clone, Copy, Debug)]
pub struct FloorsOver<'a> {
  /// The view the frame was made from.
  pub view: &'a View,
  /// The frame before any fold.
  pub base: &'a Frame,
  /// The masks a fold is made with.
  pub masks: &'a Masks,
  /// The leave-one-subject-out splits whose rows are the folds.
  pub splits: &'a Splits,
  /// The gallery each fold's queries are ranked in.
  pub gallery: GallerySpec,
  /// The floors.
  pub floors: &'a [FloorSpec],
  /// The dataset name and bootstrap of every card.
  pub context: &'a ScoringContext,
  /// Whether folds run side by side, a few at a time on the caller's pool: `true` for a host, `false` for one fold at
  /// a time. The cards are the same bytes either way.
  pub lookahead: bool,
}

/// One fold's floors: each floor's card and how its ranking was obtained.
#[derive(Clone, Debug)]
pub struct FoldFloors {
  /// The fold's row in the splits.
  pub fold: usize,
  /// The held-out subject, whose readings are the queries.
  pub held_out: String,
  /// The key of the readings artifact the floors are keyed on.
  pub readings: Key,
  /// Each floor with its card, in the order asked.
  pub cards: Vec<(FloorSpec, Scorecard)>,
  /// How each floor's ranking was obtained, in the same order.
  pub outcomes: Vec<Outcome>,
  /// Floors found in the store.
  pub hits: usize,
  /// Floors ranked and stored by this run.
  pub made: usize,
}

/// Every fold's floors, and each floor's spread over the folds when more than one ran.
#[derive(Clone, Debug)]
pub struct FloorSweep {
  /// The folds, in the order asked.
  pub folds: Vec<FoldFloors>,
  /// Each floor's leave-one-subject-out summary over the folds; empty for a single fold.
  pub spreads: Vec<(FloorSpec, LosoSummary)>,
}

/// One fold made ready to rank: its readings and gallery, and nothing fitted or ranked.
struct Prepared {
  /// The fold's row.
  fold: usize,
  /// The held-out subject.
  held_out: String,
  /// The fold's readings, found or stored.
  stored: StoredReadings,
  /// The gallery of the held-out readings.
  gallery: Gallery,
}

/// The floors of each fold of `folds` (rows of `request.splits`), in that order, through the store: each floor's
/// ranking found or ranked and kept, then its card.
///
/// `on_fold` is called on the caller's thread with each fold, in fold order, so a host prints as it goes. With
/// `lookahead`, the folds run in windows of a few folds side by side on the caller's rayon pool (each folded, its
/// readings read, its gallery built and its floors ranked), and a window is reported in fold order once it is done.
/// Every fold computes alone, so the cards do not depend on the window or the thread count. Inside a store producer
/// ([`the_store::is_apart`]) folds are taken one at a time, since two artifacts must not be made side by side there.
///
/// # Errors
///
/// The first error in fold order: a fold out of range or that cannot be made ([`VerdictError::View`]), its readings
/// ([`VerdictError::Readings`], [`VerdictError::Store`]), a gallery that cannot be built ([`VerdictError::Gallery`]),
/// a floor's errors as [`FloorCache::rankings`] gives them, a card's as [`floor_scorecards`] does, a spread's as
/// [`LosoSummary::from_folds`] does, and [`VerdictError::Cancelled`] when `cancel` fires. A fold's error is returned
/// after `on_fold` has seen every fold before it.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_store::{Cancel, Store};
/// use the_verdict::{FloorInputs, FloorSpec, FloorsOver, GallerySpec, ScoringContext, floors_over};
/// use the_view::{Epoch, Protocol, Signal, Split, View, testing};
///
/// let root = testing::tempdir()?;
/// let store = Store::open(root.path())?;
/// testing::trial_cohort(&store, "trials")?;
///
/// let view = View::open(&store, "trials")?;
/// let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
/// let masks = view.masks(&epochs, EventKind::Trial)?;
/// let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Trial))?;
/// let base = view.frame(&epochs, &Signal::default())?;
/// let floors = FloorSpec::defaults(&FloorInputs::default());
/// let context = ScoringContext { dataset: "trials".into(), ..ScoringContext::default() };
/// let request = FloorsOver {
///   view: &view,
///   base: &base,
///   masks: &masks,
///   splits: &splits,
///   gallery: GallerySpec::CrossReader,
///   floors: &floors,
///   context: &context,
///   lookahead: true,
/// };
///
/// let mut seen = Vec::new();
/// let sweep = floors_over(&store, &request, &[0, 1], &Cancel::new(), &mut |fold| seen.push(fold.fold))?;
///
/// assert_eq!(seen, [0, 1]);
/// assert_eq!(sweep.spreads.len(), floors.len(), "two folds ran: one spread per floor");
/// # Ok(())
/// # }
/// ```
pub fn floors_over(
  store: &Store,
  request: &FloorsOver<'_>,
  folds: &[usize],
  cancel: &Cancel,
  on_fold: &mut dyn FnMut(&FoldFloors),
) -> Result<FloorSweep, VerdictError> {
  floors_over_in(store, request, folds, cancel, on_fold, &Window::default())
}

/// How [`floors_over_in`] runs its folds: how many side by side, and a count of the folds it has started.
struct Window {
  /// The most folds side by side when the request looks ahead.
  in_flight: usize,
  /// One more for each fold started.
  started: AtomicUsize,
}

impl Default for Window {
  /// [`FOLDS_IN_FLIGHT`] folds side by side, none started.
  fn default() -> Self {
    Self {
      in_flight: FOLDS_IN_FLIGHT,
      started: AtomicUsize::new(0),
    }
  }
}

/// [`floors_over`] with folds side by side in windows of `window.in_flight`, counting each fold it starts.
fn floors_over_in(
  store: &Store,
  request: &FloorsOver<'_>,
  folds: &[usize],
  cancel: &Cancel,
  on_fold: &mut dyn FnMut(&FoldFloors),
  window: &Window,
) -> Result<FloorSweep, VerdictError> {
  // On a pool `apart` lent, a fold made beside another would make two artifacts side by side: one at a time there.
  let in_flight = if request.lookahead && !the_store::is_apart() {
    window.in_flight.max(1)
  } else {
    1
  };
  let mut done: Vec<FoldFloors> = Vec::with_capacity(folds.len());

  for batch in folds.chunks(in_flight) {
    // Each fold computes alone, and `collect` keeps fold order: the bytes are those of one fold after another.
    let results: Vec<Result<FoldFloors, VerdictError>> = batch
      .par_iter()
      .map(|&fold| {
        window.started.fetch_add(1, Ordering::Relaxed);

        let ready = prepare(store, request, fold, cancel)?;

        finish(store, request, ready, cancel)
      })
      .collect();

    // The first error in fold order is returned once every fold before it is reported.
    for finished in results {
      let finished = finished?;

      on_fold(&finished);
      done.push(finished);
    }
  }

  let spreads = if done.len() > 1 {
    request
      .floors
      .iter()
      .enumerate()
      .map(|(at, floor)| {
        let cards: Vec<Scorecard> = done.iter().map(|fold| fold.cards[at].1.clone()).collect();

        Ok((floor.clone(), LosoSummary::from_folds(&cards)?))
      })
      .collect::<Result<_, VerdictError>>()?
  } else {
    Vec::new()
  };

  Ok(FloorSweep { folds: done, spreads })
}

/// Fold `fold` of `request` made ready to rank: folded, its readings found or stored, its queries selected and its
/// gallery built.
fn prepare(store: &Store, request: &FloorsOver<'_>, fold: usize, cancel: &Cancel) -> Result<Prepared, VerdictError> {
  cancel.check()?;

  let frame = request.base.clone().fold(request.masks, request.splits, fold)?;
  let stored = frame_readings(store, request.view, &frame, cancel)?;
  let readings = &stored.readings.readings;
  let selection = stored.readings.selection()?;

  let texts = request.gallery.is_text().then(|| stimuli(readings));
  let gallery = build(request.gallery, readings, &selection.queries, texts.as_deref())?;
  let held_out = request
    .splits
    .folds()
    .get(fold)
    .map(|held| held.held_out.clone())
    .ok_or_else(|| VerdictError::NotApplicable(format!("fold {fold} is not a row of the splits")))?;

  Ok(Prepared {
    fold,
    held_out,
    stored,
    gallery,
  })
}

/// Ranks every floor of the prepared fold `ready` (found or made and kept) and scores each.
fn finish(
  store: &Store,
  request: &FloorsOver<'_>,
  ready: Prepared,
  cancel: &Cancel,
) -> Result<FoldFloors, VerdictError> {
  cancel.check()?;

  let Prepared {
    fold,
    held_out,
    stored,
    gallery,
  } = ready;
  let readings = &stored.readings.readings;

  let cached =
    FloorCache::new(store).rankings(request.floors, &gallery, &FloorInputs::default(), &Fit::None, cancel)?;
  let cards = floor_scorecards(&gallery, readings, &cached.rankings, request.context, cancel)?;

  Ok(FoldFloors {
    fold,
    held_out,
    readings: stored.key,
    cards,
    outcomes: cached.outcomes,
    hits: cached.hits,
    made: cached.made,
  })
}

/// The distinct stimuli of `readings`, sorted: the texts of a text gallery that has no table of its own.
fn stimuli(readings: &Readings) -> Vec<u64> {
  let mut texts: Vec<u64> = (0..readings.len())
    .map(|row| readings.stimulus(row))
    .filter(|&stimulus| stimulus != 0)
    .collect();

  texts.sort_unstable();
  texts.dedup();

  texts
}

/// The gallery `spec` names: `queries` ranked among every reading (a reader gallery) or among `texts` (a text
/// gallery, whose lengths are the median word counts of each text's readings).
fn build(
  spec: GallerySpec,
  readings: &Readings,
  queries: &[usize],
  texts: Option<&[u64]>,
) -> Result<Gallery, VerdictError> {
  if spec.is_text() {
    let texts = texts.ok_or_else(|| VerdictError::Gallery("a text gallery needs texts".into()))?;
    let lengths = Gallery::text_lengths(readings, texts);

    Gallery::text(spec, readings, queries, texts, &lengths)
  } else {
    Gallery::cross_reader(spec, readings, queries, &readings.all_rows())
  }
}
