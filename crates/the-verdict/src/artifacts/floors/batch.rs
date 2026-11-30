//! A gallery's floors read or ranked together: the held ones read, the missing ones ranked in one pass (beside a
//! model's ranking when a scorecard asks), then published one at a time, each behind the next floor's serialisation.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use the_store::{Cancel, Outcome, Recipe, Store};

use super::{CachedFloors, FILE, recipe};
use crate::artifacts::{produce, read_json, to_json, write_bytes};
use crate::floor::source;
use crate::rank::{RANKED, SCORE_BUDGET_BYTES, rank_many_counted};
use crate::{Fit, FloorInputs, FloorSpec, Gallery, Ranking, ScoreSource, VerdictError};

/// What a batch did, counted: candidate passes, sources ranked, floors published and the most publishes in flight.
#[derive(Default)]
pub(crate) struct Meter {
  /// Queries whose candidates were listed.
  passes: AtomicUsize,
  /// Sources handed to the ranking pass.
  ranked: AtomicUsize,
  /// Floors published.
  published: AtomicUsize,
  /// Publishes running now.
  in_flight: AtomicUsize,
  /// The most publishes that ran at once.
  peak: AtomicUsize,
  /// Called after each publish with the count so far: a test's hook into the middle of a batch.
  #[cfg(test)]
  after_publish: Option<Box<dyn Fn(usize) + Sync>>,
}

impl Meter {
  /// A meter that calls `hook` after each publish with the count so far.
  #[cfg(test)]
  pub(crate) fn calling(hook: impl Fn(usize) + Sync + 'static) -> Self {
    Self {
      after_publish: Some(Box::new(hook)),
      ..Self::default()
    }
  }

  /// Queries whose candidates were listed.
  pub(crate) fn passes(&self) -> usize {
    self.passes.load(Ordering::Relaxed)
  }

  /// Sources handed to the ranking pass.
  #[cfg(test)]
  pub(crate) fn ranked(&self) -> usize {
    self.ranked.load(Ordering::Relaxed)
  }

  /// Floors published.
  #[cfg(test)]
  pub(crate) fn published(&self) -> usize {
    self.published.load(Ordering::Relaxed)
  }

  /// The most publishes that ran at once.
  #[cfg(test)]
  pub(crate) fn peak(&self) -> usize {
    self.peak.load(Ordering::Relaxed)
  }

  /// Runs `publish`, counted in flight while it runs.
  fn publishing<T>(&self, publish: impl FnOnce() -> T) -> T {
    let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;

    self.peak.fetch_max(now, Ordering::SeqCst);

    let done = publish();

    self.in_flight.fetch_sub(1, Ordering::SeqCst);
    self.published.fetch_add(1, Ordering::SeqCst);

    #[cfg(test)]
    if let Some(hook) = &self.after_publish {
      hook(self.published.load(Ordering::SeqCst));
    }

    done
  }
}

/// What a batch found: the floors in the order asked, and the tail's value when every floor was found or made.
pub(in crate::artifacts) struct Batch<T> {
  /// The floors.
  pub(in crate::artifacts) floors: CachedFloors,
  /// The tail's value.
  pub(in crate::artifacts) tail: T,
}

/// One floor of the batch: its recipe, and its ranking once read or ranked.
struct Planned<'s> {
  /// The floor.
  spec: &'s FloorSpec,
  /// Its recipe.
  recipe: Recipe,
  /// Its ranking and how it was obtained; `None` while it is missing.
  found: Option<(Ranking, Outcome)>,
}

// The floors of `specs` (each with its inputs' digest), in spec order:
//
// 1. Each recipe is built as `FloorCache::ranking` builds it and probed with `Store::get`; a held floor is read.
// 2. The missing floors' sources are built in spec order. A refusal ends the batch after the ones before it are
//    ranked and published, so a failing floor stores what it stored one floor at a time.
// 3. Every missing source, and `model` when given, is ranked in one pass: each query's candidates listed once.
// 4. The missing floors are published in spec order, one at a time: each publish runs beside the next floor's
//    serialisation, and the last beside `tail`, all on the current pool. The side beside a publish never calls the
//    store, so inside a producer (on a pool `apart` lent) no two key locks are ever held by this batch at once.
//
// A floor published now hands back its ranking from memory (it is what was written: rankings survive the JSON round
// trip bit for bit); one a racing process published first is read back.
/// The floors of `specs` read or ranked, published one at a time, with `tail` run on every floor's ranking and the
/// model's (when `model` is given) beside the last publish.
///
/// # Errors
///
/// A floor's refusal or the store's error in spec order, the ranking pass's errors (a misshapen `model` is refused
/// after the floors are stored, as a model ranked after them was), [`VerdictError::Cancelled`] when `cancel` fires
/// before the pass or a publish, then the tail's error.
#[expect(
  clippy::too_many_arguments,
  reason = "the floors' arguments, the model, the tail and the meter"
)]
pub(in crate::artifacts) fn batch<T: Send>(
  store: &Store,
  specs: &[(&FloorSpec, Option<String>)],
  gallery: &Gallery,
  inputs: &FloorInputs<'_>,
  fit: &Fit,
  cancel: &Cancel,
  model: Option<&dyn ScoreSource>,
  tail: impl FnOnce(&[(FloorSpec, Ranking)], Option<&Ranking>) -> Result<T, VerdictError> + Send,
  meter: &Meter,
) -> Result<Batch<T>, VerdictError> {
  // A model of another shape is refused where a model ranked after its floors was: once the floors are stored.
  if let Some(Err(refused)) = model.map(|model| model.check(gallery)) {
    batch(store, specs, gallery, inputs, fit, cancel, None, no_tail, meter)?;

    return Err(refused);
  }

  // Each probe is a few local stats: too small to pay for a dispatch, so they run on the caller, in spec order.
  let mut planned = Vec::with_capacity(specs.len());

  for (spec, digest) in specs {
    let recipe = recipe(spec, digest.as_deref(), gallery, fit)?;
    let found = probe(store, &recipe)?;

    planned.push(Planned { spec, recipe, found });
  }

  let missing: Vec<usize> = (0..planned.len()).filter(|&at| planned[at].found.is_none()).collect();

  // Sources are built in spec order; a refusal ranks and publishes the floors before it, then ends the batch.
  let mut sources: Vec<Box<dyn ScoreSource>> = Vec::with_capacity(missing.len());
  let mut refusal = None;

  for &at in &missing {
    match source(planned[at].spec, gallery, inputs, fit) {
      Ok(built) => sources.push(built),
      Err(error) => {
        refusal = Some(error);

        break;
      }
    }
  }

  let ranked = &missing[..sources.len()];
  let model = model.filter(|_| refusal.is_none());

  let mut all: Vec<&dyn ScoreSource> = sources.iter().map(|source| &**source).collect();
  all.extend(model);

  meter.ranked.fetch_add(all.len(), Ordering::Relaxed);

  let mut rankings = if all.is_empty() {
    Vec::new()
  } else {
    rank_many_counted(gallery, &all, &RANKED, cancel, SCORE_BUDGET_BYTES, &meter.passes)?
  };

  // Every source is dropped here: only the rankings are held from now on.
  drop(all);
  drop(sources);

  let model_ranking = if model.is_some() { rankings.pop() } else { None };

  for (&at, ranking) in ranked.iter().zip(rankings) {
    planned[at].found = Some((ranking, Outcome::Created));
  }

  // Every floor with a ranking, in spec order (all of them unless one was refused), and which of them to publish.
  let mut floors: Vec<(FloorSpec, Ranking)> = Vec::with_capacity(planned.len());
  let mut outcomes: Vec<Outcome> = Vec::with_capacity(planned.len());
  let mut fresh: Vec<(usize, &Recipe)> = Vec::with_capacity(ranked.len());

  for (at, floor) in planned.iter_mut().enumerate() {
    let Some((ranking, outcome)) = floor.found.take() else {
      continue;
    };

    if ranked.contains(&at) {
      fresh.push((floors.len(), &floor.recipe));
    }

    floors.push((floor.spec.clone(), ranking));
    outcomes.push(outcome);
  }

  let run_tail = refusal.is_none();
  let (published, tail) = publish(
    store,
    &floors,
    &fresh,
    cancel,
    model_ranking.as_ref(),
    run_tail,
    tail,
    meter,
  )?;

  if let Some(refusal) = refusal {
    return Err(refusal);
  }

  for ((at, _), (outcome, stored)) in fresh.iter().zip(published) {
    outcomes[*at] = outcome;

    if let Some(stored) = stored {
      floors[*at].1 = stored;
    }
  }

  let hits = outcomes.iter().filter(|&&outcome| outcome == Outcome::Hit).count();
  let made = outcomes.len() - hits;
  let tail = tail.ok_or_else(|| VerdictError::Shape("a batch ended without its tail".into()))?;

  Ok(Batch {
    floors: CachedFloors {
      rankings: floors,
      outcomes,
      hits,
      made,
    },
    tail,
  })
}

/// The tail of a batch that only wants its floors.
#[expect(clippy::unnecessary_wraps, reason = "a tail's signature")]
pub(in crate::artifacts) fn no_tail(_: &[(FloorSpec, Ranking)], _: Option<&Ranking>) -> Result<(), VerdictError> {
  Ok(())
}

/// The floor `recipe` names, read when the store holds it.
fn probe(store: &Store, recipe: &Recipe) -> Result<Option<(Ranking, Outcome)>, VerdictError> {
  let key = recipe.key();

  // A local copy is a hit; one found only on the remote tier is fetched, as `get_or_create` would report it.
  let local = store.contains(&key);

  let Some(artifact) = store.get(&key)? else {
    return Ok(None);
  };

  let outcome = if local { Outcome::Hit } else { Outcome::Fetched };

  Ok(Some((read_json(&artifact, FILE)?, outcome)))
}

/// What one publish leaves: its outcome, and the stored ranking when another process published it first.
type Published = (Outcome, Option<Ranking>);

/// Publishes the `fresh` floors of `floors` (each its place there and its recipe) in order, one at a time, each beside
/// the next one's serialisation and the last beside `tail`, which runs (only when `run_tail`) on `floors` and `model`.
#[expect(clippy::too_many_arguments, reason = "the batch's state, the tail and the meter")]
fn publish<T: Send>(
  store: &Store,
  floors: &[(FloorSpec, Ranking)],
  fresh: &[(usize, &Recipe)],
  cancel: &Cancel,
  model: Option<&Ranking>,
  run_tail: bool,
  tail: impl FnOnce(&[(FloorSpec, Ranking)], Option<&Ranking>) -> Result<T, VerdictError> + Send,
  meter: &Meter,
) -> Result<(Vec<Published>, Option<T>), VerdictError> {
  let mut tail = run_tail.then_some(tail);
  let serialise = |place: usize| to_json(Path::new(""), FILE, &floors[place].1);

  let Some(&(first, _)) = fresh.first() else {
    return Ok((Vec::new(), tail.map(|tail| tail(floors, model)).transpose()?));
  };

  let mut published = Vec::with_capacity(fresh.len());
  let mut next = serialise(first)?;
  let mut value = None;

  for (step, &(_, recipe)) in fresh.iter().enumerate() {
    cancel.check()?;

    let bytes = std::mem::take(&mut next);
    let following = fresh.get(step + 1).map(|&(place, _)| place);
    let last = if following.is_none() { tail.take() } else { None };

    let (done, beside) = rayon::join(
      || meter.publishing(|| publish_one(store, recipe, &bytes)),
      || match (following, last) {
        (Some(place), _) => serialise(place).map(Beside::Bytes),
        (None, Some(tail)) => tail(floors, model).map(|value| Beside::Tail(Some(value))),
        (None, None) => Ok(Beside::Tail(None)),
      },
    );

    let (outcome, artifact) = done?;
    let stored = match outcome {
      Outcome::Created => None,
      _ => Some(read_json(&artifact, FILE)?),
    };

    published.push((outcome, stored));

    // A publish's error comes before the work beside it.
    match beside? {
      Beside::Bytes(bytes) => next = bytes,
      Beside::Tail(found) => value = found,
    }
  }

  Ok((published, value))
}

/// What ran beside a publish: the next floor's bytes, or the tail's value after the last.
enum Beside<T> {
  /// The next floor serialised.
  Bytes(Vec<u8>),
  /// The tail's value, when it ran.
  Tail(Option<T>),
}

/// Publishes one floor's serialised ranking under `recipe`.
fn publish_one(store: &Store, recipe: &Recipe, bytes: &[u8]) -> Result<(Outcome, the_store::Artifact), VerdictError> {
  let (artifact, outcome) = produce(store, recipe, |dir| write_bytes(dir, FILE, bytes))?;

  Ok((outcome, artifact))
}
