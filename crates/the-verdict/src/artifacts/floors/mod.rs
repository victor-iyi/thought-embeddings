//! The `verdict.floor` artifact: one floor's ranking of one gallery, made once; a gallery's floors read or ranked
//! together ([`batch`]).

mod batch;

#[cfg(test)]
mod tests;

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};

use the_store::{Cancel, Outcome, Recipe, Store, producer};

pub(crate) use batch::Meter;
pub(super) use batch::{Batch, batch, no_tail};

use super::{FLOOR_VERSION, produce, read_json, write_json};
use crate::{Fit, FloorInputs, FloorSpec, Gallery, Ranking, VerdictError, floor_ranking};

/// The file of a stored floor artifact.
const FILE: &str = "floor.json";

/// A floor's ranking and whether this run made it.
#[derive(Clone, Debug)]
pub struct CachedFloor {
  /// The floor's ranking of the gallery's queries.
  pub ranking: Ranking,
  /// [`Outcome::Hit`] when the store already held it.
  pub outcome: Outcome,
}

/// Several floors' rankings of one gallery, in the order asked, and how many the store already held.
#[derive(Clone, Debug)]
pub struct CachedFloors {
  /// Each floor with its ranking.
  pub rankings: Vec<(FloorSpec, Ranking)>,
  /// How each floor was obtained, in the same order.
  pub outcomes: Vec<Outcome>,
  /// Floors found in the store.
  pub hits: usize,
  /// Floors this run ranked and stored.
  pub made: usize,
}

/// Floors of galleries, found in the store or ranked once and kept.
///
/// A floor's artifact is keyed on the gallery (its key digests every row, subject, stimulus and length it ranks, and
/// the rows it dropped are keyed beside it) and the floor, with a digest of any other input the floor reads: piece
/// counts for a signature, a feature table and the fit rows for a features floor, nothing for a length. The same
/// floor on the same gallery is therefore ranked once, whatever signal, fold or archive asks for it.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_store::{Cancel, Outcome, Store};
/// use the_verdict::{Fit, FloorCache, FloorInputs, FloorSpec, Gallery, GallerySpec, ReadingColumns, Readings};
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
/// let gallery = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &readings.rows_of(0), &readings.all_rows())?;
///
/// let cache = FloorCache::new(&store);
/// let spec = FloorSpec::Length { tol: 0 };
///
/// let first = cache.ranking(&spec, &gallery, &FloorInputs::default(), &Fit::None, &Cancel::new())?;
/// let again = cache.ranking(&spec, &gallery, &FloorInputs::default(), &Fit::None, &Cancel::new())?;
///
/// assert_eq!((first.outcome, again.outcome), (Outcome::Created, Outcome::Hit));
/// assert_eq!(first.ranking, again.ranking);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct FloorCache<'a> {
  /// Where floors are kept.
  store: &'a Store,
}

impl<'a> FloorCache<'a> {
  /// A cache of floors in `store`.
  #[must_use]
  pub const fn new(store: &'a Store) -> Self {
    Self { store }
  }

  /// The ranking of `gallery` by floor `spec`: the stored one, else [`floor_ranking`], stored.
  ///
  /// # Errors
  ///
  /// The errors of [`floor_ranking`], [`VerdictError::Cancelled`] when `cancel` fires (nothing is stored) and
  /// [`VerdictError::Store`] when the store fails.
  pub fn ranking(
    &self,
    spec: &FloorSpec,
    gallery: &Gallery,
    inputs: &FloorInputs<'_>,
    fit: &Fit,
    cancel: &Cancel,
  ) -> Result<CachedFloor, VerdictError> {
    let recipe = recipe(spec, inputs_digest(spec, gallery, inputs).as_deref(), gallery, fit)?;

    let (artifact, outcome) = produce(self.store, &recipe, |dir| {
      write_json(dir, FILE, &floor_ranking(spec, gallery, inputs, fit, cancel)?)
    })?;

    Ok(CachedFloor {
      ranking: read_json(&artifact, FILE)?,
      outcome,
    })
  }
}

impl FloorCache<'_> {
  /// The rankings of `gallery` by every floor of `specs`, each from the store or made and stored.
  ///
  /// # Errors
  ///
  /// As [`FloorCache::ranking`], for the first floor that fails.
  pub fn rankings(
    &self,
    specs: &[FloorSpec],
    gallery: &Gallery,
    inputs: &FloorInputs<'_>,
    fit: &Fit,
    cancel: &Cancel,
  ) -> Result<CachedFloors, VerdictError> {
    self.rankings_counted(specs, gallery, inputs, fit, cancel, &AtomicUsize::new(0))
  }

  /// [`FloorCache::rankings`], adding one to `passes` for each query whose candidates it lists.
  pub(crate) fn rankings_counted(
    self,
    specs: &[FloorSpec],
    gallery: &Gallery,
    inputs: &FloorInputs<'_>,
    fit: &Fit,
    cancel: &Cancel,
    passes: &AtomicUsize,
  ) -> Result<CachedFloors, VerdictError> {
    let meter = Meter::default();
    let found = self.rankings_metered(specs, gallery, inputs, fit, cancel, &meter);

    passes.fetch_add(meter.passes(), Ordering::Relaxed);

    found
  }

  /// [`FloorCache::rankings`], counting what it ranks and publishes into `meter`.
  pub(crate) fn rankings_metered(
    self,
    specs: &[FloorSpec],
    gallery: &Gallery,
    inputs: &FloorInputs<'_>,
    fit: &Fit,
    cancel: &Cancel,
    meter: &Meter,
  ) -> Result<CachedFloors, VerdictError> {
    let keyed: Vec<(&FloorSpec, Option<String>)> = specs
      .iter()
      .map(|spec| (spec, inputs_digest(spec, gallery, inputs)))
      .collect();
    let Batch { floors, .. } = batch(self.store, &keyed, gallery, inputs, fit, cancel, None, no_tail, meter)?;

    Ok(floors)
  }
}

/// The recipe of floor `spec` on `gallery`: the gallery's key and what its key leaves out, the floor, the digest of
/// what the floor reads besides the gallery, and for a floor fitted on features the fit.
fn recipe(spec: &FloorSpec, digest: Option<&str>, gallery: &Gallery, fit: &Fit) -> Result<Recipe, VerdictError> {
  // The fit is read only by the floors fitted on features; hashing it for a length or a signature would rank them
  // again.
  let fitted = matches!(spec, FloorSpec::Features { .. } | FloorSpec::FeaturesToText { .. });
  let fit_key = fitted.then(|| fit_digest(fit));

  Ok(
    Recipe::new("verdict.floor", producer!("the-verdict/floor", FLOOR_VERSION)).params(&(
      gallery.key(),
      gallery_extras(gallery),
      spec,
      digest,
      fit_key,
    ))?,
  )
}

/// What a ranking records of its gallery that the gallery's key does not digest: the rows dropped before scoring.
pub(super) fn gallery_extras(gallery: &Gallery) -> (usize, usize, usize) {
  (
    gallery.unlabelled(),
    gallery.non_finite_queries(),
    gallery.non_finite_candidates(),
  )
}

/// A digest of what `spec` reads besides the gallery: the piece counts of the gallery's stimuli for a signature, the
/// feature table for a feature floor, the feature table with each reading's stimulus and every text vector for a
/// features-to-text floor, nothing for a length, a position (the gallery's key covers every place) or a word floor
/// (its word facts are digested into the gallery's key by [`Gallery::with_words`]).
pub(super) fn inputs_digest(spec: &FloorSpec, gallery: &Gallery, inputs: &FloorInputs<'_>) -> Option<String> {
  let mut hasher = blake3::Hasher::new();

  match spec {
    FloorSpec::Length { .. } | FloorSpec::Position | FloorSpec::Word { .. } => return None,
    FloorSpec::Signature { .. } => {
      let pieces = inputs.pieces?;
      let stimuli: BTreeSet<u64> = (0..gallery.query_count())
        .map(|query| gallery.query_stimulus(query))
        .chain((0..gallery.universe_len()).map(|candidate| gallery.universe_stimulus(candidate)))
        .collect();

      for stimulus in stimuli {
        hasher.update(&stimulus.to_le_bytes());

        for &count in pieces.counts(stimulus).unwrap_or(&[]) {
          hasher.update(&count.to_le_bytes());
        }

        // A stimulus ends with a marker no count equals, so [1, 2] [3] and [1] [2, 3] differ.
        hasher.update(&u32::MAX.to_le_bytes());
      }
    }
    FloorSpec::Features { name } => {
      let features = inputs.features.iter().find(|features| &features.name == name)?;

      features.values.hash_into(&mut hasher);
    }
    FloorSpec::FeaturesToText { name, .. } => {
      let features = inputs.features.iter().find(|features| &features.name == name)?;

      features.values.hash_into(&mut hasher);

      // Without targets the floor is refused; the marker keeps that key apart from any with targets.
      let Some(targets) = features.targets else {
        hasher.update(b"no targets");

        return Some(hasher.finalize().to_hex().to_string());
      };

      for &stimulus in &targets.readings.columns().stimulus {
        hasher.update(&stimulus.to_le_bytes());
      }

      hasher.update(&(targets.texts.ids.len() as u64).to_le_bytes());

      for &id in &targets.texts.ids {
        hasher.update(&id.to_le_bytes());
      }

      targets.texts.vectors.hash_into(&mut hasher);
    }
  }

  Some(hasher.finalize().to_hex().to_string())
}

/// A digest of the fit: its kind and the rows it saw.
pub(super) fn fit_digest(fit: &Fit) -> String {
  let mut hasher = blake3::Hasher::new();

  hasher.update(match fit {
    Fit::None => b"none",
    Fit::TrainSplit { .. } => b"train",
    Fit::TrainStimuli { .. } => b"train_stimuli",
    Fit::Enrollment { .. } => b"enrol",
  });

  for &row in fit.rows() {
    hasher.update(&(row as u64).to_le_bytes());
  }

  hasher.finalize().to_hex().to_string()
}
