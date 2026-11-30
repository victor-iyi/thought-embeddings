//! Tests of a gallery's floors read or ranked together: held floors are read, missing ones ranked in one pass and
//! published one at a time, with the same rankings, bytes and keys as floors ranked and stored one by one.

use std::collections::BTreeMap;
use std::ops::Range;
use std::path::Path;

use the_store::{Cancel, Outcome, Store};

use super::*;
use crate::artifacts::{cached_scorecard_metered, column_readings};
use crate::floor::fixture::{Cohort, on_threads, ranking_bits};
use crate::rank::{RANKED, rank};
use crate::{
  Cosine, Embeddings, GallerySpec, NamedFeatures, ScoreSource, ScorecardRequest, ScoringContext, SignatureKind,
  floor_ranking, scorecard,
};

/// What each test returns: its first error fails it.
type TestResult = Result<(), Box<dyn std::error::Error>>;

/// A scratch store and the directory that holds it.
fn scratch() -> Result<(tempfile::TempDir, Store), Box<dyn std::error::Error>> {
  let root = the_view::testing::tempdir()?;
  let store = Store::open(root.path())?;

  Ok((root, store))
}

/// Every stored floor of the store at `root`: its key (the object folder's name) and its file's bytes.
fn stored_floors(root: &Path) -> Result<BTreeMap<String, Vec<u8>>, std::io::Error> {
  let mut floors = BTreeMap::new();

  for shard in std::fs::read_dir(root.join("objects"))? {
    for object in std::fs::read_dir(shard?.path())? {
      let object = object?.path();
      let file = object.join(FILE);

      if file.is_file() {
        let key = object
          .file_name()
          .map_or_else(String::new, |name| name.to_string_lossy().into_owned());

        floors.insert(key, std::fs::read(file)?);
      }
    }
  }

  Ok(floors)
}

/// Length at 0, 1 and 2 and the three piece signatures: every floor of a reader gallery with piece counts.
fn six_floors() -> Vec<FloorSpec> {
  let mut floors: Vec<FloorSpec> = (0..3).map(|tol| FloorSpec::Length { tol }).collect();

  floors.extend(SignatureKind::ALL.map(|kind| FloorSpec::Signature { kind }));

  floors
}

/// A model source that cancels `cancel` as it fills its first block.
struct Cancelling<'a> {
  /// The scores.
  inner: Cosine,
  /// What it cancels.
  cancel: &'a Cancel,
}

impl ScoreSource for Cancelling<'_> {
  fn fill(&self, queries: Range<usize>, out: &mut [f64]) {
    self.cancel.cancel();
    self.inner.fill(queries, out);
  }

  fn shape(&self) -> (usize, usize) {
    self.inner.shape()
  }
}

#[test]
fn held_floors_are_read_and_only_missing_ones_are_ranked() -> TestResult {
  let (_root, store) = scratch()?;
  let cohort = Cohort::small();
  let gallery = cohort.gallery(GallerySpec::CrossReader);
  let inputs = cohort.inputs();
  let specs = [
    FloorSpec::Length { tol: 0 },
    FloorSpec::Length { tol: 1 },
    FloorSpec::Signature {
      kind: SignatureKind::Total,
    },
  ];
  let cache = FloorCache::new(&store);

  cache.ranking(&specs[0], &gallery, &inputs, &Fit::None, &Cancel::new())?;

  let meter = Meter::default();
  let found = cache.rankings_metered(&specs, &gallery, &inputs, &Fit::None, &Cancel::new(), &meter)?;

  assert_eq!(meter.ranked(), 2, "sources ranked");
  assert_eq!(meter.published(), 2);
  assert_eq!(found.outcomes, [Outcome::Hit, Outcome::Created, Outcome::Created]);
  assert_eq!((found.hits, found.made), (1, 2));

  Ok(())
}

#[test]
fn at_most_one_floor_publish_is_in_flight() -> TestResult {
  let cohort = Cohort::small();
  let gallery = cohort.gallery(GallerySpec::CrossReader);
  let inputs = cohort.inputs();
  let specs = six_floors();

  for inside in [false, true] {
    let (_root, store) = scratch()?;
    let meter = Meter::default();
    let run =
      || FloorCache::new(&store).rankings_metered(&specs, &gallery, &inputs, &Fit::None, &Cancel::new(), &meter);

    let found = if inside { the_store::apart(run)? } else { run() }?;

    assert_eq!(found.made, 6, "inside apart: {inside}");
    assert_eq!((meter.published(), meter.peak()), (6, 1), "inside apart: {inside}");
  }

  Ok(())
}

#[test]
fn floors_published_behind_compute_equal_floors_ranked_one_by_one() -> TestResult {
  let cohort = Cohort::of(4, 30);
  let gallery = cohort.gallery(GallerySpec::CrossReader);
  let features = Embeddings::new(
    (0..cohort.readings.len() * 3)
      .map(|at| {
        if at % 17 == 5 {
          f64::NAN
        } else {
          f64::from(u32::try_from(at % 7).unwrap_or(0)) * 0.5 - 1.0
        }
      })
      .collect(),
    3,
  )?;
  let inputs = FloorInputs {
    pieces: Some(&cohort.pieces),
    features: vec![NamedFeatures {
      name: "gaze".into(),
      values: &features,
      targets: None,
    }],
  };
  let mut specs = six_floors();

  specs.push(FloorSpec::Features { name: "gaze".into() });

  let train: Vec<usize> = [2, 3]
    .into_iter()
    .flat_map(|subject| cohort.readings.rows_of(subject))
    .collect();
  let fit = Fit::TrainSplit { rows: train };

  for threads in [1, 4] {
    let ((_batched, together), (_single, alone)) = (scratch()?, scratch()?);

    let found = on_threads(threads, || {
      FloorCache::new(&together).rankings(&specs, &gallery, &inputs, &fit, &Cancel::new())
    })?;

    for ((spec, ranking), want) in found.rankings.iter().zip(&specs) {
      let one = on_threads(threads, || {
        FloorCache::new(&alone).ranking(want, &gallery, &inputs, &fit, &Cancel::new())
      })?;
      let direct = floor_ranking(want, &gallery, &inputs, &fit, &Cancel::new())?;

      assert_eq!(spec, want);
      assert_eq!(
        ranking_bits(ranking),
        ranking_bits(&one.ranking),
        "{spec}, {threads} threads"
      );
      assert_eq!(
        ranking_bits(ranking),
        ranking_bits(&direct),
        "{spec}, {threads} threads"
      );
      assert_eq!(ranking, &direct);
    }

    let (batched, single) = (stored_floors(together.root())?, stored_floors(alone.root())?);

    assert_eq!(batched.len(), specs.len());
    assert_eq!(batched, single, "the same keys hold the same bytes, {threads} threads");
  }

  Ok(())
}

#[test]
fn a_scorecard_ranks_its_model_and_missing_floors_in_one_pass() -> TestResult {
  let cohort = Cohort::small();
  let gallery = cohort.gallery(GallerySpec::CrossReader);
  let inputs = cohort.inputs();
  let floors = six_floors();
  let context = ScoringContext::default();
  let cancel = Cancel::new();

  // The card from its parts, one ranking at a time.
  let cosine = Cosine::from_normalised(&gallery, &cohort.vectors, &cohort.vectors)?;
  let model = rank(&gallery, &cosine, &RANKED, &cancel)?;
  let ranked: Vec<(FloorSpec, Ranking)> = floors
    .iter()
    .map(|spec| {
      Ok((
        spec.clone(),
        floor_ranking(spec, &gallery, &inputs, &Fit::None, &cancel)?,
      ))
    })
    .collect::<Result<_, VerdictError>>()?;
  let want = scorecard(&gallery, &cohort.readings, &model, &ranked, &context, &cancel)?;

  for threads in [1, 4] {
    let (_root, store) = scratch()?;
    let (readings_key, _) = column_readings(&store, &cohort.readings)?;
    let request = ScorecardRequest {
      readings_key,
      gallery: &gallery,
      readings: &cohort.readings,
      query_vectors: cohort.vectors.digest(),
      universe_vectors: cohort.vectors.digest(),
      floors: &floors,
      inputs: &inputs,
      context: &context,
    };
    let meter = Meter::default();
    let source = || Cosine::from_normalised(&gallery, &cohort.vectors, &cohort.vectors);

    let made = on_threads(threads, || {
      cached_scorecard_metered(&store, &request, source, &cancel, &meter)
    })?;

    assert_eq!(
      meter.passes(),
      gallery.query_count(),
      "one candidate pass per query, {threads} threads"
    );
    assert_eq!(meter.ranked(), floors.len() + 1);
    assert_eq!(
      (made.outcome, made.floors_made, made.floors_found),
      (Outcome::Created, 6, 0)
    );
    assert_eq!(made.card, want);
    assert_eq!(
      format!("{:?}", made.card),
      format!("{want:?}"),
      "bit for bit, {threads} threads"
    );
  }

  Ok(())
}

#[test]
fn a_refused_floor_stores_the_floors_before_it() -> TestResult {
  let (root, store) = scratch()?;
  let cohort = Cohort::small();
  let gallery = cohort.gallery(GallerySpec::CrossReader);
  let specs = [
    FloorSpec::Length { tol: 0 },
    FloorSpec::Signature {
      kind: SignatureKind::Total,
    },
    FloorSpec::Length { tol: 1 },
  ];
  let cache = FloorCache::new(&store);
  let none = FloorInputs::default();

  let refused = cache.rankings(&specs, &gallery, &none, &Fit::None, &Cancel::new());

  assert!(matches!(refused, Err(VerdictError::Floor { .. })), "{refused:?}");
  assert_eq!(stored_floors(root.path())?.len(), 1);

  let before = cache.ranking(&specs[0], &gallery, &none, &Fit::None, &Cancel::new())?;
  let after = cache.ranking(&specs[2], &gallery, &none, &Fit::None, &Cancel::new())?;

  assert_eq!((before.outcome, after.outcome), (Outcome::Hit, Outcome::Created));

  Ok(())
}

#[test]
fn a_cancel_during_the_rank_many_pass_stores_none_of_its_floors() -> TestResult {
  let (root, store) = scratch()?;
  let cohort = Cohort::of(3, 200);
  let gallery = cohort.gallery(GallerySpec::CrossReader);
  let inputs = cohort.inputs();
  let floors = six_floors();
  let context = ScoringContext::default();
  let cancel = Cancel::new();
  let (readings_key, _) = column_readings(&store, &cohort.readings)?;
  let request = ScorecardRequest {
    readings_key,
    gallery: &gallery,
    readings: &cohort.readings,
    query_vectors: cohort.vectors.digest(),
    universe_vectors: cohort.vectors.digest(),
    floors: &floors,
    inputs: &inputs,
    context: &context,
  };
  let meter = Meter::default();
  let source = || {
    Ok(Cancelling {
      inner: Cosine::from_normalised(&gallery, &cohort.vectors, &cohort.vectors)?,
      cancel: &cancel,
    })
  };

  // On one thread the blocks run in order: the first is ranked, and the second sees the cancel.
  let stopped = on_threads(1, || {
    cached_scorecard_metered(&store, &request, source, &cancel, &meter)
  });

  assert!(matches!(stopped, Err(VerdictError::Cancelled)), "{stopped:?}");
  assert!(
    meter.passes() > 0 && meter.passes() < gallery.query_count(),
    "{} passes",
    meter.passes()
  );
  assert_eq!(meter.published(), 0);
  assert!(stored_floors(root.path())?.is_empty());

  Ok(())
}

#[test]
fn a_cancelled_fold_publishes_no_floor_it_had_not_ranked() -> TestResult {
  let cohort = Cohort::small();
  let gallery = cohort.gallery(GallerySpec::CrossReader);
  let inputs = cohort.inputs();
  let specs = &six_floors()[..3];

  // Cancelled before it starts: nothing is ranked, so nothing is published.
  let (early_root, early) = scratch()?;
  let cancel = Cancel::new();
  let meter = Meter::default();

  cancel.cancel();

  let stopped = FloorCache::new(&early).rankings_metered(specs, &gallery, &inputs, &Fit::None, &cancel, &meter);

  assert!(matches!(stopped, Err(VerdictError::Cancelled)), "{stopped:?}");
  assert_eq!((meter.passes(), meter.published()), (0, 0));
  assert!(stored_floors(early_root.path())?.is_empty());

  // Cancelled after the first publish: that floor stays, the others are not published, and a rerun finds it.
  let (root, store) = scratch()?;
  let cancel = Cancel::new();
  let watched = cancel.clone();
  let meter = Meter::calling(move |published| {
    if published == 1 {
      watched.cancel();
    }
  });

  let stopped = FloorCache::new(&store).rankings_metered(specs, &gallery, &inputs, &Fit::None, &cancel, &meter);

  assert!(matches!(stopped, Err(VerdictError::Cancelled)), "{stopped:?}");
  assert_eq!(meter.published(), 1);
  assert_eq!(stored_floors(root.path())?.len(), 1);

  let rerun = FloorCache::new(&store).rankings(specs, &gallery, &inputs, &Fit::None, &Cancel::new())?;

  assert_eq!(rerun.outcomes, [Outcome::Hit, Outcome::Created, Outcome::Created]);

  Ok(())
}
