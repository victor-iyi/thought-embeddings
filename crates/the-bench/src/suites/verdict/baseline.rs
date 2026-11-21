//! The rows that count what a fold's floors and rankings cost today: every floor made into an empty store, the model's
//! ranking beside six floors (one source at a time, and seven sources in one pass), and an archive of arrays opened and
//! read.

use the::store::Cancel;
use the::verdict::{
  Cosine, Fit, FloorCache, FloorInputs, FloorSpec, Gallery, GallerySpec, KS, Npz, NpzWriter, ScoreSource,
  floor_ranking, rank, rank_many,
};

use super::data::{Cohort, Shape};
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::lazily;
use crate::suites::signal::signal;

/// Floors `rank/model+6-floors` ranks beside the model.
const FLOORS: usize = 6;

/// Bytes of the archive `npz/open/64MiB` opens.
const NPZ_BYTES: usize = 64 << 20;

/// The same in a quick run.
const QUICK_NPZ_BYTES: usize = 64 << 10;

/// Arrays the archive holds.
const NPZ_ARRAYS: usize = 8;

/// The columns of each of those arrays.
const NPZ_WIDTH: usize = 384;

/// A length floor's scores, built here from the gallery's public lengths: 1 when both are known and within `tol`.
struct LengthScores {
  /// Each query's length, NaN when unknown.
  queries: Vec<f64>,
  /// Each universe entry's length, NaN when unknown.
  universe: Vec<f64>,
  /// The tolerance.
  tol: f64,
}

impl LengthScores {
  /// The scores of `gallery` at `tol`.
  fn new(gallery: &Gallery, tol: u32) -> Self {
    Self {
      queries: (0..gallery.query_count())
        .map(|q| gallery.query_length(q).unwrap_or(f64::NAN))
        .collect(),
      universe: (0..gallery.universe_len())
        .map(|c| gallery.universe_length(c).unwrap_or(f64::NAN))
        .collect(),
      tol: f64::from(tol),
    }
  }
}

impl ScoreSource for LengthScores {
  fn fill(&self, queries: std::ops::Range<usize>, out: &mut [f64]) {
    for (query, row) in queries.zip(out.chunks_exact_mut(self.universe.len())) {
      let own = self.queries[query];

      for (score, &length) in row.iter_mut().zip(&self.universe) {
        // NaN compares false: an unknown length matches nothing.
        *score = f64::from(u8::from((own - length).abs() <= self.tol));
      }
    }
  }

  fn shape(&self) -> (usize, usize) {
    (self.queries.len(), self.universe.len())
  }
}

/// The fold's cross-reader gallery in a one-word band: no length floor of the defaults but the exact one applies.
fn banded(cohort: &Cohort) -> Result<Gallery, BenchError> {
  Ok(Gallery::cross_reader(
    GallerySpec::CrossReaderLengthBand { tol: 1 },
    &cohort.readings,
    &cohort.fold_queries(),
    &cohort.readings.all_rows(),
  )?)
}

/// The fold's cross-reader gallery with no band, on which every default floor applies.
fn open(cohort: &Cohort) -> Result<Gallery, BenchError> {
  Ok(Gallery::cross_reader(
    GallerySpec::CrossReader,
    &cohort.readings,
    &cohort.fold_queries(),
    &cohort.readings.all_rows(),
  )?)
}

/// The benchmarks `floors/fold/cold`, `rank/model+6-floors`, `rank/model+6-floors/one-pass` and `npz/open/64MiB`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a floor or a ranking cannot be made, or an archive cannot be written or read.
pub(super) fn benchmarks(suite: &mut Suite, shape: Shape, cohort: &mut Option<Cohort>) -> Result<(), BenchError> {
  let cancel = Cancel::new();
  let npz_bytes = suite.sized(NPZ_BYTES, QUICK_NPZ_BYTES);

  suite.bench("floors/fold/cold", |b| {
    let cohort = lazily(cohort, || Cohort::make(shape))?;
    let gallery = banded(cohort)?;
    let inputs = FloorInputs {
      pieces: Some(&cohort.pieces),
      features: Vec::new(),
    };

    let floors = FloorSpec::defaults_for(GallerySpec::CrossReaderLengthBand { tol: 1 }, &inputs);
    let scratch = b.scratch();

    b.throughput_items(floors.len() as u64);

    b.try_iter_with_setup(
      || scratch.store(),
      |store| {
        let made = FloorCache::new(&store).rankings(&floors, &gallery, &inputs, &Fit::None, &cancel)?;

        check(
          made.made == floors.len() && made.hits == 0,
          "every floor is made, none found",
        )?;

        Ok((made, store))
      },
    )
  })?;

  suite.bench("rank/model+6-floors", |b| {
    let cohort = lazily(cohort, || Cohort::make(shape))?;
    let gallery = open(cohort)?;
    let inputs = FloorInputs {
      pieces: Some(&cohort.pieces),
      features: Vec::new(),
    };

    let floors: Vec<FloorSpec> = FloorSpec::defaults(&inputs).into_iter().take(FLOORS).collect();

    check(
      floors.len() == FLOORS,
      "the defaults hold six floors for a gallery with no band",
    )?;

    b.throughput_items(gallery.query_count() as u64);

    b.try_iter(|| {
      let cosine = Cosine::new(&gallery, &cohort.embeddings, &cohort.embeddings)?;
      let model = rank(&gallery, &cosine, &KS, &cancel)?;

      check(model.scored() > 0, "the model ranks the queries")?;

      let rankings = floors
        .iter()
        .map(|floor| floor_ranking(floor, &gallery, &inputs, &Fit::None, &cancel))
        .collect::<Result<Vec<_>, _>>()?;

      check(
        rankings.iter().all(|ranking| ranking.scored() > 0),
        "every floor ranks the queries",
      )?;

      Ok((model, rankings))
    })
  })?;

  one_pass(suite, shape, cohort, &cancel)?;

  suite.bench("npz/open/64MiB", |b| {
    let dir = b.scratch_dir()?;
    let path = dir.path().join("arrays.npz");
    let rows = npz_bytes / (NPZ_ARRAYS * NPZ_WIDTH * size_of::<f32>());
    let rows = rows.max(1);

    let mut writer = NpzWriter::new();

    for index in 0..NPZ_ARRAYS {
      writer
        .array(
          &format!("array-{index}"),
          &[rows as u64, NPZ_WIDTH as u64],
          &signal(rows * NPZ_WIDTH, index as u64),
        )
        .map_err(BenchError::other)?;
    }

    writer.write(&path)?;

    b.throughput_bytes((NPZ_ARRAYS * rows * NPZ_WIDTH * size_of::<f32>()) as u64);

    b.try_iter(|| {
      let npz = Npz::open(&path)?;
      let mut values = 0;

      for name in npz.names() {
        values += npz.array(name)?.shape.iter().product::<usize>();
      }

      check(values == NPZ_ARRAYS * rows * NPZ_WIDTH, "every array is read in full")?;

      Ok(npz)
    })
  })
}

// Its own row, not a new body of `rank/model+6-floors`: the six sources are length scores at six tolerances (a
// signature floor's source is the verdict crate's own) and the model's scores are made before the clock.
/// The benchmark `rank/model+6-floors/one-pass`: the model and six length sources of the fold ranked in one pass.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a ranking cannot be made, or [`BenchError::Check`] if the one pass differs from seven
/// `rank` calls.
fn one_pass(suite: &mut Suite, shape: Shape, cohort: &mut Option<Cohort>, cancel: &Cancel) -> Result<(), BenchError> {
  suite.bench("rank/model+6-floors/one-pass", |b| {
    let cohort = lazily(cohort, || Cohort::make(shape))?;
    let gallery = open(cohort)?;

    let cosine = Cosine::new(&gallery, &cohort.embeddings, &cohort.embeddings)?;
    let lengths: Vec<LengthScores> = (0_u8..)
      .take(FLOORS)
      .map(|tol| LengthScores::new(&gallery, u32::from(tol)))
      .collect();
    let sources: Vec<&dyn ScoreSource> = std::iter::once(&cosine as &dyn ScoreSource)
      .chain(lengths.iter().map(|source| source as &dyn ScoreSource))
      .collect();

    // Once, before timing: the one pass gives the seven rankings seven `rank` calls give, bit for bit.
    let together = rank_many(&gallery, &sources, &KS, cancel)?;
    let apart = sources
      .iter()
      .map(|&source| rank(&gallery, source, &KS, cancel))
      .collect::<Result<Vec<_>, _>>()?;

    check(
      format!("{together:?}") == format!("{apart:?}") && together.len() == FLOORS + 1,
      "rank_many equals seven rank calls",
    )?;

    b.throughput_items(gallery.query_count() as u64);

    b.try_iter(|| {
      let rankings = rank_many(&gallery, &sources, &KS, cancel)?;

      check(
        rankings.iter().all(|ranking| ranking.scored() > 0),
        "every source ranks the queries",
      )?;

      Ok(rankings)
    })
  })
}
