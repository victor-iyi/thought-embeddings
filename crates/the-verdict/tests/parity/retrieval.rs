//! Retrieval parity: reader galleries against `cross_subject_holdout_retrieval` and `stratified_retrieval`, text
//! galleries against `_rescore_cell`, every number of every block.

use std::collections::BTreeSet;
use std::error::Error;
use std::path::Path;

use serde_json::Value;
use the_store::Cancel;
use the_verdict::{
  Cosine, Embeddings, Gallery, GallerySpec, KS, Npz, NpzReadings, Ranking, binomial_tail_python, numpy_bootstrap_ci,
  rank, round_half_even,
};

use crate::check::{
  BOOTSTRAP_RELATIVE, Checker, TAIL_ABSOLUTE, TestResult, expected, fixtures, float, ids, indexes, mean, median,
  number, numbers, round4, whole,
};

/// One seeded case: its readings, embeddings and text tables.
pub struct Case {
  /// The readings and embeddings.
  pub extract: NpzReadings,
  /// The archive, for the text tables.
  pub npz: Npz,
}

impl Case {
  /// Reads `file` from the fixture directory.
  pub fn open(file: &str) -> Result<Self, Box<dyn Error>> {
    let path: &Path = &fixtures().join(file);
    let npz = Npz::open(path)?;

    Ok(Self {
      extract: NpzReadings::from_npz(&npz)?,
      npz,
    })
  }

  /// The reading rows of subject `name`.
  fn rows_of(&self, name: &str) -> Result<Vec<usize>, Box<dyn Error>> {
    let subject = self.extract.readings.subject_index(name).ok_or("a held-out subject")?;

    Ok(self.extract.readings.rows_of(subject))
  }
}

/// What a block describes beyond its ranking: the band tolerance (`None` when unbanded) and, for text galleries,
/// the number of texts.
#[derive(Clone, Copy)]
struct Cell {
  /// The length tolerance of the band.
  tol: Option<u32>,
  /// The number of gallery texts.
  n_gallery: Option<usize>,
}

/// Compares the pooled top-K rates and their binomial tails, recording the keys it read.
fn compare_tops(check: &mut Checker, what: &str, ranking: &Ranking, block: &Value, compared: &mut BTreeSet<&str>) {
  let n = ranking.scored();
  let chance_top1 = mean(ranking.chance_hits(1).unwrap_or_default());

  for (k, top_key, p_key) in [(1, "top1", "top1_p"), (5, "top5", "top5_p"), (10, "top10", "top10_p")] {
    let top = mean(ranking.hits(k).unwrap_or_default());
    let tail = |rate: f64, chance: f64| {
      binomial_tail_python(
        whole(round_half_even(rate * float(n))),
        whole(float(n)),
        chance * f64::from(k),
      )
    };
    let reference = &block[p_key];

    check.key(what, block, top_key, top);

    // On the reference's own rate and chance the tail is reproduced to the deterministic tolerance; on ours, which
    // agree to the last bits, only to the tail's absolute precision.
    let same_inputs = tail(number(&block[top_key]), number(&block["chance_top1"]));
    check.exact(
      &format!("{what} {p_key} on the reference's inputs"),
      same_inputs,
      reference,
    );
    check.near(
      &format!("{what} {p_key}"),
      tail(top, chance_top1),
      number(reference),
      TAIL_ABSOLUTE,
    );
    compared.extend([top_key, p_key]);
  }
}

/// Compares the bootstrap interval of the rank percentile, drawn as the reference draws it (2000 resamples, alpha
/// 0.05, seed 0): its mean and bounds exactly.
fn compare_interval(check: &mut Checker, what: &str, ranking: &Ranking, reference: &Value) {
  let (mean, low, high) = numpy_bootstrap_ci(&ranking.rank_percentile, 2000, 0.05, 0);

  check.exact(&format!("{what} ci mean"), mean, &reference[0]);
  check.close(
    &format!("{what} ci low"),
    low,
    number(&reference[1]),
    BOOTSTRAP_RELATIVE,
  );
  check.close(
    &format!("{what} ci high"),
    high,
    number(&reference[2]),
    BOOTSTRAP_RELATIVE,
  );
}

/// Compares a ranking with a reference retrieval block, key by key, and fails for any key it leaves out.
fn compare_block(check: &mut Checker, what: &str, ranking: &Ranking, block: &Value, cell: Cell) {
  let mut compared: BTreeSet<&str> = BTreeSet::new();
  let n = ranking.scored();
  let chance_top1 = mean(ranking.chance_hits(1).unwrap_or_default());

  compare_tops(check, what, ranking, block, &mut compared);

  check.key(what, block, "mrr", mean(&ranking.reciprocal));
  check.key(what, block, "chance_top1", chance_top1);
  check.key(what, block, "rank_percentile", mean(&ranking.rank_percentile));
  check.key(what, block, "n_queries", float(n));
  check.key(what, block, "excluded_no_positive", float(ranking.excluded_no_positive));
  compared.extend([
    "mrr",
    "chance_top1",
    "rank_percentile",
    "n_queries",
    "excluded_no_positive",
  ]);

  let galleries: Vec<f64> = ranking.candidates.iter().map(|&c| f64::from(c)).collect();
  let optional: [(&str, f64); 6] = [
    ("chance_rank_percentile", mean(&ranking.chance.rank_percentile)),
    ("mean_rank", mean(&ranking.rank)),
    ("median_rank", median(&ranking.rank)),
    ("mean_gallery", mean(&galleries)),
    ("median_gallery", median(&galleries)),
    (
      "lift_top1",
      round4(mean(ranking.hits(1).unwrap_or_default()) - chance_top1),
    ),
  ];

  for (key, actual) in optional {
    if block.get(key).is_some() {
      check.key(what, block, key, actual);
      compared.insert(key);
    }
  }

  if block.get("length_tol").is_some() {
    check.key(what, block, "length_tol", cell.tol.map_or(f64::NAN, f64::from));
    compared.insert("length_tol");
  }

  if let Some(texts) = cell.n_gallery {
    check.key(what, block, "n_gallery", float(texts));
    compared.insert("n_gallery");
  }

  if let Some(hits) = block.get("top1_hits") {
    let ours = ranking.hits(1).unwrap_or_default();
    let theirs = numbers(hits);

    check.close(
      &format!("{what} top1_hits length"),
      float(ours.len()),
      float(theirs.len()),
      0.0,
    );

    for (index, (actual, reference)) in ours.iter().zip(theirs).enumerate() {
      check.close(
        &format!("{what} top1_hits[{index}]"),
        *actual,
        reference,
        crate::check::RELATIVE,
      );
    }

    compared.insert("top1_hits");
  }

  compare_interval(check, what, ranking, &block["rank_percentile_ci"]);
  compared.insert("rank_percentile_ci");

  check.account(what, block, &compared);
}

/// Ranks the held-out subject's readings on a reader gallery by cosine.
fn rank_readers(case: &Case, holdout: &str, spec: GallerySpec) -> Result<Ranking, Box<dyn Error>> {
  let readings = &case.extract.readings;
  let gallery = Gallery::cross_reader(spec, readings, &case.rows_of(holdout)?, &readings.all_rows())?;
  let cosine = Cosine::new(&gallery, &case.extract.embeddings, &case.extract.embeddings)?;

  Ok(rank(&gallery, &cosine, &KS, &Cancel::new())?)
}

/// The holdouts of a reference block, refusing a missing or empty one.
fn holdouts<'a>(block: &'a Value, what: &str) -> Result<&'a serde_json::Map<String, Value>, Box<dyn Error>> {
  let map = block["by_holdout"]
    .as_object()
    .ok_or_else(|| format!("{what}: no holdouts"))?;

  if map.is_empty() {
    return Err(format!("{what}: no holdouts").into());
  }

  Ok(map)
}

#[test]
fn cross_reader_galleries_match_holdout_and_stratified_retrieval() -> TestResult {
  let expected = expected()?;
  let mut check = Checker::default();

  for (name, block) in expected["cases"].as_object().ok_or("cases")? {
    let case = Case::open(block["file"].as_str().ok_or("file")?)?;
    let unbanded = Cell {
      tol: None,
      n_gallery: None,
    };

    for (holdout, reference) in holdouts(&block["cross_subject_holdout_retrieval"], name)? {
      let ranking = rank_readers(&case, holdout, GallerySpec::CrossReader)?;

      compare_block(
        &mut check,
        &format!("{name} {holdout} holdout"),
        &ranking,
        reference,
        unbanded,
      );
    }

    for (holdout, cells) in holdouts(&block["stratified_retrieval"], name)? {
      for (cell, tol) in [("none", None), ("tol0", Some(0)), ("tol1", Some(1)), ("tol2", Some(2))] {
        let spec = tol.map_or(GallerySpec::CrossReader, |tol| GallerySpec::CrossReaderLengthBand {
          tol,
        });
        let ranking = rank_readers(&case, holdout, spec)?;
        let what = format!("{name} {holdout} stratified {cell}");

        compare_block(&mut check, &what, &ranking, &cells[cell], Cell { tol, n_gallery: None });
      }
    }
  }

  check.finish("cross-reader galleries")
}

#[test]
fn text_galleries_match_rescore_cell() -> TestResult {
  let expected = expected()?;
  let mut check = Checker::default();

  for (name, block) in expected["cases"].as_object().ok_or("cases")? {
    let case = Case::open(block["file"].as_str().ok_or("file")?)?;
    let vectors = case.npz.array("text_vectors")?;
    let all_texts = Embeddings::new(vectors.to_f64().ok_or("text vectors")?, vectors.shape[1])?;
    let readings = &case.extract.readings;

    for (variant, gallery_block) in block["rescore_cell"]["variants"].as_object().ok_or("variants")? {
      let rows = indexes(&gallery_block["gallery_text_rows"]);
      let text_ids = ids(&gallery_block["gallery_content_id"]);
      let lengths = numbers(&gallery_block["gallery_lengths"]);
      let texts = all_texts.gather(rows)?;

      for (holdout, held) in holdouts(gallery_block, name)? {
        let queries = indexes(&held["query_rows"]);

        for (cell, tol) in [
          ("text", None),
          ("band_tol0", Some(0)),
          ("band_tol1", Some(1)),
          ("band_tol2", Some(2)),
        ] {
          let spec = tol.map_or(GallerySpec::Text, |tol| GallerySpec::TextLengthBand { tol });
          let gallery = Gallery::text(spec, readings, &queries, &text_ids, &lengths)?;
          let what = format!("{name} {variant} {holdout} {cell}");
          let query_lengths = numbers(&held["query_gallery_lengths"]);

          check.close(
            &format!("{what} query count"),
            float(gallery.query_count()),
            float(query_lengths.len()),
            0.0,
          );

          for (query, reference) in query_lengths.into_iter().enumerate() {
            check.close(
              &format!("{what} query length {query}"),
              gallery.query_length(query).unwrap_or(f64::NAN),
              reference,
              crate::check::RELATIVE,
            );
          }

          let cosine = Cosine::new(&gallery, &case.extract.embeddings, &texts)?;
          let ranking = rank(&gallery, &cosine, &KS, &Cancel::new())?;
          let described = Cell {
            tol,
            n_gallery: Some(gallery.universe_len()),
          };

          compare_block(&mut check, &what, &ranking, &held["cells"][cell], described);
        }
      }
    }
  }

  check.finish("text galleries")
}
