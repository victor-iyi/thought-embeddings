//! `the verdict parity`: the numbers an archive scores, against a reference file written by zte's own functions.

use std::path::PathBuf;
use std::process::ExitCode;

use color_eyre::eyre::{Result, WrapErr as _, bail, ensure, eyre};
use serde::Serialize;
use serde_json::Value;
use the::store::Cancel;
use the::verdict::{Cosine, Gallery, GallerySpec, KS, Normalised, Npz, NpzReadings, Precomputed, Ranking, rank};

use crate::output::emit;

/// The relative tolerance of every deterministic number.
const RELATIVE: f64 = 1e-9;

/// The difference below which two numbers near 0 are equal.
const ABSOLUTE: f64 = 1e-15;

/// The most differences the text form lists; the JSON form lists them all.
const SHOWN: usize = 20;

/// The reference keys a block is compared on, each a pooled number of a retrieval.
const KEYS: [&str; 8] = [
  "top1",
  "top5",
  "top10",
  "mrr",
  "rank_percentile",
  "chance_top1",
  "n_queries",
  "excluded_no_positive",
];

#[cfg(test)]
mod tests;

/// The options of `the verdict parity`.
#[derive(Debug, clap::Args)]
pub struct Args {
  /// The archive of embeddings, in zte's extract format (`.npz`).
  #[arg(long, value_name = "NPZ")]
  npz: PathBuf,
  /// The reference file (`expected.json`), written by zte's own functions for archives like this one.
  #[arg(long, value_name = "JSON")]
  expected: PathBuf,
  /// The case of the reference file [default: the one whose `file` is the archive's file name].
  #[arg(long, value_name = "NAME")]
  case: Option<String>,
  /// The exact float32 scores zte's `stratified_retrieval` ranked (`reference.py --dump-scores`); the stratified
  /// blocks are scored from them instead of from the archive's embeddings.
  #[arg(long, value_name = "NPZ")]
  scores: Option<PathBuf>,
  /// Report the stratified differences as the effect of zte's float32 scoring, not as instrument failures.
  ///
  /// Only without `--scores`: with the exact scores a difference is always a failure.
  #[arg(long)]
  float32_tolerant: bool,
}

/// One number that differs.
#[derive(Debug, Serialize)]
struct Mismatch {
  /// Where in the reference it sits.
  what: String,
  /// What this reader computed.
  ours: f64,
  /// What the reference holds.
  reference: f64,
}

/// What `--json` prints.
#[derive(Debug, Serialize)]
struct Report {
  /// The case compared.
  case: String,
  /// The numbers compared.
  compared: usize,
  /// Those that differ.
  mismatches: Vec<Mismatch>,
  /// The stratified numbers that differ because the reference scored in float32, when `--float32-tolerant` is given.
  float32_reference: Option<Float32Effect>,
}

/// The stratified differences attributed to zte's float32 similarities.
#[derive(Debug, Serialize)]
struct Float32Effect {
  /// How many numbers differ.
  differ: usize,
  /// The largest relative difference among them.
  max_relative: f64,
  /// The median relative difference among them.
  median_relative: f64,
  /// Each of them.
  mismatches: Vec<Mismatch>,
}

/// Collects the numbers compared and the ones that differ.
#[derive(Debug, Default)]
struct Tally {
  /// The numbers compared.
  compared: usize,
  /// Those that differ.
  mismatches: Vec<Mismatch>,
  /// Whether stratified differences are set apart as the float32 effect instead of counted as failures.
  tolerant: bool,
  /// Whether the numbers being compared are stratified ones.
  stratified: bool,
  /// The stratified differences set apart.
  float32: Vec<Mismatch>,
}

/// The relative difference of two numbers, 0 when both are 0.
fn relative(mismatch: &Mismatch) -> f64 {
  let scale = mismatch.ours.abs().max(mismatch.reference.abs());

  if scale == 0.0 {
    0.0
  } else {
    (mismatch.ours - mismatch.reference).abs() / scale
  }
}

impl Tally {
  /// Records a difference, setting it apart when stratified numbers are tolerated.
  fn differ(&mut self, mismatch: Mismatch) {
    if self.tolerant && self.stratified {
      self.float32.push(mismatch);
    } else {
      self.mismatches.push(mismatch);
    }
  }

  /// Compares `ours` with `reference`, equal when within [`RELATIVE`]; a NaN on either side is a difference.
  fn compare(&mut self, what: String, ours: f64, reference: f64) {
    self.compared += 1;

    let same = (ours - reference).abs() <= RELATIVE * ours.abs().max(reference.abs()).max(ABSOLUTE / RELATIVE);

    if !same {
      self.differ(Mismatch { what, ours, reference });
    }
  }

  /// Compares every [`KEYS`] number of `ranking` with the reference `block`; a key the block lacks is a difference.
  fn block(&mut self, what: &str, ranking: &Ranking, block: &Value) {
    let mean = |values: Option<&[f64]>| {
      let values = values.unwrap_or_default();

      values.iter().sum::<f64>() / f64::from(u32::try_from(values.len()).unwrap_or(u32::MAX))
    };

    let ours = [
      mean(ranking.hits(1)),
      mean(ranking.hits(5)),
      mean(ranking.hits(10)),
      mean(Some(&ranking.reciprocal)),
      mean(Some(&ranking.rank_percentile)),
      mean(ranking.chance_hits(1)),
      f64::from(u32::try_from(ranking.scored()).unwrap_or(u32::MAX)),
      f64::from(u32::try_from(ranking.excluded_no_positive).unwrap_or(u32::MAX)),
    ];

    for (key, ours) in KEYS.into_iter().zip(ours) {
      match block.get(key).map(Value::as_f64) {
        Some(Some(reference)) => self.compare(format!("{what} {key}"), ours, reference),
        // A reference that is not a number cannot agree with anything, not even a NaN.
        Some(None) => self.differ(Mismatch {
          what: format!("{what} {key} (the reference's value is not a number)"),
          ours,
          reference: f64::NAN,
        }),
        None => self.differ(Mismatch {
          what: format!("{what} {key} (the reference has none)"),
          ours,
          reference: f64::NAN,
        }),
      }
    }
  }
}

/// The reference's blocks keyed by a name, as a non-empty JSON object: a reference with no blocks compares nothing.
fn object<'a>(value: &'a Value, what: &str) -> Result<&'a serde_json::Map<String, Value>> {
  let map = value
    .as_object()
    .ok_or_else(|| eyre!("the reference has no `{what}` object"))?;

  ensure!(
    !map.is_empty(),
    "the reference's `{what}` is empty, so there is nothing to compare"
  );

  Ok(map)
}

/// The unsigned integers of a JSON array; an entry that is not one is an error, not skipped.
fn ids(value: &Value, what: &str) -> Result<Vec<u64>> {
  value
    .as_array()
    .ok_or_else(|| eyre!("the reference has no `{what}` array"))?
    .iter()
    .map(|item| {
      item
        .as_u64()
        .ok_or_else(|| eyre!("the reference's `{what}` holds {item}, not an unsigned integer"))
    })
    .collect()
}

/// The row indexes of a JSON array of unsigned integers.
fn indexes(value: &Value, what: &str) -> Result<Vec<usize>> {
  ids(value, what)?
    .into_iter()
    .map(|id| usize::try_from(id).map_err(|_| eyre!("the reference's `{what}` holds {id}, which is not a row")))
    .collect()
}

/// The numbers of a JSON array; an entry that is not one is an error, not a NaN.
fn numbers(value: &Value, what: &str) -> Result<Vec<f64>> {
  value
    .as_array()
    .ok_or_else(|| eyre!("the reference has no `{what}` array"))?
    .iter()
    .map(|item| {
      item
        .as_f64()
        .ok_or_else(|| eyre!("the reference's `{what}` holds {item}, not a number"))
    })
    .collect()
}

/// The case of `expected` to compare: the one named, else the one whose `file` is `npz`'s file name.
fn find_case<'a>(expected: &'a Value, args: &Args) -> Result<(String, &'a Value)> {
  let cases = object(&expected["cases"], "cases")?;

  if let Some(name) = &args.case {
    let block = cases.get(name).ok_or_else(|| {
      eyre!(
        "no case `{name}`; the reference has {}",
        cases.keys().cloned().collect::<Vec<_>>().join(", ")
      )
    })?;

    return Ok((name.clone(), block));
  }

  let file = args.npz.file_name().and_then(|name| name.to_str()).unwrap_or_default();

  cases
    .iter()
    .find(|(_, block)| block["file"].as_str() == Some(file))
    .map(|(name, block)| (name.clone(), block))
    .ok_or_else(|| {
      eyre!(
        "no case of the reference names `{file}`; it has {}: pass --case",
        cases.keys().cloned().collect::<Vec<_>>().join(", ")
      )
    })
}

/// The float32 similarities zte ranked for `holdout`'s queries, widened to f64 (exact), after checking that they are
/// for these queries.
///
/// # Errors
///
/// An error when the archive lacks the holdout's scores or query rows, or they are not for `queries`.
fn exact_scores(scores: &Npz, holdout: &str, queries: &[usize]) -> Result<Precomputed> {
  let rows = scores
    .array(&format!("queries__{holdout}"))?
    .to_i64()
    .ok_or_else(|| eyre!("`queries__{holdout}` is not an integer array"))?;

  ensure!(
    rows
      .iter()
      .copied()
      .eq(queries.iter().filter_map(|&row| i64::try_from(row).ok())),
    "the scores of `{holdout}` are for other queries than the archive's rows of that subject"
  );

  let (shape, values) = scores.floats(&format!("scores__{holdout}"))?;

  ensure!(
    shape.len() == 2 && shape[0] == queries.len(),
    "the scores of `{holdout}` have shape {shape:?}, not one row per query"
  );

  Ok(Precomputed::new(values, shape[1])?)
}

/// Compares the retrievals of a case: the reader galleries of every holdout, then the text galleries when the
/// archive has a text table.
///
/// # Errors
///
/// An error when the reference lacks a block it should have, names a subject the archive does not, a gallery cannot
/// be ranked, or `scores` lacks a holdout's matrix or holds one of another shape.
fn compare(extract: &NpzReadings, block: &Value, scores: Option<&Npz>, tally: &mut Tally) -> Result<()> {
  let readings = &extract.readings;
  let cancel = Cancel::new();

  let rows_of = |name: &str| -> Result<Vec<usize>> {
    let subject = readings
      .subject_index(name)
      .ok_or_else(|| eyre!("the reference holds out `{name}`, which the archive lacks"))?;

    Ok(readings.rows_of(subject))
  };

  // The archive is normalised once; every holdout and band shares it.
  let vectors = Normalised::new(extract.embeddings.clone());

  let readers = |spec: GallerySpec, queries: &[usize]| -> Result<Ranking> {
    let gallery = Gallery::cross_reader(spec, readings, queries, &readings.all_rows())?;
    let cosine = Cosine::from_normalised(&gallery, &vectors, &vectors)?;

    Ok(rank(&gallery, &cosine, &KS, &cancel)?)
  };

  for (holdout, reference) in object(&block["cross_subject_holdout_retrieval"]["by_holdout"], "by_holdout")? {
    let ranking = readers(GallerySpec::CrossReader, &rows_of(holdout)?)?;

    tally.block(&format!("{holdout} holdout"), &ranking, reference);
  }

  tally.stratified = true;

  for (holdout, cells) in object(&block["stratified_retrieval"]["by_holdout"], "by_holdout")? {
    let queries = rows_of(holdout)?;
    let exact = scores
      .map(|scores| exact_scores(scores, holdout, &queries))
      .transpose()?;

    for (cell, tol) in [("none", None), ("tol0", Some(0)), ("tol1", Some(1)), ("tol2", Some(2))] {
      let spec = tol.map_or(GallerySpec::CrossReader, |tol| GallerySpec::CrossReaderLengthBand {
        tol,
      });

      let ranking = match &exact {
        // The scores zte ranked, widened from float32 (exact), through the same gallery, kernel and metrics.
        Some(matrix) => {
          let gallery = Gallery::cross_reader(spec, readings, &queries, &readings.all_rows())?;

          rank(&gallery, matrix, &KS, &cancel)?
        }
        None => readers(spec, &queries)?,
      };

      tally.block(&format!("{holdout} stratified {cell}"), &ranking, &cells[cell]);
    }
  }

  tally.stratified = false;

  let has_variants = block["rescore_cell"]["variants"]
    .as_object()
    .is_some_and(|variants| !variants.is_empty());

  let Some(texts) = &extract.texts else {
    // The reference holds text retrievals this archive cannot reproduce: that is a failed check, not a skipped one.
    ensure!(
      !has_variants,
      "the reference holds `rescore_cell` text galleries, and the archive has no `text_vectors` to score them with"
    );

    return Ok(());
  };

  for (variant, gallery_block) in object(&block["rescore_cell"]["variants"], "variants")? {
    let rows = indexes(&gallery_block["gallery_text_rows"], "gallery_text_rows")?;
    let table = Normalised::new(texts.vectors.gather(rows)?);
    let text_ids = ids(&gallery_block["gallery_content_id"], "gallery_content_id")?;
    let lengths = numbers(&gallery_block["gallery_lengths"], "gallery_lengths")?;

    for (holdout, held) in object(&gallery_block["by_holdout"], "by_holdout")? {
      let queries = indexes(&held["query_rows"], "query_rows")?;

      for (cell, tol) in [
        ("text", None),
        ("band_tol0", Some(0)),
        ("band_tol1", Some(1)),
        ("band_tol2", Some(2)),
      ] {
        let spec = tol.map_or(GallerySpec::Text, |tol| GallerySpec::TextLengthBand { tol });
        let gallery = Gallery::text(spec, readings, &queries, &text_ids, &lengths)?;
        let cosine = Cosine::from_normalised(&gallery, &vectors, &table)?;
        let ranking = rank(&gallery, &cosine, &KS, &cancel)?;

        tally.block(&format!("{variant} {holdout} {cell}"), &ranking, &held["cells"][cell]);
      }
    }
  }

  Ok(())
}

/// Compares the archive with the reference and prints what differs; exits 1 when any number does.
///
/// # Errors
///
/// An error when a file cannot be read or is not what it should be, or the reference's case is not found.
pub(super) fn run(args: &Args, json: bool) -> Result<ExitCode> {
  let extract = NpzReadings::from_npz(&Npz::open(&args.npz)?)?;
  let text = std::fs::read(&args.expected).wrap_err_with(|| format!("cannot read {}", args.expected.display()))?;
  let expected: Value =
    serde_json::from_slice(&text).wrap_err_with(|| format!("{} is not JSON", args.expected.display()))?;

  let (case, block) = find_case(&expected, args)?;
  let scores = args.scores.as_ref().map(Npz::open).transpose()?;
  let mut tally = Tally {
    // With the exact scores nothing is float32: a difference is the instrument's.
    tolerant: args.float32_tolerant && scores.is_none(),
    ..Tally::default()
  };

  compare(&extract, block, scores.as_ref(), &mut tally)?;

  // A check that compared nothing proves nothing: an empty reference must not read as agreement.
  if tally.compared == 0 {
    bail!("case {case} compared no numbers: the reference holds nothing this archive can be checked against");
  }

  let clean = tally.mismatches.is_empty();

  let effect = tally.tolerant.then(|| {
    let mut spread: Vec<f64> = tally.float32.iter().map(relative).collect();
    spread.sort_by(f64::total_cmp);

    Float32Effect {
      differ: tally.float32.len(),
      max_relative: spread.last().copied().unwrap_or(0.0),
      median_relative: spread.get(spread.len() / 2).copied().unwrap_or(0.0),
      mismatches: std::mem::take(&mut tally.float32),
    }
  });

  if json {
    emit(&Report {
      case,
      compared: tally.compared,
      mismatches: tally.mismatches,
      float32_reference: effect,
    })?;
  } else {
    println!(
      "case {case}: {} numbers compared, {} differ",
      tally.compared,
      tally.mismatches.len()
    );

    for mismatch in tally.mismatches.iter().take(SHOWN) {
      println!(
        "  {}: ours {}, reference {}",
        mismatch.what, mismatch.ours, mismatch.reference
      );
    }

    if tally.mismatches.len() > SHOWN {
      println!(
        "  ... and {} more (--json lists every one)",
        tally.mismatches.len() - SHOWN
      );
    }

    if let Some(effect) = &effect {
      println!(
        "float32 reference scores: {} numbers differ, max relative {:e}, median {:e}",
        effect.differ, effect.max_relative, effect.median_relative
      );

      for mismatch in effect.mismatches.iter().take(SHOWN) {
        println!(
          "  {}: ours {}, reference {}",
          mismatch.what, mismatch.ours, mismatch.reference
        );
      }
    }
  }

  Ok(if clean { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}
