//! `GET /api/space/{run}/neighbours`: a row's nearest rows by cosine in the full embedding (never the 3D picture),
//! among the rows of one role, with their labels and texts.

use rayon::prelude::*;
use serde::Serialize;
use the_lens::labels::Labels;
use the_runs::artifacts::MappedEmbeddings;
use the_store::{Key, Store};
use the_verdict::gemm_abt;

use super::find::{self, ALL_ROLES, Opened};
use crate::api::sourced::Source;
use crate::api::{ApiError, number_param, ok};
use crate::error::DashError;
use crate::http::request::Request;
use crate::http::response::Response;

/// The neighbours a reply carries when the request names no `k`.
pub(super) const DEFAULT_NEIGHBOURS: u64 = 10;

/// The most neighbours one reply carries.
pub(super) const MAX_NEIGHBOURS: u64 = 50;

// A block of rows is turned to f64 for one product with the query: 1024 rows of 1024 values are 8 MB, so the whole
// search holds a few blocks at once however many rows there are.
/// Candidate rows per product with the query.
const BLOCK: usize = 1024;

/// One row as a reply names it.
#[derive(Debug, Serialize)]
pub(super) struct Point<'a> {
  /// The row in the embeddings.
  row: usize,
  /// Its unit.
  unit: u32,
  /// Its subject, when labelled.
  subject: Option<&'a str>,
  /// Its task, when labelled.
  task: Option<&'a str>,
  /// Its role, when labelled.
  role: Option<&'a str>,
  /// Its text, when labelled.
  text: Option<&'a str>,
  /// Its word index, when the unit is a word.
  word_index: Option<u32>,
  /// Its sentence's words, 0 when unknown.
  n_words: u16,
  /// Cosine with the query; absent on the query itself.
  #[serde(skip_serializing_if = "Option::is_none")]
  cosine: Option<f64>,
}

/// Row `row` with its labels.
fn point<'a>(labels: Option<&'a Labels>, units: &[u32], row: usize, cosine: Option<f64>) -> Point<'a> {
  let labelled = labels.filter(|labels| row < labels.len());

  Point {
    row,
    unit: units.get(row).copied().unwrap_or(u32::MAX),
    subject: labelled.map(|labels| labels.subject(row)),
    task: labelled.and_then(|labels| {
      labels
        .dicts
        .task
        .get(labels.task_code(row) as usize)
        .map(String::as_str)
    }),
    role: labelled.and_then(|labels| labels.role(row)),
    text: labelled.map(|labels| labels.text(row)).filter(|text| !text.is_empty()),
    word_index: labelled.and_then(|labels| labels.word_index(row)),
    n_words: labelled
      .and_then(|labels| labels.n_words.get(row).copied())
      .unwrap_or(0),
    cosine,
  }
}

/// The search's basis: what was searched and how.
#[derive(Debug, Serialize)]
struct Basis<'a> {
  /// The space searched.
  space: &'static str,
  /// The metric.
  metric: &'static str,
  /// The embedding's width.
  dim: usize,
  /// The role whose rows were candidates.
  role: &'a str,
  /// The candidates, the query left out.
  searched: usize,
}

/// The reply of a neighbours read.
#[derive(Debug, Serialize)]
struct Reply<'a> {
  /// The run.
  run: Key,
  /// The query.
  query: Point<'a>,
  /// The nearest rows, nearest first.
  neighbours: Vec<Point<'a>>,
  /// What was searched.
  basis: Basis<'a>,
  /// Where the vectors were read.
  source: Source,
}

/// The rows of `role` (every row for `all`), by the labels' role codes.
///
/// # Errors
///
/// [`ApiError::NotFound`] when a role is asked of rows with no labels.
pub(super) fn rows_of(labels: Option<&Labels>, rows: usize, role: &str) -> Result<Vec<usize>, DashError> {
  if role == ALL_ROLES {
    return Ok((0..rows).collect());
  }

  let labels = labels.ok_or_else(|| {
    ApiError::NotFound("the run's rows carry no labels, so no role can be read; ask for role=all".to_owned())
  })?;

  Ok(
    labels
      .rows_of(Some(role))
      .into_iter()
      .filter(|&row| row < rows)
      .collect(),
  )
}

/// The `k` candidates nearest `query` by cosine, nearest first, the lower row first on a tie.
fn nearest(vectors: &MappedEmbeddings, query: &[f32], candidates: &[usize], k: usize) -> Vec<(usize, f64)> {
  let dim = vectors.dim();
  let all = vectors.vectors();
  let q: Vec<f64> = query.iter().map(|&value| f64::from(value)).collect();
  let norm = q
    .iter()
    .map(|value| value * value)
    .sum::<f64>()
    .sqrt()
    .max(f64::MIN_POSITIVE);

  let scored: Vec<(usize, f64)> = candidates
    .par_chunks(BLOCK)
    .flat_map_iter(|block| {
      let gathered: Vec<f64> = block
        .iter()
        .flat_map(|&row| all[row * dim..(row + 1) * dim].iter().map(|&value| f64::from(value)))
        .collect();
      let mut dots = vec![0.0; block.len()];
      gemm_abt(&gathered, &q, dim, &mut dots);

      block
        .iter()
        .zip(dots)
        .enumerate()
        .map(move |(i, (&row, dot))| {
          let own = gathered[i * dim..(i + 1) * dim]
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
          (row, dot / (norm * own.max(f64::MIN_POSITIVE)))
        })
        .collect::<Vec<_>>()
    })
    .collect();

  // Only the k nearest are ordered: a selection puts them first, then they alone are sorted.
  let mut scored = scored;
  let order = |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));

  if k < scored.len() {
    scored.select_nth_unstable_by(k, order);
    scored.truncate(k);
  }

  scored.sort_by(order);

  scored
}

/// `GET /api/space/{run}/neighbours?row&k&role`.
pub(super) fn neighbours(store: &Store, id: &str, request: &Request) -> Result<Response, DashError> {
  let role = find::role_param(request)?;
  let row = usize::try_from(number_param(request, "row", u64::MAX)?).unwrap_or(usize::MAX);
  let k = number_param(request, "k", DEFAULT_NEIGHBOURS)?;

  if row == usize::MAX {
    return Err(ApiError::BadRequest("the parameter `row` is required".to_owned()).into());
  }

  if !(1..=MAX_NEIGHBOURS).contains(&k) {
    return Err(ApiError::BadRequest(format!("`k` must be 1 to {MAX_NEIGHBOURS}")).into());
  }

  let Opened { run, vectors, labels } = find::open(store, id)?;
  let labels = labels.as_ref().map(|(_, labels)| labels);
  let query = find::row(&vectors, row)?;
  let candidates: Vec<usize> = rows_of(labels, vectors.len(), role)?
    .into_iter()
    .filter(|&other| other != row)
    .collect();
  let found = nearest(&vectors, query, &candidates, usize::try_from(k).unwrap_or(usize::MAX));
  let units = vectors.units();

  ok(&Reply {
    run,
    query: point(labels, units, row, None),
    neighbours: found
      .into_iter()
      .map(|(other, cosine)| point(labels, units, other, Some(cosine)))
      .collect(),
    basis: Basis {
      space: "the full embedding, not its projection",
      metric: "cosine",
      dim: vectors.dim(),
      role,
      searched: candidates.len(),
    },
    source: Source::artifact(vectors.key()),
  })
}
