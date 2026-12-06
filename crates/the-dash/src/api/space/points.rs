//! `GET /api/space/{run}/points`: a projection's points with every label column as codes, binary, and the names the
//! codes stand for in the header; with `gallery`, whether each point's query was a top-10 hit in that gallery of the
//! run's held-out report.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use the_lens::labels::{Labels, NO_ROLE, NO_WORD, column};
use the_lens::projection::{MappedProjection, ProjectionHead};
use the_runs::pins::Pin;
use the_store::{Key, Store};

use super::find::{self, Opened};
use crate::api::ApiError;
use crate::error::DashError;
use crate::http::binary::{self, Column};
use crate::http::request::Request;
use crate::http::response::Response;

// Texts ride in the header so hovering names a point at once; a few thousand words or sentences are tens of
// kilobytes, and any other text arrives with a point's neighbours.
/// The most content texts one points reply carries; the rest are read through a point's neighbours.
pub(super) const MAX_TEXTS: usize = 4096;

/// The cut-off whose hit colours a point: top-10.
const HIT_AT: u32 = 10;

/// A point's hit code: missed (hit probability 0).
const MISS: u8 = 0;

/// A point's hit code: hit (hit probability 1).
const HIT: u8 = 1;

/// A point's hit code: tied at the cut-off, a hit only by the chance of the tie-break (probability between 0 and 1).
const TIED: u8 = 2;

/// A point's hit code: not a scored query of that gallery.
const UNSCORED: u8 = u8::MAX;

/// A code that does not fit a label column's width, or a row with no value in it.
const NO_CODE: u16 = u16::MAX;

/// What a points reply says of itself beside its columns.
#[derive(Debug, Serialize)]
struct PointsHeader<'a> {
  /// The run.
  run: Key,
  /// The projection artifact.
  projection: Key,
  /// The embeddings artifact.
  embeddings: Key,
  /// The labels artifact, when there are labels.
  labels: Option<Key>,
  /// The projection's head as stored: method, role, rows, explained variance, caption.
  head: &'a ProjectionHead,
  /// The names behind each code column.
  dicts: Dicts<'a>,
  /// `[content code, text]` for at most [`MAX_TEXTS`] contents among the points.
  texts: Vec<(u32, &'a str)>,
  /// Contents among the points whose text this reply leaves out.
  texts_left_out: usize,
  /// The gallery the `hit` column reads, its cut-off and its source.
  hits: Option<Hits>,
}

/// The names of a points reply's code columns.
#[derive(Debug, Default, Serialize)]
struct Dicts<'a> {
  /// Subject names by code.
  subject: &'a [String],
  /// Task names by code.
  task: &'a [String],
  /// Role names by code.
  role: &'a [String],
  /// Dataset ids.
  dataset: &'a [String],
}

/// The basis of a `hit` column.
#[derive(Debug, Serialize)]
struct Hits {
  /// The gallery label.
  gallery: String,
  /// The cut-off.
  k: u32,
  /// The held-out report it was read from.
  report: Key,
  /// The scorecard.
  scorecard: Key,
}

/// The part of a stored scorecard a hit column reads.
#[derive(Debug, Deserialize)]
struct CardHits {
  /// The per-query values.
  per_query: PerQueryHits,
}

/// Each scored query's row and its hit probability per cut-off.
#[derive(Debug, Deserialize)]
struct PerQueryHits {
  /// The reading row of each query.
  rows: Vec<u32>,
  /// The cut-offs.
  ks: Vec<u32>,
  /// Per cut-off, each query's hit probability; `null` where it is not a number.
  hit_at: Vec<Vec<Option<f64>>>,
}

/// Each embeddings row's hit code in `gallery` of `run`'s held-out report: [`HIT`], [`MISS`], [`TIED`] or
/// [`UNSCORED`].
///
/// # Errors
///
/// [`ApiError::NotFound`] when the run has no held-out report or no such gallery, and a refusal for a card that does
/// not read.
fn hit_codes(store: &Store, run: &Key, gallery: &str, rows: usize) -> Result<(Vec<u8>, Hits), DashError> {
  let report = store
    .without_tier()
    .pinned(&Pin::Report.name(run))?
    .ok_or_else(|| ApiError::NotFound(format!("run {run} has no held-out report to colour hits by")))?;
  let file = crate::api::report::read_report(store, &report)?
    .ok_or_else(|| ApiError::NotFound(format!("the report {report} is not in the store")))?;
  let card = file
    .cards
    .get(gallery)
    .ok_or_else(|| ApiError::NotFound(format!("the held-out report has no gallery `{gallery}`")))?;
  let read: CardHits = serde_json::from_str(card.card.get())
    .map_err(|error| ApiError::NotFound(format!("the scorecard {} does not read: {error}", card.key)))?;
  let per_query = read.per_query;
  let at = per_query
    .ks
    .iter()
    .position(|&k| k == HIT_AT)
    .ok_or_else(|| ApiError::NotFound(format!("the gallery `{gallery}` has no top-{HIT_AT}")))?;
  let mut codes = vec![UNSCORED; rows];

  for (query, &row) in per_query.rows.iter().enumerate() {
    let hit = per_query
      .hit_at
      .get(at)
      .and_then(|line| line.get(query))
      .copied()
      .flatten();

    if let (Some(code), Some(hit)) = (codes.get_mut(row as usize), hit) {
      *code = if hit >= 1.0 {
        HIT
      } else if hit <= 0.0 {
        MISS
      } else {
        TIED
      };
    }
  }

  Ok((
    codes,
    Hits {
      gallery: gallery.to_owned(),
      k: HIT_AT,
      report,
      scorecard: card.key,
    },
  ))
}

/// The labels' column `at` for each point, as `u16` codes: [`NO_CODE`] past its width, for an unlabelled row and
/// for `none`, the column's own code for no value.
fn code_column(labels: &Labels, rows: &[u32], at: usize, none: u32) -> Vec<u16> {
  rows
    .iter()
    .map(|&row| {
      labels
        .rows
        .get(row as usize)
        .filter(|line| line[at] != none)
        .and_then(|line| u16::try_from(line[at]).ok())
        .unwrap_or(NO_CODE)
    })
    .collect()
}

/// `GET /api/space/{run}/points?role&method&gallery`.
pub(super) fn points(store: &Store, id: &str, request: &Request) -> Result<Response, DashError> {
  let (role, method) = (find::role_param(request)?, find::method_param(request)?);
  let Opened { run, vectors, labels } = find::open(store, id)?;
  let projection: MappedProjection = find::projection(store, &run, role, method)?.ok_or_else(|| {
    ApiError::NotFound(format!(
      "run {run} has no {method} projection of its {role} rows yet: run `the lens` for it"
    ))
  })?;
  let rows = projection.rows();
  let embedded = vectors.len();

  if let Some(&past) = rows.iter().find(|&&row| row as usize >= embedded) {
    return Err(
      ApiError::NotFound(format!(
        "the projection {} names row {past} of {embedded}",
        projection.key()
      ))
      .into(),
    );
  }

  let hits = request
    .param("gallery")
    .filter(|gallery| !gallery.is_empty())
    .map(|gallery| hit_codes(store, &run, gallery, embedded))
    .transpose()?;
  let hit: Option<Vec<u8>> = hits
    .as_ref()
    .map(|(codes, _)| rows.iter().map(|&row| codes[row as usize]).collect());

  let empty = no_labels();
  let (labels_key, labels) = labels
    .as_ref()
    .map_or((None, &empty), |(key, labels)| (Some(*key), labels));

  let subject = code_column(labels, rows, column::SUBJECT, u32::MAX);
  let task = code_column(labels, rows, column::TASK, u32::MAX);
  let role_code = code_column(labels, rows, column::ROLE, NO_ROLE);
  let content: Vec<u32> = rows
    .iter()
    .map(|&row| {
      labels
        .rows
        .get(row as usize)
        .map_or(u32::MAX, |line| line[column::CONTENT])
    })
    .collect();
  let word: Vec<u16> = code_column(labels, rows, column::WORD_INDEX, NO_WORD);
  let n_words: Vec<u16> = rows
    .iter()
    .map(|&row| labels.n_words.get(row as usize).copied().unwrap_or(0))
    .collect();

  // One text and one length per distinct content, in code order: the first MAX_TEXTS go in the header.
  let mut present: BTreeMap<u32, &str> = BTreeMap::new();

  for &code in &content {
    if let Some((_, text)) = labels.dicts.content.get(code as usize) {
      present.entry(code).or_insert(text.as_str());
    }
  }

  let length = |code: u32| {
    present
      .get(&code)
      .map_or(0, |text| u16::try_from(text.chars().count()).unwrap_or(u16::MAX))
  };
  let chars: Vec<u16> = content.iter().map(|&code| length(code)).collect();
  let texts: Vec<(u32, &str)> = present
    .iter()
    .take(MAX_TEXTS)
    .map(|(&code, &text)| (code, text))
    .collect();

  let header = PointsHeader {
    run,
    projection: projection.key(),
    embeddings: vectors.key(),
    labels: labels_key,
    head: &projection.head,
    dicts: Dicts {
      subject: &labels.dicts.subject,
      task: &labels.dicts.task,
      role: &labels.dicts.role,
      dataset: &labels.head.dataset,
    },
    texts_left_out: present.len() - texts.len(),
    texts,
    hits: hits.map(|(_, basis)| basis),
  };

  let mut columns = vec![
    ("position", Column::from(projection.points())),
    ("row", Column::from(rows)),
    ("subject", Column::from(&subject[..])),
    ("task", Column::from(&task[..])),
    ("role", Column::from(&role_code[..])),
    ("content", Column::from(&content[..])),
    ("word_index", Column::from(&word[..])),
    ("n_words", Column::from(&n_words[..])),
    ("chars", Column::from(&chars[..])),
  ];

  if let Some(hit) = &hit {
    columns.push(("hit", Column::from(&hit[..])));
  }

  Ok(binary::response(&header, &columns))
}

/// Labels with no rows: what a points reply reads when the run's labels are not written.
fn no_labels() -> Labels {
  Labels {
    head: the_lens::labels::LabelsHead {
      schema: String::new(),
      embeddings: Key::from_bytes([0; 32]),
      readings: Key::from_bytes([0; 32]),
      dataset: Vec::new(),
      columns: Vec::new(),
      gaze: None,
    },
    rows: Vec::new().into(),
    first_fixation: None,
    sentence: None,
    n_words: Vec::new(),
    dicts: the_lens::labels::Dicts::default(),
  }
}
