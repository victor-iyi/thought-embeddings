//! `GET /api/space/compare`: two runs' spaces side by side. Their 3D projections laid one over the other by Procrustes
//! on the units both show (a rotation, or a rotation after a mirror, and a scale), each shared point's displacement,
//! and the linear CKA `the lens compare` stored for the pair, when it has. Pictures and a similarity, never a verdict.
//! Two runs are compared only when their rows index the same readings: a unit names a reading only under one key.

use std::collections::HashMap;

use serde::Serialize;
use the_lens::compare::{Comparison, read_comparison};
use the_lens::pins::compare_pin;
use the_store::{Key, Store};

use super::align::{float, procrustes};
use super::find::{self, Opened};
use crate::api::{ApiError, required};
use crate::error::DashError;
use crate::http::binary::{self, Column};
use crate::http::request::Request;
use crate::http::response::Response;

/// What every comparison says of itself.
const CAPTION: &str =
  "a picture, not evidence: CKA is dominated by high-variance directions, and a displacement has no null";

/// CKA as `the lens compare` stored it, or how to make it.
#[derive(Debug, Serialize)]
#[serde(untagged)]
enum CkaLine {
  /// The stored comparison and its artifact.
  Stored {
    /// The `lens.compare` artifact.
    key: Key,
    /// What it holds: value, chance level, rows and basis.
    comparison: Box<Comparison>,
  },
  /// None is stored: the command and the job that make it.
  Missing {
    /// Why there is no number.
    missing: String,
    /// The command that makes it.
    command: String,
    /// The job that makes it from the page.
    job: serde_json::Value,
  },
}

/// The alignment's numbers.
#[derive(Debug, Serialize)]
struct Fit {
  /// Whether run b's points were mirrored before the rotation: each projection picks its axes' signs on its own.
  reflected: bool,
  /// The scale applied to run b's points.
  scale: f64,
  /// Run a's spread (root mean square distance from its centre): the unit displacements are in.
  spread: f64,
  /// The root mean square displacement, in units of the spread.
  residual: f64,
}

/// What a comparison says beside its columns.
#[derive(Debug, Serialize)]
struct Header<'a> {
  /// Run a.
  a: Key,
  /// Run b.
  b: Key,
  /// Run a's projection.
  a_projection: Key,
  /// Run b's projection.
  b_projection: Key,
  /// The role compared.
  role: &'static str,
  /// The projection method.
  method: &'static str,
  /// The points both projections show.
  shared: usize,
  /// How the points were matched: the readings both runs' rows index, and the datasets.
  matched_by: String,
  /// The datasets both runs read.
  datasets: &'a [String],
  /// The alignment.
  procrustes: Fit,
  /// CKA between the full embeddings, as stored.
  cka: CkaLine,
  /// What the comparison is and is not.
  caption: &'static str,
}

/// One point both projections show: its unit, its row in each run's embeddings, and its place in each picture.
struct Matched {
  /// The unit.
  unit: u32,
  /// Run a's row.
  a_row: u32,
  /// Run b's row.
  b_row: u32,
  /// Run a's point.
  a: [f64; 3],
  /// Run b's point, as stored.
  b: [f64; 3],
}

/// `value` as the f32 a picture is drawn in.
#[expect(
  clippy::cast_possible_truncation,
  reason = "a picture is drawn in f32; the lost digits are below a pixel"
)]
fn narrow(value: f64) -> f32 {
  value as f32
}

/// Each unit's first row among `rows`.
fn by_unit(units: &[u32], rows: impl IntoIterator<Item = usize>) -> HashMap<u32, usize> {
  let mut out = HashMap::new();

  for row in rows {
    if let Some(&unit) = units.get(row) {
      out.entry(unit).or_insert(row);
    }
  }

  out
}

/// The readings both runs' rows index, or a refusal naming what differs.
///
/// # Errors
///
/// [`ApiError::BadRequest`] when either run has no labels, or their datasets or readings differ.
fn matching<'a>(a: &'a Opened, b: &Opened) -> Result<(Key, &'a [String]), DashError> {
  let unlabelled = |run: Key| {
    ApiError::BadRequest(format!(
      "run {run}'s rows carry no labels, so nothing says which reading a unit is: run `the lens` for it"
    ))
  };
  let (_, a_labels) = a.labels.as_ref().ok_or_else(|| unlabelled(a.run))?;
  let (_, b_labels) = b.labels.as_ref().ok_or_else(|| unlabelled(b.run))?;

  if a_labels.head.dataset != b_labels.head.dataset {
    return Err(
      ApiError::BadRequest(format!(
        "run {} read {:?} and run {} read {:?}: units of different datasets name different readings",
        a.run, a_labels.head.dataset, b.run, b_labels.head.dataset
      ))
      .into(),
    );
  }

  if a_labels.head.readings != b_labels.head.readings {
    return Err(
      ApiError::BadRequest(format!(
        "run {} indexes readings {} and run {} readings {}: a unit names the same reading only under one key",
        a.run, a_labels.head.readings, b.run, b_labels.head.readings
      ))
      .into(),
    );
  }

  Ok((a_labels.head.readings, &a_labels.head.dataset))
}

/// The CKA `the lens compare` stored for `a` and `b` (in either order) on `role`, or how to make it.
///
/// # Errors
///
/// A stored comparison that does not read, and the store's errors.
fn stored_cka(store: &Store, a: Key, b: Key, role: &'static str) -> Result<CkaLine, DashError> {
  let lens_role = find::lens_role(role);

  for pin in [compare_pin(&a, &b, lens_role), compare_pin(&b, &a, lens_role)] {
    if let Some(key) = store.pinned(&pin)?
      && let Some(artifact) = store.get(&key)?
    {
      return Ok(CkaLine::Stored {
        key,
        comparison: Box::new(read_comparison(&artifact)?),
      });
    }
  }

  Ok(CkaLine::Missing {
    missing: format!("no CKA of these two runs' {role} rows is stored"),
    command: format!("the lens compare {a} {b} --role {role}"),
    job: serde_json::json!({ "kind": "lens_compare", "a": a, "b": b, "role": role }),
  })
}

/// `GET /api/space/compare?a&b&role&method`.
pub(super) fn compare(store: &Store, request: &Request) -> Result<Response, DashError> {
  let (role, method) = (find::role_param(request)?, find::method_param(request)?);
  let (a, b) = (
    find::open(store, required(request, "a")?)?,
    find::open(store, required(request, "b")?)?,
  );

  if a.run == b.run {
    return Err(ApiError::BadRequest("a run compared with itself says nothing: name two runs".to_owned()).into());
  }

  let (readings, datasets) = matching(&a, &b)?;

  let missing = |run: Key| ApiError::NotFound(format!("run {run} has no {method} projection of its {role} rows yet"));
  let a_projection = find::projection(store, &a.run, role, method)?.ok_or_else(|| missing(a.run))?;
  let b_projection = find::projection(store, &b.run, role, method)?.ok_or_else(|| missing(b.run))?;

  // The points both pictures show, matched by unit, in a's order.
  let (a_units, b_units) = (a.vectors.units(), b.vectors.units());
  let b_rows = b_projection.rows();
  let b_index = by_unit(b_units, b_rows.iter().map(|&row| row as usize));
  let b_point: HashMap<usize, usize> = b_rows.iter().enumerate().map(|(i, &row)| (row as usize, i)).collect();
  let (a_points, b_points) = (a_projection.points(), b_projection.points());
  let mut matched: Vec<Matched> = Vec::new();

  for (i, &row) in a_projection.rows().iter().enumerate() {
    let Some(&unit) = a_units.get(row as usize) else {
      continue;
    };
    let Some(&other) = b_index.get(&unit) else {
      continue;
    };
    let Some(&j) = b_point.get(&other) else {
      continue;
    };
    let read = |points: &[f32], at: usize| std::array::from_fn(|axis| f64::from(points[at * 3 + axis]));

    matched.push(Matched {
      unit,
      a_row: row,
      b_row: u32::try_from(other).unwrap_or(u32::MAX),
      a: read(a_points, i),
      b: read(b_points, j),
    });
  }

  if matched.len() < 3 {
    return Err(
      ApiError::NotFound(format!(
        "the two projections share {} units; three or more are needed",
        matched.len()
      ))
      .into(),
    );
  }

  let fixed: Vec<[f64; 3]> = matched.iter().map(|m| m.a).collect();
  let moving: Vec<[f64; 3]> = matched.iter().map(|m| m.b).collect();
  let alignment = procrustes(&fixed, &moving);
  let spread = alignment.spread.max(f64::MIN_POSITIVE);
  let aligned: Vec<[f64; 3]> = moving.iter().map(|&p| alignment.apply(p)).collect();
  let displacement: Vec<f32> = fixed
    .iter()
    .zip(&aligned)
    .map(|(f, m)| narrow((f[0] - m[0]).hypot(f[1] - m[1]).hypot(f[2] - m[2]) / spread))
    .collect();
  let residual =
    (displacement.iter().map(|&d| f64::from(d) * f64::from(d)).sum::<f64>() / float(displacement.len())).sqrt();

  let header = Header {
    a: a.run,
    b: b.run,
    a_projection: a_projection.key(),
    b_projection: b_projection.key(),
    role,
    method: method.name(),
    shared: matched.len(),
    matched_by: format!("unit of readings {readings}"),
    datasets,
    procrustes: Fit {
      reflected: alignment.reflected,
      scale: alignment.scale,
      spread,
      residual,
    },
    cka: stored_cka(store, a.run, b.run, role)?,
    caption: CAPTION,
  };

  let units: Vec<u32> = matched.iter().map(|m| m.unit).collect();
  let a_row: Vec<u32> = matched.iter().map(|m| m.a_row).collect();
  let b_row: Vec<u32> = matched.iter().map(|m| m.b_row).collect();
  let a_position: Vec<f32> = fixed.iter().flat_map(|p| p.map(narrow)).collect();
  let b_position: Vec<f32> = aligned.iter().flat_map(|p| p.map(narrow)).collect();

  Ok(binary::response(
    &header,
    &[
      ("unit", Column::from(&units[..])),
      ("a_row", Column::from(&a_row[..])),
      ("b_row", Column::from(&b_row[..])),
      ("a_position", Column::from(&a_position[..])),
      ("b_position", Column::from(&b_position[..])),
      ("displacement", Column::from(&displacement[..])),
    ],
  ))
}
