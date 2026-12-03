//! The reads of a run's embedding space from the artifacts `the lens` writes (`lens.labels`, `lens.projection`,
//! `lens.report`) beside the run's `train.embeddings`: what exists, the projected points, a row's neighbours, the
//! report, and two runs compared. Nothing here computes a projection or a report; a page that finds none offers the
//! `lens_run` job.

mod align;
mod compare;
mod find;
mod neighbours;
mod points;

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;
use serde_json::value::RawValue;
use the_lens::pins::{LENS_PIN_PREFIX, report_pin};
use the_lens::projection::{MappedProjection, Method, ProjectionHead};
use the_lens::report::report_bytes;
use the_runs::pins::Pin;
use the_store::Key;

use self::find::{LensPin, Opened};
use super::sourced::Source;
use super::{ApiError, ok};
use crate::error::DashError;
use crate::http::Shared;
use crate::http::request::Request;
use crate::http::response::Response;

/// The embeddings a space overview names.
#[derive(Debug, Serialize)]
struct EmbeddingsLine {
  /// The artifact.
  key: Key,
  /// Its rows.
  rows: usize,
  /// Values per row.
  dim: usize,
  /// Rows per role, by the labels' role names (`code <n>` without labels).
  roles: BTreeMap<String, usize>,
  /// Where it was read.
  source: Source,
}

/// The labels a space overview names.
#[derive(Debug, Serialize)]
struct LabelsLine<'a> {
  /// The artifact.
  key: Key,
  /// The datasets read.
  dataset: &'a [String],
  /// The columns of its rows.
  columns: &'a [String],
  /// Distinct subjects, tasks and contents.
  subjects: usize,
  /// Distinct tasks.
  tasks: usize,
  /// Distinct contents.
  contents: usize,
}

/// A projection a space overview names.
#[derive(Debug, Serialize)]
struct ProjectionLine {
  /// Its role.
  role: String,
  /// Its method.
  method: String,
  /// The artifact.
  key: Key,
  /// Its head as stored, when it reads.
  head: Option<ProjectionHead>,
}

/// A report a space overview names.
#[derive(Debug, Serialize)]
struct ReportLine {
  /// Its role.
  role: String,
  /// The artifact.
  key: Key,
}

/// The reply of `GET /api/space/{run}`.
#[derive(Debug, Serialize)]
struct Overview<'a> {
  /// The run.
  run: Key,
  /// Its embeddings.
  embeddings: EmbeddingsLine,
  /// Their labels; `null` when they are not written.
  labels: Option<LabelsLine<'a>>,
  /// Every projection `the lens` pinned.
  projections: Vec<ProjectionLine>,
  /// Every report `the lens` pinned.
  reports: Vec<ReportLine>,
  /// The galleries of the run's held-out report, which the points can be coloured by (hit at top-10).
  galleries: Vec<String>,
  /// The roles a read may ask for, test first.
  roles: [&'static str; 5],
  /// The projection methods.
  methods: [&'static str; Method::ALL.len()],
  /// The job that makes what is missing.
  job: serde_json::Value,
}

/// The reply of `GET /api/space`.
#[derive(Debug, Serialize)]
struct Index {
  /// The runs `the lens` has pinned anything for, by key, in key order.
  runs: BTreeSet<String>,
}

/// `GET /api/space`: the runs with a projection or report, so a picker can offer those first.
pub(super) fn index(shared: &Shared) -> Result<Response, DashError> {
  let runs = shared
    .store
    .pins_with_prefix(LENS_PIN_PREFIX)?
    .into_iter()
    .filter_map(|(name, _)| {
      let rest = name.strip_prefix(LENS_PIN_PREFIX)?;

      rest.split_once('.').map(|(run, _)| run.to_owned())
    })
    .collect();

  ok(&Index { runs })
}

/// `GET /api/space/{run}`: which embeddings, labels, projections and reports the run has.
pub(super) fn space(shared: &Shared, run: &str, _request: &Request) -> Result<Response, DashError> {
  let store = &shared.store;
  let Opened { run, vectors, labels } = find::open(store, run)?;
  let codes = vectors.roles();
  let mut roles: BTreeMap<String, usize> = BTreeMap::new();

  for &code in codes {
    let name = labels
      .as_ref()
      .and_then(|(_, labels)| labels.dicts.role.get(usize::from(code)).cloned())
      .unwrap_or_else(|| {
        if code == u8::MAX {
          "none".to_owned()
        } else {
          format!("code {code}")
        }
      });
    *roles.entry(name).or_default() += 1;
  }

  let mut projections = Vec::new();
  let mut reports = Vec::new();

  for (pin, key) in find::lens_pins(store, &run)? {
    match pin {
      LensPin::Projection { role, method } => {
        let head = store
          .get(&key)?
          .and_then(|artifact| MappedProjection::open(&artifact).ok())
          .map(|projection| projection.head);
        projections.push(ProjectionLine {
          role,
          method,
          key,
          head,
        });
      }
      LensPin::Report { role } => reports.push(ReportLine { role, key }),
    }
  }

  let galleries = match store.without_tier().pinned(&Pin::Report.name(&run))? {
    Some(report) => {
      super::report::read_report(store, &report)?.map_or_else(Vec::new, |file| file.cards.into_keys().collect())
    }
    None => Vec::new(),
  };

  ok(&Overview {
    run,
    embeddings: EmbeddingsLine {
      key: vectors.key(),
      rows: vectors.len(),
      dim: vectors.dim(),
      roles,
      source: Source::artifact(vectors.key()),
    },
    labels: labels.as_ref().map(|(key, labels)| LabelsLine {
      key: *key,
      dataset: &labels.head.dataset,
      columns: &labels.head.columns,
      subjects: labels.dicts.subject.len(),
      tasks: labels.dicts.task.len(),
      contents: labels.dicts.content.len(),
    }),
    projections,
    reports,
    galleries,
    roles: find::ROLES,
    methods: Method::NAMES,
    job: serde_json::json!({ "kind": "lens_run", "run": run }),
  })
}

/// `GET /api/space/{run}/points?role&method&gallery`: projected positions and label codes, binary.
pub(super) fn points(shared: &Shared, run: &str, request: &Request) -> Result<Response, DashError> {
  points::points(&shared.store, run, request)
}

/// `GET /api/space/{run}/neighbours?row&k&role`: a row's nearest rows by cosine in the full embedding.
pub(super) fn neighbours(shared: &Shared, run: &str, request: &Request) -> Result<Response, DashError> {
  neighbours::neighbours(&shared.store, run, request)
}

/// The reply of a report read: the report as stored, with its source.
#[derive(Debug, Serialize)]
struct ReportReply<'a> {
  /// The run.
  run: Key,
  /// The role read.
  role: &'static str,
  /// The report artifact.
  key: Key,
  /// Where it was read.
  source: Source,
  /// `report.json`, byte for byte.
  report: &'a RawValue,
}

/// `GET /api/space/{run}/report?role`: the `lens.report` JSON as stored.
pub(super) fn report(shared: &Shared, run: &str, request: &Request) -> Result<Response, DashError> {
  let store = &shared.store;
  let role = find::role_param(request)?;
  let run = the_runs::list::resolve(store, run)?;
  let key = store.pinned(&report_pin(&run, find::lens_role(role)))?.ok_or_else(|| {
    ApiError::NotFound(format!(
      "run {run} has no lens report of its {role} rows yet: run `the lens` for it"
    ))
  })?;
  let artifact = store
    .get(&key)?
    .ok_or_else(|| ApiError::NotFound(format!("the lens report {key} is not in the store")))?;
  let bytes = report_bytes(&artifact)?;
  let raw: &RawValue =
    serde_json::from_slice(&bytes).map_err(|error| find::malformed(&artifact, &error.to_string()))?;

  ok(&ReportReply {
    run,
    role,
    key,
    source: Source::artifact(key),
    report: raw,
  })
}

/// `GET /api/space/compare?a&b&role&method`: two runs' projections aligned on their shared units, and their CKA.
pub(super) fn compare(shared: &Shared, request: &Request) -> Result<Response, DashError> {
  compare::compare(&shared.store, request)
}
