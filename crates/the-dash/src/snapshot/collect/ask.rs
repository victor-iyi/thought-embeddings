//! How a snapshot asks the API: each request parsed as a page's, answered on this thread or on the runtime, and kept
//! once by its path; the plans and the runs a few at a time.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde_json::Value;
use serde_json::value::RawValue;
use the_io::IoError;

use super::super::SnapshotError;
use super::super::restrict::raw;
use super::{Answer, Asking, Reader, parse, refused, tolerant};
use crate::api::FAN_OUT;
use crate::error::DashError;
use crate::http::request::parse_head;

impl Reader<'_> {
  /// The status and body the API answers `GET /api/{path}` with, asked of its dispatcher as a page's request would be:
  /// the same parse of the request line, the same router, the same bytes.
  pub(super) async fn ask(&self, path: &str) -> Result<(u16, Box<RawValue>), DashError> {
    if self.cancel.is_cancelled() {
      return Err(DashError::Cancelled);
    }

    let head = format!("GET /api/{path} HTTP/1.1\r\nHost: snapshot\r\n\r\n");
    let request = parse_head(head.as_bytes()).map_err(|error| SnapshotError::Request {
      path: path.to_owned(),
      why: error.to_string(),
    })?;
    let segments: Vec<String> = request.path()[1..]
      .iter()
      .map(|segment| (*segment).to_owned())
      .collect();

    let response = match self.asking {
      Asking::Here => {
        let segments: Vec<&str> = segments.iter().map(String::as_str).collect();

        crate::api::get(self.shared, &segments, &request)
      }
      Asking::Runtime => {
        #[cfg(test)]
        super::tests::delay(path).await;

        crate::api::get_async(Arc::clone(self.shared), segments, request).await
      }
    };

    // Every endpoint a snapshot asks answers JSON; a body that is not is kept as `null`.
    let body = String::from_utf8(response.body)
      .ok()
      .and_then(|text| RawValue::from_string(text).ok())
      .map_or_else(|| raw(&Value::Null), Ok)?;

    Ok((response.status, body))
  }

  /// Everything the pages ask of each plan, then of each run: on the runtime [`FAN_OUT`] of them at once, each with
  /// answers of its own, merged in index order (plans first) keeping the first answer of a path, as asking one after
  /// another keeps it.
  pub(super) async fn plans_and_runs(&mut self, plans: &[String], runs: &[String]) -> Result<(), DashError> {
    if self.asking == Asking::Here {
      for plan in plans {
        self.plan(plan).await?;
      }

      for key in runs {
        self.run(key).await?;
      }

      return Ok(());
    }

    let (shared, asking) = (self.shared, self.asking);
    let collected = the_io::ordered(
      plans.len() + runs.len(),
      FAN_OUT,
      self.cancel.child(),
      |at, child| async move {
        let mut sub = Reader {
          shared,
          cancel: &child,
          asking,
          answers: BTreeMap::new(),
          compared: BTreeSet::new(),
        };

        let asked = match plans.get(at) {
          Some(plan) => sub.plan(plan).await,
          None => sub.run(runs.get(at - plans.len()).map_or("", String::as_str)).await,
        };

        match asked {
          Ok(()) => Ok(sub.answers),
          Err(error) => Err(Collecting::Dash(error)),
        }
      },
    )
    .await
    .map_err(DashError::from)?;

    for answers in collected {
      for (path, answer) in answers {
        self.answers.entry(path).or_insert(answer);
      }
    }

    Ok(())
  }

  /// Asks for `path` without keeping the answer: its body when it answers 200, `None` for 404, and a failure for any
  /// other status.
  pub(super) async fn peek(&self, path: &str) -> Result<Option<Box<RawValue>>, DashError> {
    let (status, body) = self.ask(path).await?;

    match status {
      200 => Ok(Some(body)),
      404 => Ok(None),
      status => Err(refused(path, status, &body)),
    }
  }

  /// Asks for `path` without keeping the answer, and requires a 200.
  pub(super) async fn required(&self, path: &str) -> Result<Box<RawValue>, DashError> {
    self.peek(path).await?.ok_or_else(|| {
      SnapshotError::Answer {
        path: path.to_owned(),
        status: 404,
        message: "nothing is there".to_owned(),
      }
      .into()
    })
  }

  /// Stores an answer under `path`.
  pub(super) fn keep(&mut self, path: &str, status: u16, body: Box<RawValue>) {
    self.answers.insert(
      path.to_owned(),
      Answer {
        path: path.to_owned(),
        status,
        body,
      },
    );
  }

  /// Asks for `path` and keeps a 200 or a 404, since a page reads either; returns the status. A path already kept is
  /// not asked again. Any other status is a failure, and is not kept: the page meets "not in this snapshot".
  pub(super) async fn fetch(&mut self, path: &str) -> Result<u16, DashError> {
    if let Some(kept) = self.answers.get(path) {
      return Ok(kept.status);
    }

    let (status, body) = self.ask(path).await?;

    if !matches!(status, 200 | 404) {
      return Err(refused(path, status, &body));
    }

    self.keep(path, status, body);

    Ok(status)
  }

  /// [`Reader::fetch`], with the body of a 200 read as JSON for the caller to look into.
  pub(super) async fn read(&mut self, path: &str) -> Result<Option<Value>, DashError> {
    if self.fetch(path).await? != 200 {
      return Ok(None);
    }

    Ok(self.answers.get(path).map(|answer| parse(&answer.body)))
  }

  /// [`Reader::read`], leaving out an answer that is not a 200 or a 404.
  pub(super) async fn maybe(&mut self, path: &str) -> Result<Option<Value>, DashError> {
    tolerant(self.read(path).await)
  }

  /// [`Reader::fetch`], leaving out an answer that is not a 200 or a 404; the body is not read.
  pub(super) async fn maybe_keep(&mut self, path: &str) -> Result<(), DashError> {
    match self.fetch(path).await {
      Ok(_) | Err(DashError::Snapshot(SnapshotError::Answer { .. })) => Ok(()),
      Err(error) => Err(error),
    }
  }
}

/// A failure of one of the readers a snapshot runs at once.
enum Collecting {
  /// The runtime gave up, or the snapshot was cancelled.
  Io(IoError),
  /// A request failed.
  Dash(DashError),
}

impl From<IoError> for Collecting {
  fn from(error: IoError) -> Self {
    Self::Io(error)
  }
}

impl From<Collecting> for DashError {
  fn from(failed: Collecting) -> Self {
    match failed {
      Collecting::Io(IoError::Cancelled | IoError::Closed) => Self::Cancelled,
      Collecting::Io(error) => SnapshotError::Io(error).into(),
      Collecting::Dash(error) => error,
    }
  }
}
