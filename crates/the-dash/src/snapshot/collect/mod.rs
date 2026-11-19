//! What a snapshot holds: the answers of the API to every request the pages make of the selected runs, each asked of
//! the API's own dispatcher in this process and kept as the bytes a server would have sent.

mod compare;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde::Serialize;
use serde_json::Value;
use serde_json::value::RawValue;
use the_store::Cancel;

use super::restrict::{keys_in, raw, restrict_library, restrict_now, rows_of};
use super::{Selection, SnapshotError};
use crate::error::DashError;
use crate::http::Shared;
use crate::http::request::parse_head;

/// The width the pages ask series to be reduced to.
const PX: usize = 900;

/// The metrics the Matrix and Compare pages offer, as the API names them.
const METRICS: [&str; 5] = ["rank_percentile", "mrr", "top-1", "top-5", "top-10"];

/// The kinds of line the Run page reads besides scalars and scores.
const RUN_KINDS: &str = "open,phase,state,sealed,control,resume,frozen,warn,note,end,selection";

/// The most runs the Compare page takes.
const COMPARE_RUNS: usize = 8;

/// How many of the first runs are also compared two at a time, which is what picking two rows of Runs opens.
const COMPARE_PAIRS: usize = 6;

/// The most artifacts a snapshot adds for the provenance chips to open.
const MOST_ARTIFACTS: usize = 512;

/// One answer: the status the API gave and its body.
#[derive(Debug, Serialize)]
pub(super) struct Answer {
  /// The request's path under `/api/`, as a page writes it.
  pub(super) path: String,
  /// The status: 200, or 404 where a page reads a missing answer as "none yet".
  pub(super) status: u16,
  /// The body, the JSON the API wrote, byte for byte.
  pub(super) body: Box<RawValue>,
}

/// What was read: the answers, and the runs and plans they are about.
pub(super) struct Collected {
  /// The answers, in the order they are written.
  pub(super) answers: Vec<Answer>,
  /// The selected runs' keys, in the order the selection names them.
  pub(super) runs: Vec<String>,
}

/// Asks the API and keeps the answers a page will ask for again.
struct Reader<'a> {
  /// What the API reads: the store, the host, the registry, the tier's claims.
  shared: &'a Shared,
  /// Whether the caller gave up.
  cancel: &'a Cancel,
  /// The answers by path, so a path read twice is kept once.
  answers: BTreeMap<String, Answer>,
  /// The comparisons already read, by the `diff` request that opens each.
  compared: BTreeSet<String>,
}

/// `text` percent-encoded the way a browser's `encodeURIComponent` writes a path segment or a query value.
pub(super) fn encode(text: &str) -> String {
  let mut out = String::with_capacity(text.len());

  for byte in text.bytes() {
    if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
      out.push(char::from(byte));
    } else {
      let _ = write!(out, "%{byte:02X}");
    }
  }

  out
}

/// Reads everything a snapshot of `selection` holds from the API over `shared`.
///
/// # Errors
///
/// [`DashError::Cancelled`] when `cancel` is set, [`SnapshotError::Empty`] and [`SnapshotError::Unknown`] for a
/// selection that names nothing, and the errors of the requests.
pub(super) fn collect(shared: &Shared, selection: &Selection, cancel: &Cancel) -> Result<Collected, DashError> {
  let mut reader = Reader {
    shared,
    cancel,
    answers: BTreeMap::new(),
    compared: BTreeSet::new(),
  };

  // `runs`, `now` and `library` are kept cut down to the selection, so they are asked for without being kept.
  let library = reader.required("library")?;
  let (runs, plans) = reader.resolve(selection, &library)?;

  if runs.is_empty() {
    return Err(SnapshotError::Empty.into());
  }

  let kept = rows_of(&reader.required("runs")?, &runs);
  let rows: Vec<Value> = kept.iter().map(|row| parse(row)).collect();

  if let Some(missing) = runs
    .iter()
    .find(|key| !rows.iter().any(|row| row["key"].as_str() == Some(key.as_str())))
  {
    return Err(SnapshotError::Unknown(missing.clone()).into());
  }

  let now = reader.required("now")?;

  reader.keep("runs", 200, raw(&RunsAnswer { runs: &kept })?);
  reader.keep("now", 200, restrict_now(&now, &runs, &plans, &kept, &rows)?);
  reader.keep("library", 200, restrict_library(&library, &plans)?);
  reader.fetch("meta")?;
  reader.fetch("models")?;

  for plan in &plans {
    reader.plan(plan)?;
  }

  for key in &runs {
    reader.run(key)?;
  }

  reader.diffs(&rows)?;
  let first = &runs[..runs.len().min(COMPARE_RUNS)];

  reader.compare(first)?;

  for (at, a) in first.iter().take(COMPARE_PAIRS).enumerate() {
    for b in first.iter().take(COMPARE_PAIRS).skip(at + 1) {
      reader.compare(&[a.clone(), b.clone()])?;
    }
  }

  reader.artifacts()?;

  Ok(Collected {
    answers: reader.answers.into_values().collect(),
    runs,
  })
}

/// The `runs` answer of a snapshot: the selected rows, each as the API wrote it.
#[derive(Serialize)]
struct RunsAnswer<'a> {
  /// The rows.
  runs: &'a [Box<RawValue>],
}

/// `raw` as a JSON value; `null` for a body that is not JSON.
fn parse(raw: &RawValue) -> Value {
  serde_json::from_str(raw.get()).unwrap_or(Value::Null)
}

impl Reader<'_> {
  /// The selection's run keys and the plans' keys; `library` is the API's whole `library` answer.
  ///
  /// A run named by its whole key is asked for at the path its Run page asks, so that answer is kept and not asked
  /// again; one named by a prefix or a name is not kept.
  fn resolve(&mut self, selection: &Selection, library: &RawValue) -> Result<(Vec<String>, Vec<String>), DashError> {
    match selection {
      Selection::Runs(ids) => {
        let mut keys: Vec<String> = Vec::new();

        for id in ids {
          let path = format!("runs/{}", encode(id));
          let reply = self.peek(&path)?;
          let key = reply
            .as_ref()
            .and_then(|reply| parse(reply)["run"]["key"].as_str().map(str::to_owned))
            .ok_or_else(|| SnapshotError::Unknown(id.clone()))?;

          if let Some(reply) = reply
            && path == format!("runs/{key}")
          {
            self.keep(&path, 200, reply);
          }

          if !keys.contains(&key) {
            keys.push(key);
          }
        }

        Ok((keys, Vec::new()))
      }
      Selection::Plan(name) => {
        let library = parse(library);
        let found: Vec<&Value> = library["plans"].as_array().map_or_default(|plans| {
          plans
            .iter()
            .filter(|plan| {
              plan["pin"].as_str() == Some(name.as_str())
                || plan["plan"].as_str().is_some_and(|key| key.starts_with(name.as_str()))
            })
            .collect()
        });

        let [plan] = found.as_slice() else {
          return Err(SnapshotError::Unknown(name.clone()).into());
        };
        let key = plan["plan"]
          .as_str()
          .ok_or_else(|| SnapshotError::Unknown(name.clone()))?;
        let rows = parse(&self.required(&format!("runs?plan={key}"))?);
        let keys = rows["runs"].as_array().map_or_default(|rows| {
          rows
            .iter()
            .filter_map(|row| row["key"].as_str().map(str::to_owned))
            .collect()
        });

        Ok((keys, vec![key.to_owned()]))
      }
    }
  }

  /// The status and body the API answers `GET /api/{path}` with, asked of its dispatcher as a page's request would be:
  /// the same parse of the request line, the same router, the same bytes.
  fn ask(&self, path: &str) -> Result<(u16, Box<RawValue>), DashError> {
    // One request at a time: the answers share the column store, and a snapshot's requests are many and small.
    if self.cancel.is_cancelled() {
      return Err(DashError::Cancelled);
    }

    let head = format!("GET /api/{path} HTTP/1.1\r\nHost: snapshot\r\n\r\n");
    let request = parse_head(head.as_bytes()).map_err(|error| SnapshotError::Request {
      path: path.to_owned(),
      why: error.to_string(),
    })?;
    let segments = request.path();
    let response = crate::api::get(self.shared, &segments[1..], &request);

    // Every endpoint a snapshot asks answers JSON; a body that is not is kept as `null`.
    let body = String::from_utf8(response.body)
      .ok()
      .and_then(|text| RawValue::from_string(text).ok())
      .map_or_else(|| raw(&Value::Null), Ok)?;

    Ok((response.status, body))
  }

  /// Asks for `path` without keeping the answer: its body when it answers 200, `None` for 404, and a failure for any
  /// other status.
  fn peek(&self, path: &str) -> Result<Option<Box<RawValue>>, DashError> {
    let (status, body) = self.ask(path)?;

    match status {
      200 => Ok(Some(body)),
      404 => Ok(None),
      status => Err(refused(path, status, &body)),
    }
  }

  /// Asks for `path` without keeping the answer, and requires a 200.
  fn required(&self, path: &str) -> Result<Box<RawValue>, DashError> {
    self.peek(path)?.ok_or_else(|| {
      SnapshotError::Answer {
        path: path.to_owned(),
        status: 404,
        message: "nothing is there".to_owned(),
      }
      .into()
    })
  }

  /// Stores an answer under `path`.
  fn keep(&mut self, path: &str, status: u16, body: Box<RawValue>) {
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
  fn fetch(&mut self, path: &str) -> Result<u16, DashError> {
    if let Some(kept) = self.answers.get(path) {
      return Ok(kept.status);
    }

    let (status, body) = self.ask(path)?;

    if !matches!(status, 200 | 404) {
      return Err(refused(path, status, &body));
    }

    self.keep(path, status, body);

    Ok(status)
  }

  /// [`Reader::fetch`], with the body of a 200 read as JSON for the caller to look into.
  fn read(&mut self, path: &str) -> Result<Option<Value>, DashError> {
    if self.fetch(path)? != 200 {
      return Ok(None);
    }

    Ok(self.answers.get(path).map(|answer| parse(&answer.body)))
  }

  /// [`Reader::read`], leaving out an answer that is not a 200 or a 404.
  fn maybe(&mut self, path: &str) -> Result<Option<Value>, DashError> {
    tolerant(self.read(path))
  }

  /// [`Reader::fetch`], leaving out an answer that is not a 200 or a 404; the body is not read.
  fn maybe_keep(&mut self, path: &str) -> Result<(), DashError> {
    match self.fetch(path) {
      Ok(_) | Err(DashError::Snapshot(SnapshotError::Answer { .. })) => Ok(()),
      Err(error) => Err(error),
    }
  }

  /// A plan's matrix for every metric and role the page offers, each held-out gallery too, and its artifact.
  fn plan(&mut self, plan: &str) -> Result<(), DashError> {
    for metric in METRICS {
      self.maybe_keep(&format!("matrix?plan={plan}&metric={metric}&role=validation"))?;

      let held_out = format!("matrix?plan={plan}&metric={metric}&role=held_out");
      let labels: Vec<String> = self
        .maybe(&held_out)?
        .and_then(|reply| reply["labels"].as_array().cloned())
        .unwrap_or_default()
        .iter()
        .filter_map(|label| label.as_str().map(str::to_owned))
        .collect();

      for label in labels {
        self.maybe_keep(&format!("{held_out}&label={}", encode(&label)))?;
      }
    }

    self.maybe_keep(&format!("artifacts/{plan}"))?;

    Ok(())
  }

  /// Everything the Run page, the Now page and the Checkpoints tab ask of one run.
  fn run(&mut self, key: &str) -> Result<(), DashError> {
    let base = format!("runs/{key}");

    self.maybe_keep(&base)?;
    self.events(key, RUN_KINDS)?;
    self.events(key, "score,selection,state")?;

    self.maybe_keep(&format!("{base}/cards"))?;
    self.maybe_keep(&format!("{base}/cards?purpose=selection"))?;
    self.maybe_keep(&format!("{base}/report"))?;
    self.maybe_keep(&format!("{base}/system?px={PX}"))?;
    self.maybe_keep(&format!("{base}/lineage"))?;
    self.maybe_keep(&format!("{base}/verify"))?;

    let loss = self.maybe(&format!("{base}/series?names=loss/total&x=units&px={PX}"))?;
    let names: Vec<String> = loss
      .and_then(|reply| reply["names"].as_array().cloned())
      .unwrap_or_default()
      .iter()
      .filter_map(|name| name.as_str().map(encode))
      .collect();

    if !names.is_empty() {
      for axis in ["units", "epochs", "time"] {
        self.maybe_keep(&format!("{base}/series?names={}&x={axis}&px={PX}", names.join(",")))?;
      }
    }

    Ok(())
  }

  /// A run's journal lines of `kinds`, page by page.
  fn events(&mut self, key: &str, kinds: &str) -> Result<(), DashError> {
    let path = format!("runs/{key}/events?kinds={kinds}");
    let mut next = self.maybe(&path)?.and_then(|page| page["next"].as_u64());

    while let Some(after) = next {
      next = self
        .maybe(&format!("{path}&after={after}"))?
        .and_then(|page| page["next"].as_u64());
    }

    Ok(())
  }

  /// The artifacts the answers name, so each provenance chip opens a page: every 64-digit key found in the answers,
  /// then the inputs of those, and the inputs of those inputs, at most [`MOST_ARTIFACTS`] in all.
  fn artifacts(&mut self) -> Result<(), DashError> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut round: BTreeSet<String> = BTreeSet::new();

    for answer in self.answers.values() {
      keys_in(answer.body.get(), &mut round);
    }

    for _ in 0..2 {
      let mut found: BTreeSet<String> = BTreeSet::new();

      for key in std::mem::take(&mut round) {
        if seen.len() >= MOST_ARTIFACTS || !seen.insert(key.clone()) {
          continue;
        }

        let path = format!("artifacts/{key}");

        if let Some(reply) = self.maybe(&path)? {
          // The inputs of what was found are the next round's.
          if let Some(inputs) = reply["recipe"]["inputs"].as_array() {
            found.extend(inputs.iter().filter_map(|input| input.as_str().map(str::to_owned)));
          }
        } else {
          // Not an artifact (a content hash, say): a page that asks is told it is not here.
          self.answers.remove(&path);
        }
      }

      round = found;
    }

    Ok(())
  }
}

/// The failure of an answer of `status` to `path`, with the API's words.
fn refused(path: &str, status: u16, body: &RawValue) -> DashError {
  SnapshotError::Answer {
    path: path.to_owned(),
    status,
    message: parse(body)["error"].as_str().unwrap_or_default().to_owned(),
  }
  .into()
}

/// `result`, with an answer the API refused (neither a 200 nor a 404) read as none.
fn tolerant<T>(result: Result<Option<T>, DashError>) -> Result<Option<T>, DashError> {
  match result {
    Err(DashError::Snapshot(SnapshotError::Answer { .. })) => Ok(None),
    other => other,
  }
}

#[cfg(test)]
mod tests {
  use super::encode;

  #[test]
  fn a_path_segment_is_encoded_as_a_browser_writes_it() {
    assert_eq!(encode("loss/total"), "loss%2Ftotal");
    assert_eq!(encode("a-b_c.d~e"), "a-b_c.d~e");
    assert_eq!(encode("é"), "%C3%A9");
  }
}
