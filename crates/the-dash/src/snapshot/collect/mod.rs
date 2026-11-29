//! What a snapshot holds: the answers of the API to every request the pages make of the selected runs, each asked of
//! the API's own dispatcher in this process and kept as the bytes a server would have sent.

mod ask;
mod compare;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::Arc;

use serde::Serialize;
use serde_json::Value;
use serde_json::value::RawValue;
use the_store::Cancel;

use super::restrict::{keys_in, raw, restrict_library, restrict_now, rows_of};
use super::{Selection, SnapshotError};
use crate::error::DashError;
use crate::http::Shared;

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

/// How a snapshot asks the API.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Asking {
  /// On the caller's thread, one request at a time, each view built there: for a caller on a pool's thread, which
  /// may not wait on the runtime.
  Here,
  /// On the runtime, as a server's routes answer, plans and runs [`FAN_OUT`](crate::api::FAN_OUT) at a time.
  Runtime,
}

/// Asks the API and keeps the answers a page will ask for again.
struct Reader<'a> {
  /// What the API reads: the store, the host, the registry, the tier's claims.
  shared: &'a Arc<Shared>,
  /// Whether the caller gave up.
  cancel: &'a Cancel,
  /// How it asks.
  asking: Asking,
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
pub(super) async fn collect(
  shared: Arc<Shared>,
  selection: Selection,
  cancel: Cancel,
  asking: Asking,
) -> Result<Collected, DashError> {
  let (shared, selection, cancel) = (&shared, &selection, &cancel);
  let mut reader = Reader {
    shared,
    cancel,
    asking,
    answers: BTreeMap::new(),
    compared: BTreeSet::new(),
  };

  // `runs`, `now` and `library` are kept cut down to the selection, so they are asked for without being kept.
  let library = reader.required("library").await?;
  let (runs, plans) = reader.resolve(selection, &library).await?;

  if runs.is_empty() {
    return Err(SnapshotError::Empty.into());
  }

  let kept = rows_of(&reader.required("runs").await?, &runs);
  let rows: Vec<Value> = kept.iter().map(|row| parse(row)).collect();

  if let Some(missing) = runs
    .iter()
    .find(|key| !rows.iter().any(|row| row["key"].as_str() == Some(key.as_str())))
  {
    return Err(SnapshotError::Unknown(missing.clone()).into());
  }

  let now = reader.required("now").await?;

  reader.keep("runs", 200, raw(&RunsAnswer { runs: &kept })?);
  reader.keep("now", 200, restrict_now(&now, &runs, &plans, &kept, &rows)?);
  reader.keep("library", 200, restrict_library(&library, &plans)?);
  reader.fetch("meta").await?;
  reader.fetch("models").await?;

  reader.plans_and_runs(&plans, &runs).await?;

  reader.diffs(&rows).await?;
  let first = &runs[..runs.len().min(COMPARE_RUNS)];

  reader.compare(first).await?;

  for (at, a) in first.iter().take(COMPARE_PAIRS).enumerate() {
    for b in first.iter().take(COMPARE_PAIRS).skip(at + 1) {
      reader.compare(&[a.clone(), b.clone()]).await?;
    }
  }

  reader.artifacts().await?;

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
pub(super) fn parse(raw: &RawValue) -> Value {
  serde_json::from_str(raw.get()).unwrap_or(Value::Null)
}

impl Reader<'_> {
  /// The selection's run keys and the plans' keys; `library` is the API's whole `library` answer.
  ///
  /// A run named by its whole key is asked for at the path its Run page asks, so that answer is kept and not asked
  /// again; one named by a prefix or a name is not kept.
  async fn resolve(
    &mut self,
    selection: &Selection,
    library: &RawValue,
  ) -> Result<(Vec<String>, Vec<String>), DashError> {
    match selection {
      Selection::Runs(ids) => {
        let mut keys: Vec<String> = Vec::new();

        for id in ids {
          let path = format!("runs/{}", encode(id));
          let reply = self.peek(&path).await?;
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
        let rows = parse(&self.required(&format!("runs?plan={key}")).await?);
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

  /// A plan's matrix for every metric and role the page offers, each held-out gallery too, and its artifact.
  async fn plan(&mut self, plan: &str) -> Result<(), DashError> {
    for metric in METRICS {
      self
        .maybe_keep(&format!("matrix?plan={plan}&metric={metric}&role=validation"))
        .await?;

      let held_out = format!("matrix?plan={plan}&metric={metric}&role=held_out");
      let labels: Vec<String> = self
        .maybe(&held_out)
        .await?
        .and_then(|reply| reply["labels"].as_array().cloned())
        .unwrap_or_default()
        .iter()
        .filter_map(|label| label.as_str().map(str::to_owned))
        .collect();

      for label in labels {
        self.maybe_keep(&format!("{held_out}&label={}", encode(&label))).await?;
      }
    }

    self.maybe_keep(&format!("artifacts/{plan}")).await?;

    Ok(())
  }

  /// Everything the Run page, the Now page and the Checkpoints tab ask of one run.
  async fn run(&mut self, key: &str) -> Result<(), DashError> {
    let base = format!("runs/{key}");

    self.maybe_keep(&base).await?;
    self.events(key, RUN_KINDS).await?;
    self.events(key, "score,selection,state").await?;

    self.maybe_keep(&format!("{base}/cards")).await?;
    self.maybe_keep(&format!("{base}/cards?purpose=selection")).await?;
    self.maybe_keep(&format!("{base}/report")).await?;
    self.maybe_keep(&format!("{base}/system?px={PX}")).await?;
    self.maybe_keep(&format!("{base}/lineage")).await?;
    self.maybe_keep(&format!("{base}/verify")).await?;

    let loss = self
      .maybe(&format!("{base}/series?names=loss/total&x=units&px={PX}"))
      .await?;
    let names: Vec<String> = loss
      .and_then(|reply| reply["names"].as_array().cloned())
      .unwrap_or_default()
      .iter()
      .filter_map(|name| name.as_str().map(encode))
      .collect();

    if !names.is_empty() {
      for axis in ["units", "epochs", "time"] {
        self
          .maybe_keep(&format!("{base}/series?names={}&x={axis}&px={PX}", names.join(",")))
          .await?;
      }
    }

    Ok(())
  }

  /// A run's journal lines of `kinds`, page by page.
  async fn events(&mut self, key: &str, kinds: &str) -> Result<(), DashError> {
    let path = format!("runs/{key}/events?kinds={kinds}");
    let mut next = self.maybe(&path).await?.and_then(|page| page["next"].as_u64());

    while let Some(after) = next {
      next = self
        .maybe(&format!("{path}&after={after}"))
        .await?
        .and_then(|page| page["next"].as_u64());
    }

    Ok(())
  }

  /// The artifacts the answers name, so each provenance chip opens a page: every 64-digit key found in the answers,
  /// then the inputs of those, and the inputs of those inputs, at most [`MOST_ARTIFACTS`] in all.
  async fn artifacts(&mut self) -> Result<(), DashError> {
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

        if let Some(reply) = self.maybe(&path).await? {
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
pub(super) fn refused(path: &str, status: u16, body: &RawValue) -> DashError {
  SnapshotError::Answer {
    path: path.to_owned(),
    status,
    message: parse(body)["error"].as_str().unwrap_or_default().to_owned(),
  }
  .into()
}

/// `result`, with an answer the API refused (neither a 200 nor a 404) read as none.
pub(super) fn tolerant<T>(result: Result<Option<T>, DashError>) -> Result<Option<T>, DashError> {
  match result {
    Err(DashError::Snapshot(SnapshotError::Answer { .. })) => Ok(None),
    other => other,
  }
}

#[cfg(test)]
pub(super) mod tests {
  use std::sync::Mutex;
  use std::time::Duration;

  use super::encode;

  /// The runs whose requests the tests slow down, so that the indices after them finish first.
  pub(in crate::snapshot) static DELAYED: Mutex<Vec<String>> = Mutex::new(Vec::new());

  /// How long a slowed request waits.
  const DELAY: Duration = Duration::from_millis(20);

  /// Waits before asking `path` when it names a run in [`DELAYED`].
  pub(in crate::snapshot) async fn delay(path: &str) {
    let slowed = crate::locked(&DELAYED).iter().any(|run| path.contains(run.as_str()));

    if slowed {
      tokio::time::sleep(DELAY).await;
    }
  }

  #[test]
  fn a_path_segment_is_encoded_as_a_browser_writes_it() {
    assert_eq!(encode("loss/total"), "loss%2Ftotal");
    assert_eq!(encode("a-b_c.d~e"), "a-b_c.d~e");
    assert_eq!(encode("é"), "%C3%A9");
  }
}
