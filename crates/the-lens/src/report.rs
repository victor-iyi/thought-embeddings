//! `lens.report`: the five property cards, the probes, the semantic structure and the falsifiability checklist of one
//! role of a run's space, in one file.
//!
//! ```text
//! report.json   { schema, embeddings, labels, role, protocol, presentation, properties: [Property],
//!                 probes: [Probe], semantic: Rsa|null, falsifiability: { run: [..], not_run: [..] } }
//! ```

use serde::{Deserialize, Serialize};
use the_store::{Artifact, Cancel, Determinism, Key, Outcome, Recipe, Store, producer};

use crate::LensError;
use crate::files::{read_json, write_json};
use crate::probes::{FloorFeatures, Probe, probes, subject_probe};
use crate::properties::{
  ArmRun, Decodability, Falsifiability, InvarianceInputs, Property, compositionality, decodability, device_agnosticism,
  subject_invariance,
};
use crate::rsa::{Rsa, TargetVectors, rsa};
use crate::space::Space;

/// The report's kind.
pub const REPORT_KIND: &str = "lens.report";

/// The schema `report.json` names.
pub const REPORT_SCHEMA: &str = "the.lens.report/1";

/// The version of the report's producer.
pub const REPORT_VERSION: u32 = 1;

/// `report.json`.
const FILE: &str = "report.json";

// A report is five cards, a handful of probes and one RSA: kilobytes. The cap refuses a file that is not one.
/// The most bytes [`report_bytes`] reads.
pub const MAX_REPORT_BYTES: u64 = 16 << 20;

/// What a report reads beside the space: facts of the run that are not in its rows.
#[derive(Clone, Debug, Default)]
pub struct RunFacts {
  /// The run's protocol (`loso`, `hold_out_groups`, `hold_out_stimuli`).
  pub protocol: String,
  /// The montage names of the neural streams the run read.
  pub montages: Vec<String>,
  /// Decodability from the run's held-out report.
  pub decodability: Decodability,
  /// The run's held-out report artifact, when there is one.
  pub scorecards: Option<Key>,
  /// The control arms run against this result: finished, with a held-out report, under the same protocol and
  /// held-out set.
  pub arms: Vec<ArmRun>,
  /// The target space, for the semantic structure; its artifact's key beside it.
  pub targets: Option<(Key, TargetVectors)>,
  /// Brain-free features of every row, for the probes' floors.
  pub floor: Option<FloorFeatures>,
}

/// The report of one role of a space.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Report {
  /// [`REPORT_SCHEMA`].
  pub schema: String,
  /// The `train.embeddings` artifact.
  pub embeddings: Key,
  /// The `lens.labels` artifact.
  pub labels: Key,
  /// The role read; `null` for every row.
  pub role: Option<String>,
  /// The run's protocol.
  pub protocol: String,
  /// The presentation of the run's reader galleries, as its scorecard names it.
  pub presentation: Option<String>,
  /// The five property cards.
  pub properties: Vec<Property>,
  /// The probes.
  pub probes: Vec<Probe>,
  /// The semantic structure; `null` without a target space.
  pub semantic: Option<Rsa>,
  /// The floors and control arms run and not run.
  pub falsifiability: Falsifiability,
}

/// The recipe of the report of `space`'s rows of `role` with `facts`: keyed on the embeddings, the labels, the
/// scorecards and targets read, and the facts that are not artifacts (protocol, montages, arms).
///
/// # Errors
///
/// [`LensError::Store`] when the parameters do not serialise.
///
/// # Examples
///
/// ```
/// use the_lens::report::{REPORT_KIND, RunFacts, report_recipe};
/// use the_store::Key;
///
/// let recipe = report_recipe(Key::from_bytes([1; 32]), Key::from_bytes([2; 32]), Some("test"), &RunFacts::default())?;
/// assert_eq!(recipe.kind, REPORT_KIND);
/// # Ok::<(), the_lens::LensError>(())
/// ```
pub fn report_recipe(embeddings: Key, labels: Key, role: Option<&str>, facts: &RunFacts) -> Result<Recipe, LensError> {
  let recipe = Recipe::new(REPORT_KIND, producer!("the-lens/report", REPORT_VERSION))
    .params(&serde_json::json!({
      "role": role,
      "protocol": facts.protocol,
      "montages": facts.montages,
      "arms": facts.arms,
      "floor": facts.floor.as_ref().map(|floor| (&floor.name, floor.values.digest())),
    }))?
    .input(embeddings)
    .input(labels);

  Ok(
    recipe
      .inputs(facts.scorecards)
      .inputs(facts.targets.as_ref().map(|(key, _)| *key)),
  )
}

/// The report of `space`'s rows of `role`: found in the store, or computed and stored.
///
/// # Errors
///
/// [`LensError::NotApplicable`] when the role has no rows; [`LensError::Cancelled`] when `cancel` fires; the store's
/// and Verdict's errors.
///
/// # Examples
///
/// ```
/// # use the_lens::report::{RunFacts, report};
/// # use the_lens::space::Space;
/// # fn demo(store: &the_store::Store, space: &Space) -> Result<(), the_lens::LensError> {
/// let (found, _) = report(store, space, Some("test"), &RunFacts::default(), &the_store::Cancel::new())?;
/// assert_eq!(found.properties.len(), 5);
/// # Ok(())
/// # }
/// ```
pub fn report(
  store: &Store,
  space: &Space,
  role: Option<&str>,
  facts: &RunFacts,
  cancel: &Cancel,
) -> Result<(Report, Outcome), LensError> {
  let recipe = report_recipe(space.embeddings, space.labels_key, role, facts)?;

  // The work runs inside the store's producer, under the key's lock: a second caller of the same recipe waits for
  // this one and finds its artifact instead of computing it again.
  let mut made: Option<Report> = None;
  let mut failed: Option<LensError> = None;

  let (artifact, outcome) = store
    .get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
      let built = match build(space, role, facts, cancel) {
        Ok(built) => built,
        Err(error) => {
          let reason = error.to_string();
          failed = Some(error);

          return Err(reason.into());
        }
      };
      let entries = vec![write_json(dir, FILE, &built)?];
      made = Some(built);

      Ok(entries)
    })
    .map_err(|error| failed.take().unwrap_or_else(|| error.into()))?;

  let found = match made {
    Some(found) => found,
    None => read_report(&artifact)?,
  };

  Ok((found, outcome))
}

/// Computes the report of `space`'s rows of `role`, storing nothing.
///
/// # Errors
///
/// As [`report`].
pub fn build(space: &Space, role: Option<&str>, facts: &RunFacts, cancel: &Cancel) -> Result<Report, LensError> {
  let rows = space.rows_of(role);

  if rows.is_empty() {
    return Err(LensError::NotApplicable(format!(
      "no row of role {}",
      role.unwrap_or("any")
    )));
  }

  let basis = format!(
    "role {}; {} rows; protocol {}",
    role.unwrap_or("every role"),
    rows.len(),
    facts.protocol
  );
  let probes = probes(space, &rows, role, facts.floor.as_ref(), cancel)?;
  let subject = subject_probe(space, &rows, cancel);
  let subject = match &subject {
    Ok(probe) => Ok(probe),
    Err(LensError::NotApplicable(reason)) => Err(reason.clone()),
    Err(LensError::Cancelled) => return Err(LensError::Cancelled),
    Err(other) => Err(other.to_string()),
  };

  let invariance = subject_invariance(&InvarianceInputs {
    protocol: &facts.protocol,
    role,
    probe: subject,
    variance: variance(space, &rows),
    decodability: &facts.decodability,
  });

  let semantic = match &facts.targets {
    Some((_, targets)) => match rsa(space, &rows, role, targets, cancel) {
      Ok(found) => Some(found),
      Err(LensError::NotApplicable(_)) => None,
      Err(error) => return Err(error),
    },
    None => None,
  };

  Ok(Report {
    schema: REPORT_SCHEMA.to_owned(),
    embeddings: space.embeddings,
    labels: space.labels_key,
    role: role.map(str::to_owned),
    protocol: facts.protocol.clone(),
    presentation: facts.decodability.presentation.clone(),
    properties: vec![
      invariance,
      compositionality(&basis),
      device_agnosticism(&facts.montages, &basis),
      decodability(&facts.decodability, &basis),
      falsifiability_card(&basis),
    ],
    probes,
    semantic,
    falsifiability: Falsifiability::of(&facts.decodability, &facts.arms),
  })
}

/// The falsifiability card: a pointer to the checklist, never a pass or a fail.
fn falsifiability_card(basis: &str) -> Property {
  Property {
    name: "falsifiability".to_owned(),
    status: crate::properties::Status::Untestable,
    measure: "a checklist of floors and control arms run and not run".to_owned(),
    value: None,
    ci: None,
    chance: None,
    basis: basis.to_owned(),
    note: "read the report's falsifiability checklist: a property is falsifiable by the controls run".to_owned(),
  }
}

/// The total variance (the trace of the covariance) of `rows` of `space` over their mean squared norm, summed in row
/// order; 0 for rows of no length.
fn variance(space: &Space, rows: &[usize]) -> f64 {
  let values = space.gather(rows);
  let dim = space.dim;
  let count = crate::as_f64(rows.len());

  let total: f64 = (0..dim)
    .map(|column| {
      let column_values = values.iter().skip(column).step_by(dim);
      let mean = column_values.clone().sum::<f64>() / count;

      column_values.map(|value| (value - mean).powi(2)).sum::<f64>() / count
    })
    .sum();
  let norm = values.iter().map(|value| value * value).sum::<f64>() / count;

  if norm > 0.0 { total / norm } else { 0.0 }
}

/// The report a stored `lens.report` holds.
///
/// # Errors
///
/// [`LensError::Malformed`] for another schema, and the errors of reading the file.
///
/// # Examples
///
/// See [`report`].
pub fn read_report(artifact: &Artifact) -> Result<Report, LensError> {
  let found: Report = read_json(artifact, FILE)?;

  if found.schema != REPORT_SCHEMA {
    return Err(LensError::Malformed {
      key: artifact.key(),
      kind: REPORT_KIND,
      reason: format!("schema {} is not {REPORT_SCHEMA}", found.schema),
    });
  }

  Ok(found)
}

/// `report.json` of a stored `lens.report`, as stored, for a reader that serves it unparsed.
///
/// # Errors
///
/// [`LensError::Malformed`] for a file past [`MAX_REPORT_BYTES`], [`LensError::Io`] when it does not read, and the
/// store's error for a path that is not the artifact's.
///
/// # Examples
///
/// ```
/// # use the_lens::report::{RunFacts, report, report_bytes, report_recipe};
/// # use the_lens::space::Space;
/// # fn demo(store: &the_store::Store, space: &Space) -> Result<(), the_lens::LensError> {
/// report(store, space, Some("test"), &RunFacts::default(), &the_store::Cancel::new())?;
/// let key = report_recipe(space.embeddings, space.labels_key, Some("test"), &RunFacts::default())?.key();
/// let artifact = store.get(&key)?.ok_or(the_lens::LensError::NotApplicable("gone".into()))?;
///
/// assert!(report_bytes(&artifact)?.starts_with(b"{"));
/// # Ok(())
/// # }
/// ```
pub fn report_bytes(artifact: &Artifact) -> Result<Vec<u8>, LensError> {
  use std::io::Read as _;

  let path = artifact.path(FILE)?;
  let io = |source| LensError::Io {
    path: path.clone(),
    source,
  };
  let mut bytes = Vec::new();

  std::fs::File::open(&path)
    .map_err(io)?
    .take(MAX_REPORT_BYTES + 1)
    .read_to_end(&mut bytes)
    .map_err(io)?;

  if bytes.len() as u64 > MAX_REPORT_BYTES {
    return Err(LensError::Malformed {
      key: artifact.key(),
      kind: REPORT_KIND,
      reason: format!("{FILE} is larger than {MAX_REPORT_BYTES} bytes"),
    });
  }

  Ok(bytes)
}
