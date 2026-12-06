//! The `text.parity` artifact: a text encoder's gate against a `PyTorch` reference, every difference recorded.
//!
//! The gate verifies every file's size and SHA-256, builds the encoder as the registry entry claims it, checks the
//! load, compares the token ids of every text under every prefix, compares the hidden states and pooled vectors on
//! the reference's batches in f64 and f32, and runs the four negative controls in f64. It records everything,
//! passed or not, in `parity.json`; a run's card cites the record's key.

mod compare;
mod reference;

use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;
use the_compute::{Backend, Compute, FloatKind, NUMERICS_EPOCH};
use the_hub::ModelEntry;
use the_hub::source::{ModelSpec, Prefixes};
use the_store::{Artifact, Cancel, Determinism, Outcome, Producer, Recipe, Store, write_file};
use tracing::info;

use crate::TextError;
use crate::bert::Defect;
use crate::encoder::{open_bert, spec};
use crate::load::{LoadReport, ModelFiles};
use crate::tokenize::TextTokenizer;

pub use compare::{BatchDiff, Control, compare_batch, max_abs, run_batch};
pub use reference::{RefBatch, RefPrefix, Reference};

/// The version of the `text.parity` producer; bumped when the gate checks or records something else.
pub const PARITY_VERSION: u32 = 1;

/// The record's file.
pub const PARITY_FILE: &str = "parity.json";

/// The bounds the gate holds an encoder to.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tolerances {
  /// The largest f64 hidden-state difference.
  pub hidden_f64: f64,
  /// The largest f64 pooled difference.
  pub pooled_f64: f64,
  /// The largest f32 pooled difference.
  pub pooled_f32: f64,
  /// The f32 hidden-state difference allowed, as a multiple of the reference's own eager-against-SDPA difference.
  pub hidden_f32_over_sdpa: f64,
  /// How many times the f64 hidden tolerance each negative control must miss the reference by.
  pub control_factor: f64,
}

// f64 runs agree with PyTorch to about 5e-15 on the tiny fixtures and f32 pooled vectors to about 1e-7, so these
// leave room for a deep model's accumulated error while a real defect (1e-4 and up) is still caught a thousand times
// over.
/// The gate's bounds.
pub const TOLERANCES: Tolerances = Tolerances {
  hidden_f64: 1e-9,
  pooled_f64: 1e-10,
  pooled_f32: 1e-5,
  hidden_f32_over_sdpa: 10.0,
  control_factor: 1000.0,
};

/// Everything a gate measured, and whether it passed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParityReport {
  /// The entry.
  pub model: String,
  /// The commit the reference and the files are.
  pub revision: String,
  /// The bounds applied.
  pub tolerances: Tolerances,
  /// The number of files whose size and SHA-256 were checked.
  pub files_verified: usize,
  /// The load in f64.
  pub load_f64: LoadReport,
  /// The load in f32.
  pub load_f32: LoadReport,
  /// The number of texts whose ids were compared, per prefix.
  pub texts: usize,
  /// The texts (by index and prefix name) whose ids differ.
  pub token_mismatches: Vec<(usize, String)>,
  /// Each batch's differences.
  pub batches: Vec<BatchDiff>,
  /// The reference's eager-against-SDPA difference in f32.
  pub sdpa_f32: f64,
  /// The negative controls.
  pub controls: Vec<Control>,
  /// What failed; empty when the gate passed.
  pub failures: Vec<String>,
}

impl ParityReport {
  /// Whether every check held.
  #[must_use]
  pub fn passed(&self) -> bool {
    self.failures.is_empty()
  }
}

/// A `text.parity` artifact in the store.
#[derive(Debug)]
pub struct StoredParity {
  /// The artifact.
  pub artifact: Artifact,
  /// Whether it was made now or found.
  pub outcome: Outcome,
  /// The record.
  pub report: ParityReport,
}

/// Runs (or finds) the parity gate of `entry` against the reference at `reference`, on `compute`.
///
/// The record is keyed by the numerics epoch, the model files' keys, the spec and the reference's BLAKE3. A gate
/// that fails is recorded too: [`ParityReport::failures`] says why.
///
/// # Errors
///
/// [`TextError::NotFetched`] when a model file is not in the store, [`TextError::Hub`] when a stored file is not the
/// one the registry names, [`TextError::Reference`] when the reference is malformed or names another revision or
/// length, [`TextError::Unsupported`] for an entry that is not a BERT-family encoder or a `compute` that is not
/// Flex, and
/// [`TextError::Cancelled`] when `cancel` fires.
pub fn parity(
  store: &Store,
  entry: &ModelEntry,
  reference: &Path,
  compute: &Compute,
  cancel: &Cancel,
) -> Result<StoredParity, TextError> {
  if !matches!(entry.spec, ModelSpec::TextEncoder { .. }) {
    return Err(TextError::Unsupported {
      name: entry.name.clone(),
      reason: "the parity gate runs a BERT-family encoder".to_owned(),
    });
  }

  // The key names no device, so a run on another backend would store its numbers under a Flex run's key.
  if compute.identity().id.backend != Backend::Flex {
    return Err(TextError::Unsupported {
      name: entry.name.clone(),
      reason: format!(
        "the parity gate is computed on Flex, since its key names no device; {} was given",
        compute.identity().id
      ),
    });
  }

  let recipe = Recipe::new(
    "text.parity",
    Producer::with_closure("the-text/parity", PARITY_VERSION.to_string(), NUMERICS_EPOCH),
  )
  .inputs(ModelFiles::keys_of(entry)?.into_iter().map(|(_, key)| key))
  .input(store.fingerprint(reference)?)
  .params(&json!({"spec": spec(entry)?}))?;

  let (artifact, outcome) = store.get_or_create_prehashed(&recipe, Determinism::Recipe, |dir| {
    let report = gate(store, entry, reference, compute, cancel)?;

    Ok(vec![write_file(
      dir,
      PARITY_FILE,
      &serde_json::to_vec_pretty(&report)?,
    )?])
  })?;

  let path = artifact.path(PARITY_FILE)?;
  let bytes = std::fs::read(&path).map_err(|source| TextError::io(&path, source))?;
  let report: ParityReport = serde_json::from_slice(&bytes).map_err(|source| TextError::Json { path, source })?;

  info!(model = %entry.name, passed = report.passed(), ?outcome, failures = ?report.failures, "text parity");

  Ok(StoredParity {
    artifact,
    outcome,
    report,
  })
}

/// The gate itself: every check, every difference.
fn gate(
  store: &Store,
  entry: &ModelEntry,
  path: &Path,
  compute: &Compute,
  cancel: &Cancel,
) -> Result<ParityReport, TextError> {
  let ModelSpec::TextEncoder {
    max_length,
    pooling,
    prefixes,
    ..
  } = &entry.spec
  else {
    return Err(TextError::Unsupported {
      name: entry.name.clone(),
      reason: "the parity gate runs a BERT-family encoder".to_owned(),
    });
  };

  let reference = Reference::open(path)?;
  let bad = |reason: String| TextError::Reference {
    path: path.to_owned(),
    reason,
  };

  if reference.revision != entry.source.revision.to_string() {
    return Err(bad(format!(
      "it ran revision {}, the registry pins {}",
      reference.revision, entry.source.revision
    )));
  }

  if reference.max_length != *max_length as usize {
    return Err(bad(format!(
      "it truncates at {}, the registry at {max_length}",
      reference.max_length
    )));
  }

  // 1. Every file is the one the registry names.
  let verified = the_hub::verify(store, entry, cancel)?;
  verified.require_complete()?;

  let files = ModelFiles::open(store, entry)?;
  let mut failures = Vec::new();

  // 2. The loads, in both dtypes (each checks itself and fails the gate with an error).
  let (module_f64, tokenizer, load_f64) = open_bert(entry, &files, compute, FloatKind::F64, Defect::None)?;
  let (module_f32, _, load_f32) = open_bert(entry, &files, compute, FloatKind::F32, Defect::None)?;

  // 3. The ids of every text under every prefix the entry names.
  let token_mismatches = token_mismatches(&reference, prefixes, &tokenizer, &mut failures)?;

  // 4. The batches: a mask bug shows only with padding, a truncation bug only at the limit.
  let prefix = crate::encoder::prefix(entry);
  let batches = reference
    .batches
    .par_iter()
    .enumerate()
    .map(|(number, batch)| {
      cancel.check()?;

      compare_batch(
        number,
        batch,
        &reference.texts,
        &prefix,
        &tokenizer,
        &module_f64,
        &module_f32,
        compute,
        *pooling,
      )
    })
    .collect::<Result<Vec<_>, TextError>>()?;

  if !batches.iter().any(|diff| diff.padded) || !batches.iter().any(|diff| !diff.padded) {
    failures.push("the reference needs a padded batch and an unpadded one".to_owned());
  }

  if !batches.iter().any(|diff| diff.longest == reference.max_length) {
    failures.push(format!(
      "no text of the reference reaches the {} tokens it is truncated at",
      reference.max_length
    ));
  }

  failures.extend(compare::failures(&batches, reference.sdpa_f32));

  // The batch comparisons are done: free both modules before the controls build theirs.
  drop(module_f64);
  drop(module_f32);

  // 5. The negative controls, in f64, on the first padded batch.
  let controls = match reference.batches.iter().zip(&batches).find(|(_, diff)| diff.padded) {
    Some((batch, _)) => compare::controls(entry, &files, compute, batch, *pooling, cancel)?,
    None => Vec::new(),
  };

  failures.extend(controls.iter().filter(|control| !control.passed).map(|control| {
    format!(
      "the {} control missed the reference by only {:.3e}",
      control.defect, control.hidden_f64
    )
  }));

  Ok(ParityReport {
    model: entry.name.clone(),
    revision: entry.source.revision.to_string(),
    tolerances: TOLERANCES,
    files_verified: verified.files.len(),
    load_f64,
    load_f32,
    texts: reference.texts.len(),
    token_mismatches,
    batches,
    sdpa_f32: reference.sdpa_f32,
    controls,
    failures,
  })
}

/// The texts (by index and prefix name) whose ids under each prefix the entry names differ from the reference's.
///
/// A prefix the reference lacks is a failure; a prefix it gives another text for is an error, since the reference
/// was then made for another entry.
fn token_mismatches(
  reference: &Reference,
  prefixes: &Prefixes,
  tokenizer: &TextTokenizer,
  failures: &mut Vec<String>,
) -> Result<Vec<(usize, String)>, TextError> {
  let mut mismatches = Vec::new();

  for (name, wanted) in [("query", &prefixes.query), ("passage", &prefixes.passage)] {
    if wanted.is_empty() {
      continue;
    }

    let Some(RefPrefix { value, rows, .. }) = reference.prefixes.iter().find(|prefix| prefix.name == name) else {
      failures.push(format!("the reference has no ids under the {name} prefix"));
      continue;
    };

    if value != wanted {
      return Err(TextError::Reference {
        path: reference.path.clone(),
        reason: format!("its {name} prefix is {value:?}, the registry's {wanted:?}"),
      });
    }

    let differ = reference
      .texts
      .par_iter()
      .zip(rows)
      .map(|(text, expected)| {
        let ids = tokenizer.encode(&format!("{value}{text}"))?.ids;

        Ok(ids.len() != expected.len() || ids.iter().zip(expected).any(|(&id, &want)| i64::from(id) != want))
      })
      .collect::<Result<Vec<bool>, TextError>>()?;

    mismatches.extend(
      differ
        .iter()
        .enumerate()
        .filter(|&(_, &differs)| differs)
        .map(|(index, _)| (index, name.to_owned())),
    );
  }

  if !mismatches.is_empty() {
    failures.push(format!("{} text(s) tokenise differently", mismatches.len()));
  }

  Ok(mismatches)
}
