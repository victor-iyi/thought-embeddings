//! One subject's sums over its epochs, stored once as a `view.fit_partial` artifact: what a per-subject fit takes as
//! each group's total, so a subject that trains in many folds is summed once.
//!
//! `n` is `channels` for [`Moments::Channel`] and `channels^2` for [`Moments::Covariance`].
//!
//! | File | Shape, dtype | What |
//! | --- | --- | --- |
//! | [`PARTIAL_COUNT`] | `(n,)` u64 | each channel's count of values, or each pair's count of epochs |
//! | [`PARTIAL_MEAN`] | `(channels,)` f64 | each channel's mean; zeros for a covariance sum |
//! | [`PARTIAL_SECOND`] | `(n,)` f64 | each channel's sum of squared deviations, or the sum of epoch covariances |
//! | [`PARTIAL_REPORT`] | JSON | the subject, the moment kind, the channel count, and the epochs and rows summed |

use std::path::Path;

use serde::{Deserialize, Serialize};
use the_ir::IrError;
use the_store::{FileEntry, Npy, NpyWriter, Outcome, Recipe, producer};

use super::Transform;
use super::build::digest;
use super::moments::{Partial, sum_groups};
use crate::error::ViewError;
use crate::frame::Frame;
use crate::json::{read_json, write_json};
use crate::produce::produce;

// Closures hash no source code: a change to what `add_epoch` or the chunking sums must bump this.
/// The fit partial producer's version.
pub(crate) const FIT_PARTIAL_VERSION: u32 = 1;

/// A partial's counts' file name.
pub(crate) const PARTIAL_COUNT: &str = "count.npy";

/// A partial's means' file name.
pub(crate) const PARTIAL_MEAN: &str = "mean.npy";

/// A partial's second moments' file name.
pub(crate) const PARTIAL_SECOND: &str = "second.npy";

/// A partial's report's file name.
pub(crate) const PARTIAL_REPORT: &str = "partial.json";

// Keyed on the kind, not the transform: an alignment's shrinkage is applied only to the sums, so two shrinkages share
// one subject's partial instead of summing its epochs twice.
/// What a partial sums: per-channel moments (z-score) or the epoch covariance sum (alignment).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Moments {
  /// Each channel's count, mean and sum of squared deviations.
  Channel,
  /// Each channel pair's count of epochs and sum of epoch covariances.
  Covariance,
}

impl Moments {
  /// What `transform` sums.
  pub(super) fn of(transform: Transform) -> Self {
    match transform {
      Transform::ZScore => Self::Channel,
      Transform::Euclidean { .. } => Self::Covariance,
    }
  }

  /// A transform that sums this kind: summing never reads an alignment's shrinkage.
  fn transform(self) -> Transform {
    match self {
      Self::Channel => Transform::ZScore,
      Self::Covariance => Transform::Euclidean { shrinkage: 0.0 },
    }
  }
}

/// What a partial is and summed: written beside its sums.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct PartialReport {
  /// The subject's name.
  subject: Option<String>,
  /// What it sums.
  moments: Moments,
  /// Channels of the frame.
  channels: usize,
  /// Epochs that gave at least one valid row.
  epochs: u64,
  /// Valid rows seen.
  rows: u64,
  /// Rows skipped as invalid.
  skipped: u64,
}

impl Frame {
  /// The recipe of `subject`'s partial of `moments` over the rows whose digest is `digest`.
  fn partial_recipe(&self, moments: Moments, subject: u32, digest: &str) -> Result<Recipe, ViewError> {
    Ok(
      Recipe::new(
        "view.fit_partial",
        producer!("the-view/fit-partial", FIT_PARTIAL_VERSION),
      )
      .input(self.base_id())
      .input(self.epochs().key())
      .params(&(moments, subject, digest))?,
    )
  }

  /// Writes `total`, `subject`'s sums of `moments`, into `dir` as a partial's files.
  fn write_partial(
    &self,
    dir: &Path,
    moments: Moments,
    subject: u32,
    total: &Partial,
  ) -> Result<Vec<FileEntry>, ViewError> {
    let entries = vec![
      NpyWriter::write_vec(dir, PARTIAL_COUNT, &total.count)?,
      NpyWriter::write_vec(dir, PARTIAL_MEAN, &total.mean)?,
      NpyWriter::write_vec(dir, PARTIAL_SECOND, &total.second)?,
    ];

    let report = PartialReport {
      subject: self.subjects().get(subject as usize).cloned(),
      moments,
      channels: self.channels().len(),
      epochs: total.epochs,
      rows: total.rows,
      skipped: total.skipped,
    };

    write_json(dir, PARTIAL_REPORT, &report)?;

    Ok(entries)
  }

  /// One subject's sums over `rows` (rising), found in the store or summed once and stored; `digest` is the digest
  /// of `rows` the fit's key already holds.
  ///
  /// # Errors
  ///
  /// As the store and [`Frame::prepare`] fail, [`ViewError::Cancelled`] once the frame's token fires, and
  /// [`ViewError::Ir`] if the stored partial does not hold the frame's channels.
  pub(super) fn partial(
    &self,
    moments: Moments,
    subject: u32,
    rows: &[u32],
    digest: &str,
  ) -> Result<Partial, ViewError> {
    let recipe = self.partial_recipe(moments, subject, digest)?;

    // The sums just written, handed back as they are instead of read again from the files.
    let mut made = None;

    let (artifact, outcome) = produce(self.store(), &recipe, |dir| {
      let groups = [(subject, rows.to_vec())];
      let summed = sum_groups(self, moments.transform(), &groups)?;
      let total = summed
        .into_iter()
        .next()
        .ok_or_else(|| ViewError::Request("no group was summed".into()))?;

      let entries = self.write_partial(dir, moments, subject, &total)?;
      made = Some(total);

      Ok(entries)
    })?;

    let partial = match (outcome, made) {
      (Outcome::Created, Some(total)) => total,
      _ => read_partial(&artifact.dir, moments, self.channels().len())?,
    };

    #[cfg(test)]
    read_log::record(self, subject);

    Ok(partial)
  }

  // A subject's partial summed alone or beside others is the same bits (`sum_groups` never lets a chunk cross groups),
  // so summing the missing subjects in one pass changes no bit of what is stored.
  /// Each subject's sums over its rows, in group order: the stored partials read, every missing one summed in a single
  /// pass with all its chunks side by side, then stored.
  ///
  /// Two cold callers at once may each sum a subject neither found; both get the same bits, and the store keeps one.
  ///
  /// # Errors
  ///
  /// As the store and [`Frame::prepare`] fail, [`ViewError::Cancelled`] once the frame's token fires, and
  /// [`ViewError::Ir`] if a stored partial does not hold the frame's channels.
  pub(super) fn partials(&self, moments: Moments, groups: &[(u32, Vec<u32>)]) -> Result<Vec<Partial>, ViewError> {
    let width = self.channels().len();

    let recipes = groups
      .iter()
      .map(|(subject, rows)| self.partial_recipe(moments, *subject, &digest(rows)))
      .collect::<Result<Vec<_>, _>>()?;

    let mut found = Vec::with_capacity(groups.len());

    for recipe in &recipes {
      self.cancel().check()?;

      found.push(match self.store().get(&recipe.key())? {
        Some(artifact) => Some(read_partial(&artifact.dir, moments, width)?),
        None => None,
      });
    }

    let missing: Vec<usize> = (0..groups.len()).filter(|&index| found[index].is_none()).collect();
    let summed = sum_groups(
      self,
      moments.transform(),
      &missing.iter().map(|&index| groups[index].clone()).collect::<Vec<_>>(),
    )?;

    for (&index, total) in missing.iter().zip(summed) {
      self.cancel().check()?;

      let subject = groups[index].0;
      // Found instead when another caller stored it first, with the same bits.
      produce(self.store(), &recipes[index], |dir| {
        self.write_partial(dir, moments, subject, &total)
      })?;

      found[index] = Some(total);
    }

    #[cfg(test)]
    for (subject, _) in groups {
      read_log::record(self, *subject);
    }

    Ok(found.into_iter().flatten().collect())
  }
}

/// Reads a stored partial of `moments` over `channels` channels, bit for bit as it was summed.
///
/// # Errors
///
/// As the files fail to read, and [`ViewError::Ir`] if the report or a file's length does not match `moments` and
/// `channels`.
pub(super) fn read_partial(dir: &Path, moments: Moments, channels: usize) -> Result<Partial, ViewError> {
  let report: PartialReport = read_json(dir, PARTIAL_REPORT)?;
  let invalid = |what: String| ViewError::Ir(IrError::invalid(dir, what));

  if report.moments != moments || report.channels != channels {
    return Err(invalid(format!(
      "{PARTIAL_REPORT} sums {:?} over {} channels, not {moments:?} over {channels}",
      report.moments, report.channels
    )));
  }

  let wide = match moments {
    Moments::Channel => channels,
    Moments::Covariance => channels * channels,
  };

  let count = Npy::open(dir.join(PARTIAL_COUNT))?.as_slice::<u64>()?.to_vec();
  let mean = Npy::open(dir.join(PARTIAL_MEAN))?.as_slice::<f64>()?.to_vec();
  let second = Npy::open(dir.join(PARTIAL_SECOND))?.as_slice::<f64>()?.to_vec();

  for (name, found, expected) in [
    (PARTIAL_COUNT, count.len(), wide),
    (PARTIAL_MEAN, mean.len(), channels),
    (PARTIAL_SECOND, second.len(), wide),
  ] {
    if found != expected {
      return Err(invalid(format!("{name} holds {found} values, not {expected}")));
    }
  }

  Ok(Partial {
    epochs: report.epochs,
    rows: report.rows,
    skipped: report.skipped,
    count,
    mean,
    second,
  })
}

// Tests share the process, so each log is kept under the root of the store the frame writes to.
/// Test only: the (frame id, subject) of every partial a fit read, per store root, and a token to fire after the next.
#[cfg(test)]
pub(super) mod read_log {
  use std::collections::BTreeMap;
  use std::path::{Path, PathBuf};
  use std::sync::{Mutex, PoisonError};

  use the_store::{Cancel, Key};

  use crate::frame::Frame;

  /// The partials read, by store root.
  static READ: Mutex<BTreeMap<PathBuf, Vec<(Key, u32)>>> = Mutex::new(BTreeMap::new());

  /// A token to fire once the next partial of a store root is read.
  static FIRE: Mutex<BTreeMap<PathBuf, Cancel>> = Mutex::new(BTreeMap::new());

  /// Records that a fit in `frame` read `subject`'s partial, and fires the root's token if one waits.
  pub(in crate::transform) fn record(frame: &Frame, subject: u32) {
    let root = frame.store().root().to_path_buf();

    if let Some(cancel) = FIRE.lock().unwrap_or_else(PoisonError::into_inner).remove(&root) {
      cancel.cancel();
    }

    READ
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .entry(root)
      .or_default()
      .push((frame.id(), subject));
  }

  /// Every (frame id, subject) of a partial read by fits in the store at `root`, in read order.
  pub(in crate::transform) fn read(root: &Path) -> Vec<(Key, u32)> {
    READ
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .get(root)
      .cloned()
      .unwrap_or_default()
  }

  /// Fires `cancel` once the next partial of the store at `root` is read.
  pub(in crate::transform) fn fire_after_next(root: &Path, cancel: Cancel) {
    FIRE
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .insert(root.to_path_buf(), cancel);
  }
}
