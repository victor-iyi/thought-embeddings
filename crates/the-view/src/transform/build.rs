//! [`Frame::fit`]: which epochs a fit sees, grouped by subject or pooled, and the parameters computed from them in
//! f64 over fixed chunks of epochs folded in order, so a fit is the same bytes on one thread as on many.

use std::path::Path;

use rayon::prelude::*;
use the_store::{FileEntry, NpyWriter, Recipe, producer};

use super::moments::{Partial, Scratch, add_epoch, parameters};
use super::{
  Basis, FIT_GROUPS, FIT_MATRIX, FIT_REPORT, FIT_SCALE, FIT_SHIFT, FIT_VERSION, Fit, FitReport, Fitted, GroupReport,
  Per, Transform,
};
use crate::error::ViewError;
use crate::frame::{Frame, UNSET};
use crate::json::write_json;
use crate::produce::produce;
use crate::splits::Role;
use crate::table::code;

// Chunks and batches are counted in epochs, not threads, so the order sums are folded in, and with it every bit of
// the result, is the same on any machine.
/// Epochs summed into one partial before partials are folded.
const CHUNK_EPOCHS: usize = 32;

/// Chunks computed side by side before they are folded in order.
const BATCH_CHUNKS: usize = 64;

/// One chunk of one group's epochs.
#[derive(Debug, Clone, Copy)]
struct Chunk<'a> {
  /// The group.
  group: usize,
  /// Its epochs, as rows of the epochs table.
  rows: &'a [u32],
}

impl Frame {
  /// `fit` fitted in this frame: on the epochs of its roles in the frame's fold (every epoch, outside a fold), pooled
  /// or per subject.
  ///
  /// It is one store artifact per (frame, spec), computed on all cores the first time and read after. Rows with a
  /// non-finite value in a good channel are skipped and counted; bad channels are left out of every statistic.
  ///
  /// # Errors
  ///
  /// [`ViewError::Request`], before any work, if the fit names no role, its shrinkage is outside 0 to 1, or it sees
  /// no epoch; then as the store and the IR fail, and [`ViewError::Cancelled`] once the frame's token fires.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_view::{Basis, Epoch, Fit, Protocol, Signal, Split, View, testing};
  ///
  /// let root = the_view::testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::trial_cohort(&store, "trials")?;
  ///
  /// let view = View::open(&store, "trials")?;
  /// let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  /// let masks = view.masks(&epochs, EventKind::Trial)?;
  /// let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Trial))?;
  /// let frame = view.frame(&epochs, &Signal::default())?.fold(&masks, &splits, 0)?;
  ///
  /// let zscore = frame.fit(&Fit::zscore())?;
  /// assert_eq!((zscore.basis(), zscore.frame()), (Basis::TrainSplit, frame.id()));
  ///
  /// // Alignment per subject sees the held-out subject's own epochs.
  /// assert_eq!(frame.fit(&Fit::euclidean(0.0))?.basis(), Basis::Enrollment);
  /// # Ok(())
  /// # }
  /// ```
  pub fn fit(&self, fit: &Fit) -> Result<Fitted, ViewError> {
    self.cancel().check()?;

    if fit.roles().is_empty() {
      return Err(ViewError::Request("a fit must see at least one role".into()));
    }

    if let Transform::Euclidean { shrinkage } = fit.transform()
      && !(0.0..=1.0).contains(&shrinkage)
    {
      return Err(ViewError::Request(format!("shrinkage {shrinkage} is outside 0 to 1")));
    }

    let (rows, basis) = self.fitted_rows(fit);

    let groups = self.groups(&rows, fit.per());

    if groups.iter().all(|(_, rows)| rows.is_empty()) {
      return Err(ViewError::Request("the fit sees no epoch".into()));
    }

    // Keyed on what the bytes depend on: the frame without its fold, the spec, the basis, and each group's subject and
    // epochs. A per-subject fit sees the same epochs of a subject in every fold of a LOSO split, so its folds share
    // one artifact; the basis is in the key, so a shared artifact never carries another basis.
    let digests: Vec<(u32, String)> = groups.iter().map(|(subject, rows)| (*subject, digest(rows))).collect();

    let recipe = Recipe::new("view.fit", producer!("the-view/fit", FIT_VERSION))
      .input(self.base_id())
      .input(self.epochs().key())
      .params(&(fit, basis, digests))?;

    let (artifact, outcome) = produce(self.store(), &recipe, |dir| self.write_fit(fit, basis, &groups, dir))?;

    Fitted::open(&artifact.dir, artifact.key(), outcome, self.id())
  }

  /// The epochs `fit` sees, rising, and the basis that makes: every epoch outside a fold; its roles' epochs inside.
  fn fitted_rows(&self, fit: &Fit) -> (Vec<u32>, Basis) {
    if self.folded().is_none() {
      return (self.all().to_vec(), Basis::Unsplit);
    }

    let mut rows: Vec<u32> = fit
      .roles()
      .iter()
      .flat_map(|&role| self.role(role).iter().copied())
      .collect();

    rows.par_sort_unstable();

    let held_out = fit
      .roles()
      .iter()
      .any(|role| matches!(role, Role::Test | Role::Calibration));

    (rows, if held_out { Basis::Enrollment } else { Basis::TrainSplit })
  }

  /// The fit's groups: the pooled one, or one per subject in subject order; each with its rows, rising.
  fn groups(&self, rows: &[u32], per: Per) -> Vec<(u32, Vec<u32>)> {
    match per {
      Per::Pool => vec![(UNSET, rows.to_vec())],
      Per::Subject => {
        let mut groups: Vec<(u32, Vec<u32>)> = Vec::new();

        let mut keyed: Vec<(u32, u32)> = rows
          .iter()
          .filter_map(|&row| self.subject(row).map(|subject| (subject, row)))
          .collect();

        keyed.par_sort_unstable();

        for (subject, row) in keyed {
          match groups.last_mut() {
            Some((last, rows)) if *last == subject => rows.push(row),
            _ => groups.push((subject, vec![row])),
          }
        }

        groups
      }
    }
  }

  /// Computes the fit over `groups` and writes it into `dir`.
  fn write_fit(
    &self,
    fit: &Fit,
    basis: Basis,
    groups: &[(u32, Vec<u32>)],
    dir: &Path,
  ) -> Result<Vec<FileEntry>, ViewError> {
    let (transform, width) = (fit.transform(), self.channels().len());

    let chunks: Vec<Chunk<'_>> = groups
      .iter()
      .enumerate()
      .flat_map(|(group, (_, rows))| rows.chunks(CHUNK_EPOCHS).map(move |rows| Chunk { group, rows }))
      .collect();

    let mut totals: Vec<Partial> = groups.iter().map(|_| Partial::empty(transform, width)).collect();

    for batch in chunks.chunks(BATCH_CHUNKS) {
      self.cancel().check()?;

      let partials = batch
        .par_iter()
        .map_init(Scratch::default, |scratch, chunk| -> Result<Partial, ViewError> {
          let mut partial = Partial::empty(transform, width);

          for &row in chunk.rows {
            self.cancel().check()?;

            let length = self.length(row).unwrap_or(0);
            scratch.rows.resize(length * width, 0.0);
            scratch.valid.resize(length, 0);
            self.prepare(row, &mut scratch.rows, &mut scratch.valid)?;

            let good = self.source(row).map_or(&[][..], |source| source.kept.good());
            add_epoch(&mut partial, scratch, good, transform, width);
          }

          Ok(partial)
        })
        .collect::<Result<Vec<_>, _>>()?;

      for (chunk, partial) in batch.iter().zip(&partials) {
        totals[chunk.group].merge(partial, transform);
      }
    }

    // Each group's parameters on its own core (an alignment's eigendecomposition is the costly part), joined in group
    // order, so the bytes do not depend on the thread count.
    let computed: Vec<(Vec<f64>, Vec<f64>)> = totals
      .par_iter()
      .map(|total| parameters(total, transform, width))
      .collect();

    let shift: Vec<f64> = computed.iter().flat_map(|(s, _)| s.iter().copied()).collect();
    let matrix: Vec<f64> = computed.iter().flat_map(|(_, m)| m.iter().copied()).collect();

    let count = code(groups.len()).cast_unsigned();
    let channels = code(width).cast_unsigned();
    let subjects: Vec<u32> = groups.iter().map(|&(subject, _)| subject).collect();

    let mut entries = vec![
      NpyWriter::write_vec(dir, FIT_GROUPS, &subjects)?,
      NpyWriter::write_array(dir, FIT_SHIFT, &[count, channels], &shift)?,
    ];

    entries.push(match transform {
      Transform::ZScore => NpyWriter::write_array(dir, FIT_SCALE, &[count, channels], &matrix)?,
      Transform::Euclidean { .. } => NpyWriter::write_array(dir, FIT_MATRIX, &[count, channels, channels], &matrix)?,
    });

    let report = FitReport {
      fit: fit.clone(),
      basis,
      frame: self.base_id().to_hex(),
      channels: self.channels().to_vec(),
      rate_hz: self.rate_hz(),
      groups: groups
        .iter()
        .zip(&totals)
        .map(|((subject, _), total)| GroupReport {
          subject: self.subjects().get(*subject as usize).cloned(),
          epochs: total.epochs,
          rows: total.rows,
          skipped: total.skipped,
        })
        .collect(),
    };

    write_json(dir, FIT_REPORT, &report)?;

    Ok(entries)
  }
}

/// A digest of a group's epoch rows: equal row sets, and only those, give equal digests.
fn digest(rows: &[u32]) -> String {
  let mut hasher = blake3::Hasher::new();
  let mut block = [0_u8; 4096];

  // A block of rows at a time: the hasher is fast on long inputs and slow on four bytes.
  for chunk in rows.chunks(block.len() / 4) {
    for (bytes, row) in block.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
      *bytes = row.to_le_bytes();
    }

    hasher.update(&block[..chunk.len() * 4]);
  }

  hasher.finalize().to_hex().to_string()
}
