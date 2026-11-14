//! Packing: a list of a frame's epochs gathered into one [`Batch`], unpadded, in one pass that reads each sample once
//! and writes it once, every epoch into its own slice of the output on its own core.

use rayon::prelude::*;
use the_ir::layout::NO_TEXT;
use the_store::Key;

use crate::error::ViewError;
use crate::frame::{Frame, UNSET};
use crate::transform::{Basis, Fitted};

/// Marks an epoch with no role in a batch's roles.
pub const NO_ROLE: u8 = u8::MAX;

/// A frame's epochs packed for a model: every epoch's rows end to end, unpadded, with its offsets and what each
/// epoch is.
///
/// The samples are `rows x channels` row-major f32 (time by channel): epoch `i` is rows
/// `offsets[i]..offsets[i + 1]`. That is the variable-length layout masked attention over length buckets reads, and
/// one contiguous upload to a device. A row whose source had a gap in a good channel reads zero and is marked
/// invalid in [`valid`](Self::valid).
///
/// A batch is meant to be reused: packing into it again keeps its buffers, so a training loop allocates nothing per
/// step once the largest batch has been seen.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_view::{Batch, Epoch, Fit, Protocol, Role, Signal, Split, View, testing};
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
/// let zscore = frame.fit(&Fit::zscore())?;
///
/// let mut batch = Batch::default();
/// let train = &frame.role(Role::Train)[..8];
/// frame.pack(train, Some(&zscore), &mut batch)?;
///
/// assert_eq!((batch.len(), batch.channels()), (8, 64));
/// assert_eq!(batch.samples().len(), batch.rows() * 64);
/// assert_eq!(batch.epoch(0).len(), frame.length(train[0]).ok_or("held")? * 64);
/// assert!(batch.roles().iter().all(|&role| role == Role::Train as u8));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Default)]
pub struct Batch {
  /// The samples, `rows x channels`.
  samples: Vec<f32>,
  /// Each epoch's first row, and the total at the end.
  offsets: Vec<u64>,
  /// Each row's validity: 1, or 0 where its source had a gap.
  valid: Vec<u8>,
  /// Each epoch's row in the epochs table.
  epochs: Vec<u32>,
  /// Each epoch's recording, as a position in the dataset index.
  recordings: Vec<u32>,
  /// Each epoch's subject, as a row of the frame's subjects, or [`UNSET`].
  subjects: Vec<u32>,
  /// Each epoch's unit, as a row of the units table, or [`UNSET`] outside a fold.
  units: Vec<u32>,
  /// Each epoch's stimulus, as a row of the split's stimuli, or [`UNSET`] outside a fold.
  stimuli: Vec<u32>,
  /// Each epoch's text, as a content id, or `NO_TEXT`.
  texts: Vec<u64>,
  /// Each epoch's role, as a [`Role`](crate::Role) code, or [`NO_ROLE`].
  roles: Vec<u8>,
  /// Values per row.
  channels: usize,
  /// The rows' rate, in Hz.
  rate_hz: f64,
  /// The frame it was packed from.
  frame: Option<Key>,
  /// The basis of the fit it was packed with, if any.
  basis: Option<Basis>,
}

impl Batch {
  /// The samples, `rows x channels` row-major f32.
  #[must_use]
  pub fn samples(&self) -> &[f32] {
    &self.samples
  }

  /// Epoch `i`'s samples, `length x channels`.
  ///
  /// # Panics
  ///
  /// If `i` is not below [`len`](Self::len).
  #[must_use]
  pub fn epoch(&self, i: usize) -> &[f32] {
    let (first, end) = (self.offsets[i], self.offsets[i + 1]);

    &self.samples
      [usize::try_from(first).unwrap_or(0) * self.channels..usize::try_from(end).unwrap_or(0) * self.channels]
  }

  /// Each epoch's first row, and the total rows at the end: `len() + 1` values.
  #[must_use]
  pub fn offsets(&self) -> &[u64] {
    &self.offsets
  }

  /// Each row's validity: 1, or 0 where the row read zero because its source had a gap.
  #[must_use]
  pub fn valid(&self) -> &[u8] {
    &self.valid
  }

  /// Each epoch's row in the epochs table.
  #[must_use]
  pub fn epochs(&self) -> &[u32] {
    &self.epochs
  }

  /// Each epoch's recording, as its position in the dataset index.
  #[must_use]
  pub fn recordings(&self) -> &[u32] {
    &self.recordings
  }

  /// Each epoch's subject, as a row of [`Frame::subjects`], or [`UNSET`] for an aggregate recording.
  #[must_use]
  pub fn subjects(&self) -> &[u32] {
    &self.subjects
  }

  /// Each epoch's unit, as a row of the masks' and split's units, or [`UNSET`] outside a fold or without one.
  #[must_use]
  pub fn units(&self) -> &[u32] {
    &self.units
  }

  /// Each epoch's stimulus, as a row of the split's stimuli, or [`UNSET`] outside a fold or without one.
  #[must_use]
  pub fn stimuli(&self) -> &[u32] {
    &self.stimuli
  }

  /// Each epoch's text, as a content id (see [`Frame::text`]), or `NO_TEXT`.
  #[must_use]
  pub fn texts(&self) -> &[u64] {
    &self.texts
  }

  /// Each epoch's role in the frame's fold, as a [`Role`](crate::Role) code, or [`NO_ROLE`].
  #[must_use]
  pub fn roles(&self) -> &[u8] {
    &self.roles
  }

  /// Values per row.
  #[must_use]
  pub fn channels(&self) -> usize {
    self.channels
  }

  /// The rows' rate, in Hz.
  #[must_use]
  pub fn rate_hz(&self) -> f64 {
    self.rate_hz
  }

  /// The number of epochs.
  #[must_use]
  pub fn len(&self) -> usize {
    self.epochs.len()
  }

  /// Whether the batch holds no epoch.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.epochs.is_empty()
  }

  /// The total rows over every epoch.
  #[must_use]
  pub fn rows(&self) -> usize {
    self.valid.len()
  }

  /// The id of the frame the batch was packed from.
  #[must_use]
  pub fn frame(&self) -> Option<Key> {
    self.frame
  }

  /// The basis of the fit the batch was packed with; `None` when it was packed without one.
  #[must_use]
  pub fn basis(&self) -> Option<Basis> {
    self.basis
  }

  /// Empties the batch, keeping its buffers: what a failed pack leaves.
  pub fn clear(&mut self) {
    for column in [
      &mut self.epochs,
      &mut self.recordings,
      &mut self.subjects,
      &mut self.units,
      &mut self.stimuli,
    ] {
      column.clear();
    }

    self.samples.clear();
    self.offsets.clear();
    self.valid.clear();
    self.texts.clear();
    self.roles.clear();
    self.channels = 0;
    self.rate_hz = 0.0;
    self.frame = None;
    self.basis = None;
  }
}

impl Frame {
  /// Packs epochs `rows` (rows of the epochs table, in the order wanted) into `batch`, through `fitted` if given.
  ///
  /// Every sample is read once, from the mapped part or the resampled artifact, and written once: kept channels,
  /// re-referenced, transformed, and zero where its row had a gap. Each epoch is packed on its own core into its
  /// own slice of the output, so the result does not depend on the thread count. `batch` keeps its buffers.
  ///
  /// # Errors
  ///
  /// [`ViewError::Frame`], before any work, if `fitted` was fitted in another frame; [`ViewError::Request`] if a row
  /// is not in the frame or, for a fit per subject, an epoch's subject was not fitted; then as the IR fails. On an
  /// error `batch` holds no epoch.
  ///
  /// # Examples
  ///
  /// See [`Batch`].
  pub fn pack(&self, rows: &[u32], fitted: Option<&Fitted>, batch: &mut Batch) -> Result<(), ViewError> {
    batch.clear();

    if let Some(fitted) = fitted
      && fitted.frame() != self.id()
    {
      return Err(ViewError::Frame {
        fitted: fitted.frame(),
        frame: self.id(),
      });
    }

    // Each epoch's group in the fit, checked before any sample is read.
    let groups: Vec<usize> = rows
      .iter()
      .map(|&row| {
        if !self.holds(row) {
          return Err(ViewError::Request(format!("epoch row {row} is not in the frame")));
        }

        let Some(fitted) = fitted else {
          return Ok(0);
        };

        let subject = self.subject(row).unwrap_or(UNSET);

        fitted.group_of(subject).ok_or_else(|| {
          let name = self
            .subjects()
            .get(subject as usize)
            .map_or("an aggregate recording", String::as_str);
          ViewError::Request(format!(
            "epoch row {row}: its subject ({name}) was not fitted, or its group saw no valid row"
          ))
        })
      })
      .collect::<Result<_, _>>()?;

    let width = self.channels().len();
    let mut total = 0_u64;

    batch.offsets.reserve(rows.len() + 1);
    batch.offsets.push(0);

    for &row in rows {
      total += u64::from(self.lengths()[row as usize]);
      batch.offsets.push(total);
    }

    let total = usize::try_from(total).map_err(|_| ViewError::Request(format!("{total} rows do not fit memory")))?;

    batch.samples.resize(total * width, 0.0);
    batch.valid.resize(total, 0);

    // Each epoch's own slices of the output: disjoint, so every epoch is written on its own core without a lock.
    let mut slices: Vec<(&mut [f32], &mut [u8])> = Vec::with_capacity(rows.len());
    let (mut samples, mut valid) = (batch.samples.as_mut_slice(), batch.valid.as_mut_slice());

    for &row in rows {
      let length = self.lengths()[row as usize] as usize;
      let (epoch, rest) = std::mem::take(&mut samples).split_at_mut(length * width);
      let (flags, others) = std::mem::take(&mut valid).split_at_mut(length);

      slices.push((epoch, flags));
      (samples, valid) = (rest, others);
    }

    let packed = rows
      .par_iter()
      .zip(groups.par_iter())
      .zip(slices.into_par_iter())
      .try_for_each_init(
        || vec![0.0_f32; width],
        |scratch, ((&row, &group), (out, flags))| -> Result<(), ViewError> {
          self.prepare(row, out, flags)?;

          if let Some(fitted) = fitted {
            let good = self.source(row).map_or(&[][..], |source| source.kept.good());

            for (sample, _) in out
              .chunks_exact_mut(width.max(1))
              .zip(flags.iter())
              .filter(|&(_, &flag)| flag == 1)
            {
              fitted.apply(group, sample, scratch);

              // A bad channel reads zero after the transform too: the fit mixes channels, or shifts them.
              for (value, _) in sample.iter_mut().zip(good).filter(|&(_, &good)| !good) {
                *value = 0.0;
              }
            }
          }

          Ok(())
        },
      );

    if let Err(error) = packed {
      batch.clear();

      return Err(error);
    }

    self.describe(rows, fitted, batch);

    Ok(())
  }

  /// Fills what each of `rows` is into `batch`, which already holds their samples.
  fn describe(&self, rows: &[u32], fitted: Option<&Fitted>, batch: &mut Batch) {
    let folded = self.folded();
    let position = |row: u32| {
      self
        .source(row)
        .map_or(UNSET, |s| u32::try_from(s.position).unwrap_or(UNSET))
    };

    refill(&mut batch.epochs, rows, |row| row);
    refill(&mut batch.recordings, rows, position);
    refill(&mut batch.subjects, rows, |row| self.subject(row).unwrap_or(UNSET));
    refill(&mut batch.units, rows, |row| {
      folded.map_or(UNSET, |fold| fold.unit(row))
    });
    refill(&mut batch.stimuli, rows, |row| {
      folded.map_or(UNSET, |fold| fold.stimulus(row))
    });
    refill(&mut batch.texts, rows, |row| self.text(row).unwrap_or(NO_TEXT));
    refill(&mut batch.roles, rows, |row| {
      self.role_of(row).map_or(NO_ROLE, |role| role as u8)
    });

    batch.channels = self.channels().len();
    batch.rate_hz = self.rate_hz();
    batch.frame = Some(self.id());
    batch.basis = fitted.map(Fitted::basis);
  }
}

/// Refills `column` with `value` of each of `rows`, in place, so its buffer is kept from batch to batch.
fn refill<T>(column: &mut Vec<T>, rows: &[u32], value: impl Fn(u32) -> T) {
  column.clear();
  column.extend(rows.iter().map(|&row| value(row)));
}
