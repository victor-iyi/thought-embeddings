//! [`Side`]: one side of a gallery (its queries, or its candidate universe) in columns, and how a reading becomes an
//! entry of one.

use std::collections::BTreeMap;

use crate::readings::UNKNOWN_PLACE;
use crate::{Readings, VerdictError};

/// One side of a gallery (its queries, or its candidate universe) in columns.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Side {
  /// Reading rows (queries, reader candidates) or text indexes (text candidates).
  pub(super) rows: Vec<u32>,
  /// Subjects, [`NO_SUBJECT`](super::NO_SUBJECT) for texts.
  pub(super) subject: Vec<u32>,
  /// Stimulus content ids.
  pub(super) stimulus: Vec<u64>,
  /// Word counts in the gallery's unit, NaN when unknown.
  pub(super) length: Vec<f64>,
  /// Presentation places ([`Readings::place`]), [`UNKNOWN_PLACE`] when unknown or for a text.
  pub(super) place: Vec<u64>,
}

impl Side {
  /// Appends one entry.
  pub(super) fn push(&mut self, row: u32, subject: u32, stimulus: u64, length: f64, place: u64) {
    self.rows.push(row);
    self.subject.push(subject);
    self.stimulus.push(stimulus);
    self.length.push(length);
    self.place.push(place);
  }

  /// Feeds every column into a key.
  pub(super) fn hash(&self, hasher: &mut blake3::Hasher) {
    hasher.update(&(self.rows.len() as u64).to_le_bytes());

    for index in 0..self.rows.len() {
      hasher.update(&self.rows[index].to_le_bytes());
      hasher.update(&self.subject[index].to_le_bytes());
      hasher.update(&self.stimulus[index].to_le_bytes());
      hasher.update(&self.length[index].to_bits().to_le_bytes());
      hasher.update(&self.place[index].to_le_bytes());
    }
  }
}

/// A reading's own word count as a gallery length, NaN when unknown.
pub(super) fn reading_length(readings: &Readings, row: usize) -> f64 {
  readings.length(row).map_or(f64::NAN, f64::from)
}

/// A reading's stimulus length (`medians`, from [`Readings::stimulus_lengths`]) as a gallery length, NaN when its
/// stimulus has no reading of known length.
pub(super) fn stimulus_length(readings: &Readings, medians: &BTreeMap<u64, f64>, row: usize) -> f64 {
  medians.get(&readings.stimulus(row)).copied().unwrap_or(f64::NAN)
}

/// A reading's presentation place, [`UNKNOWN_PLACE`] when unknown.
pub(super) fn place(readings: &Readings, row: usize) -> u64 {
  readings.place(row).unwrap_or(UNKNOWN_PLACE)
}

/// `row` as a u32, refused when it is past `readings`.
pub(super) fn checked_row(readings: &Readings, row: usize) -> Result<u32, VerdictError> {
  if row >= readings.len() {
    return Err(VerdictError::Gallery(format!(
      "row {row} is past the {} readings",
      readings.len()
    )));
  }

  // `Readings::new` caps the reading count at u32::MAX.
  u32::try_from(row).map_err(|_| VerdictError::Gallery(format!("row {row} does not fit a u32")))
}

/// The labelled queries of `rows`, with lengths from `length`, and the count of rows without a stimulus.
pub(super) fn query_side(
  readings: &Readings,
  rows: &[usize],
  length: impl Fn(usize) -> f64,
) -> Result<(Side, usize), VerdictError> {
  let mut side = Side::default();
  let mut unlabelled = 0;

  for &row in rows {
    let index = checked_row(readings, row)?;

    if readings.stimulus(row) == 0 {
      unlabelled += 1;
      continue;
    }

    side.push(
      index,
      readings.subject(row),
      readings.stimulus(row),
      length(row),
      place(readings, row),
    );
  }

  Ok((side, unlabelled))
}
