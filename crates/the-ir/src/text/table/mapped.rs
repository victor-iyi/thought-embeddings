//! A text table read in place: the two files stay mapped, and a lookup is a binary search over the stored rows.

use std::path::{Path, PathBuf};

use the_store::{Npy, NpyTable};

use crate::error::IrError;
use crate::layout::{TEXT_BYTES, TEXT_UNITS, unit};
use crate::tables::{PARALLEL_TEXTS, first_failure, typed};
use crate::text::content::{ContentId, normalized};
use crate::text::level::Level;

/// `dir` as the filesystem names it, so two spellings of one directory compare equal.
///
/// Symbolic links and `..` are resolved. A directory that cannot be resolved (it does not exist yet) comes back as
/// given.
fn resolved(dir: &Path) -> PathBuf {
  dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf())
}

/// The two files of a stored text table, mapped and checked once, so every lookup after that is infallible.
#[derive(Debug)]
pub(super) struct Mapped {
  /// The directory the two files are in, as the caller of [`open`](Self::open) spelled it.
  dir: PathBuf,
  /// [`TEXT_UNITS`]: one row per unit, in strictly increasing id order.
  units: NpyTable<u64, { unit::WIDTH }>,
  /// [`TEXT_BYTES`]: every unit's UTF-8 text, concatenated.
  bytes: Npy,
}

impl Mapped {
  /// Maps the two files in `dir` and checks every unit, returning the table and its units per level code.
  ///
  /// Each unit is checked as a writer stores it: after the previous one in id order, inside the bytes, UTF-8, of a
  /// known level, not empty, normalised, and under the id its level and text hash to. Units are checked on every core
  /// once there are enough of them; the error is always the lowest failing row's.
  ///
  /// # Errors
  ///
  /// [`IrError::Store`] if a file is missing, cannot be mapped or has the wrong dtype, and [`IrError::Invalid`] if
  /// the units table has the wrong shape or a unit fails a check above.
  pub(super) fn open(dir: &Path) -> Result<(Self, [u64; Level::ALL.len()]), IrError> {
    let units = Npy::open(dir.join(TEXT_UNITS))?;
    let bytes = Npy::open(dir.join(TEXT_BYTES))?;
    let rows: &[[u64; unit::WIDTH]] = typed(dir, TEXT_UNITS, &units)?;
    let data: &[u8] = bytes.as_slice()?;

    if let Some(error) = first_failure(rows.len(), PARALLEL_TEXTS, |row| check_unit(dir, rows, data, row).err()) {
      return Err(error);
    }

    // One add per unit, with no work to share out: counted on this thread. Every level code was checked above.
    let mut by_level = [0_u64; Level::ALL.len()];

    for row in rows {
      if let Some(count) = usize::try_from(row[unit::LEVEL])
        .ok()
        .and_then(|level| by_level.get_mut(level))
      {
        *count += 1;
      }
    }

    Ok((
      Self {
        dir: dir.to_path_buf(),
        units: units.into_table()?,
        bytes,
      },
      by_level,
    ))
  }

  /// Whether `dir` is the directory the two files were mapped from, however it is spelled.
  ///
  /// Both sides are resolved here, on the filesystem, rather than when the table is opened: only a write asks.
  pub(super) fn is_in(&self, dir: &Path) -> bool {
    self.dir == dir || resolved(&self.dir) == resolved(dir)
  }

  /// The unit rows, in id order.
  fn rows(&self) -> &[[u64; unit::WIDTH]] {
    self.units.rows()
  }

  /// The level and text of the unit in `row`.
  fn unit(&self, row: &[u64; unit::WIDTH]) -> Option<(Level, &str)> {
    // `open` checked every row's level, range and encoding, so a stored row always yields its unit.
    let level = Level::from_column(row[unit::LEVEL])?;
    let start = usize::try_from(row[unit::START]).ok()?;
    let end = start.checked_add(usize::try_from(row[unit::LEN]).ok()?)?;
    let text = std::str::from_utf8(self.bytes.data().get(start..end)?).ok()?;

    Some((level, text))
  }

  /// The bytes of every unit's text in all, from the stored lengths; no text is decoded.
  pub(super) fn text_bytes(&self) -> usize {
    self
      .rows()
      .iter()
      .map(|row| usize::try_from(row[unit::LEN]).unwrap_or(0))
      .sum()
  }

  /// The row holding `id`, found by binary search over the id column.
  fn find(&self, id: ContentId) -> Option<&[u64; unit::WIDTH]> {
    let rows = self.rows();

    rows
      .binary_search_by_key(&id.0, |row| row[unit::ID])
      .ok()
      .map(|index| &rows[index])
  }

  /// The number of units.
  pub(super) fn len(&self) -> usize {
    self.rows().len()
  }

  /// Whether the table holds `id`.
  pub(super) fn contains(&self, id: ContentId) -> bool {
    self.find(id).is_some()
  }

  /// The level of `id`, without reading its text.
  pub(super) fn level(&self, id: ContentId) -> Option<Level> {
    self.find(id).and_then(|row| Level::from_column(row[unit::LEVEL]))
  }

  /// The level and text of `id`.
  pub(super) fn get(&self, id: ContentId) -> Option<(Level, &str)> {
    self.find(id).and_then(|row| self.unit(row))
  }

  /// Every unit as `(id, level, text)`, in id order.
  pub(super) fn iter(&self) -> impl Iterator<Item = (ContentId, Level, &str)> {
    self.rows().iter().filter_map(|row| {
      self
        .unit(row)
        .map(|(level, text)| (ContentId(row[unit::ID]), level, text))
    })
  }
}

/// Checks unit `index` of a stored table against the rows and bytes around it.
///
/// It reads only its own row, the row before it and its own bytes, so units can be checked in any order.
///
/// # Errors
///
/// [`IrError::Invalid`] at `dir`, naming the unit and what is wrong with it.
fn check_unit(dir: &Path, rows: &[[u64; unit::WIDTH]], data: &[u8], index: usize) -> Result<(), IrError> {
  let invalid = |reason: String| IrError::invalid(dir, reason);
  let [id, level, start, len] = rows[index];

  // Strictly increasing ids refuse repeated and reordered rows alike, so one table has one byte form.
  if index > 0 && id <= rows[index - 1][unit::ID] {
    return Err(invalid(format!(
      "text {id:016x} does not follow the previous unit in id order"
    )));
  }

  let bytes = usize::try_from(start)
    .ok()
    .zip(start.checked_add(len).and_then(|end| usize::try_from(end).ok()))
    .and_then(|(start, end)| data.get(start..end))
    .ok_or_else(|| invalid(format!("text {id:016x} leaves {TEXT_BYTES}")))?;

  let text = std::str::from_utf8(bytes).map_err(|error| invalid(format!("text {id:016x} is not UTF-8: {error}")))?;
  let level = Level::from_column(level).ok_or_else(|| invalid(format!("text level {level}")))?;

  if text.is_empty() {
    return Err(invalid(format!("text {id:016x} is empty")));
  }

  if normalized(text) != text {
    return Err(invalid(format!("text {id:016x} is stored unnormalised")));
  }

  let expected = ContentId::of_normalized(level, text);

  if expected.0 != id {
    return Err(invalid(format!("text {id:016x} hashes to {:016x}", expected.0)));
  }

  Ok(())
}
