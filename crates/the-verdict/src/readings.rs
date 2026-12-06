//! [`Readings`]: the universe a gallery draws its queries and candidates from, one row per reading or trial.

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::VerdictError;
use crate::stats::median;

/// The columns a [`Readings`] is built from, one entry per reading (a sentence read, a trial imagined).
///
/// `stimulus` is the content id of what was read or imagined (a text, a class label); 0 means none, and such a
/// reading can never be a query or a positive. `length` is the word count, 0 when unknown.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ReadingColumns {
  /// The subject names; `subject` holds rows of this table.
  pub subjects: Vec<String>,
  /// The task names; `task` holds rows of this table.
  pub tasks: Vec<String>,
  /// Each reading's subject, a row of `subjects`.
  pub subject: Vec<u32>,
  /// Each reading's task, a row of `tasks`.
  pub task: Vec<u32>,
  /// Each reading's stimulus content id; 0 for none.
  pub stimulus: Vec<u64>,
  /// Each reading's word count; 0 for unknown.
  pub length: Vec<u32>,
  /// Each reading's recording, when the source names one.
  pub recording: Option<Vec<u32>>,
}

/// Readings in columns, validated once: every column has one entry per reading and every index names a row of its
/// table.
///
/// # Examples
///
/// ```
/// use the_verdict::{ReadingColumns, Readings};
///
/// let readings = Readings::new(ReadingColumns {
///   subjects: vec!["A".into(), "B".into()],
///   tasks: vec!["read".into()],
///   subject: vec![0, 0, 1, 1],
///   task: vec![0; 4],
///   stimulus: vec![11, 12, 11, 12],
///   length: vec![5, 7, 5, 0],
///   recording: None,
/// })?;
///
/// assert_eq!(readings.len(), 4);
/// assert_eq!(readings.subject_name(2), "B");
/// assert_eq!(readings.length(3), None, "0 means the word count is unknown");
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Written", into = "Written")]
pub struct Readings {
  /// The validated columns.
  columns: ReadingColumns,
  /// Each reading's presentation position in its recording, [`UNKNOWN_POSITION`] where unknown; `None` when the
  /// source records no order at all.
  positions: Option<Vec<u32>>,
  /// Each reading's unit stimulus (a word reading's sentence), where it is not the reading's own stimulus.
  units: Option<Vec<u64>>,
}

/// A position [`Readings::with_positions`] stores for a reading whose presentation position is unknown.
pub(crate) const UNKNOWN_POSITION: u32 = u32::MAX;

/// A place [`Readings::place`] gives no reading: the presentation place is unknown.
pub(crate) const UNKNOWN_PLACE: u64 = u64::MAX;

/// The written form of [`Readings`]: its columns, and the positions beside them only when there are any, so readings
/// without an order keep the bytes they had.
#[derive(Serialize, Deserialize)]
struct Written {
  /// The columns.
  #[serde(flatten)]
  columns: ReadingColumns,
  /// The positions, when recorded.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  positions: Option<Vec<u32>>,
  /// The unit stimuli, when they are not the readings' own.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  units: Option<Vec<u64>>,
}

impl TryFrom<Written> for Readings {
  type Error = VerdictError;

  fn try_from(written: Written) -> Result<Self, Self::Error> {
    let mut readings = Self::new(written.columns)?;

    if let Some(positions) = written.positions {
      readings = readings.with_positions(positions)?;
    }

    match written.units {
      Some(units) => readings.with_unit_stimuli(units),
      None => Ok(readings),
    }
  }
}

impl From<Readings> for Written {
  fn from(readings: Readings) -> Self {
    Self {
      columns: readings.columns,
      positions: readings.positions,
      units: readings.units,
    }
  }
}

impl Readings {
  /// Validates the columns and wraps them.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Readings`] when a column's length differs from `subject`'s, an index is past its name table,
  /// a name repeats, or there are more than `u32::MAX` readings.
  pub fn new(columns: ReadingColumns) -> Result<Self, VerdictError> {
    let n = columns.subject.len();
    let lengths = [
      ("task", columns.task.len()),
      ("stimulus", columns.stimulus.len()),
      ("length", columns.length.len()),
      ("recording", columns.recording.as_ref().map_or(n, Vec::len)),
    ];

    if let Some((name, len)) = lengths.iter().find(|(_, len)| *len != n) {
      return Err(VerdictError::Readings(format!(
        "column `{name}` has {len} entries, `subject` has {n}"
      )));
    }

    if u32::try_from(n).is_err() {
      return Err(VerdictError::Readings(format!(
        "{n} readings is more than a u32 row can name"
      )));
    }

    check_names("subjects", &columns.subjects)?;
    check_names("tasks", &columns.tasks)?;
    check_indexes("subject", &columns.subject, columns.subjects.len())?;
    check_indexes("task", &columns.task, columns.tasks.len())?;

    Ok(Self {
      columns,
      positions: None,
      units: None,
    })
  }

  /// The same readings with each one's presentation position in its recording: `positions[i]` for reading `i`,
  /// `u32::MAX` where it is unknown.
  ///
  /// Two readings share a presentation place ([`Readings::place`]) when they share a task and a position: subjects
  /// who saw the stimuli in one order meet each stimulus at one place.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Readings`] when `positions` does not hold one entry per reading.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::{ReadingColumns, Readings};
  ///
  /// let readings = Readings::new(ReadingColumns {
  ///   subjects: vec!["A".into(), "B".into()],
  ///   tasks: vec!["read".into()],
  ///   subject: vec![0, 0, 1, 1],
  ///   task: vec![0; 4],
  ///   stimulus: vec![11, 12, 11, 12],
  ///   length: vec![5, 7, 5, 7],
  ///   recording: None,
  /// })?
  /// .with_positions(vec![0, 1, 0, u32::MAX])?;
  ///
  /// assert_eq!(readings.position(1), Some(1));
  /// assert_eq!(readings.position(3), None, "u32::MAX means unknown");
  /// assert_eq!(readings.place(0), readings.place(2), "both subjects saw text 11 first");
  /// # Ok::<(), the_verdict::VerdictError>(())
  /// ```
  pub fn with_positions(mut self, positions: Vec<u32>) -> Result<Self, VerdictError> {
    if positions.len() != self.len() {
      return Err(VerdictError::Readings(format!(
        "{} positions for {} readings",
        positions.len(),
        self.len()
      )));
    }

    self.positions = Some(positions);

    Ok(self)
  }

  /// The same readings with each one's unit stimulus: the stimulus a split holds out with it (a word reading's
  /// sentence), where it is not the reading's own.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Readings`] when `units` is not one per reading.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::{ReadingColumns, Readings};
  ///
  /// let readings = Readings::new(ReadingColumns {
  ///   subjects: vec!["A".into()],
  ///   tasks: vec!["read".into()],
  ///   subject: vec![0; 2],
  ///   task: vec![0; 2],
  ///   stimulus: vec![7, 8],
  ///   length: vec![0; 2],
  ///   recording: None,
  /// })?;
  ///
  /// assert_eq!(readings.unit_stimulus(1), 8, "a reading is its own unit until told otherwise");
  /// assert_eq!(readings.with_unit_stimuli(vec![40, 40])?.unit_stimulus(1), 40);
  /// # Ok::<(), the_verdict::VerdictError>(())
  /// ```
  pub fn with_unit_stimuli(mut self, units: Vec<u64>) -> Result<Self, VerdictError> {
    if units.len() != self.len() {
      return Err(VerdictError::Readings(format!(
        "{} unit stimuli for {} readings",
        units.len(),
        self.len()
      )));
    }

    self.units = Some(units);

    Ok(self)
  }

  /// The stimulus reading `row`'s unit is held out by: its sentence for a word reading, else its own stimulus.
  ///
  /// # Panics
  ///
  /// When `row` is not below [`Readings::len`].
  #[must_use]
  pub fn unit_stimulus(&self, row: usize) -> u64 {
    self
      .units
      .as_ref()
      .map_or(self.columns.stimulus[row], |units| units[row])
  }

  /// The number of readings.
  #[must_use]
  pub fn len(&self) -> usize {
    self.columns.subject.len()
  }

  /// Whether there are no readings.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.columns.subject.is_empty()
  }

  /// The subject names.
  #[must_use]
  pub fn subjects(&self) -> &[String] {
    &self.columns.subjects
  }

  /// The task names.
  #[must_use]
  pub fn tasks(&self) -> &[String] {
    &self.columns.tasks
  }

  /// The columns, read-only.
  #[must_use]
  pub fn columns(&self) -> &ReadingColumns {
    &self.columns
  }

  /// Readings `keep`, in that order, with the name tables whole and each kept reading's position, when recorded.
  ///
  /// # Errors
  ///
  /// As [`Readings::new`], which the cut columns pass through.
  ///
  /// # Panics
  ///
  /// When a row of `keep` is not below [`Readings::len`].
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::{ReadingColumns, Readings};
  ///
  /// let readings = Readings::new(ReadingColumns {
  ///   subjects: vec!["A".into(), "B".into()],
  ///   tasks: vec!["t".into()],
  ///   subject: vec![0, 0, 1],
  ///   task: vec![0; 3],
  ///   stimulus: vec![11, 12, 11],
  ///   length: vec![5, 7, 5],
  ///   recording: None,
  /// })?
  /// .with_positions(vec![0, 1, 0])?;
  /// let cut = readings.rows(&[0, 2])?;
  ///
  /// assert_eq!(cut.len(), 2);
  /// assert_eq!(cut.subjects(), readings.subjects(), "the name tables stay whole");
  /// assert_eq!(cut.place(1), readings.place(2), "a kept reading keeps its position");
  /// # Ok::<(), the_verdict::VerdictError>(())
  /// ```
  pub fn rows(&self, keep: &[usize]) -> Result<Self, VerdictError> {
    let columns = &self.columns;
    let pick = |column: &[u32]| keep.iter().map(|&row| column[row]).collect::<Vec<u32>>();

    let cut = Self::new(ReadingColumns {
      subjects: columns.subjects.clone(),
      tasks: columns.tasks.clone(),
      subject: pick(&columns.subject),
      task: pick(&columns.task),
      stimulus: keep.iter().map(|&row| columns.stimulus[row]).collect(),
      length: pick(&columns.length),
      recording: columns.recording.as_deref().map(pick),
    })?;

    let cut = match &self.positions {
      Some(positions) => cut.with_positions(pick(positions))?,
      None => cut,
    };

    match &self.units {
      Some(units) => cut.with_unit_stimuli(keep.iter().map(|&row| units[row]).collect()),
      None => Ok(cut),
    }
  }

  /// The subject (a row of [`Readings::subjects`]) of reading `row`.
  ///
  /// # Panics
  ///
  /// When `row` is not below [`Readings::len`].
  #[must_use]
  pub fn subject(&self, row: usize) -> u32 {
    self.columns.subject[row]
  }

  /// The subject name of reading `row`.
  ///
  /// # Panics
  ///
  /// When `row` is not below [`Readings::len`].
  #[must_use]
  pub fn subject_name(&self, row: usize) -> &str {
    &self.columns.subjects[self.columns.subject[row] as usize]
  }

  /// The task (a row of [`Readings::tasks`]) of reading `row`.
  ///
  /// # Panics
  ///
  /// When `row` is not below [`Readings::len`].
  #[must_use]
  pub fn task(&self, row: usize) -> u32 {
    self.columns.task[row]
  }

  /// The stimulus content id of reading `row`, 0 for none.
  ///
  /// # Panics
  ///
  /// When `row` is not below [`Readings::len`].
  #[must_use]
  pub fn stimulus(&self, row: usize) -> u64 {
    self.columns.stimulus[row]
  }

  /// The word count of reading `row`, or `None` when it is unknown.
  ///
  /// # Panics
  ///
  /// When `row` is not below [`Readings::len`].
  #[must_use]
  pub fn length(&self, row: usize) -> Option<u32> {
    Some(self.columns.length[row]).filter(|&len| len > 0)
  }

  /// The recording of reading `row`, when the source names one.
  ///
  /// # Panics
  ///
  /// When `row` is not below [`Readings::len`].
  #[must_use]
  pub fn recording(&self, row: usize) -> Option<u32> {
    self.columns.recording.as_ref().map(|recording| recording[row])
  }

  /// The presentation position of reading `row` in its recording, or `None` when it is unknown.
  ///
  /// # Panics
  ///
  /// When `row` is not below [`Readings::len`].
  ///
  /// # Examples
  ///
  /// See [`Readings::with_positions`].
  #[must_use]
  pub fn position(&self, row: usize) -> Option<u32> {
    let positions = self.positions.as_ref()?;

    Some(positions[row]).filter(|&position| position != UNKNOWN_POSITION)
  }

  /// Where reading `row` was presented: its task and its position, one number, `None` when the position is unknown.
  ///
  /// # Panics
  ///
  /// When `row` is not below [`Readings::len`].
  ///
  /// # Examples
  ///
  /// See [`Readings::with_positions`].
  #[must_use]
  pub fn place(&self, row: usize) -> Option<u64> {
    self
      .position(row)
      .map(|position| (u64::from(self.columns.task[row]) << 32) | u64::from(position))
  }

  /// The row of `name` in [`Readings::subjects`].
  #[must_use]
  pub fn subject_index(&self, name: &str) -> Option<u32> {
    let row = self.columns.subjects.iter().position(|subject| subject == name)?;

    u32::try_from(row).ok()
  }

  /// Every reading of `subject`, in row order.
  #[must_use]
  pub fn rows_of(&self, subject: u32) -> Vec<usize> {
    (0..self.len())
      .filter(|&row| self.columns.subject[row] == subject)
      .collect()
  }

  /// Every reading not of `subject`, in row order.
  #[must_use]
  pub fn rows_except(&self, subject: u32) -> Vec<usize> {
    (0..self.len())
      .filter(|&row| self.columns.subject[row] != subject)
      .collect()
  }

  /// Every reading, in row order.
  #[must_use]
  pub fn all_rows(&self) -> Vec<usize> {
    (0..self.len()).collect()
  }

  /// The median word count of each stimulus over its readings of known length.
  ///
  /// The median is the middle value, or the mean of the two middle values for an even count, so two readings of one
  /// text segmented differently agree on one length.
  #[must_use]
  pub fn stimulus_lengths(&self) -> BTreeMap<u64, f64> {
    self.stimulus_lengths_where(|_| true)
  }

  /// [`Readings::stimulus_lengths`] over only the rows `keep` accepts, so a gallery's lengths come from the readings
  /// it holds and from no other.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::{ReadingColumns, Readings};
  ///
  /// let readings = Readings::new(ReadingColumns {
  ///   subjects: vec!["A".into(), "B".into()],
  ///   tasks: vec!["t".into()],
  ///   subject: vec![0, 1],
  ///   task: vec![0; 2],
  ///   stimulus: vec![7, 7],
  ///   length: vec![4, 6],
  ///   recording: None,
  /// })?;
  ///
  /// assert_eq!(readings.stimulus_lengths()[&7], 5.0);
  /// assert_eq!(readings.stimulus_lengths_where(|row| row == 0)[&7], 4.0);
  /// # Ok::<(), the_verdict::VerdictError>(())
  /// ```
  #[must_use]
  pub fn stimulus_lengths_where(&self, keep: impl Fn(usize) -> bool) -> BTreeMap<u64, f64> {
    let mut counts: BTreeMap<u64, Vec<f64>> = BTreeMap::new();

    for row in (0..self.len()).filter(|&row| keep(row)) {
      let stimulus = self.columns.stimulus[row];

      if let Some(length) = self.length(row).filter(|_| stimulus != 0) {
        counts.entry(stimulus).or_default().push(f64::from(length));
      }
    }

    counts
      .into_iter()
      .map(|(stimulus, mut lengths)| (stimulus, median(&mut lengths)))
      .collect()
  }
}

/// Refuses a name table with a repeated entry.
fn check_names(table: &str, names: &[String]) -> Result<(), VerdictError> {
  let mut seen = HashSet::with_capacity(names.len());

  match names.iter().find(|name| !seen.insert(name.as_str())) {
    Some(name) => Err(VerdictError::Readings(format!("`{table}` names `{name}` twice"))),
    None => Ok(()),
  }
}

/// Refuses an index column with an entry past its name table.
fn check_indexes(column: &str, indexes: &[u32], names: usize) -> Result<(), VerdictError> {
  match indexes.iter().position(|&index| index as usize >= names) {
    Some(row) => Err(VerdictError::Readings(format!(
      "`{column}` of reading {row} is {}, but there are {names} names",
      indexes[row]
    ))),
    None => Ok(()),
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Two subjects reading two texts, the last reading of unknown length.
  fn columns() -> ReadingColumns {
    ReadingColumns {
      subjects: vec!["A".into(), "B".into()],
      tasks: vec!["t".into()],
      subject: vec![0, 0, 1, 1],
      task: vec![0; 4],
      stimulus: vec![1, 2, 1, 2],
      length: vec![4, 6, 5, 0],
      recording: None,
    }
  }

  #[test]
  fn columns_of_different_lengths_are_refused() {
    let mut bad = columns();
    bad.stimulus.pop();

    assert!(matches!(Readings::new(bad), Err(VerdictError::Readings(_))));
  }

  #[test]
  fn an_index_past_its_table_is_refused() {
    let mut bad = columns();
    bad.subject[3] = 2;

    assert!(matches!(Readings::new(bad), Err(VerdictError::Readings(_))));
  }

  #[test]
  fn a_repeated_subject_name_is_refused() {
    let mut bad = columns();
    bad.subjects[1] = "A".into();

    assert!(matches!(Readings::new(bad), Err(VerdictError::Readings(_))));
  }

  #[test]
  fn stimulus_lengths_are_medians_over_known_lengths() -> Result<(), VerdictError> {
    let readings = Readings::new(columns())?;
    let lengths = readings.stimulus_lengths();

    assert_eq!(lengths.get(&1), Some(&4.5), "the median of 4 and 5");
    assert_eq!(lengths.get(&2), Some(&6.0), "the unknown length is left out");

    Ok(())
  }

  #[test]
  fn positions_travel_with_the_readings_and_readings_without_them_keep_their_bytes()
  -> Result<(), Box<dyn std::error::Error>> {
    let plain = Readings::new(columns())?;
    let ordered = plain.clone().with_positions(vec![0, 1, 1, 0])?;

    assert_eq!(serde_json::to_string(&plain)?, serde_json::to_string(&columns())?);
    assert_eq!(
      serde_json::from_str::<Readings>(&serde_json::to_string(&ordered)?)?,
      ordered
    );
    assert!(
      plain.clone().with_positions(vec![0]).is_err(),
      "one position per reading"
    );
    assert_eq!(ordered.place(1), Some(1), "task 0, position 1");

    Ok(())
  }

  #[test]
  fn deserialising_validates_like_new() {
    let mut bad = columns();
    bad.task[0] = 9;
    let json = serde_json::to_string(&bad).unwrap_or_default();

    assert!(serde_json::from_str::<Readings>(&json).is_err());
  }
}
