//! [`UnitReadings`]: one reading per unit of a folded frame (one subject's reading of one sentence, or one trial),
//! named by its unit row, in unit order.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use the_store::Cancel;
use the_view::{Frame, Role, View};

use super::{check_dataset, count_words, presentations, task_names, task_row, to_u32};
use crate::readings::UNKNOWN_POSITION;
use crate::{ReadingColumns, Readings, VerdictError};

/// The readings of a frame's units: reading `i` is unit `units[i]` of the units table, and `roles[i]` its role in the
/// frame's fold.
///
/// An embedding matrix scored against these readings holds one row per unit in this order; a writer checks the
/// unit rows it was given against `units` ([`UnitReadings::check_order`]) before it publishes anything.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_store::{Cancel, Store};
/// use the_verdict::Readings;
/// use the_view::{Epoch, Protocol, Role, Signal, Split, View, testing};
///
/// let root = testing::tempdir()?;
/// let store = Store::open(root.path())?;
/// testing::trial_cohort(&store, "trials")?;
///
/// let view = View::open(&store, "trials")?;
/// let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
/// let masks = view.masks(&epochs, EventKind::Trial)?;
/// let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Trial))?;
/// let frame = view.frame(&epochs, &Signal::default())?.fold(&masks, &splits, 0)?;
///
/// // A trial is a unit of one epoch: one reading per trial, its class label the stimulus.
/// let units = Readings::from_units(&view, &frame, &Cancel::new())?;
///
/// assert_eq!(units.readings.len(), units.units.len());
/// assert!(units.units.windows(2).all(|pair| pair[0] < pair[1]), "unit rows rise");
/// assert!(!units.with_role(Role::Test).is_empty());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnitReadings {
  /// The readings: subject, task, stimulus and word count of each unit.
  pub readings: Readings,
  /// The unit row of each reading, rising.
  pub units: Vec<u32>,
  /// Each reading's role in the frame's fold.
  pub roles: Vec<Option<Role>>,
}

impl UnitReadings {
  /// Only the readings `keep` names, in that order, each with its unit, role and position.
  ///
  /// # Errors
  ///
  /// As [`Readings::rows`].
  ///
  /// # Panics
  ///
  /// When a row of `keep` is not below the number of readings.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::{ReadingColumns, Readings, UnitReadings};
  /// use the_view::Role;
  ///
  /// let all = UnitReadings {
  ///   readings: Readings::new(ReadingColumns {
  ///     subjects: vec!["A".into(), "B".into()],
  ///     tasks: vec!["t".into()],
  ///     subject: vec![0, 1],
  ///     task: vec![0; 2],
  ///     stimulus: vec![7, 7],
  ///     length: vec![4, 6],
  ///     recording: None,
  ///   })?,
  ///   units: vec![3, 9],
  ///   roles: vec![Some(Role::Test), None],
  /// };
  /// let cut = all.rows(&[1])?;
  ///
  /// assert_eq!((cut.units, cut.roles), (vec![9], vec![None]));
  /// # Ok::<(), the_verdict::VerdictError>(())
  /// ```
  pub fn rows(&self, keep: &[usize]) -> Result<Self, VerdictError> {
    Ok(Self {
      readings: self.readings.rows(keep)?,
      units: keep.iter().map(|&row| self.units[row]).collect(),
      roles: keep.iter().map(|&row| self.roles[row]).collect(),
    })
  }

  /// The reading rows whose role in the fold is `role`, in row order.
  #[must_use]
  pub fn with_role(&self, role: Role) -> Vec<usize> {
    self
      .roles
      .iter()
      .enumerate()
      .filter(|&(_, &held)| held == Some(role))
      .map(|(row, _)| row)
      .collect()
  }

  /// Refuses a matrix whose rows are not these readings' units in this order: `units` is the unit row of each row
  /// of the matrix, as its writer recorded them.
  ///
  /// A matrix in another order would score as plausible, wrong numbers; this is the check that stops it.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Shape`] naming the row count, or the first row whose unit differs.
  pub fn check_order(&self, units: &[u32]) -> Result<(), VerdictError> {
    if units.len() != self.units.len() {
      return Err(VerdictError::Shape(format!(
        "{} rows for {} unit readings",
        units.len(),
        self.units.len()
      )));
    }

    match units.iter().zip(&self.units).position(|(given, own)| given != own) {
      None => Ok(()),
      Some(row) => Err(VerdictError::Shape(format!(
        "row {row} holds unit {}, but reading {row} is unit {}: the matrix is not in unit order",
        units[row], self.units[row]
      ))),
    }
  }
}

/// One unit's reading before the columns are built: its unit and first member rows, subject, recording position and
/// task name, stimulus, word count and presentation position.
struct Found<'a> {
  /// The unit row.
  unit: u32,
  /// The unit's first member, as an epoch row: where its role is read.
  first: u32,
  /// The subject, as a row of the frame's subjects.
  subject: u32,
  /// The recording's position in the dataset index.
  position: u32,
  /// The recording's task.
  task: &'a str,
  /// The unit's text as a content id; 0 for none.
  stimulus: u64,
  /// The unit's word count as written; 0 for a trial.
  length: u32,
  /// The unit's presentation position in its recording, [`UNKNOWN_POSITION`] when unknown.
  presented: u32,
}

impl Readings {
  /// One reading per unit of `frame` that holds at least one epoch, in unit order: its subject, task, stimulus (the
  /// sentence's content id, or a trial's class label id) and word count (0 for a trial). `units[i]` is the unit row
  /// of reading `i`.
  ///
  /// A unit's stimulus is the split's stimulus of the unit ([`Frame::unit_text`]): the unit event's own text, so
  /// every member of a sentence unit, fixation or word, gives the sentence's id whatever its own group event carries;
  /// a unit whose split stimulus is none has stimulus 0. Units of an aggregate (subject-less) recording are left
  /// out, as [`Readings::from_frame`] leaves out their epochs.
  ///
  /// # Errors
  ///
  /// [`VerdictError::View`] outside a fold or when a recording's events do not read, [`VerdictError::Readings`] when
  /// `frame` was made over another dataset than `view`'s or a row or task does not fit, and
  /// [`VerdictError::Cancelled`] when `cancel` fires.
  ///
  /// # Examples
  ///
  /// See [`UnitReadings`].
  pub fn from_units(view: &View, frame: &Frame, cancel: &Cancel) -> Result<UnitReadings, VerdictError> {
    unit_readings_of(view, frame, cancel).map(|(readings, _)| readings)
  }
}

/// [`Readings::from_units`], with each reading's first member as an epoch row: where a stored form reads the roles of
/// another fold.
pub(crate) fn unit_readings_of(
  view: &View,
  frame: &Frame,
  cancel: &Cancel,
) -> Result<(UnitReadings, Vec<u32>), VerdictError> {
  check_dataset(view, frame)?;
  cancel.check()?;

  let members = frame.unit_members()?;
  let index = view.dataset().index();

  count_words(frame, cancel)?;

  let presented = presentations(frame, cancel)?;
  let epochs = frame.epochs();

  // Each unit's values are a few lookups at its first member; the units are many, so they are split over the pool
  // and collected in unit order.
  let found: Vec<Option<Found<'_>>> = members
    .units()
    .par_iter()
    .map(|&unit| {
      cancel.check()?;

      let Some(&first) = members.of(unit).first() else {
        return Ok(None);
      };

      let Some(subject) = frame.subject(first) else {
        return Ok(None);
      };

      let (recording, epoch) = epochs.at_row(first as usize).ok_or_else(|| {
        VerdictError::Readings(format!("epoch row {first} of unit {unit} is not in the frame's epochs"))
      })?;
      let position = recording.position();
      let shown = presented
        .get(&position)
        .and_then(|positions| positions.get(epoch).copied().flatten())
        .unwrap_or(UNKNOWN_POSITION);

      Ok(Some(Found {
        unit,
        first,
        subject,
        position: to_u32(position, "a recording position")?,
        task: index.recordings[position].id.task.as_str(),
        stimulus: frame.unit_text(first).unwrap_or(0),
        length: frame.unit_words(first),
        presented: shown,
      }))
    })
    .collect::<Result<_, VerdictError>>()?;

  let mut columns = ReadingColumns {
    subjects: frame.subjects().to_vec(),
    tasks: task_names(view, frame),
    recording: Some(Vec::with_capacity(found.len())),
    ..ReadingColumns::default()
  };
  let mut units = Vec::with_capacity(found.len());
  let mut roles = Vec::with_capacity(found.len());
  let mut firsts = Vec::with_capacity(found.len());
  let mut positions = Vec::with_capacity(found.len());

  for found in found.into_iter().flatten() {
    let task = task_row(&columns.tasks, found.task)?;

    columns.subject.push(found.subject);
    columns.task.push(task);
    columns.stimulus.push(found.stimulus);
    columns.length.push(found.length);

    if let Some(recordings) = columns.recording.as_mut() {
      recordings.push(found.position);
    }

    positions.push(found.presented);
    units.push(found.unit);
    roles.push(frame.role_of(found.first));
    firsts.push(found.first);
  }

  let readings = UnitReadings {
    readings: Readings::new(columns)?.with_positions(positions)?,
    units,
    roles,
  };

  Ok((readings, firsts))
}
