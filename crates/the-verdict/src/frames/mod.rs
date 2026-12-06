//! [`FrameReadings`]: the readings of a view's frame, and the queries and gallery a fold of it selects; one reading
//! per unit ([`UnitReadings`]) and what gaze alone says about each ([`GazeFeatures`]).

mod gaze;
mod units;

use std::collections::{BTreeSet, HashMap};

use serde::{Deserialize, Serialize};
use the_store::Cancel;
use the_view::{Frame, Role, View};

pub use gaze::{
  GAZE_SLOTS, GAZE_SUMMARIES, GAZE_WIDTH, GazeFeatures, gaze_features, gaze_features_from, has_gaze_route,
};
pub use units::UnitReadings;
pub(crate) use units::unit_readings_of;

use crate::readings::UNKNOWN_POSITION;
use crate::{ReadingColumns, Readings, VerdictError};

/// The readings of a frame, with the epoch row each came from and the role its fold gave it.
///
/// A reading is an epoch the frame holds that belongs to a subject: an aggregate recording (a grand average) has no
/// subject, so it is left out. `rows` and `roles` line up with the readings, so an embedding computed for epoch
/// `rows[i]` belongs to reading `i`.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_store::{Cancel, Store};
/// use the_verdict::Readings;
/// use the_view::{Epoch, Protocol, Signal, Split, View, testing};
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
/// let found = Readings::from_frame(&view, &frame, &Cancel::new())?;
/// let selection = found.selection()?;
///
/// assert_eq!(found.readings.subjects().len(), 5);
/// assert!(selection.queries.iter().all(|&row| found.readings.subject_name(row) == "P01"));
/// assert_eq!(selection.gallery.len(), found.readings.len(), "every reading is a candidate");
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameReadings {
  /// The readings: subject, task, stimulus (the group event's text) and word count of each epoch.
  pub readings: Readings,
  /// The epoch row of each reading, rising.
  pub rows: Vec<u32>,
  /// Each reading's role in the frame's fold; all `None` for a frame outside a fold.
  pub roles: Vec<Option<Role>>,
}

/// The queries of a fold and the readings they are ranked among, as rows of the [`Readings`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
  /// The held-out subject's readings: those with the test role.
  pub queries: Vec<usize>,
  /// Every reading; a cross-reader gallery leaves out a query's own subject on its own.
  pub gallery: Vec<usize>,
}

impl Readings {
  /// The readings of `frame`, over the recordings `view` selects.
  ///
  /// The stimulus of an epoch is the content id of its group event's text (0 when it has none), its length the word
  /// count of that sentence (0, unknown, for a trial or any group that is not a sentence), and its presentation
  /// position the ordinal of its outermost event ([`RecordingEpochs::presentation`]).
  ///
  /// [`RecordingEpochs::presentation`]: the_view::RecordingEpochs::presentation
  ///
  /// # Errors
  ///
  /// [`VerdictError::Readings`] when `frame` was made over another dataset than `view`'s or an epoch row, recording
  /// position or task does not fit (a reading is never skipped),
  /// [`VerdictError::Cancelled`] when `cancel` fires, and [`VerdictError::View`] when a recording's events do not
  /// read.
  pub fn from_frame(view: &View, frame: &Frame, cancel: &Cancel) -> Result<FrameReadings, VerdictError> {
    let epochs = frame.epochs();

    check_dataset(view, frame)?;

    let index = view.dataset().index();
    let recordings = epochs.recordings();
    let tasks = task_names(view, frame);

    let mut columns = ReadingColumns {
      subjects: frame.subjects().to_vec(),
      tasks,
      recording: Some(Vec::new()),
      ..ReadingColumns::default()
    };

    let mut rows = Vec::new();
    let mut roles = Vec::new();
    let mut positions = Vec::new();

    // One recording at a time: the work per epoch is a few lookups, and each recording's word-count and position
    // passes are already parallel on the caller's pool.
    for recording in &recordings {
      cancel.check()?;

      let counts = recording.word_counts()?;
      let presented = recording.presentation()?;
      let task = &index.recordings[recording.position()].id.task;
      let position = to_u32(recording.position(), "a recording position")?;

      let task = task_row(&columns.tasks, task)?;

      for epoch in 0..recording.len() {
        let row = to_u32(recording.row(epoch), "an epoch row")?;

        let Some(subject) = frame.holds(row).then(|| frame.subject(row)).flatten() else {
          continue;
        };

        columns.subject.push(subject);
        columns.task.push(task);
        columns.stimulus.push(frame.text(row).unwrap_or(0));
        columns.length.push(counts.get(epoch).copied().unwrap_or(0));

        if let Some(recordings) = columns.recording.as_mut() {
          recordings.push(position);
        }

        positions.push(presented.get(epoch).copied().flatten().unwrap_or(UNKNOWN_POSITION));
        rows.push(row);
        roles.push(frame.role_of(row));
      }
    }

    Ok(FrameReadings {
      readings: Readings::new(columns)?.with_positions(positions)?,
      rows,
      roles,
    })
  }
}

/// `value` as a u32, or an error naming `what`: a reading is never skipped because its row does not fit.
fn to_u32(value: usize, what: &str) -> Result<u32, VerdictError> {
  u32::try_from(value).map_err(|_| VerdictError::Readings(format!("{what} ({value}) does not fit a 32-bit row")))
}

/// Refuses a frame made over another dataset than `view`'s.
fn check_dataset(view: &View, frame: &Frame) -> Result<(), VerdictError> {
  let epochs = frame.epochs();

  if epochs.dataset() == view.key() {
    return Ok(());
  }

  Err(VerdictError::Readings(format!(
    "the frame was made over dataset index {}, not {}",
    epochs.dataset(),
    view.key()
  )))
}

/// The tasks of the recordings `frame` reads, sorted, without repeats: a reading's task is a row of this list.
fn task_names(view: &View, frame: &Frame) -> Vec<String> {
  let index = view.dataset().index();

  frame
    .epochs()
    .recordings()
    .iter()
    .map(|recording| index.recordings[recording.position()].id.task.to_string())
    .collect::<BTreeSet<_>>()
    .into_iter()
    .collect()
}

/// Computes each recording's word counts once, one recording at a time, before a parallel pass reads them.
///
/// A recording's counts are made by a parallel pass of their own and then kept; asked for first from inside a
/// parallel pass over units, several threads could each make the same recording's counts before one is kept. A
/// recording whose counts are already kept costs one lookup here.
fn count_words(frame: &Frame, cancel: &Cancel) -> Result<(), VerdictError> {
  for recording in frame.epochs().recordings() {
    cancel.check()?;
    recording.word_counts()?;
  }

  Ok(())
}

/// Each recording's epoch positions ([`RecordingEpochs::presentation`]), by the recording's position in the dataset
/// index, one recording at a time (each pass is parallel on its own).
///
/// [`RecordingEpochs::presentation`]: the_view::RecordingEpochs::presentation
fn presentations(frame: &Frame, cancel: &Cancel) -> Result<HashMap<usize, Vec<Option<u32>>>, VerdictError> {
  let recordings = frame.epochs().recordings();
  let mut found = HashMap::with_capacity(recordings.len());

  for recording in recordings {
    cancel.check()?;
    found.insert(recording.position(), recording.presentation()?);
  }

  Ok(found)
}

/// The row of `task` in the sorted `tasks`.
///
/// Every task is found by construction; a miss is a corrupt index, never a reading to skip.
fn task_row(tasks: &[String], task: &str) -> Result<u32, VerdictError> {
  tasks
    .binary_search_by(|known| known.as_str().cmp(task))
    .map_err(|_| VerdictError::Readings(format!("the task `{task}` is missing from the frame's tasks")))
    .and_then(|at| to_u32(at, "a task row"))
}

impl FrameReadings {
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

  /// The queries and gallery of the frame's fold: the test-role readings, ranked among every reading.
  ///
  /// # Errors
  ///
  /// [`VerdictError::NotApplicable`] when no reading has the test role: the frame is outside a fold.
  pub fn selection(&self) -> Result<Selection, VerdictError> {
    let queries = self.with_role(Role::Test);

    if queries.is_empty() {
      return Err(VerdictError::NotApplicable(
        "the frame has no test readings: fold it first".into(),
      ));
    }

    Ok(Selection {
      queries,
      gallery: self.readings.all_rows(),
    })
  }
}
