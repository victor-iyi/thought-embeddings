//! Unit tests of the masks' private parts: grouping epochs by unit, tables that do not depend on how recordings
//! are batched, and tables that break what their readers rely on.

use the_ir::EventKind;

use super::build::{counted, grouped, write};
use super::tables::MaskTables;
use super::{MaskReport, NAN, NAN_RUNS, NO_UNIT, OWNERS, UNIT_EPOCH_OFFSETS, UNIT_EPOCHS, UNITS};
use crate::epochs::{Epoch, REPORT, Tables};
use crate::error::ViewError;
use crate::json::write_json;
use crate::table::by_hand::{write_flat, write_rows};

#[test]
fn epochs_are_grouped_by_unit_in_unit_order_and_rise_within_a_unit() {
  // Six epochs over four units: unit 2 has none, one epoch has no unit, and unit 0's epochs are not side by side.
  let owners = [1, 0, 3, NO_UNIT, 0, 3];
  let counts = counted(&owners, 4);

  assert_eq!(counts, [2, 1, 0, 2]);
  assert_eq!(grouped(&owners, &counts), [1, 4, 0, 2, 5]);

  assert_eq!(counted(&[], 2), [0, 0]);
  assert!(grouped(&[], &[0, 0]).is_empty(), "no epoch, nothing listed");
}

#[test]
fn the_tables_are_the_same_bytes_however_the_recordings_are_batched() -> Result<(), Box<dyn std::error::Error>> {
  let root = crate::testing::tempdir()?;
  let store = the_store::Store::open(root.path())?;
  crate::testing::reading(&store, "reading")?;
  crate::testing::dropouts(&store, "dropouts")?;

  // Every table's entry (its bytes' hash) and the report, for one way of weighing a dataset's recordings.
  let written = |dataset: &str, anchor: EventKind, unit: EventKind, weights: &[u64]| {
    let view = crate::View::open(&store, dataset)?;
    let epochs = view.epochs(&Epoch::new(anchor, "eeg"))?;
    let nan = view.nan("eeg")?;
    let dir = crate::testing::tempdir()?;
    let eyes = anchor == EventKind::Fixation;

    let entries = write(
      &view.every_recording()?,
      weights,
      epochs.tables(),
      &nan,
      (unit, eyes),
      &the_store::Cancel::new(),
      dir.path(),
    )?;

    Ok::<_, Box<dyn std::error::Error>>((entries, std::fs::read(dir.path().join(REPORT))?))
  };

  // Words under fixation epochs, in two recordings: units, owners and each unit's epochs are numbered across them.
  let together = written("reading", EventKind::Fixation, EventKind::Word, &[0, 0])?;
  assert_eq!(together.0.len(), 6, "six tables");

  assert_eq!(
    together,
    written("reading", EventKind::Fixation, EventKind::Word, &[u64::MAX; 2])?,
    "a batch each"
  );

  // Trials in three recordings, with NaN runs in the second and third: the runs' epochs are numbered across them.
  let together = written("dropouts", EventKind::Trial, EventKind::Trial, &[0, 0, 0])?;

  for weights in [[u64::MAX, 0, 0], [0, u64::MAX, 0], [u64::MAX; 3]] {
    assert_eq!(
      together,
      written("dropouts", EventKind::Trial, EventKind::Trial, &weights)?,
      "weights {weights:?}"
    );
  }

  Ok(())
}

/// A masks artifact's tables, as rows: well-formed by default, over two recordings with two and one epochs of ten
/// elements each.
#[derive(Debug, Clone)]
struct Written {
  /// The units table.
  units: Vec<[i64; 4]>,
  /// The per-epoch NaN table.
  nan: Vec<[i64; 2]>,
  /// The NaN runs.
  runs: Vec<[i64; 3]>,
  /// Each epoch's unit.
  owners: Vec<i64>,
  /// The units' epochs.
  unit_epochs: Vec<i64>,
  /// The offsets into them.
  offsets: Vec<i64>,
  /// Units per recording, as the reports count them.
  counted: [u64; 2],
}

impl Default for Written {
  fn default() -> Self {
    Self {
      // Recording 1's second unit (event 5) has no epoch.
      units: vec![[0, 0, -1, 1], [0, 1, -1, 1], [1, 0, -1, 1], [1, 5, -1, 0]],
      nan: vec![[0, 10], [3, 10], [10, 10]],
      runs: vec![[1, 2, 3], [2, 0, 10]],
      owners: vec![0, 1, 2],
      unit_epochs: vec![0, 1, 2],
      offsets: vec![0, 1, 2, 3, 3],
      counted: [2, 2],
    }
  }
}

impl Written {
  /// Writes the tables beside an epochs artifact of three one-segment epochs and opens them against it.
  fn open(&self) -> Result<MaskTables, ViewError> {
    let dir = crate::testing::tempdir().map_err(|error| ViewError::Request(error.to_string()))?;
    let dir = dir.path();

    // Recording 0 has two epochs of ten rows, recording 1 one.
    let tables = Tables::by_hand(
      dir,
      &[[0, 0, 0, 1, 10], [0, 1, 1, 1, 10], [1, 0, 2, 1, 10]],
      &[[0, 0, 0, 0, 10], [1, 0, 0, 10, 10], [0, 0, 0, 0, 10]],
      &[[0, 2], [2, 1]],
    )?;

    // The masks' own tables go in a directory of their own: both artifacts name a `report.json`.
    let masks = dir.join("masks");
    std::fs::create_dir(&masks).map_err(|error| ViewError::Request(error.to_string()))?;

    write_rows(&masks, UNITS, &self.units)?;
    write_rows(&masks, NAN, &self.nan)?;
    write_rows(&masks, NAN_RUNS, &self.runs)?;
    write_flat(&masks, OWNERS, &self.owners)?;
    write_flat(&masks, UNIT_EPOCHS, &self.unit_epochs)?;
    write_flat(&masks, UNIT_EPOCH_OFFSETS, &self.offsets)?;

    let reports: Vec<MaskReport> = self
      .counted
      .iter()
      .map(|&units| MaskReport {
        units,
        ..MaskReport::default()
      })
      .collect();

    write_json(&masks, REPORT, &reports)?;

    MaskTables::open(&masks, &tables)
  }
}

#[test]
fn masks_that_break_an_invariant_their_readers_rely_on_are_refused() {
  let sound = Written::default();
  let opened = sound.open();

  assert!(opened.is_ok(), "the well-formed tables open: {:?}", opened.err());

  let refused = |broken: Written, why: &str| {
    assert!(matches!(broken.open(), Err(ViewError::Ir(_))), "{why}");
  };

  let mut broken = sound.clone();
  broken.units.swap(0, 1);
  refused(broken, "units out of (recording, event) order");

  let mut broken = sound.clone();
  broken.units[3] = [2, 5, -1, 0];
  refused(broken, "a unit of a recording that does not exist");

  let mut broken = sound.clone();
  broken.counted = [3, 2];
  refused(broken, "a report that counts other units");

  let mut broken = sound.clone();
  (broken.nan[1], broken.runs[0]) = ([11, 10], [1, 0, 11]);
  refused(broken, "more NaN than elements");

  let mut broken = sound.clone();
  broken.runs[0] = [1, 8, 3];
  refused(broken, "a run past its epoch's elements");

  let mut broken = sound.clone();
  broken.nan[1] = [4, 10];
  refused(broken, "runs that do not sum to the count");

  let mut broken = sound.clone();
  broken.runs.remove(0);
  refused(broken, "an epoch with NaN and no run");

  let mut broken = sound.clone();
  broken.runs.swap(0, 1);
  refused(broken, "runs out of order");

  // Self-consistent in every other way: epoch 0 (recording 0) is listed and counted by unit 2 (recording 1).
  let mut broken = sound.clone();
  (broken.owners, broken.unit_epochs) = (vec![2, 1, 2], vec![1, 0, 2]);
  (broken.offsets, broken.units[0][3], broken.units[2][3]) = (vec![0, 0, 1, 3, 3], 0, 2);
  refused(broken, "an epoch owned by a unit of another recording");

  let mut broken = sound.clone();
  broken.owners[2] = 9;
  refused(broken, "an epoch owned by a unit that does not exist");

  let mut broken = sound.clone();
  broken.unit_epochs = vec![1, 0, 2];
  refused(broken, "a unit listing an epoch it does not own");

  let mut broken = sound.clone();
  broken.offsets = vec![0, 2, 2, 3, 3];
  refused(broken, "offsets that disagree with the units' epoch counts");

  let mut broken = sound.clone();
  (broken.owners[1], broken.units[1][3]) = (NO_UNIT, 0);
  refused(broken, "a unit listing an epoch nothing owns");

  let mut broken = sound.clone();
  broken.owners.pop();
  refused(broken, "fewer owners than epochs");

  let mut broken = sound.clone();
  broken.nan.pop();
  refused(broken, "fewer NaN rows than epochs");

  let mut broken = sound;
  broken.offsets.pop();
  refused(broken, "fewer offsets than units need");
}
