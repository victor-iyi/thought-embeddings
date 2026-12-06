//! Building the units artifact of a (dataset, unit kind): every unit with its subject, task and stimulus, the
//! stimuli's canonical classes, and their near-duplicate graph.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;
use the_ir::layout::{NO_TEXT, event, event_text};
use the_ir::{ContentId, EventKind, IrError, Recording, TextTable};
use the_store::{Cancel, FileEntry, NpyWriter};

use super::Names;
use crate::error::ViewError;
use crate::json::write_json;
use crate::splits::near::{canonical_normalized, near_graph};
use crate::splits::unit_column::NONE;
use crate::splits::{CLASSES, NAMES, NEAR, NEAR_OFFSETS, STIMULI, UNIT_COLUMNS, UNIT_ROWS, unit_column, unit_row};
use crate::table::code;

/// One unit while the units are gathered: its row, subject, task, content id and whether it has neural samples.
type Gathered = ([i64; unit_row::WIDTH], u32, u32, u64, bool);

/// Every unit of kind `unit` in `recordings`, per recording in (recording, event) order, with the subject and task
/// names; on all cores.
///
/// # Arguments
///
/// * `recordings` - every recording of the dataset index, opened, in index order.
/// * `cancel` - polled before each recording.
///
/// # Errors
///
/// [`ViewError::Ir`] if a table does not read, [`ViewError::Cancelled`] once `cancel` fires.
fn gather(
  recordings: &[Arc<Recording>],
  unit: EventKind,
  cancel: &Cancel,
) -> Result<(Vec<Vec<Gathered>>, Names), ViewError> {
  let sorted = |names: BTreeSet<String>| names.into_iter().collect::<Vec<_>>();

  let names = Names {
    subjects: sorted(
      recordings
        .iter()
        .filter(|r| !r.meta().id.aggregate)
        .map(|r| r.meta().id.subject.to_string())
        .collect(),
    ),
    tasks: sorted(recordings.iter().map(|r| r.meta().id.task.to_string()).collect()),
  };

  let index_of = |list: &[String], name: &str| {
    list
      .binary_search_by(|entry| entry.as_str().cmp(name))
      .ok()
      .and_then(|i| u32::try_from(i).ok())
      .unwrap_or(NONE)
  };

  let per_recording = recordings
    .par_iter()
    .enumerate()
    .map(|(position, recording)| -> Result<Vec<Gathered>, ViewError> {
      cancel.check()?;

      let id = &recording.meta().id;

      let subject = if id.aggregate {
        NONE
      } else {
        index_of(&names.subjects, &id.subject)
      };

      let task = index_of(&names.tasks, &id.task);

      let (events, texts) = (recording.events()?, recording.event_texts()?);

      // Whether each event has an extent in a neural stream: the recording's own answer, the one the dataset index
      // counts its capabilities by.
      let neural = recording.neural_events()?;

      Ok(
        events
          .par_iter()
          .zip(texts.par_iter())
          .enumerate()
          .filter(|(_, (columns, _))| columns[event::KIND] == unit.code())
          .map(|(row, (_, text))| {
            (
              [code(position), code(row)],
              subject,
              task,
              text[event_text::TEXT],
              neural[row],
            )
          })
          .collect(),
      )
    })
    .collect::<Result<Vec<_>, _>>()?;

  Ok((per_recording, names))
}

/// Writes the units of kind `unit` over every recording into `dir`: rows, columns, stimuli, their canonical classes
/// and near-duplicate graph, and the names. `texts` holds the dataset's texts.
///
/// # Arguments
///
/// * `recordings` - every recording of the dataset index, opened, in index order.
/// * `cancel` - polled before each recording and each stimulus of the near-duplicate join.
/// * `dir` - an empty directory (a store producer's staging directory).
///
/// # Errors
///
/// [`ViewError::Ir`] if a table does not read or a unit's text is not in the dataset's texts, [`near_graph`]'s,
/// [`ViewError::Cancelled`] once `cancel` fires, and [`ViewError::Store`] if a file cannot be written.
pub(super) fn write_units(
  recordings: &[Arc<Recording>],
  unit: EventKind,
  texts: &TextTable,
  cancel: &Cancel,
  dir: &Path,
) -> Result<Vec<FileEntry>, ViewError> {
  let (gathered, names) = gather(recordings, unit, cancel)?;

  let mut stimuli: Vec<u64> = gathered
    .par_iter()
    .flat_map_iter(|recording| recording.iter().map(|g| g.3))
    .filter(|&text| text != NO_TEXT)
    .collect();

  stimuli.par_sort_unstable();
  stimuli.dedup();

  let canonical = stimuli
    .par_iter()
    .map(|&id| {
      texts
        .get(ContentId(id))
        .map(|(_, text)| canonical_normalized(text))
        .ok_or_else(|| {
          ViewError::Ir(IrError::invalid(
            dir,
            format!("content id {id:016x} is not in the dataset's texts"),
          ))
        })
    })
    .collect::<Result<Vec<String>, _>>()?;

  let mut by_text: Vec<u32> = (0..u32::try_from(stimuli.len()).unwrap_or(u32::MAX)).collect();
  by_text.par_sort_unstable_by(|&a, &b| canonical[a as usize].cmp(&canonical[b as usize]));

  let mut classes = vec![0_u32; stimuli.len()];
  let mut class = 0_u32;

  for pair in by_text.windows(2) {
    if canonical[pair[0] as usize] != canonical[pair[1] as usize] {
      class += 1;
    }

    classes[pair[1] as usize] = class;
  }

  let (near_offsets, near) = near_graph(&canonical, cancel)?;

  let rows: Vec<[i64; unit_row::WIDTH]> = gathered
    .par_iter()
    .flat_map_iter(|recording| recording.iter().map(|g| g.0))
    .collect();

  let columns: Vec<[u32; unit_column::WIDTH]> = gathered
    .par_iter()
    .flat_map_iter(|recording| recording.iter())
    .map(|&(_, subject, task, text, neural)| {
      let stimulus = if text == NO_TEXT {
        NONE
      } else {
        stimuli
          .binary_search(&text)
          .ok()
          .and_then(|s| u32::try_from(s).ok())
          .unwrap_or(NONE)
      };

      [subject, task, stimulus, u32::from(neural)]
    })
    .collect();

  let entries = vec![
    NpyWriter::write_rows(dir, UNIT_ROWS, &rows)?,
    NpyWriter::write_rows(dir, UNIT_COLUMNS, &columns)?,
    NpyWriter::write_vec(dir, STIMULI, &stimuli)?,
    NpyWriter::write_vec(dir, CLASSES, &classes)?,
    NpyWriter::write_vec(dir, NEAR_OFFSETS, &near_offsets)?,
    NpyWriter::write_vec(dir, NEAR, &near)?,
  ];

  write_json(dir, NAMES, &names)?;

  Ok(entries)
}
