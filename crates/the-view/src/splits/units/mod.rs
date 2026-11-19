//! The units of a (dataset, unit kind), mapped: [`UnitTable`] with its checks, its [`Names`] and the units a
//! protocol can place, and `View::split_units`, which builds or finds the artifact once for each `View`.

mod build;

use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use the_ir::layout::{EVENT_TEXTS, EVENTS, EXTENTS};
use the_ir::{EventKind, IrError, StreamKind};
use the_store::{Key, NpyTable, Recipe, producer};

use self::build::write_units;
use super::spec::{Exclusion, Protocol};
use super::unit_column::NONE;
use super::{
  CLASSES, NAMES, NEAR, NEAR_OFFSETS, SPLIT_UNITS_VERSION, STIMULI, UNIT_COLUMNS, UNIT_ROWS, unit_column, unit_row,
};
use crate::error::ViewError;
use crate::json::read_json;
use crate::produce::produce;
use crate::table::{at, flat, open_flat, open_rows};
use crate::view::View;

/// Subject and task names, by the indexes the unit columns hold.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Names {
  /// Subjects of the non-aggregate recordings, sorted.
  pub(super) subjects: Vec<String>,
  /// Tasks of every recording, sorted.
  pub(super) tasks: Vec<String>,
}

/// The units of a (dataset, unit kind), mapped from their artifact.
#[derive(Debug)]
pub(crate) struct UnitTable {
  /// The artifact's content hash: what a split is keyed on.
  pub(super) output: Key,
  /// The units table.
  rows: NpyTable<i64, { unit_row::WIDTH }>,
  /// The unit columns.
  columns: NpyTable<u32, { unit_column::WIDTH }>,
  /// The stimuli's canonical classes.
  classes: NpyTable<u32, 1>,
  /// The near-duplicate offsets.
  near_offsets: NpyTable<i64, 1>,
  /// The near-duplicate neighbours.
  near: NpyTable<u32, 1>,
  /// The stimuli's content ids, sorted: a stimulus is its row here.
  ids: NpyTable<u64, 1>,
  /// How many stimuli there are.
  pub(super) stimuli: usize,
  /// Subject and task names.
  pub(super) names: Names,
  /// The qualifying units and other units' exclusions, once computed, for protocols that place by stimulus (1) or
  /// not (0).
  qualified: Mutex<[Option<Arc<Qualified>>; 2]>,
}

/// The units a protocol can place, in order, and how many of the rest each reason excludes.
pub(super) type Qualified = (Vec<u32>, [u64; Exclusion::ALL.len()]);

impl UnitTable {
  /// Maps the units artifact in `dir` and checks, on all cores, what the folds rely on.
  ///
  /// What is checked:
  ///
  /// - the shapes;
  /// - rows sorted, naming recordings that exist;
  /// - every column within its names, stimuli or flag;
  /// - stimuli sorted, each with a class;
  /// - the near-duplicate graph's offsets rising to its length, and its neighbours naming stimuli.
  ///
  /// # Arguments
  ///
  /// * `output` - its content hash.
  /// * `recordings` - how many recordings the dataset index has.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] naming the broken invariant, [`ViewError::Store`] if a table has the wrong dtype.
  pub(super) fn open(dir: &Path, output: Key, recordings: usize) -> Result<Self, ViewError> {
    let ids: NpyTable<u64, 1> = open_flat(dir, STIMULI)?;

    let table = Self {
      output,
      rows: open_rows(dir, UNIT_ROWS)?,
      columns: open_rows(dir, UNIT_COLUMNS)?,
      classes: open_flat(dir, CLASSES)?,
      near_offsets: open_flat(dir, NEAR_OFFSETS)?,
      near: open_flat(dir, NEAR)?,
      stimuli: flat(&ids).len(),
      ids,
      names: read_json(dir, NAMES)?,
      qualified: Mutex::new([None, None]),
    };

    let invalid = |reason: String| ViewError::Ir(IrError::invalid(dir, reason));

    let (classes, offsets, near) = (flat(&table.classes), flat(&table.near_offsets), flat(&table.near));

    if !(table.rows().len() == table.columns().len()
      && classes.len() == table.stimuli
      && offsets.len() == table.stimuli + 1)
    {
      return Err(invalid("the units' tables disagree in shape".into()));
    }

    let (rows, columns, ids) = (table.rows(), table.columns(), table.stimuli_ids());
    let (subjects, tasks, stimuli) = (table.names.subjects.len(), table.names.tasks.len(), table.stimuli);

    let rows_ok = rows.par_windows(2).all(|pair| pair[0] < pair[1])
      && rows.par_iter().all(|row| at(row[unit_row::RECORDING]) < recordings);

    let columns_ok = columns.par_iter().all(|c| {
      (c[unit_column::SUBJECT] == NONE || (c[unit_column::SUBJECT] as usize) < subjects)
        && (c[unit_column::TASK] as usize) < tasks
        && (c[unit_column::STIMULUS] == NONE || (c[unit_column::STIMULUS] as usize) < stimuli)
        && c[unit_column::NEURAL] <= 1
    });

    let stimuli_ok =
      ids.par_windows(2).all(|pair| pair[0] < pair[1]) && classes.par_iter().all(|&c| (c as usize) < stimuli.max(1));

    let graph_ok = offsets.first() == Some(&0)
      && offsets.last().is_some_and(|&end| at(end) == near.len())
      && offsets.par_windows(2).all(|pair| pair[0] <= pair[1])
      && near.par_iter().all(|&s| (s as usize) < stimuli);

    if !(rows_ok && columns_ok && stimuli_ok && graph_ok) {
      return Err(invalid(format!(
        "units sorted and named {rows_ok}, columns in range {columns_ok}, stimuli sorted {stimuli_ok}, near-duplicate \
         graph sound {graph_ok}"
      )));
    }

    Ok(table)
  }

  /// Every unit's row.
  pub(super) fn rows(&self) -> &[[i64; unit_row::WIDTH]] {
    self.rows.rows()
  }

  /// Every unit's columns.
  pub(super) fn columns(&self) -> &[[u32; unit_column::WIDTH]] {
    self.columns.rows()
  }

  /// Each stimulus's content id, sorted.
  pub(super) fn stimuli_ids(&self) -> &[u64] {
    flat(&self.ids)
  }

  /// Each stimulus's canonical class.
  pub(super) fn classes(&self) -> &[u32] {
    flat(&self.classes)
  }

  /// Stimulus `s`'s near-duplicates.
  pub(super) fn neighbours(&self, s: u32) -> &[u32] {
    let (offsets, near) = (flat(&self.near_offsets), flat(&self.near));
    let s = s as usize;

    match (offsets.get(s), offsets.get(s + 1)) {
      (Some(&start), Some(&end)) => near.get(at(start)..at(end)).unwrap_or(&[]),
      _ => &[],
    }
  }

  /// The units `protocol` can place at all (a subject, neural samples, and a text where it places by stimulus), in
  /// order, and how many of the rest each reason excludes: computed once per table for each kind of protocol.
  pub(super) fn qualifying(&self, protocol: Protocol) -> Arc<Qualified> {
    let slot = usize::from(protocol.by_stimulus());

    if let Some(kept) = &self.qualified.lock().unwrap_or_else(PoisonError::into_inner)[slot] {
      return Arc::clone(kept);
    }

    // Computed without the lock (it is parallel); the first kept wins.
    let computed = Arc::new(self.qualify(protocol));
    let mut held = self.qualified.lock().unwrap_or_else(PoisonError::into_inner);

    Arc::clone(held[slot].get_or_insert(computed))
  }

  /// [`UnitTable::qualifying`], computed on all cores.
  fn qualify(&self, protocol: Protocol) -> Qualified {
    let reason = |c: &[u32; unit_column::WIDTH]| {
      if c[unit_column::SUBJECT] == NONE {
        Some(Exclusion::Aggregate)
      } else if c[unit_column::NEURAL] == 0 {
        Some(Exclusion::NoNeural)
      } else if protocol.by_stimulus() && c[unit_column::STIMULUS] == NONE {
        Some(Exclusion::NoText)
      } else {
        None
      }
    };

    let columns = self.columns();

    let units = (0..columns.len())
      .into_par_iter()
      .filter(|&u| reason(&columns[u]).is_none())
      .filter_map(|u| u32::try_from(u).ok())
      .collect();

    let excluded = columns
      .par_iter()
      .filter_map(reason)
      .fold(
        || [0_u64; Exclusion::ALL.len()],
        |mut counts, why| {
          counts[why as usize] += 1;
          counts
        },
      )
      .reduce(
        || [0_u64; Exclusion::ALL.len()],
        |mut a, b| {
          for (x, y) in a.iter_mut().zip(b) {
            *x += y;
          }

          a
        },
      );

    (units, excluded)
  }
}

impl View {
  /// The units of kind `unit` over every recording.
  ///
  /// They come from one store artifact per (dataset, unit kind), shared by every split and keyed by what it reads.
  /// The key is read from the recordings' manifests, without hashing their files. The `View` keeps the table it
  /// opened, so the second split of a unit kind asks the store nothing.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] if a recording is not in the store or its manifest lacks a table; then as [`write_units`] and
  /// the store fail.
  pub(super) fn split_units(&self, unit: EventKind) -> Result<Arc<UnitTable>, ViewError> {
    self.split_units.get_or_open(&unit, || {
      self.cancel().check()?;

      let index = self.dataset().index();
      let invalid = |reason: String| ViewError::Ir(IrError::invalid(self.dataset().dir(), reason));
      let read = [EVENTS, EVENT_TEXTS, EXTENTS];

      let described = index
        .recordings
        .par_iter()
        .map(|entry| {
          let manifest = self
            .store()
            .manifest(&entry.key)?
            .ok_or_else(|| invalid(format!("recording {} is not in the store", entry.key)))?;

          let hashes = read
            .iter()
            .map(|name| {
              manifest
                .files
                .iter()
                .find(|file| file.path == *name)
                .map(|file| file.blake3.to_hex())
                .ok_or_else(|| invalid(format!("recording {} has no {name}", entry.key)))
            })
            .collect::<Result<Vec<String>, ViewError>>()?;

          let neural: Vec<usize> = entry
            .streams
            .iter()
            .enumerate()
            .filter(|(_, stream)| stream.kind == StreamKind::Neural)
            .map(|(i, _)| i)
            .collect();

          Ok((&entry.id.subject, &entry.id.task, entry.id.aggregate, neural, hashes))
        })
        .collect::<Result<Vec<_>, ViewError>>()?;

      let recipe = Recipe::new(
        "view.split_units",
        producer!("the-view/split-units", SPLIT_UNITS_VERSION),
      )
      .params(&(unit, &described))?;

      let (artifact, _) = produce(self.store(), &recipe, |dir| {
        write_units(
          &self.every_recording()?,
          unit,
          self.dataset().texts(),
          self.cancel(),
          dir,
        )
      })?;

      UnitTable::open(&artifact.dir, artifact.manifest.output, index.recordings.len())
    })
  }
}
