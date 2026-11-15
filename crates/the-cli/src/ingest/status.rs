//! `the ingest status`: what is built, per dataset, from its two pins.

use std::process::ExitCode;

use color_eyre::eyre::Result;
use serde::Serialize;
use the::data;
use the::ingest::{SourceIndex, pinned_index, pinned_source};
use the::ir::DatasetIndex;
use the::store::{Key, Store};

use super::index::{print_index, print_source};
use crate::output::emit;

/// One built dataset, as `--json` prints it.
#[derive(Debug, Serialize)]
struct Built<'a> {
  /// The dataset id.
  dataset: &'a str,
  /// The pinned source index; `null` when only the dataset index is pinned.
  source: Option<Pinned<'a, SourceIndex>>,
  /// The pinned dataset index; `null` when only the source index is pinned.
  index: Option<Pinned<'a, DatasetIndex>>,
}

/// A pinned index with the key of the artifact holding it.
#[derive(Debug, Serialize)]
struct Pinned<'a, T> {
  /// The index artifact's key.
  key: Key,
  /// The index itself.
  index: &'a T,
}

impl<'a, T> Pinned<'a, T> {
  /// The pair a pin lookup returns, borrowed for printing.
  fn new((key, index): &'a (Key, T)) -> Self {
    Self { key: *key, index }
  }
}

/// Prints what is built: per dataset, its pinned dataset index and its pinned source index with per-unit parity.
///
/// `only` names one dataset; without it, every implemented dataset is looked up. With `json`, one array of [`Built`]
/// objects is printed instead: an empty array when nothing is built.
///
/// Only the two index files are read: no recording is opened and no text is read.
///
/// # Errors
///
/// [`IngestError::UnknownDataset`] for an id with no adapter, or an error if a pin or an index cannot be read or the
/// JSON cannot be written.
///
/// [`IngestError::UnknownDataset`]: the::ingest::IngestError::UnknownDataset
pub(super) fn status(store: &Store, only: Option<&str>, json: bool) -> Result<ExitCode> {
  let ids: Vec<&str> = match only {
    Some(id) => vec![data::adapter(id)?.id()],
    None => data::IMPLEMENTED.to_vec(),
  };

  let mut found = Vec::new();

  for id in ids {
    let source = pinned_source(store, id)?;
    let dataset = pinned_index(store, id)?;

    if source.is_some() || dataset.is_some() {
      found.push((id, source, dataset));
    }
  }

  if json {
    let built: Vec<Built<'_>> = found
      .iter()
      .map(|(id, source, dataset)| Built {
        dataset: id,
        source: source.as_ref().map(Pinned::new),
        index: dataset.as_ref().map(Pinned::new),
      })
      .collect();

    emit(&built)?;

    return Ok(ExitCode::SUCCESS);
  }

  if found.is_empty() {
    println!("nothing built yet: run `the ingest build --dataset ID` (add `--fetch` to download it first)");

    return Ok(ExitCode::SUCCESS);
  }

  for (_, source, dataset) in &found {
    if let Some((key, index)) = dataset {
      print_index(*key, index);
    }

    if let Some((key, source)) = source {
      print_source(*key, source);
    }
  }

  Ok(ExitCode::SUCCESS)
}
