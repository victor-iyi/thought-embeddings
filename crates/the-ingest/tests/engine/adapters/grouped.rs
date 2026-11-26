//! The demo with a native parse in column groups, of which the lowering reads only one.

use std::fs;
use std::io::Read;
use std::path::Path;

use the_ingest::testing::{CheckedDemo, lower_text};
use the_ingest::{Adapter, Compared, IngestError, Job, Lowering, Native, Parity, Source, Unit};
use the_ir::{DatasetCard, DatasetId};
use the_store::{Artifact, Cancel, FileEntry, Producer, producer};

use super::demo::local;

/// The demo with a native parse that splits each file into the trials the lowering reads (`text/`, comment lines
/// dropped) and the raw bytes it does not (`raw/`); the lowering takes only `text/` as input.
pub(crate) struct Grouped;

impl Adapter for Grouped {
  fn id(&self) -> &'static DatasetId {
    const { &DatasetId::from_static("demo") }
  }

  fn card(&self) -> DatasetCard {
    local().card()
  }

  fn expected(&self) -> &'static str {
    "<subject>.csv"
  }

  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
    local().discover(root)
  }

  fn native(&self) -> Option<&dyn Native> {
    Some(self)
  }

  fn lowering(&self) -> Producer {
    producer!("test/demo-grouped-lower", 1)
  }

  fn lower(
    &self,
    input: &Lowering<'_>,
    _: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    let trials = input.native.unwrap().path("text/trials.csv")?;
    let text = fs::read_to_string(&trials).map_err(|source| IngestError::io(&trials, source))?;

    lower_text(input, &text, dir, job)
  }
}

impl Native for Grouped {
  fn kind(&self) -> &'static str {
    "demo.grouped"
  }

  fn producer(&self) -> Producer {
    producer!("test/demo-grouped", 1)
  }

  fn groups(&self) -> &'static [&'static str] {
    &["text/"]
  }

  fn parse(&self, _: &Unit, sources: &mut [Source], dir: &Path, _: &Job<'_>) -> Result<Vec<FileEntry>, IngestError> {
    let mut raw = String::new();

    sources[0]
      .read_to_string(&mut raw)
      .map_err(|source| IngestError::io(dir, source))?;

    let trials: String = raw
      .split_inclusive('\n')
      .filter(|line| !line.starts_with('#'))
      .collect();

    for (folder, bytes) in [("text", trials), ("raw", raw)] {
      fs::create_dir_all(dir.join(folder)).map_err(|source| IngestError::io(dir, source))?;

      let name = if folder == "text" { "trials.csv" } else { "source.csv" };
      fs::write(dir.join(folder).join(name), bytes).map_err(|source| IngestError::io(dir, source))?;
    }

    Ok(Vec::new())
  }

  fn parity(&self) -> Option<&dyn Parity> {
    Some(self)
  }
}

impl Parity for Grouped {
  fn producer(&self) -> Producer {
    producer!("test/demo-grouped-digest", 1)
  }

  /// The BLAKE3 of the trials, comments dropped: what an independent reader of the trials would compute.
  fn digest(&self, native: &Artifact, _: &Cancel) -> Result<Vec<u8>, IngestError> {
    let trials = native.path("text/trials.csv")?;
    let bytes = fs::read(&trials).map_err(|source| IngestError::io(&trials, source))?;

    Ok(blake3::hash(&bytes).to_hex().as_bytes().to_vec())
  }

  fn compare(&self, ours: &[u8], theirs: &[u8]) -> Result<Compared, IngestError> {
    CheckedDemo { spec: 1 }.compare(ours, theirs)
  }
}
