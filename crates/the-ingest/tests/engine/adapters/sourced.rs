//! Adapters that watch or disturb how their sources are read: one whose units have two files and that records which
//! of them were hashed, one that rewrites its source under its own lowering.

use std::fs;
use std::io::Read;
use std::path::Path;
use std::sync::Mutex;

use the_ingest::testing::lower_text;
use the_ingest::{Adapter, IngestError, Job, Lowering, Source, Unit};
use the_ir::{DatasetCard, DatasetId};
use the_store::{FileEntry, Producer, producer};

use super::demo::local;

/// The demo with two files per unit, `<subject>.csv` (the trials) and `<subject>.notes` (read, not lowered).
pub(crate) struct Paired {
  /// Per lowering that ran, in the order they ran: whether each source was hashed in the pass that read it.
  pub(crate) hashed: Mutex<Vec<Vec<bool>>>,
}

impl Paired {
  /// An adapter that has lowered nothing yet.
  pub(crate) fn new() -> Self {
    Self {
      hashed: Mutex::new(Vec::new()),
    }
  }

  /// What the lowerings so far saw, then forgotten.
  pub(crate) fn seen(&self) -> Vec<Vec<bool>> {
    std::mem::take(&mut self.hashed.lock().unwrap())
  }
}

impl Adapter for Paired {
  fn id(&self) -> &'static DatasetId {
    const { &DatasetId::from_static("demo") }
  }

  fn card(&self) -> DatasetCard {
    local().card()
  }

  fn expected(&self) -> &'static str {
    "<subject>.csv beside <subject>.notes"
  }

  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
    let mut units = local().discover(root)?;

    for unit in &mut units {
      let notes = unit.name.replace(".csv", ".notes");
      unit.bytes += fs::metadata(root.join(&notes)).unwrap().len();
      unit.files.push(notes);
    }

    Ok(units)
  }

  fn lowering(&self) -> Producer {
    producer!("test/demo-paired-lower", 1)
  }

  fn lower(
    &self,
    input: &Lowering<'_>,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    self
      .hashed
      .lock()
      .unwrap()
      .push(sources.iter().map(Source::is_hashing).collect());

    let mut texts = Vec::new();

    for source in sources.iter_mut() {
      let mut text = String::new();

      source
        .read_to_string(&mut text)
        .map_err(|error| IngestError::io(source.path(), error))?;

      texts.push(text);
    }

    lower_text(input, &texts[0], dir, job)
  }
}

/// The demo, whose lowering overwrites its source with `with` before it reads it: a file that changes under a parse.
pub(crate) struct Rewriting {
  /// What the source holds once the lowering has started.
  pub(crate) with: &'static str,
}

impl Adapter for Rewriting {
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

  fn lowering(&self) -> Producer {
    local().lowering()
  }

  fn lower(
    &self,
    input: &Lowering<'_>,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    // In place, so the file the engine already opened now holds other bytes.
    fs::write(sources[0].path(), self.with).map_err(|error| IngestError::io(sources[0].path(), error))?;

    local().lower(input, sources, dir, job)
  }
}
