//! The library's demo dataset as the tests use it: two source texts, its adapter with nothing published, and a
//! variant that lists every unit twice.

use std::path::Path;

use the_ingest::testing::Demo;
use the_ingest::{Adapter, IngestError, Job, Lowering, Source, Unit};
use the_ir::{DatasetCard, DatasetId};
use the_store::{FileEntry, Producer};

/// A source file of two sentences.
pub(crate) const A: &str = "The cat sat.;1 2 3 4\nA dog ran.;5 6 7\n";

/// A source file of one sentence, the first of [`A`], with other samples.
pub(crate) const B: &str = "The cat sat.;9 8 7 6\n";

/// The demo dataset, read from local files: it publishes nothing.
pub(crate) fn local() -> Demo {
  Demo::default()
}

/// A unit list with every unit twice.
pub(crate) struct Doubled;

impl Adapter for Doubled {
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
    let units = local().discover(root)?;

    Ok(units.iter().cloned().chain(units.iter().cloned()).collect())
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
    local().lower(input, sources, dir, job)
  }
}
