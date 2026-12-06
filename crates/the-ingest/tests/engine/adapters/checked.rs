//! The library's checked demo (a native parse and a parity check), whose digest here cancels the run it belongs to.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use the_ingest::testing::CheckedDemo;
use the_ingest::{Adapter, Compared, IngestError, Job, Lowering, Native, Parity, Source, Unit};
use the_ir::{DatasetCard, DatasetId};
use the_store::{Artifact, Cancel, FileEntry, Producer};

/// The adapter every method but the digest is handed to.
const CHECKED: CheckedDemo = CheckedDemo { spec: 1 };

/// [`CheckedDemo`], whose digest cancels the run it belongs to and counts how often it ran.
pub(crate) struct Halting {
  /// Digests started so far.
  pub(crate) digests: AtomicUsize,
}

impl Adapter for Halting {
  fn id(&self) -> &'static DatasetId {
    CHECKED.id()
  }

  fn card(&self) -> DatasetCard {
    CHECKED.card()
  }

  fn expected(&self) -> &'static str {
    CHECKED.expected()
  }

  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
    CHECKED.discover(root)
  }

  fn native(&self) -> Option<&dyn Native> {
    Some(self)
  }

  fn lowering(&self) -> Producer {
    CHECKED.lowering()
  }

  fn lower(
    &self,
    input: &Lowering<'_>,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    CHECKED.lower(input, sources, dir, job)
  }
}

impl Native for Halting {
  fn kind(&self) -> &'static str {
    Native::kind(&CHECKED)
  }

  fn producer(&self) -> Producer {
    Native::producer(&CHECKED)
  }

  fn parse(
    &self,
    unit: &Unit,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    CHECKED.parse(unit, sources, dir, job)
  }

  fn parity(&self) -> Option<&dyn Parity> {
    Some(self)
  }
}

impl Parity for Halting {
  fn producer(&self) -> Producer {
    Parity::producer(&CHECKED)
  }

  fn digest(&self, native: &Artifact, cancel: &Cancel) -> Result<Vec<u8>, IngestError> {
    self.digests.fetch_add(1, Ordering::SeqCst);
    cancel.cancel();

    CHECKED.digest(native, cancel)
  }

  fn compare(&self, ours: &[u8], theirs: &[u8]) -> Result<Compared, IngestError> {
    CHECKED.compare(ours, theirs)
  }
}
