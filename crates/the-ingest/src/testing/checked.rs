//! The demo dataset with a native parse and an independent check of it: what a parity check needs.

use std::fs;
use std::io::Read as _;
use std::path::Path;

use the_adapter::{Adapter, Compared, IngestError, Job, Lowering, Native, Parity, Source, Unit};
use the_ir::{DatasetCard, DatasetId};
use the_store::{Artifact, Cancel, FileEntry, Producer, producer};

use super::demo::{Demo, lower_text};

/// The one file of the demo's native artifact: a copy of the unit's source.
const COPY: &str = "copy.csv";

/// The demo dataset ([`Demo`]) with a native parse and a parity check.
///
/// The native parse copies each source file into its artifact, and the lowering reads that copy. The parity check
/// digests the copy (its BLAKE3) and compares it with the digest an independent reader wrote for the same file
/// ([`CheckedDemo::reference`]). It is the least an adapter needs for [`verify`](crate::verify) to run.
///
/// # Examples
///
/// ```
/// use the_ingest::testing::CheckedDemo;
/// use the_ingest::{Adapter, Native};
///
/// let demo = CheckedDemo::default();
///
/// // It has a native parse, and that parse names an independent reader to be checked against.
/// let native = demo.native().ok_or("a native parse")?;
/// assert!(native.parity().is_some());
///
/// // The reader's digest of a file is the BLAKE3 of its bytes, in hexadecimal.
/// assert_eq!(CheckedDemo::reference("The cat sat.;1 2 3 4\n").len(), 64);
/// # Ok::<(), &str>(())
/// ```
#[derive(Debug, Clone)]
pub struct CheckedDemo {
  /// The version of the digest's specification.
  ///
  /// Another version is another digest, so the parity recorded under the old one is not carried.
  pub spec: u32,
}

impl Default for CheckedDemo {
  /// The first version of the digest's specification.
  fn default() -> Self {
    Self { spec: 1 }
  }
}

impl CheckedDemo {
  /// The reference digest an independent reader writes for a source file holding `text`.
  ///
  /// A parity check looks for it as `<stem>.json` in the reference folder, for the unit `<stem>.csv`.
  #[must_use]
  pub fn reference(text: &str) -> String {
    blake3::hash(text.as_bytes()).to_hex().to_string()
  }
}

impl Adapter for CheckedDemo {
  fn id(&self) -> &'static DatasetId {
    const { &DatasetId::from_static(Demo::ID) }
  }

  fn card(&self) -> DatasetCard {
    Demo::default().card()
  }

  fn expected(&self) -> &'static str {
    Demo::default().expected()
  }

  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
    Demo::default().discover(root)
  }

  fn native(&self) -> Option<&dyn Native> {
    Some(self)
  }

  fn lowering(&self) -> Producer {
    producer!("the-ingest/testing-checked-demo-lower", 1)
  }

  fn lower(
    &self,
    input: &Lowering<'_>,
    _: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    let Some(native) = input.native else {
      return Err(IngestError::Unrecognised {
        path: dir.to_path_buf(),
        reason: format!("unit {} has no native artifact to lower from", input.unit.name),
      });
    };

    let copy = native.path(COPY)?;
    let text = fs::read_to_string(&copy).map_err(|source| IngestError::io(&copy, source))?;

    lower_text(input, &text, dir, job)
  }
}

impl Native for CheckedDemo {
  fn kind(&self) -> &'static str {
    "demo.copy"
  }

  fn producer(&self) -> Producer {
    producer!("the-ingest/testing-checked-demo-copy", 1)
  }

  fn parse(&self, _: &Unit, sources: &mut [Source], dir: &Path, job: &Job<'_>) -> Result<Vec<FileEntry>, IngestError> {
    let [source] = sources else {
      return Err(IngestError::Unrecognised {
        path: dir.to_path_buf(),
        reason: format!("expected one source file, got {}", sources.len()),
      });
    };

    let path = source.path().to_path_buf();
    let mut bytes = Vec::new();

    source
      .read_to_end(&mut bytes)
      .map_err(|error| IngestError::io(&path, error))?;

    job.progress(source.len());

    let copy = dir.join(COPY);
    fs::write(&copy, bytes).map_err(|error| IngestError::io(&copy, error))?;

    Ok(Vec::new())
  }

  fn parity(&self) -> Option<&dyn Parity> {
    Some(self)
  }
}

impl Parity for CheckedDemo {
  fn producer(&self) -> Producer {
    producer!("the-ingest/testing-checked-demo-digest", self.spec)
  }

  fn digest(&self, native: &Artifact, _: &Cancel) -> Result<Vec<u8>, IngestError> {
    let copy = native.path(COPY)?;
    let bytes = fs::read(&copy).map_err(|source| IngestError::io(&copy, source))?;

    Ok(blake3::hash(&bytes).to_hex().as_bytes().to_vec())
  }

  fn compare(&self, ours: &[u8], theirs: &[u8]) -> Result<Compared, IngestError> {
    let pass = ours == theirs;

    // One pattern: the whole file.
    let report = serde_json::json!({
      "pass": pass,
      "matched": u8::from(pass),
      "mismatched": u8::from(!pass),
    });

    Ok(Compared {
      pass,
      matched: u64::from(pass),
      mismatched: u64::from(!pass),
      report: report.to_string().into_bytes(),
    })
  }
}
