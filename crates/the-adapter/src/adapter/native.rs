//! The native parse: an optional, lossless first stage for a source format nothing else reads well.

use std::path::Path;

use the_store::{Artifact, FileEntry, Producer};

use super::{Job, Parity, Unit};
use crate::error::IngestError;
use crate::source::Source;

/// A lossless parse of a source format nothing else reads well (MAT v5, say), cached per unit by its source's bytes.
///
/// Optional: a dataset whose source is already easy to read lowers straight from it.
///
/// The unit is what is cached and what is resumed. A unit whose parse finished is found in the store by the next
/// run. A unit whose parse was cancelled or failed leaves nothing behind and is parsed again from its first byte: a
/// compressed stream cannot be picked up in the middle.
///
/// # Examples
///
/// A parse of a MAT file that holds one struct array. The array is decoded one element ahead of the code that
/// writes it:
///
/// ```
/// use std::io::Write;
/// use std::path::Path;
///
/// use the_adapter::mat::testing::{WriteOptions, write_mat};
/// use the_adapter::mat::{Char, Dims, MatFile, Struct, Value};
/// use the_adapter::{IngestError, Job, Native, Source, Unit, ahead};
/// use the_store::{Cancel, FileEntry, Producer, producer};
///
/// struct Trials;
///
/// impl Native for Trials {
///   fn kind(&self) -> &'static str {
///     "doc.trials"
///   }
///
///   fn producer(&self) -> Producer {
///     producer!("doc/trials", 1)
///   }
///
///   fn parse(
///     &self,
///     unit: &Unit,
///     sources: &mut [Source],
///     dir: &Path,
///     job: &Job<'_>,
///   ) -> Result<Vec<FileEntry>, IngestError> {
///     let source = Source::single(sources, unit)?;
///     let path = source.path().to_path_buf();
///     let missing = |reason: &str| IngestError::Unrecognised { path: path.clone(), reason: reason.to_owned() };
///
///     let mut file = MatFile::buffered(source)?;
///     let variable = file.next_variable()?.ok_or_else(|| missing("no variable"))?;
///     let mut trials = variable.into_struct_array()?;
///     let content = trials.field_index("content").ok_or_else(|| missing("no field `content`"))?;
///
///     let out = dir.join("content.txt");
///     let mut text = std::fs::File::create(&out).map_err(|e| IngestError::io(&out, e))?;
///
///     // The reader runs ahead on the pool the engine lent this unit; this closure stays on the calling thread.
///     ahead(trials.positioned().map(|item| item.map_err(IngestError::from)), |(trial, position)| {
///       job.check()?;
///       let line = trial.value(content).and_then(Value::as_char).map(Char::text).unwrap_or_default();
///       writeln!(text, "{line}").map_err(|e| IngestError::io(&out, e))?;
///       job.progress(position.input);
///       Ok(())
///     })?;
///
///     // No file was hashed while it was written, so the store hashes them all.
///     Ok(Vec::new())
///   }
/// }
///
/// // A source file of two trials, and the parse run on it as the engine runs it.
/// let dir = tempfile::tempdir()?;
/// let trials = Value::Struct(Struct {
///   dims: Dims::row(2),
///   fields: vec!["content".into()],
///   values: vec![Value::Char(Char::from_text("first")), Value::Char(Char::from_text("second"))],
/// });
/// std::fs::write(dir.path().join("s1.mat"), write_mat(&[("trials", &trials)], WriteOptions::default())?)?;
///
/// let unit = Unit::from_files(dir.path(), "s1", "S1", vec!["s1.mat".to_owned()])?;
/// let mut sources = [Source::plain(dir.path().join("s1.mat"))?];
/// let staging = tempfile::tempdir()?;
/// let (cancel, progress) = (Cancel::new(), |_| {});
///
/// Trials.parse(&unit, &mut sources, staging.path(), &Job::new(&cancel, &progress))?;
///
/// assert_eq!(std::fs::read_to_string(staging.path().join("content.txt"))?, "first\nsecond\n");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait Native: Sync {
  /// The artifact kind, `<dataset>.<name>` (`alice-eeg.bdf`).
  fn kind(&self) -> &'static str;

  /// The producer, declared with `the_store::producer!` in the adapter's crate.
  ///
  /// Bump its version when the same source would parse differently.
  fn producer(&self) -> Producer;

  /// Parameters of the parse beyond the source's bytes (a layout version, say); part of the artifact's recipe.
  ///
  /// Defaults to `null`: the source's bytes and the producer are the whole recipe.
  fn params(&self) -> serde_json::Value {
    serde_json::Value::Null
  }

  /// The artifact's column groups (directory prefixes such as `fields/`).
  ///
  /// The lowering takes their group hashes as inputs, so a change that leaves the groups it reads unchanged does not
  /// re-lower. Defaults to empty: the whole artifact is the input.
  fn groups(&self) -> &'static [&'static str] {
    &[]
  }

  /// Parses one unit's sources into `dir`, reading each source front to back once.
  ///
  /// # Arguments
  ///
  /// * `sources` - The unit's [`Unit::files`], opened in that order; reading them is what fingerprints them.
  /// * `dir` - The empty staging directory the artifact's files are written into.
  /// * `job` - Polled for cancellation and told of progress.
  ///
  /// # Returns
  ///
  /// The entries of the files it hashed as it wrote them; the store hashes every other file in `dir`.
  ///
  /// # Errors
  ///
  /// Any error of the source format or the writer; [`IngestError::Cancelled`] when `job` says so.
  fn parse(
    &self,
    unit: &Unit,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError>;

  /// What the index records of a parsed unit (counts a reader wants without opening the artifact).
  ///
  /// Defaults to `null`.
  ///
  /// # Errors
  ///
  /// [`IngestError::Io`] or [`IngestError::Json`] if the artifact's summary cannot be read.
  fn summary(&self, artifact: &Artifact) -> Result<serde_json::Value, IngestError> {
    let _ = artifact;

    Ok(serde_json::Value::Null)
  }

  /// The check of this parse against an independent reader of the same source, if one exists (defaults to none).
  fn parity(&self) -> Option<&dyn Parity> {
    None
  }

  /// Whether this parse, given plain sources, reads `unit`'s files under `root` by address rather than front to back,
  /// so a hash in the same pass would read a file twice.
  ///
  /// The engine asks only when a build hashes beside the parse (an option that starts off) and a source's
  /// fingerprint is unknown. On `true` it opens the sources plain and hashes them beside the parse; on `false`, the
  /// default, the parse hashes in its own pass and the option leaves the unit alone. An answer may cost one short
  /// read of a file's header.
  ///
  /// # Errors
  ///
  /// [`IngestError::Io`] if a file the answer reads cannot be opened or read.
  fn reads_by_address(&self, unit: &Unit, root: &Path) -> Result<bool, IngestError> {
    let _ = (unit, root);

    Ok(false)
  }
}
