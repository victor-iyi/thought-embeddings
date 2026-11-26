//! The check of a native parse against an independent reader of the same source.

use the_store::{Artifact, Cancel, Producer};

use crate::error::IngestError;

/// The comparison of a native parse with an independent reader's digest of the same source file.
///
/// # Examples
///
/// A check that digests one file of the native artifact. Only the producer and the digest are written; the
/// comparison is the default one:
///
/// ```
/// use the_adapter::parity::{self, Digest, PatternDigest};
/// use the_adapter::{IngestError, Parity};
/// use the_store::{Artifact, Cancel, Determinism, Producer, Recipe, Store, producer};
///
/// struct Lines;
///
/// impl Parity for Lines {
///   fn producer(&self) -> Producer {
///     producer!("doc/lines-digest", 1)
///   }
///
///   // One pattern, `content`: the hash of the file the parse wrote, and how many lines it holds.
///   fn digest(&self, native: &Artifact, cancel: &Cancel) -> Result<Vec<u8>, IngestError> {
///     cancel.check()?;
///
///     let path = native.dir.join("content.txt");
///     let text = std::fs::read_to_string(&path).map_err(|e| IngestError::io(&path, e))?;
///     let file = native.manifest.files.iter().find(|file| file.path == "content.txt");
///
///     let mut digest = Digest::new();
///     if let Some(file) = file {
///       let entry = PatternDigest { blake3: file.blake3, count: text.lines().count() as u64 };
///       digest.insert("content".to_owned(), entry);
///     }
///
///     parity::to_json(&digest).map_err(|source| IngestError::Json { path, source })
///   }
/// }
///
/// // A native artifact holding the file, as a parse would have published it.
/// let dir = tempfile::tempdir()?;
/// let store = Store::open(dir.path())?;
/// let recipe = Recipe::new("doc.lines", producer!("doc/lines", 1));
/// let (native, _) = store.get_or_create(&recipe, Determinism::Exact, |staging| {
///   std::fs::write(staging.join("content.txt"), "first\nsecond\n")?;
///   Ok(())
/// })?;
///
/// let ours = Lines.digest(&native, &Cancel::new())?;
/// // An independent reader that saw the same two lines wrote the same digest.
/// let compared = Lines.compare(&ours, &ours)?;
/// assert!(compared.pass);
/// assert_eq!((compared.matched, compared.mismatched), (1, 0));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait Parity: Sync {
  /// The producer of the digest, declared with `the_store::producer!`; bump its version when the digest changes.
  fn producer(&self) -> Producer;

  /// The digest of a native artifact, as JSON in the independent reader's format.
  ///
  /// # Arguments
  ///
  /// * `cancel` - Polled while the digest is computed.
  ///
  /// # Errors
  ///
  /// Any error reading the artifact; [`IngestError::Cancelled`] if `cancel` fires.
  fn digest(&self, native: &Artifact, cancel: &Cancel) -> Result<Vec<u8>, IngestError>;

  /// Compares our digest with the reference's, both JSON.
  ///
  /// Defaults to [`parity::compare_json`](crate::parity::compare_json): both sides are a
  /// [`parity::Digest`](crate::parity::Digest), compared pattern by pattern. Override it only for a reference in
  /// another format.
  ///
  /// # Arguments
  ///
  /// * `ours` - The output of [`Parity::digest`].
  /// * `theirs` - The independent reader's digest of the same source file.
  ///
  /// # Errors
  ///
  /// [`IngestError::Json`] if either does not parse.
  fn compare(&self, ours: &[u8], theirs: &[u8]) -> Result<Compared, IngestError> {
    crate::parity::compare_json(ours, theirs)
  }
}

/// The outcome of [`Parity::compare`].
///
/// # Examples
///
/// ```
/// use the_adapter::parity::compare_json;
///
/// let digest = |count| format!(r#"{{"x": {{"blake3": "{}", "count": {count}}}}}"#, "ab".repeat(32));
/// let compared = compare_json(digest(3).as_bytes(), digest(4).as_bytes())?;
///
/// assert!(!compared.pass);
/// assert_eq!((compared.matched, compared.mismatched), (0, 1));
/// assert!(String::from_utf8_lossy(&compared.report).contains("\"differs\""));
/// # Ok::<(), the_adapter::IngestError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Compared {
  /// Whether every pattern matched.
  pub pass: bool,
  /// Patterns that matched.
  pub matched: u64,
  /// Patterns that did not.
  pub mismatched: u64,
  /// The full comparison, as JSON, kept as the parity artifact.
  pub report: Vec<u8>,
}
