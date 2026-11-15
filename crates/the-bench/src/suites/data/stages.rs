//! One source file of a dataset, taken through its adapter's stages the way the engine takes a unit.
//!
//! The engine runs three things on a unit: the native parse of its source, the lowering of the parsed form into a
//! recording and, when the dataset is verified, the digest of the parsed form. A [`Fixture`] runs each of them alone,
//! through the adapter's own traits, on the inputs the engine hands over:
//!
//! - the **parse** reads the source through a [`Source`] that fingerprints it in the same pass, as on a first build;
//! - the **lowering** and the **digest** read the parsed form as a published store artifact.
//!
//! Nothing here knows a dataset: a fixture is made from any adapter and the bytes of one source file for it.
//!
//! One thing differs from a build. The engine runs a stage inside a publication, on threads the store lends it, and
//! then hashes, syncs and installs what the stage wrote. Here a stage runs on the calling thread and writes into a
//! plain folder, so a row is the stage alone. What a publication adds is in the `store` and `ingest` suites.
//!
//! Every stage runs once when the fixture is made. A later run must write the same files, or make the same digest,
//! so a benchmark cannot measure a stage that quietly did less.

use std::path::Path;

use the::adapter::{Adapter, Job, Lowering, Native, Source, Unit};
use the::ir::Recording;
use the::store::{Artifact, Cancel, Determinism, FileEntry, Key, Outcome, Recipe, Store};

use crate::error::{BenchError, check, io};
use crate::scratch::{Scratch, ScratchStore};

/// One source file of a dataset, with its parsed form published and each stage run once.
pub(super) struct Fixture {
  /// The dataset's adapter.
  adapter: &'static dyn Adapter,
  /// The store that holds the parsed form; removed, with everything in it, when this is dropped.
  store: ScratchStore,
  /// The source folder, holding the one file; removed when this is dropped.
  root: tempfile::TempDir,
  /// The unit the adapter finds in the source folder.
  unit: Unit,
  /// The unit's parsed form, as the engine publishes it.
  native: Artifact,
  /// The files a lowering hashes as it writes them, sorted by path.
  lowered: Vec<FileEntry>,
  /// Bytes of the samples the recording holds.
  recorded_bytes: u64,
  /// The digest of the parsed form.
  digest: Vec<u8>,
  /// Never fired: each stage polls it, as it polls a build's.
  cancel: Cancel,
}

impl Fixture {
  /// Writes `bytes` as the source file `name` of the dataset `adapter` reads, and runs each stage on it once.
  ///
  /// # Errors
  ///
  /// [`BenchError::Check`] if the adapter does not find the file as its one unit, has no native parse or has no
  /// parity check; the adapter's own error if a stage fails; [`BenchError::Ir`] if the lowered recording does not
  /// open.
  pub(super) fn new(
    scratch: &Scratch,
    adapter: &'static dyn Adapter,
    name: &str,
    bytes: &[u8],
  ) -> Result<Self, BenchError> {
    let root = scratch.dir()?;
    let path = root.path().join(name);

    std::fs::write(&path, bytes).map_err(io(&path))?;

    let mut units = adapter.discover(root.path())?;

    let (Some(unit), true) = (units.pop(), units.is_empty()) else {
      return Err(BenchError::Check(format!(
        "{} finds {name} as its one unit",
        adapter.id()
      )));
    };

    let store = scratch.store()?;
    let cancel = Cancel::new();
    let native = publish(adapter, &store, root.path(), &unit, &cancel)?;

    // The lowering is checked once here: a recording that opens holds every invariant of the layout.
    let dir = scratch.dir()?;
    let lowered = lower(adapter, &unit, &native, dir.path(), &cancel)?;
    let recording = Recording::open(dir.path())?;

    let recorded_bytes = recording
      .streams()
      .iter()
      .map(|stream| stream.meta.rows * (stream.meta.montage.channels.len() * size_of::<f32>()) as u64)
      .sum();

    let digest = digest(adapter, &native, &cancel)?;

    Ok(Self {
      adapter,
      store,
      root,
      unit,
      native,
      lowered,
      recorded_bytes,
      digest,
      cancel,
    })
  }

  /// Parses the source into the empty folder `dir` as a first build does: read once, front to back, and
  /// fingerprinted in the same pass.
  ///
  /// # Errors
  ///
  /// The adapter's own error, and [`BenchError::Check`] if a file it wrote is not the file the first parse wrote.
  pub(super) fn parse(&self, dir: &Path) -> Result<Vec<FileEntry>, BenchError> {
    let (entries, _) = parse(
      self.adapter,
      &self.store,
      self.root.path(),
      &self.unit,
      dir,
      &self.cancel,
    )?;

    check(
      entries.iter().all(|entry| self.native.manifest.files.contains(entry)),
      "the parse writes the files it wrote the first time",
    )?;

    Ok(entries)
  }

  /// Lowers the parsed form into a recording in the empty folder `dir`.
  ///
  /// # Errors
  ///
  /// The adapter's own error, and [`BenchError::Check`] if the files it wrote are not the first lowering's.
  pub(super) fn lower(&self, dir: &Path) -> Result<Vec<FileEntry>, BenchError> {
    let entries = lower(self.adapter, &self.unit, &self.native, dir, &self.cancel)?;

    check(
      entries == self.lowered,
      "the lowering writes the files it wrote the first time",
    )?;

    Ok(entries)
  }

  /// Digests the parsed form, as the parity check does before it compares.
  ///
  /// # Errors
  ///
  /// The adapter's own error, and [`BenchError::Check`] if the digest is not the first one.
  pub(super) fn digest(&self) -> Result<Vec<u8>, BenchError> {
    let digest = digest(self.adapter, &self.native, &self.cancel)?;

    check(digest == self.digest, "the digest is the one made the first time")?;

    Ok(digest)
  }

  /// What the adapter's parse reports of the parsed form: the counts its source index would keep.
  ///
  /// # Errors
  ///
  /// The adapter's own error if the report cannot be read.
  pub(super) fn summary(&self) -> Result<serde_json::Value, BenchError> {
    Ok(native_of(self.adapter)?.summary(&self.native)?)
  }

  /// The size of the source file, in bytes.
  pub(super) fn source_bytes(&self) -> u64 {
    self.unit.bytes
  }

  /// The size of the parsed form, in bytes.
  pub(super) fn native_bytes(&self) -> u64 {
    self.native.manifest.total_bytes()
  }

  /// Bytes of the samples the recording holds.
  pub(super) fn recorded_bytes(&self) -> u64 {
    self.recorded_bytes
  }
}

/// The progress of a stage, which nobody watches here.
fn unwatched(_bytes: u64) {}

/// The native parse of `adapter`.
///
/// # Errors
///
/// [`BenchError::Check`] if the adapter lowers straight from its source.
fn native_of(adapter: &dyn Adapter) -> Result<&dyn Native, BenchError> {
  adapter
    .native()
    .ok_or_else(|| BenchError::Check(format!("{} has a native parse", adapter.id())))
}

// A source opened as not yet known is hashed while the parse reads it, and whatever the parse skipped is hashed when
// the source is finished. That is the whole cost of a unit's first read, so it all belongs in the timed part.
/// Parses `unit` into `dir`, each source fingerprinted in the pass that reads it. Returns the entries of the files
/// the parse hashed as it wrote them, and the fingerprint of each source.
fn parse(
  adapter: &dyn Adapter,
  store: &Store,
  root: &Path,
  unit: &Unit,
  dir: &Path,
  cancel: &Cancel,
) -> Result<(Vec<FileEntry>, Vec<Key>), BenchError> {
  let mut sources = unit
    .files
    .iter()
    .map(|file| Source::open(store, root, file, false))
    .collect::<Result<Vec<_>, _>>()?;

  let entries = native_of(adapter)?.parse(unit, &mut sources, dir, &Job::new(cancel, &unwatched))?;
  let mut fingerprints = Vec::with_capacity(sources.len());

  for source in sources {
    let Some(fingerprint) = source.finish()? else {
      return Err(BenchError::Check(
        "a source read for the first time is fingerprinted".to_owned(),
      ));
    };

    fingerprints.push(fingerprint);
  }

  Ok((entries, fingerprints))
}

// The recipe is known only once the sources are read, as in the engine: it names their fingerprints, never their
// paths.
/// Parses `unit` and publishes its parsed form into `store`, which must not hold it yet.
fn publish(
  adapter: &dyn Adapter,
  store: &Store,
  root: &Path,
  unit: &Unit,
  cancel: &Cancel,
) -> Result<Artifact, BenchError> {
  let native = native_of(adapter)?;

  let (artifact, outcome) = store.create_keyed_after(&unit.name, Determinism::Exact, |dir| {
    let (entries, fingerprints) = parse(adapter, store, root, unit, dir, cancel)?;
    let params = serde_json::json!({ "sources": fingerprints, "params": native.params() });
    let mut recipe = Recipe::new(native.kind(), native.producer()).params(&params)?;

    for fingerprint in fingerprints {
      recipe = recipe.input(fingerprint);
    }

    Ok((recipe, entries))
  })?;

  check(outcome == Outcome::Created, "a fresh store holds no parsed form yet")?;

  Ok(artifact)
}

/// Lowers `unit` from its parsed form `native` into `dir`. Returns the entries of the files the lowering hashed as
/// it wrote them, sorted by path.
fn lower(
  adapter: &dyn Adapter,
  unit: &Unit,
  native: &Artifact,
  dir: &Path,
  cancel: &Cancel,
) -> Result<Vec<FileEntry>, BenchError> {
  let input = Lowering {
    unit,
    native: Some(native),
  };

  let mut entries = adapter.lower(&input, &mut [], dir, &Job::new(cancel, &unwatched))?;
  entries.sort_by(|a, b| a.path.cmp(&b.path));

  Ok(entries)
}

/// The digest of the parsed form `native`, in the form the adapter's parity check compares.
///
/// # Errors
///
/// [`BenchError::Check`] if the adapter's parse has no parity check.
fn digest(adapter: &dyn Adapter, native: &Artifact, cancel: &Cancel) -> Result<Vec<u8>, BenchError> {
  let Some(parity) = native_of(adapter)?.parity() else {
    return Err(BenchError::Check(format!("{} has a parity check", adapter.id())));
  };

  Ok(parity.digest(native, cancel)?)
}
