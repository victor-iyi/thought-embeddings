//! The engine: runs any [`Adapter`] over its source once, the same way for every dataset.
//!
//! Each unit runs start to finish in one job (source -> native artifact -> recording), units largest first on every
//! core, so lowering overlaps parsing instead of waiting for the slowest file. A source file is read once: when the
//! store does not know its fingerprint, the parse hashes it in the same pass and the artifact is keyed afterwards.
//! Every stage is a store artifact (`get_or_create`), so a rerun on an unchanged source opens nothing but the indexes.
//!
//! - [`build`] parses and lowers every unit, then publishes and pins the source index ([`source_pin`]) and the THE-IR
//!   dataset index ([`dataset_pin`]).
//! - [`verify`] digests each native artifact, compares it with an independent reader's reference digest, and
//!   republishes both indexes with the outcome; only a dataset whose every unit passed is `verified`.
//! - [`pinned_dataset`] opens the pinned THE-IR index.
//!
//! # Examples
//!
//! ```
//! use the_ingest::pinned_dataset;
//! use the_store::Store;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let work = tempfile::tempdir()?;
//! let store = Store::open(work.path())?;
//!
//! // Nothing was built into this store: no index is pinned, which is not an error.
//! assert!(pinned_dataset(&store, "zuco1")?.is_none());
//! # Ok(())
//! # }
//! ```

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use rayon::prelude::*;

use serde::Deserialize;
use the_ir::{Capability, Dataset, DatasetBuilder, DatasetIndex, IR_VERSION, Recording};
use the_store::{Artifact, Cancel, Determinism, FileEntry, Key, Outcome, Recipe, Store, producer};
use tracing::field::Empty;
use tracing::{Span, info, info_span, warn};
use tracing_indicatif::span_ext::IndicatifSpanExt as _;

use crate::index::{
  ParityStatus, SOURCE_FILE, SOURCE_KIND, SourceIndex, SourceRecord, UnitRecord, dataset_pin, pinned_source, source_pin,
};
use crate::jobs::{Options, box_error, read_json, run, settle};
use the_adapter::IngestError;
use the_adapter::Source;
use the_adapter::{Adapter, Job, Lowering, Native, Parity, Unit};

/// Artifact kind of one lowered recording.
pub const RECORDING_KIND: &str = "ir.recording";

/// Artifact kind of a dataset index.
pub const DATASET_KIND: &str = "ir.dataset";

/// Artifact kind of a native artifact's digest.
pub const DIGEST_KIND: &str = "ingest.digest";

/// Artifact kind of a digest's comparison with a reference digest.
pub const PARITY_KIND: &str = "ingest.parity";

/// The digest artifact's file.
pub const DIGEST_FILE: &str = "digest.json";

/// The parity artifact's file.
pub const PARITY_FILE: &str = "parity.json";

/// Wall time a unit spent per stage; a stage that was a store hit costs only its lookup.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StageTimes {
  /// The native parse (with the hashing of the source in the same pass when its fingerprint was not cached); zero
  /// when the adapter has no native parse.
  pub native: Duration,
  /// The lowering into a THE-IR recording (with the hashing of the source when the adapter has no native parse).
  pub lower: Duration,
}

impl std::ops::AddAssign for StageTimes {
  /// Adds `other`'s time to each stage.
  fn add_assign(&mut self, other: Self) {
    self.native += other.native;
    self.lower += other.lower;
  }
}

/// What one unit's job found or did.
#[derive(Debug, Clone)]
pub struct UnitOutcome {
  /// The unit's name, unique within the dataset (`resultsZAB_SR.mat`).
  pub name: String,
  /// How the native artifact was obtained (a store hit or produced now), if the adapter parses natively.
  pub native: Option<Outcome>,
  /// The THE-IR recording artifact.
  pub recording: Key,
  /// How the recording was obtained.
  pub lowered: Outcome,
  /// Wall time per stage.
  pub times: StageTimes,
}

/// What [`build`] did.
#[derive(Debug, Clone)]
pub struct BuildSummary {
  /// The dataset id.
  pub dataset: String,
  /// Per unit, sorted by name.
  pub units: Vec<UnitOutcome>,
  /// The source index artifact, pinned as [`source_pin`].
  pub source_key: Key,
  /// The source index.
  pub source: SourceIndex,
  /// The dataset index artifact, pinned as [`dataset_pin`].
  pub key: Key,
  /// How the dataset index was obtained.
  pub outcome: Outcome,
  /// The dataset index.
  pub index: DatasetIndex,
  /// Staging entries of interrupted runs removed from the store at the start.
  pub swept: usize,
  /// Wall time of the whole build.
  pub elapsed: Duration,
}

impl BuildSummary {
  /// Units whose native artifact was produced by this run.
  #[must_use]
  pub fn parsed(&self) -> usize {
    self.units.iter().filter(|u| u.native.is_some_and(produced)).count()
  }

  /// Recordings lowered by this run.
  #[must_use]
  pub fn lowered(&self) -> usize {
    self.units.iter().filter(|u| produced(u.lowered)).count()
  }

  /// Whether the run did no work at all: every artifact, both indexes included, was already in the store.
  #[must_use]
  pub fn nothing_done(&self) -> bool {
    self.parsed() == 0 && self.lowered() == 0 && self.outcome == Outcome::Hit
  }

  /// Time per stage, summed over units.
  #[must_use]
  pub fn times(&self) -> StageTimes {
    let mut total = StageTimes::default();

    for unit in &self.units {
      total += unit.times;
    }

    total
  }

  /// The capabilities the dataset index declares: what experiments may ask of this dataset.
  #[must_use]
  pub fn capabilities(&self) -> &[Capability] {
    &self.index.capabilities
  }
}

/// Whether `outcome` means this run produced the artifact (it created it, or lost a race to an identical one).
fn produced(outcome: Outcome) -> bool {
  matches!(outcome, Outcome::Created | Outcome::Raced)
}

/// One unit's finished work.
struct Done {
  /// The unit's record in the source index.
  record: UnitRecord,
  /// What the unit's job did, for the summary.
  outcome: UnitOutcome,
}

/// Runs `adapter` over the source folder `root`: every unit parsed (if the adapter parses natively) and lowered into
/// a recording, the source index pinned as [`source_pin`] and the dataset index as [`dataset_pin`]; each step runs
/// only if the store lacks its artifact.
///
/// A cancelled run returns [`IngestError::Cancelled`] after its in-flight units stop; what finished stays published.
/// The dataset is `verified` only when every unit passed its parity check ([`verify`]); a unit whose native artifact
/// is unchanged keeps the parity an earlier [`verify`] recorded, as long as the digest specification is the same. A
/// pinned source index that is gone (or quarantined) costs only that carried parity, never the build.
///
/// # Arguments
///
/// * `store` - where every artifact is looked up and published, and where both indexes are pinned.
/// * `adapter` - the dataset: its units, native parse (if any) and lowering.
/// * `root` - the dataset's source folder, as the adapter's [`Adapter::discover`] reads it.
/// * `options` - `jobs` units run at once; `cancel` stops the build.
///
/// # Errors
///
/// - [`IngestError::NoUnits`] if the adapter finds nothing under `root`, [`IngestError::Io`] if it cannot list it.
/// - [`IngestError::Cancelled`] if `options.cancel` fires.
/// - [`IngestError::Files`] if any unit failed (the others are published; nothing is pinned).
/// - [`IngestError::Unrecognised`] if two units share a name.
/// - [`IngestError::Ir`] if the dataset index cannot be built, and [`IngestError::Store`] if the store fails.
///
/// # Examples
///
/// ```
/// # use std::path::Path;
/// # use the_ingest::{Adapter, Job, Lowering, Source, Unit};
/// # use the_ir::{Access, DatasetCard, Modality, Paradigm};
/// # use the_store::{FileEntry, Producer, producer};
/// # struct Csv;
/// # impl Adapter for Csv {
/// #   fn id(&self) -> &'static str { "csv" }
/// #   fn card(&self) -> DatasetCard {
/// #     DatasetCard {
/// #       id: "csv".into(), name: "CSV".into(), version: "1".into(), modality: Modality::Eeg,
/// #       paradigm: Paradigm::NaturalReading, languages: vec![], citation: String::new(), doi: None,
/// #       license: "CC0".into(), access: Access::Open, url: String::new(), preprocessing: vec![],
/// #       adapter: "csv".into(), adapter_version: 1,
/// #     }
/// #   }
/// #   fn expected(&self) -> &'static str { "<subject>.csv" }
/// #   fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
/// #     let entries = std::fs::read_dir(root).map_err(|source| IngestError::io(root, source))?;
/// #     Ok(entries.flatten().filter_map(|entry| {
/// #       let name = entry.file_name().into_string().ok()?;
/// #       let subject = name.strip_suffix(".csv")?.to_owned();
/// #       Some(Unit { subject, session: None, task: None, files: vec![name.clone()], bytes: 0, name })
/// #     }).collect())
/// #   }
/// #   fn lowering(&self) -> Producer { producer!("doc/csv", 1) }
/// #   fn lower(&self, _: &Lowering<'_>, _: &mut [Source], _: &Path, _: &the_ingest::Job<'_>)
/// #     -> Result<Vec<FileEntry>, IngestError> { unreachable!("the examples never lower") }
/// # }
/// use the_ingest::{IngestError, Options, build};
/// use the_store::Store;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let work = tempfile::tempdir()?;
/// let store = Store::open(work.path().join("store"))?;
///
/// // `Csv` reads `<subject>.csv` files; an empty folder is a typed error naming what was looked for.
/// let error = build(&store, &Csv, work.path(), &Options::default()).unwrap_err();
/// assert!(matches!(error, IngestError::NoUnits { expected: "<subject>.csv", .. }));
/// # Ok(())
/// # }
/// ```
pub fn build(
  store: &Store,
  adapter: &dyn Adapter,
  root: &Path,
  options: &Options,
) -> Result<BuildSummary, IngestError> {
  let started = Instant::now();
  let dataset = adapter.id();
  let swept = store.sweep_staging()?;
  let units = discover(adapter, root)?;
  let previous = previous_source(store, dataset)?;
  let total: u64 = units.iter().map(|u| u.bytes).sum();

  info!(
    dataset,
    units = units.len(),
    bytes = total,
    jobs = options.jobs,
    "building"
  );

  // Largest first, so the longest unit does not start last.
  let mut order: Vec<&Unit> = units.iter().collect();
  order.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.name.cmp(&b.name)));

  let overall = info_span!("build", dataset, indicatif.pb_show = Empty);
  overall.pb_set_length(total);

  let entered = overall.enter();

  let results = run(&order, options.jobs, &options.cancel, |unit| {
    let carried = previous.as_ref().and_then(|p| p.unit(&unit.name));
    run_unit(store, adapter, root, unit, carried, &options.cancel, &overall)
  });

  drop(entered);

  let mut done = settle(&order, results, &options.cancel, |unit| unit.name.clone())?;
  done.sort_by(|a, b| a.record.name.cmp(&b.record.name));

  let (records, outcomes): (Vec<UnitRecord>, Vec<UnitOutcome>) =
    done.into_iter().map(|d| (d.record, d.outcome)).unzip();

  let recordings: Vec<Key> = outcomes.iter().map(|o| o.recording).collect();
  // Both indexes are published before either is pinned, so the pins never name a source and a dataset index of two
  // different builds.
  let (source_key, source) = publish_source(store, adapter, records)?;
  let (key, outcome, index) = publish_dataset(store, adapter, &source, &recordings)?;
  store.pin(&source_pin(dataset), &source_key)?;
  store.pin(&dataset_pin(dataset), &key)?;

  let summary = BuildSummary {
    dataset: dataset.to_owned(),
    units: outcomes,
    source_key,
    source,
    key,
    outcome,
    index,
    swept,
    elapsed: started.elapsed(),
  };

  if summary.nothing_done() {
    info!(
      dataset,
      units = summary.units.len(),
      "every unit, recording and index was already in the store; nothing to do"
    );
  } else {
    let times = summary.times();

    info!(
      dataset,
      parsed = summary.parsed(),
      lowered = summary.lowered(),
      seconds = summary.elapsed.as_secs_f64(),
      native_s = times.native.as_secs_f64(),
      lower_s = times.lower.as_secs_f64(),
      "dataset built"
    );
  }

  Ok(summary)
}

/// The adapter's units under `root`, sorted by name.
///
/// # Errors
///
/// [`IngestError::NoUnits`] if there are none, [`IngestError::Unrecognised`] if two share a name, or the adapter's
/// own error.
fn discover(adapter: &dyn Adapter, root: &Path) -> Result<Vec<Unit>, IngestError> {
  let mut units = adapter.discover(root)?;

  if units.is_empty() {
    return Err(IngestError::NoUnits {
      dataset: adapter.id().to_owned(),
      dir: root.to_path_buf(),
      expected: adapter.expected(),
    });
  }

  units.sort_by(|a, b| a.name.cmp(&b.name));

  if let Some(pair) = units.windows(2).find(|pair| pair[0].name == pair[1].name) {
    return Err(IngestError::Unrecognised {
      path: root.to_path_buf(),
      reason: format!("two units are named {:?}", pair[0].name),
    });
  }

  Ok(units)
}

/// The pinned source index, if any; a lost one only costs the parity it carried.
///
/// # Errors
///
/// As [`pinned_source`], except [`IngestError::LostIndex`], which reads as no index.
fn previous_source(store: &Store, dataset: &str) -> Result<Option<SourceIndex>, IngestError> {
  match pinned_source(store, dataset) {
    Ok(pinned) => Ok(pinned.map(|(_, index)| index)),
    Err(IngestError::LostIndex(key)) => {
      warn!(%key, "the pinned source index is gone or failed verification; parity starts unchecked");
      Ok(None)
    }
    Err(error) => Err(error),
  }
}

/// One unit, start to finish: its native artifact (if any), its recording, and its index record.
///
/// # Arguments
///
/// * `store` - where the unit's artifacts are looked up and published.
/// * `adapter` - the dataset.
/// * `root` - the source folder.
/// * `unit` - the unit to run.
/// * `previous` - the unit's record in the previously pinned source index, whose parity may be carried.
/// * `cancel` - polled by the parse and the lowering.
/// * `overall` - the build's progress bar, advanced by the unit's source bytes.
///
/// # Errors
///
/// Any error of the parse, the lowering or the store; [`IngestError::Cancelled`] if `cancel` fires.
fn run_unit(
  store: &Store,
  adapter: &dyn Adapter,
  root: &Path,
  unit: &Unit,
  previous: Option<&UnitRecord>,
  cancel: &Cancel,
  overall: &Span,
) -> Result<Done, IngestError> {
  let span = info_span!(parent: overall, "unit", unit = %unit.name, indicatif.pb_show = Empty);
  span.pb_set_length(unit.bytes);

  let _entered = span.enter();
  let consumed = std::sync::atomic::AtomicU64::new(0);

  let progress = |bytes: u64| {
    span.pb_set_position(bytes);

    let before = consumed.fetch_max(bytes, std::sync::atomic::Ordering::Relaxed);
    overall.pb_inc(bytes.saturating_sub(before));
  };

  let job = Job::new(cancel, &progress);
  let mut times = StageTimes::default();

  let (record, native, native_outcome) = if let Some(native) = adapter.native() {
    let stage = Instant::now();

    let (artifact, outcome, sources) = from_sources(
      store,
      root,
      unit,
      native.kind(),
      |sources| native_recipe(native, sources),
      |sources, dir| native.parse(unit, sources, dir, &job),
    )?;

    times.native = stage.elapsed();

    let record = native_record(store, native, unit, sources, &artifact, previous)?;

    (record, Some(artifact), Some(outcome))
  } else {
    (bare_record(unit), None, None)
  };

  overall.pb_inc(
    unit
      .bytes
      .saturating_sub(consumed.load(std::sync::atomic::Ordering::Relaxed)),
  );

  let stage = Instant::now();

  let input = Lowering {
    unit,
    native: native.as_ref(),
  };

  let (recording, lowered, record) = if let Some(native) = &native {
    let recipe = lowering_recipe(adapter, unit, &lowering_inputs(adapter, native))?;

    let (artifact, outcome) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
      adapter.lower(&input, &mut [], dir, &job).map_err(box_error)
    })?;

    (artifact, outcome, record)
  } else {
    let (artifact, outcome, sources) = from_sources(
      store,
      root,
      unit,
      RECORDING_KIND,
      |sources| lowering_recipe(adapter, unit, &sources.iter().map(|s| s.blake3).collect::<Vec<_>>()),
      |sources, dir| adapter.lower(&input, sources, dir, &job),
    )?;

    (artifact, outcome, UnitRecord { sources, ..record })
  };

  times.lower = stage.elapsed();

  if produced(lowered) {
    info!(unit = %unit.name, ms = times.lower.as_millis(), "lowered");
  }

  Ok(Done {
    outcome: UnitOutcome {
      name: unit.name.clone(),
      native: native_outcome,
      recording: recording.key(),
      lowered,
      times,
    },
    record,
  })
}

// The single-read path: when every source's fingerprint is cached, the recipe is known and a store hit opens nothing;
// otherwise the producer reads the sources once, hashing them as it goes, and the artifact is keyed afterwards.
/// The artifact `produce` makes from a unit's sources, keyed by `recipe` over their fingerprints.
///
/// # Arguments
///
/// * `store` - where the artifact is looked up and published, and whose source cache knows fingerprints.
/// * `root` - the source folder the unit's files are relative to.
/// * `unit` - the unit whose files are the sources.
/// * `kind` - the artifact kind, naming the staging entry while the key is not yet known.
/// * `recipe` - the artifact's recipe from the sources' records.
/// * `produce` - writes the artifact into the staging directory from the opened sources.
///
/// # Returns
///
/// The artifact, how it was obtained, and the sources' records (path, BLAKE3, size) in the unit's file order.
///
/// # Errors
///
/// [`IngestError::Io`] if a source cannot be opened or measured, the error of `recipe` or `produce`, or
/// [`IngestError::Store`] if the store fails.
fn from_sources(
  store: &Store,
  root: &Path,
  unit: &Unit,
  kind: &str,
  recipe: impl Fn(&[SourceRecord]) -> Result<Recipe, IngestError> + Sync,
  produce: impl FnOnce(&mut [Source], &Path) -> Result<Vec<FileEntry>, IngestError> + Send,
) -> Result<(Artifact, Outcome, Vec<SourceRecord>), IngestError> {
  let mut cached = Vec::with_capacity(unit.files.len());

  for file in &unit.files {
    let path = root.join(file);

    match store.cached_fingerprint(&path)? {
      Some(blake3) => cached.push(SourceRecord {
        path: file.clone(),
        blake3,
        bytes: fs::metadata(&path)
          .map_err(|source| IngestError::io(&path, source))?
          .len(),
      }),
      None => break,
    }
  }

  if cached.len() == unit.files.len() {
    let recipe = recipe(&cached)?;

    let (artifact, outcome) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
      let mut sources = open_sources(store, root, unit, true).map_err(box_error)?;
      produce(&mut sources, dir).map_err(box_error)
    })?;

    return Ok((artifact, outcome, cached));
  }

  let mut hashed = Vec::new();
  let hint = format!("{kind}/{}", unit.name);

  let (artifact, outcome) = store.create_keyed_after(&hint, Determinism::Exact, |dir| {
    let mut sources = open_sources(store, root, unit, false).map_err(box_error)?;
    let entries = produce(&mut sources, dir).map_err(box_error)?;

    for source in sources {
      let (path, bytes) = (source.relative().to_owned(), source.len());

      let blake3 = source
        .finish()
        .map_err(box_error)?
        .ok_or("a hashing source returned no fingerprint")?;

      hashed.push(SourceRecord { path, blake3, bytes });
    }

    Ok((recipe(&hashed).map_err(box_error)?, entries))
  })?;

  Ok((artifact, outcome, hashed))
}

/// Opens each of `unit`'s files for one pass; with `known` false each is hashed as it is read.
///
/// # Errors
///
/// [`IngestError::Io`] if a file cannot be opened.
fn open_sources(store: &Store, root: &Path, unit: &Unit, known: bool) -> Result<Vec<Source>, IngestError> {
  unit
    .files
    .iter()
    .map(|file| Source::open(store, root, file, known))
    .collect()
}

/// The recipe of a native artifact: its sources' content and the parse's parameters, nothing about where they are.
///
/// # Errors
///
/// [`IngestError::Store`] if the parameters do not serialise.
fn native_recipe(native: &dyn Native, sources: &[SourceRecord]) -> Result<Recipe, IngestError> {
  let mut recipe = Recipe::new(native.kind(), native.producer()).params(&serde_json::json!({
    "sources": sources.iter().map(|s| s.blake3).collect::<Vec<_>>(),
    "params": native.params(),
  }))?;

  for source in sources {
    recipe = recipe.input(source.blake3);
  }

  Ok(recipe)
}

/// What a recording is lowered from: the native artifact's column groups (early cutoff), or the whole artifact.
fn lowering_inputs(adapter: &dyn Adapter, native: &Artifact) -> Vec<Key> {
  let groups = adapter.native().map_or(&[][..], Native::groups);

  if groups.is_empty() {
    return vec![native.key()];
  }

  groups.iter().map(|group| native.manifest.group_hash(group)).collect()
}

// The identity comes from the unit's name and coding, not its bytes: two units with equal contents are two recordings.
/// The recipe of one unit's recording over `inputs` (the native artifact's group hashes, or the sources' BLAKE3).
///
/// # Errors
///
/// [`IngestError::Store`] if the parameters do not serialise.
fn lowering_recipe(adapter: &dyn Adapter, unit: &Unit, inputs: &[Key]) -> Result<Recipe, IngestError> {
  let mut recipe = Recipe::new(RECORDING_KIND, adapter.lowering()).params(&serde_json::json!({
    "ir_version": IR_VERSION,
    "dataset": adapter.id(),
    "unit": unit.name,
    "subject": unit.subject,
    "session": unit.session,
    "task": unit.task,
    "params": adapter.lowering_params(),
  }))?;

  for input in inputs {
    recipe = recipe.input(*input);
  }

  Ok(recipe)
}

/// The record of a unit with no native artifact, no sources recorded yet, and unchecked parity.
fn bare_record(unit: &Unit) -> UnitRecord {
  UnitRecord {
    name: unit.name.clone(),
    subject: unit.subject.clone(),
    session: unit.session.clone(),
    task: unit.task.clone(),
    sources: Vec::new(),
    native: None,
    groups: BTreeMap::new(),
    bytes: BTreeMap::new(),
    summary: serde_json::Value::Null,
    digest: None,
    parity: ParityStatus::Unchecked,
  }
}

/// A unit's record once parsed; the parity of an earlier check is carried while the artifact it checked is unchanged.
///
/// # Arguments
///
/// * `store` - asked whether the carried digest and parity artifacts still exist.
/// * `native` - the parse, for its groups, summary and parity producer.
/// * `unit` - the unit.
/// * `sources` - the unit's source records.
/// * `artifact` - the unit's native artifact.
/// * `previous` - the unit's record in the previous source index.
///
/// # Errors
///
/// The adapter's [`Native::summary`] error.
fn native_record(
  store: &Store,
  native: &dyn Native,
  unit: &Unit,
  sources: Vec<SourceRecord>,
  artifact: &Artifact,
  previous: Option<&UnitRecord>,
) -> Result<UnitRecord, IngestError> {
  let manifest = &artifact.manifest;
  let groups = native.groups();

  // A digest made by another producer (a spec bump) vouches for nothing: its parity is dropped, not carried.
  let current = native
    .parity()
    .map(|parity| digest_recipe(parity, artifact.key()).key());

  let carried = previous.filter(|p| {
    p.native == Some(artifact.key())
      && current.is_some()
      && p.digest == current
      && p.digest.is_some_and(|d| store.contains(&d))
      && p.parity.key().is_none_or(|k| store.contains(&k))
  });

  Ok(UnitRecord {
    sources,
    native: Some(artifact.key()),
    groups: groups
      .iter()
      .map(|g| ((*g).to_owned(), manifest.group_hash(g)))
      .collect(),
    bytes: groups
      .iter()
      .map(|g| {
        let size = manifest
          .files
          .iter()
          .filter(|f| f.path.starts_with(g))
          .map(|f| f.bytes)
          .sum();

        ((*g).to_owned(), size)
      })
      .collect(),
    summary: native.summary(artifact)?,
    digest: carried.and_then(|p| p.digest),
    parity: carried.map_or(ParityStatus::Unchecked, |p| p.parity.clone()),
    ..bare_record(unit)
  })
}

/// The recipe of a native artifact's digest: the parity producer over the artifact.
fn digest_recipe(parity: &dyn Parity, native: Key) -> Recipe {
  Recipe::new(DIGEST_KIND, parity.producer()).input(native)
}

/// Publishes the source index over `units` (sorted by name); the caller pins it once everything it goes with is
/// published.
///
/// The index is `verified` only if the adapter has an independent reader and every unit passed.
///
/// # Errors
///
/// [`IngestError::Store`] if the store fails.
fn publish_source(
  store: &Store,
  adapter: &dyn Adapter,
  units: Vec<UnitRecord>,
) -> Result<(Key, SourceIndex), IngestError> {
  let mut index = SourceIndex {
    dataset: adapter.id().to_owned(),
    native: adapter.native().map(|n| n.kind().to_owned()),
    verified: false,
    units,
  };

  // Redundant today (without a reader no unit can carry a pass, so `all_pass` is false), kept so that "verified" can
  // never be claimed for a dataset nothing independent reads.
  index.verified = adapter.native().and_then(Native::parity).is_some() && index.all_pass();

  let mut recipe = Recipe::new(SOURCE_KIND, producer!("the-ingest/source", 1)).params(&serde_json::json!({
    "dataset": index.dataset,
    "native": index.native,
    "units": index.units.iter().map(|u| serde_json::json!({
      "name": u.name, "subject": u.subject, "session": u.session, "task": u.task,
      "sources": u.sources, "summary": u.summary,
    })).collect::<Vec<_>>(),
  }))?;

  for unit in &index.units {
    for key in unit.native.iter().chain(&unit.digest).copied().chain(unit.parity.key()) {
      recipe = recipe.input(key);
    }
  }

  let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
    let mut text = serde_json::to_vec_pretty(&index)?;
    text.push(b'\n');
    fs::write(dir.join(SOURCE_FILE), text)?;

    Ok(())
  })?;

  Ok((artifact.key(), index))
}

/// Whether the dataset index is verified, and the sentence that says why or why not.
fn verification(adapter: &dyn Adapter, source: &SourceIndex) -> (bool, String) {
  if adapter.native().and_then(Native::parity).is_none() {
    return (
      false,
      format!(
        "no independent reader of {}'s source exists to check the parse against",
        source.dataset
      ),
    );
  }

  match source.require_verified() {
    Ok(()) => (
      true,
      format!(
        "every unit's native digest matched an independent reader's digest ({} units)",
        source.units.len()
      ),
    ),
    Err(error) => (false, error.to_string()),
  }
}

/// Builds (or finds) the dataset index over `recordings`; the caller pins it.
///
/// # Arguments
///
/// * `store` - where the recordings are read and the index is published.
/// * `adapter` - the dataset, for its card.
/// * `source` - the source index, for the verification the dataset index states.
/// * `recordings` - the recording artifacts, in the order the index lists them.
///
/// # Errors
///
/// [`IngestError::MissingArtifact`] if a recording is gone, [`IngestError::Ir`] if one does not open or the index
/// cannot be built, [`IngestError::Store`] if the store fails.
fn publish_dataset(
  store: &Store,
  adapter: &dyn Adapter,
  source: &SourceIndex,
  recordings: &[Key],
) -> Result<(Key, Outcome, DatasetIndex), IngestError> {
  let card = adapter.card();
  let (verified, verification) = verification(adapter, source);

  let mut recipe = Recipe::new(DATASET_KIND, producer!("the-ingest/dataset", 2)).params(&serde_json::json!({
    "card": card,
    "verified": verified,
    "verification": verification,
    "ir_version": IR_VERSION,
  }))?;

  for key in recordings {
    recipe = recipe.input(*key);
  }

  let produce = |dir: &Path| -> Result<Vec<FileEntry>, IngestError> {
    // Each recording is opened and checked on its own core; the index is then built in order.
    let opened = recordings
      .par_iter()
      .map(|key| {
        let artifact = store.get(key)?.ok_or(IngestError::MissingArtifact(*key))?;
        Ok((*key, Recording::open(&artifact.dir)?))
      })
      .collect::<Result<Vec<_>, IngestError>>()?;

    let mut builder = DatasetBuilder::new(card.clone());

    for (key, recording) in &opened {
      builder.add(*key, recording)?;
    }

    let (_, entries) = builder.finish(dir, verified, &verification)?;

    Ok(entries)
  };

  let (artifact, outcome) =
    store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| produce(dir).map_err(box_error))?;

  Ok((artifact.key(), outcome, Dataset::open(&artifact.dir)?.index().clone()))
}

/// The pinned THE-IR index of `dataset` and its key, or `None` if it was never built.
///
/// # Arguments
///
/// * `store` - the store holding the pin.
/// * `dataset` - the dataset id (`zuco1`).
///
/// # Errors
///
/// [`IngestError::MissingArtifact`] if the pin names an artifact the store no longer holds, [`IngestError::Ir`] if
/// the index does not read, and [`IngestError::Store`] if the store fails.
///
/// # Examples
///
/// ```
/// use the_ingest::pinned_dataset;
/// use the_store::Store;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let work = tempfile::tempdir()?;
/// let store = Store::open(work.path())?;
/// assert!(pinned_dataset(&store, "zuco1")?.is_none());
/// # Ok(())
/// # }
/// ```
pub fn pinned_dataset(store: &Store, dataset: &str) -> Result<Option<(Key, Dataset)>, IngestError> {
  Dataset::pinned(store, dataset).map_err(|error| match error {
    the_ir::IrError::Lost { key, .. } => IngestError::MissingArtifact(key),
    the_ir::IrError::Store(error) => IngestError::Store(error),
    error => error.into(),
  })
}

/// One unit's result in [`verify`].
#[derive(Debug, Clone)]
pub struct UnitParity {
  /// The unit's name.
  pub name: String,
  /// The reference digest compared, or `None` if the folder has none for this unit (its status is carried).
  pub reference: Option<std::path::PathBuf>,
  /// The unit's parity now: this run's comparison, or the carried status when no reference was found.
  pub status: ParityStatus,
  /// How the parity artifact was obtained (a hit when the same digest met the same reference before), if a
  /// comparison ran.
  pub outcome: Option<Outcome>,
}

/// What [`verify`] did.
#[derive(Debug, Clone)]
pub struct VerifySummary {
  /// The republished source index artifact, now pinned as [`source_pin`].
  pub source_key: Key,
  /// The source index.
  pub source: SourceIndex,
  /// Per unit, sorted by name.
  pub units: Vec<UnitParity>,
  /// The dataset index republished with the new verification and pinned, if the pinned one holds exactly the
  /// recordings this source's units lower to; `None` if there is none, or it holds other recordings (lowered from other
  /// source bytes or by another lowering: build again to republish it).
  pub dataset: Option<Key>,
}

impl VerifySummary {
  /// Units compared in this run.
  #[must_use]
  pub fn checked(&self) -> usize {
    self.units.iter().filter(|u| u.reference.is_some()).count()
  }

  /// Units compared in this run that did not match their reference; units with no reference are not counted.
  #[must_use]
  pub fn failed(&self) -> usize {
    self
      .units
      .iter()
      .filter(|u| u.reference.is_some() && matches!(u.status, ParityStatus::Fail { .. }))
      .count()
  }

  /// Units the reference folder holds no digest for.
  #[must_use]
  pub fn missing(&self) -> Vec<&str> {
    self
      .units
      .iter()
      .filter(|u| u.reference.is_none())
      .map(|u| u.name.as_str())
      .collect()
  }
}

/// The sidecar an independent reader writes beside each reference digest: which source it was computed from.
#[derive(Debug, Clone, Deserialize)]
struct ReferenceSource {
  /// BLAKE3 of the source file the reference digest was computed from.
  source_blake3: Key,
}

/// The pass/fail summary every parity report carries.
#[derive(Debug, Clone, Deserialize)]
struct ParityCounts {
  /// Whether every pattern matched.
  pass: bool,
  /// Patterns that matched.
  matched: u64,
  /// Patterns that did not.
  mismatched: u64,
}

/// `<stem>` of a unit name `<stem>.<ext>`: the name of its reference digest `<stem>.json`.
fn stem(name: &str) -> &str {
  name.rsplit_once('.').map_or(name, |(stem, _)| stem)
}

/// Compares each unit's native digest with its reference digest `<stem>.json` in `references`, on every core, records
/// the parity, and republishes both indexes, verified only if every unit passed.
///
/// Digests are computed here, once per native artifact, never by [`build`]: a dataset nobody checks never pays for
/// them. A missing folder, or one holding no reference for any unit, is an error (a mistyped path must not read as
/// success), and so is a reference whose `<stem>.source.json` names another source than the indexed one. A unit with
/// no reference keeps the status it had. The pinned dataset index is republished and pinned only if it holds exactly
/// the recordings the verified units lower to; otherwise its pin is left alone and [`VerifySummary::dataset`] is `None`.
///
/// # Arguments
///
/// * `store` - holds the pinned source index, the native artifacts, and receives the digests and parity reports.
/// * `adapter` - the dataset; its native parse must name an independent reader ([`Native::parity`]).
/// * `references` - the folder of reference digests, `<stem>.json` per unit (with an optional `<stem>.source.json`
///   naming the source it was computed from).
/// * `options` - `jobs` units are digested at once; `cancel` stops the run before anything is pinned.
///
/// # Errors
///
/// - [`IngestError::NoParity`] if the adapter has no independent reader to compare with.
/// - [`IngestError::NotBuilt`] if the dataset has no source index (else as [`pinned_source`]).
/// - [`IngestError::NoReferences`] if `references` is missing or holds no reference for any unit.
/// - [`IngestError::StaleReference`] if a reference was computed from another source file.
/// - [`IngestError::Io`] or [`IngestError::Json`] if a reference cannot be read; [`IngestError::Files`] if some
///   unit's check failed to run.
/// - [`IngestError::MissingArtifact`] if an artifact the index names is gone; [`IngestError::Store`] if the store
///   fails; [`IngestError::Cancelled`] if `options.cancel` fires.
///
/// # Examples
///
/// ```
/// # use std::path::Path;
/// # use the_ingest::{Adapter, Job, Lowering, Source, Unit};
/// # use the_ir::{Access, DatasetCard, Modality, Paradigm};
/// # use the_store::{FileEntry, Producer, producer};
/// # struct Csv;
/// # impl Adapter for Csv {
/// #   fn id(&self) -> &'static str { "csv" }
/// #   fn card(&self) -> DatasetCard {
/// #     DatasetCard {
/// #       id: "csv".into(), name: "CSV".into(), version: "1".into(), modality: Modality::Eeg,
/// #       paradigm: Paradigm::NaturalReading, languages: vec![], citation: String::new(), doi: None,
/// #       license: "CC0".into(), access: Access::Open, url: String::new(), preprocessing: vec![],
/// #       adapter: "csv".into(), adapter_version: 1,
/// #     }
/// #   }
/// #   fn expected(&self) -> &'static str { "<subject>.csv" }
/// #   fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
/// #     let entries = std::fs::read_dir(root).map_err(|source| IngestError::io(root, source))?;
/// #     Ok(entries.flatten().filter_map(|entry| {
/// #       let name = entry.file_name().into_string().ok()?;
/// #       let subject = name.strip_suffix(".csv")?.to_owned();
/// #       Some(Unit { subject, session: None, task: None, files: vec![name.clone()], bytes: 0, name })
/// #     }).collect())
/// #   }
/// #   fn lowering(&self) -> Producer { producer!("doc/csv", 1) }
/// #   fn lower(&self, _: &Lowering<'_>, _: &mut [Source], _: &Path, _: &the_ingest::Job<'_>)
/// #     -> Result<Vec<FileEntry>, IngestError> { unreachable!("the examples never lower") }
/// # }
/// use the_ingest::{IngestError, Options, verify};
/// use the_store::Store;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let work = tempfile::tempdir()?;
/// let store = Store::open(work.path())?;
///
/// // `Csv` has no native parse, so nothing independent can vouch for it.
/// let error = verify(&store, &Csv, work.path(), &Options::default()).unwrap_err();
/// assert!(matches!(error, IngestError::NoParity(dataset) if dataset == "csv"));
/// # Ok(())
/// # }
/// ```
pub fn verify(
  store: &Store,
  adapter: &dyn Adapter,
  references: &Path,
  options: &Options,
) -> Result<VerifySummary, IngestError> {
  let dataset = adapter.id();

  let Some(parity) = adapter.native().and_then(Native::parity) else {
    return Err(IngestError::NoParity(dataset.to_owned()));
  };

  let Some((_, previous)) = pinned_source(store, dataset)? else {
    return Err(IngestError::NotBuilt(dataset.to_owned()));
  };

  check_references(&previous, references)?;

  // Largest first, as in `build`, so the longest digest does not start last; the index keeps name order.
  let mut order: Vec<&UnitRecord> = previous.units.iter().collect();

  order.sort_by(|a, b| {
    b.source_bytes()
      .cmp(&a.source_bytes())
      .then_with(|| a.name.cmp(&b.name))
  });

  let results = run(&order, options.jobs, &options.cancel, |unit| {
    check_unit(store, parity, unit, references, &options.cancel)
  });

  let mut checked = settle(&order, results, &options.cancel, |unit| unit.name.clone())?;
  checked.sort_by(|a, b| a.0.name.cmp(&b.0.name));

  let (records, units): (Vec<UnitRecord>, Vec<UnitParity>) = checked.into_iter().unzip();
  let (source_key, source) = publish_source(store, adapter, records)?;

  // The pinned dataset index is republished with the new verification only if its recordings are the ones this
  // source's units lower to.
  let dataset_key = match pinned_dataset(store, dataset)? {
    Some((_, built)) if lowered_from(adapter, built.index(), &source)? => {
      let recordings: Vec<Key> = built.index().recordings.iter().map(|r| r.key).collect();
      Some(publish_dataset(store, adapter, &source, &recordings)?.0)
    }
    Some(_) => {
      warn!(
        dataset,
        "the pinned dataset index was not lowered from this source; build again to republish it"
      );

      None
    }
    None => None,
  };

  store.pin(&source_pin(dataset), &source_key)?;

  if let Some(key) = dataset_key {
    store.pin(&dataset_pin(dataset), &key)?;
  }

  Ok(VerifySummary {
    source_key,
    source,
    units,
    dataset: dataset_key,
  })
}

// Identity alone is not provenance: an index built from other bytes of the same files names the same subjects and
// tasks. A recording's key is its lowering recipe's key, so recomputing it from the source index's records names
// exactly the recordings these sources lower to (with early cutoff, other native bytes may lower to the same ones).
/// Whether the recordings of `index` are exactly the ones `source`'s units lower to under `adapter`'s lowering.
///
/// A lowering whose producer or parameters changed since the index was built lowers to other keys, so an index of the
/// old lowering reads as not lowered from `source`: it is rebuilt, not relabelled.
///
/// # Errors
///
/// [`IngestError::Store`] if a lowering recipe's parameters do not serialise.
fn lowered_from(adapter: &dyn Adapter, index: &DatasetIndex, source: &SourceIndex) -> Result<bool, IngestError> {
  let mut expected = Vec::with_capacity(source.units.len());

  for unit in &source.units {
    let Some(key) = recording_key(adapter, unit)? else {
      return Ok(false);
    };

    expected.push(key);
  }

  let mut recordings: Vec<Key> = index.recordings.iter().map(|r| r.key).collect();
  expected.sort_unstable();
  recordings.sort_unstable();

  Ok(expected == recordings)
}

/// The key of the recording `unit` lowers to, from its record alone; `None` if the record lacks an input the lowering
/// takes (a native artifact, or the hash of one of its column groups).
///
/// # Errors
///
/// [`IngestError::Store`] if the lowering recipe's parameters do not serialise.
fn recording_key(adapter: &dyn Adapter, unit: &UnitRecord) -> Result<Option<Key>, IngestError> {
  let inputs = match (adapter.native(), unit.native) {
    (Some(native), Some(artifact)) if native.groups().is_empty() => vec![artifact],
    (Some(native), Some(_)) => {
      let Some(groups) = native
        .groups()
        .iter()
        .map(|group| unit.groups.get(*group).copied())
        .collect::<Option<Vec<Key>>>()
      else {
        return Ok(None);
      };

      groups
    }
    (None, None) => unit.sources.iter().map(|s| s.blake3).collect(),
    _ => return Ok(None),
  };

  let identity = Unit {
    name: unit.name.clone(),
    subject: unit.subject.clone(),
    session: unit.session.clone(),
    task: unit.task.clone(),
    files: Vec::new(),
    bytes: 0,
  };

  Ok(Some(lowering_recipe(adapter, &identity, &inputs)?.key()))
}

/// One unit's digest (computed once per native artifact) compared with its reference, if the folder has one.
///
/// # Arguments
///
/// * `store` - holds the native artifact and receives the digest and the parity report.
/// * `parity` - the independent reader's digest and comparison.
/// * `unit` - the unit's record in the source index.
/// * `references` - the reference folder.
/// * `cancel` - checked before the unit starts and polled by the digest.
///
/// # Returns
///
/// The unit's updated record (its digest and parity) and its result for the summary.
///
/// # Errors
///
/// [`IngestError::NotBuilt`] if the unit has no native artifact, [`IngestError::MissingArtifact`] if it is gone,
/// [`IngestError::Io`] or [`IngestError::Json`] if the reference or the report cannot be read, the parity's own
/// error, [`IngestError::Cancelled`].
fn check_unit(
  store: &Store,
  parity: &dyn Parity,
  unit: &UnitRecord,
  references: &Path,
  cancel: &Cancel,
) -> Result<(UnitRecord, UnitParity), IngestError> {
  // `run` checks the flag before handing out a unit; this closes the gap between that check and the work.
  cancel.check()?;

  let reference = references.join(format!("{}.json", stem(&unit.name)));

  if !reference.is_file() {
    warn!(unit = %unit.name, reference = %reference.display(), "no reference digest; parity unchanged");

    let result = UnitParity {
      name: unit.name.clone(),
      reference: None,
      status: unit.parity.clone(),
      outcome: None,
    };

    return Ok((unit.clone(), result));
  }

  let key = unit.native.ok_or_else(|| IngestError::NotBuilt(unit.name.clone()))?;
  let native = store.get(&key)?.ok_or(IngestError::MissingArtifact(key))?;

  let (digest, _) = store.get_or_create(&digest_recipe(parity, key), Determinism::Exact, |dir| {
    let bytes = parity.digest(&native, cancel).map_err(box_error)?;
    fs::write(dir.join(DIGEST_FILE), bytes)?;

    Ok(())
  })?;

  let theirs = fs::read(&reference).map_err(|source| IngestError::io(&reference, source))?;

  let recipe = Recipe::new(PARITY_KIND, parity.producer())
    .input(digest.key())
    .params(&serde_json::json!({ "reference_blake3": Key::from(blake3::hash(&theirs)) }))?;

  let (artifact, outcome) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
    let ours = fs::read(digest.path(DIGEST_FILE)?)?;
    let compared = parity.compare(&ours, &theirs).map_err(box_error)?;
    fs::write(dir.join(PARITY_FILE), compared.report)?;

    Ok(())
  })?;

  let counts: ParityCounts = read_json(&artifact.path(PARITY_FILE)?)?;
  let patterns = counts.matched + counts.mismatched;

  let status = if counts.pass {
    info!(unit = %unit.name, patterns, "parity: every pattern matches");

    ParityStatus::Pass {
      key: artifact.key(),
      patterns,
    }
  } else {
    warn!(unit = %unit.name, mismatched = counts.mismatched, "parity: patterns differ");

    ParityStatus::Fail {
      key: artifact.key(),
      patterns,
      mismatched: counts.mismatched,
    }
  };

  let record = UnitRecord {
    digest: Some(digest.key()),
    parity: status.clone(),
    ..unit.clone()
  };

  let result = UnitParity {
    name: unit.name.clone(),
    reference: Some(reference),
    status,
    outcome: Some(outcome),
  };

  Ok((record, result))
}

/// Refuses, before any work, a reference folder that does not exist, holds no reference for any unit, or holds one
/// computed from another source.
///
/// # Errors
///
/// [`IngestError::NoReferences`], [`IngestError::StaleReference`], or [`IngestError::Io`] or [`IngestError::Json`]
/// if a sidecar cannot be read.
fn check_references(index: &SourceIndex, references: &Path) -> Result<(), IngestError> {
  if !references.is_dir() {
    return Err(IngestError::NoReferences {
      dir: references.to_path_buf(),
      reason: "it is not a directory".to_owned(),
    });
  }

  for unit in &index.units {
    check_reference_source(unit, &references.join(format!("{}.source.json", stem(&unit.name))))?;
  }

  if index
    .units
    .iter()
    .any(|unit| references.join(format!("{}.json", stem(&unit.name))).is_file())
  {
    return Ok(());
  }

  Err(IngestError::NoReferences {
    dir: references.to_path_buf(),
    reason: format!(
      "it holds no reference digest <stem>.json for any of the {} units",
      index.units.len()
    ),
  })
}

// A reference digest computed from another source than the indexed one would fail parity for no fault of the parse,
// or (were the digests ever to collide) vouch for a file it never read; references without a sidecar are accepted.
/// Refuses a reference whose sidecar names a source file other than one of `unit`'s.
///
/// # Errors
///
/// [`IngestError::StaleReference`], or [`IngestError::Io`] or [`IngestError::Json`] if the sidecar cannot be read.
fn check_reference_source(unit: &UnitRecord, sidecar: &Path) -> Result<(), IngestError> {
  if !sidecar.is_file() {
    return Ok(());
  }

  let source: ReferenceSource = read_json(sidecar)?;

  if unit.sources.iter().any(|s| s.blake3 == source.source_blake3) {
    return Ok(());
  }

  Err(IngestError::StaleReference {
    file: unit.name.clone(),
    sidecar: sidecar.to_path_buf(),
    theirs: source.source_blake3,
    ours: unit.sources.first().map_or(Key::from_bytes([0; 32]), |s| s.blake3),
  })
}

#[cfg(test)]
mod tests {
  use super::stem;

  #[test]
  fn a_reference_is_named_by_the_unit_name_without_its_extension() {
    assert_eq!(stem("resultsZAB_SR.mat"), "resultsZAB_SR");
    assert_eq!(stem("sub-01_task-read.tar.gz"), "sub-01_task-read.tar");
    assert_eq!(stem("plain"), "plain");
  }
}
