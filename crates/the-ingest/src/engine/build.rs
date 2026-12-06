//! The build: every unit parsed and lowered in a job of its own, then both indexes published and pinned.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use the_adapter::{Adapter, IngestError, Job, Lowering, Unit};
use the_store::{Artifact, Determinism, Key, Store};
use tracing::field::Empty;
use tracing::{Span, info, info_span, warn};
use tracing_indicatif::span_ext::IndicatifSpanExt as _;

use super::publish::{Basis, publish_dataset, publish_source};
use super::ready::Ready;
use super::recipes::{lowering_inputs, lowering_recipe, native_recipe};
use super::records::{bare_record, native_record};
use super::schedule::build_as_ready;
use super::sources::{ByAddress, Stage, from_sources};
use super::summary::{BuildSummary, StageTimes, UnitOutcome, produced};
use super::{RECORDING_KIND, TARGET};
use crate::index::{SourceIndex, UnitRecord, dataset_pin, pinned_source, source_pin};
use crate::jobs::{Options, Results, run, settle};
use crate::util::box_error;

/// One unit's finished work.
pub(super) struct Done {
  /// The unit's record in the source index.
  record: UnitRecord,
  /// What the unit's job did, for the summary.
  outcome: UnitOutcome,
  /// The unit's recording, as its job got it from the store.
  recording: Artifact,
}

/// Builds a dataset: parses and lowers every unit of `adapter` under the source folder `root`, then pins both indexes.
///
/// Each unit is parsed (if the adapter has a native parse) and lowered into a recording, at most `options.jobs` units
/// at once. Then the source index is pinned as [`source_pin`] and the dataset index as [`dataset_pin`].
///
/// Each step runs only if the store lacks its artifact. So a build picks up where an interrupted one stopped: the
/// units that finished are store hits. A second build of an unchanged folder does nothing
/// ([`BuildSummary::nothing_done`]).
///
/// A source is read at most once, with one exception:
///
/// - The store knows the file's fingerprint: the unit's artifact is looked up, and the file is not opened.
/// - The fingerprint was lost, but the file most likely holds the bytes it held, and the store holds what those
///   bytes give: the file is hashed, not parsed. Two things say so. The store's own record, when the file's size and
///   modification time are unchanged (a `chmod`, a rename, a restore). And the last build's index, when the file has
///   the size it recorded (a folder mounted again or copied, a `touch`). If the hash shows other bytes after all,
///   the parse reads the file a second time.
/// - Otherwise the parse hashes the file as it reads it.
///
/// A cancelled run returns [`IngestError::Cancelled`] once its running units have stopped. What finished stays
/// published, and nothing is pinned.
///
/// The dataset is `verified` only when every unit passed its parity check ([`verify`]). A unit whose native artifact
/// is unchanged keeps the parity an earlier [`verify`] recorded, as long as the digest is still specified the same
/// way. A pinned source index that is gone (or quarantined) costs only that carried parity, never the build.
///
/// # Errors
///
/// - [`IngestError::NoUnits`] if the adapter finds nothing under `root`, [`IngestError::Io`] if it cannot list it.
/// - [`IngestError::Cancelled`] if `options.cancel` fires.
/// - [`IngestError::Files`] if any unit failed (the others are published; nothing is pinned). A source that changed
///   while its unit read it fails that unit.
/// - [`IngestError::Unrecognised`] if two units share a name.
/// - [`IngestError::Ir`] if the dataset index cannot be built, and [`IngestError::Store`] if the store fails.
///
/// # Examples
///
/// Two files of the demo dataset (`testing::Demo`, behind the `testing` feature) are built twice:
///
/// ```
/// use the_ingest::testing::Demo;
/// use the_ingest::{Options, build};
/// use the_store::Store;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let work = tempfile::tempdir()?;
/// let root = work.path().join("demo");
/// std::fs::create_dir_all(&root)?;
/// std::fs::write(root.join("S1.csv"), "The cat sat.;1 2 3 4\nA dog ran.;5 6 7\n")?;
/// std::fs::write(root.join("S2.csv"), "The cat sat.;9 8 7 6\n")?;
///
/// let store = Store::open(work.path().join("store"))?;
///
/// // The first build lowers one recording per file. The demo has no native parse, so nothing is parsed.
/// let first = build(&store, &Demo::default(), &root, &Options::default())?;
/// assert_eq!((first.units.len(), first.parsed(), first.lowered()), (2, 0, 2));
///
/// // Nothing changed, so the second build finds every artifact in the store.
/// let again = build(&store, &Demo::default(), &root, &Options::default())?;
/// assert!(again.nothing_done());
/// assert_eq!(again.key, first.key);
/// # Ok(())
/// # }
/// ```
///
/// The `csv_dataset` example writes such an adapter step by step. The `resume_build` example cancels a build and shows the
/// next one doing only the rest.
///
/// [`verify`]: crate::verify
pub fn build(
  store: &Store,
  adapter: &dyn Adapter,
  root: &Path,
  options: &Options,
) -> Result<BuildSummary, IngestError> {
  build_as_ready(store, adapter, root, options, &Ready::all())
}

/// [`build`] with every file in place: the units found once, run largest first on the pool this is called on.
///
/// # Errors
///
/// As [`build`].
pub(super) fn build_present(
  store: &Store,
  adapter: &dyn Adapter,
  root: &Path,
  options: &Options,
) -> Result<BuildSummary, IngestError> {
  let started = Instant::now();
  let dataset = adapter.id().as_str();
  let swept = store.sweep_staging()?;
  let units = discover(adapter, root)?;
  let previous = previous_source(store, dataset)?;
  let total: u64 = units.iter().map(|u| u.bytes).sum();

  info!(
    target: TARGET,
    dataset,
    units = units.len(),
    bytes = total,
    jobs = options.jobs,
    "building"
  );

  // Largest first, so the longest unit does not start last.
  let mut order: Vec<&Unit> = units.iter().collect();
  order.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.name.cmp(&b.name)));

  let overall = info_span!(target: TARGET, "build", dataset, indicatif.pb_show = Empty);
  overall.pb_set_length(total);

  let entered = overall.enter();

  let results = run(&order, options.jobs, &options.cancel, |unit| {
    let carried = previous.as_ref().and_then(|p| p.unit(&unit.name));
    run_unit(store, adapter, root, unit, carried, options, &overall)
  });

  drop(entered);

  finish(store, adapter, &order, results, options, started, swept)
}

/// The end of a build: settles the units' results (in `order`, the order they were started in), then publishes and
/// pins both indexes and logs what was done.
///
/// # Errors
///
/// [`IngestError::Cancelled`] or [`IngestError::Files`] as `settle` decides, and the errors of publishing and pinning.
pub(super) fn finish(
  store: &Store,
  adapter: &dyn Adapter,
  order: &[&Unit],
  results: Results<Done>,
  options: &Options,
  started: Instant,
  swept: usize,
) -> Result<BuildSummary, IngestError> {
  let dataset = adapter.id().as_str();
  let mut done = settle(order, results, &options.cancel, |unit| unit.name.clone())?;
  done.sort_by(|a, b| a.record.name.cmp(&b.record.name));

  let mut records = Vec::with_capacity(done.len());
  let mut outcomes = Vec::with_capacity(done.len());
  let mut held = Vec::with_capacity(done.len());

  for unit in done {
    records.push(unit.record);
    outcomes.push(unit.outcome);
    held.push(unit.recording);
  }

  let recordings: Vec<Key> = held.iter().map(Artifact::key).collect();

  // Both indexes are published before either is pinned, so the pins never name a source and a dataset index of two
  // different builds.
  let (source_key, source) = publish_source(store, adapter, records)?;
  let (published, outcome, index) = publish_dataset(store, adapter, &source, &recordings, &Basis::Recordings(&held))?;

  let key = published.key();

  // An unchanged pin is not rewritten: the store reads it, finds the key it names and only flushes its folder.
  store.pin(&source_pin(dataset), &source_key)?;
  store.pin(&dataset_pin(adapter.id()), &key)?;

  let summary = BuildSummary {
    dataset: dataset.to_owned(),
    units: outcomes,
    source_key,
    source,
    key,
    dir: published.dir,
    outcome,
    index,
    swept,
    elapsed: started.elapsed(),
  };

  if summary.nothing_done() {
    info!(
      target: TARGET,
      dataset,
      units = summary.units.len(),
      "every unit, recording and index was already in the store; nothing to do"
    );
  } else {
    let times = summary.times();

    info!(
      target: TARGET,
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
pub(super) fn discover(adapter: &dyn Adapter, root: &Path) -> Result<Vec<Unit>, IngestError> {
  let mut units = adapter.discover(root)?;

  if units.is_empty() {
    return Err(IngestError::NoUnits {
      dataset: adapter.id().to_string(),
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
pub(super) fn previous_source(store: &Store, dataset: &str) -> Result<Option<SourceIndex>, IngestError> {
  match pinned_source(store, dataset) {
    Ok(pinned) => Ok(pinned.map(|(_, index)| index)),
    Err(IngestError::LostIndex(key)) => {
      warn!(target: TARGET, %key, "the pinned source index is gone or failed verification; parity starts unchecked");
      Ok(None)
    }
    Err(error) => Err(error),
  }
}

/// Records that `consumed` source bytes of a unit are done and returns how many are new since the last report.
///
/// Reports may come from several stages and arrive out of order; the count never goes back and never counts a byte
/// twice.
fn credit(consumed: &AtomicU64, to: u64) -> u64 {
  to.saturating_sub(consumed.fetch_max(to, Ordering::Relaxed))
}

/// One unit, start to finish: its native artifact (if any), its recording, and its index record.
///
/// # Arguments
///
/// * `previous` - the unit's record in the last pinned source index. Its parity may be carried, and its source
///   records say whether a file whose fingerprint was lost is unchanged.
/// * `options` - its cancellation, and whether a parse that reads by address is hashed beside
///   ([`Options::hash_beside_parse`]).
/// * `overall` - the build's progress bar, advanced by the unit's source bytes as they are consumed.
///
/// # Errors
///
/// Any error of the parse, the lowering or the store; [`IngestError::Cancelled`] if `cancel` fires.
pub(super) fn run_unit(
  store: &Store,
  adapter: &dyn Adapter,
  root: &Path,
  unit: &Unit,
  previous: Option<&UnitRecord>,
  options: &Options,
  overall: &Span,
) -> Result<Done, IngestError> {
  let cancel = &options.cancel;
  let span = info_span!(target: TARGET, parent: overall, "unit", unit = %unit.name, indicatif.pb_show = Empty);
  span.pb_set_length(unit.bytes);

  let _entered = span.enter();
  let consumed = AtomicU64::new(0);

  let progress = |bytes: u64| {
    span.pb_set_position(bytes);
    overall.pb_inc(credit(&consumed, bytes));
  };

  let job = Job::new(cancel, &progress);
  let earlier = previous.map(|record| record.sources.as_slice());
  let mut times = StageTimes::default();

  let (record, native, native_outcome) = if let Some(native) = adapter.native() {
    let stage = Instant::now();

    let by_address = || native.reads_by_address(unit, root);
    let beside: Option<&ByAddress<'_>> = options.hash_beside_parse.then_some(&by_address);

    let (artifact, outcome, sources) = from_sources(
      store,
      root,
      unit,
      Stage {
        kind: native.kind(),
        previous: earlier,
        job: &job,
        beside,
      },
      |sources| native_recipe(native, sources),
      |sources, dir| native.parse(unit, sources, dir, &job),
    )?;

    times.native = stage.elapsed();

    let record = native_record(store, native, unit, sources, &artifact, previous)?;

    (record, Some(artifact), Some(outcome))
  } else {
    (bare_record(unit), None, None)
  };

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
      Stage {
        kind: RECORDING_KIND,
        previous: earlier,
        job: &job,
        beside: None,
      },
      |sources| lowering_recipe(adapter, unit, &sources.iter().map(|s| s.blake3).collect::<Vec<_>>()),
      |sources, dir| adapter.lower(&input, sources, dir, &job),
    )?;

    (artifact, outcome, UnitRecord { sources, ..record })
  };

  times.lower = stage.elapsed();

  // Credit whatever the stages left unreported, so the bar ends at the unit's length and never past it.
  overall.pb_inc(credit(&consumed, unit.bytes));

  if produced(lowered) {
    info!(target: TARGET, unit = %unit.name, ms = times.lower.as_millis(), "lowered");
  }

  Ok(Done {
    outcome: UnitOutcome {
      name: unit.name.clone(),
      native: native_outcome,
      native_dir: native.as_ref().map(|artifact| artifact.dir.clone()),
      recording: recording.key(),
      recording_dir: recording.dir.clone(),
      lowered,
      times,
    },
    record,
    recording,
  })
}

#[cfg(test)]
mod tests;
