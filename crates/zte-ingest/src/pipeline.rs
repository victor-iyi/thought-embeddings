//! The ingest pipeline: parse each corpus file into its L2 artifact once, digest it, check it against an independent
//! reference, and index the corpus; every step is a store artifact, so a rerun redoes only what is missing.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tracing::field::Empty;
use tracing::{Span, info, info_span, warn};
use tracing_indicatif::span_ext::IndicatifSpanExt as _;
use zte_store::{
  Artifact, BoxError, Cancel, Determinism, FileEntry, Key, Outcome, Recipe, Store, StoreError, producer,
};

use crate::error::IngestError;
use crate::mat::MatFile;
use crate::zuco::digest::{self, Digest, Parity};
use crate::zuco::layout::{self, GROUPS, LAYOUT_VERSION, VARIABLE};
use crate::zuco::{FileReport, L2File, L2Writer, SampleCounts, SegmentCounts};

/// The pin naming the current corpus index.
pub const CORPUS_PIN: &str = "corpus";

/// Files parsed at once when the machine's parallelism cannot be read.
pub const DEFAULT_JOBS: usize = 4;

// Measured with `ingest parse` on the 10 largest corpus files (10.9 GB) on a 10-core, 24 GiB Mac, fingerprints cached:
// --jobs 4 took 18.1 s and 17.6 s, 6 took 13.6 s, 8 took 13.8 s and 13.7 s, 10 took 10.7 s; peak footprint grew from
// 0.98 GB (4 jobs) to 1.70 GB (10 jobs) and maximum resident size, page cache of the mapped files included, from
// 2.6 GB to 5.5 GB, about 550 MB per job. So every core is used, and memory caps the jobs only on a small machine.
/// Memory budgeted per parse job when choosing [`default_jobs`] (half the machine's memory is given to jobs).
pub const JOB_MEMORY: u64 = 640 << 20;

/// Artifact kind of one file's L2.
pub const L2_KIND: &str = "ingest.l2.file";

/// Artifact kind of one file's digest, computed from its L2.
pub const DIGEST_KIND: &str = "ingest.digest";

/// Artifact kind of one comparison between an L2 digest and a reference digest.
pub const PARITY_KIND: &str = "ingest.parity";

/// Artifact kind of the corpus index.
pub const CORPUS_KIND: &str = "ingest.l2.corpus";

/// The digest artifact's file.
pub const DIGEST_FILE: &str = "digest.json";

/// The parity artifact's file.
pub const PARITY_FILE: &str = "parity.json";

/// The corpus index artifact's file.
pub const CORPUS_FILE: &str = "corpus.json";

// The sub-folder of an extracted corpus that holds the results files.
const MATLAB_FILES: &str = "Matlab files";

/// How to run the pipeline.
#[derive(Debug, Clone)]
pub struct Options {
  /// Files parsed at once (at least 1).
  pub jobs: usize,
  /// Polled once per sentence; a cancelled run publishes nothing half-done.
  pub cancel: Cancel,
}

impl Default for Options {
  fn default() -> Self {
    Self {
      jobs: default_jobs(),
      cancel: Cancel::new(),
    }
  }
}

/// Files parsed at once by default: the available parallelism, capped by half the machine's memory at [`JOB_MEMORY`]
/// per job.
#[must_use]
pub fn default_jobs() -> usize {
  let cores = thread::available_parallelism().map_or(DEFAULT_JOBS, std::num::NonZero::get);
  let by_memory = total_memory().map_or(usize::MAX, |bytes| {
    usize::try_from(bytes / 2 / JOB_MEMORY).unwrap_or(usize::MAX)
  });

  cores.min(by_memory).max(1)
}

/// The machine's physical memory in bytes, if the platform says.
fn total_memory() -> Option<u64> {
  #[cfg(target_os = "linux")]
  {
    let text = fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|line| line.starts_with("MemTotal:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    kib.checked_mul(1024)
  }
  #[cfg(target_os = "macos")]
  {
    let output = std::process::Command::new("/usr/sbin/sysctl")
      .args(["-n", "hw.memsize"])
      .output()
      .ok()?;
    String::from_utf8(output.stdout).ok()?.trim().parse().ok()
  }
  #[cfg(not(any(target_os = "linux", target_os = "macos")))]
  {
    None
  }
}

/// A reading task of the corpus.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Task {
  /// Normal reading (task 1, sentiment).
  #[serde(rename = "SR")]
  Sr,
  /// Normal reading (task 2, natural reading).
  #[serde(rename = "NR")]
  Nr,
  /// Task-specific reading (relation detection).
  #[serde(rename = "TSR")]
  Tsr,
}

impl Task {
  /// The task's name as it appears in file names.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Sr => "SR",
      Self::Nr => "NR",
      Self::Tsr => "TSR",
    }
  }
}

/// One `results<SUBJECT>_<TASK>.mat` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceFile {
  /// The file name, such as `resultsZAB_SR.mat`.
  pub name: String,
  /// The subject code, such as `ZAB`.
  pub subject: String,
  /// The task.
  pub task: Task,
  /// Where it is.
  pub path: PathBuf,
  /// Its size in bytes.
  pub bytes: u64,
}

/// The subject and task a results file name stands for, or `None` for any other name.
#[must_use]
pub fn parse_name(name: &str) -> Option<(String, Task)> {
  let stem = name.strip_prefix("results")?.strip_suffix(".mat")?;
  let (subject, task) = stem.split_once('_')?;
  let task = match task {
    "SR" => Task::Sr,
    "NR" => Task::Nr,
    "TSR" => Task::Tsr,
    _ => return None,
  };
  let valid = !subject.is_empty() && subject.chars().all(|c| c.is_ascii_alphanumeric());

  valid.then(|| (subject.to_owned(), task))
}

/// The results files in `corpus` (or in its `Matlab files` folder), sorted by name; other files are ignored.
///
/// # Errors
///
/// [`IngestError::Io`] if the directory cannot be listed, [`IngestError::NoFiles`] if it holds no results file.
pub fn discover(corpus: &Path) -> Result<Vec<SourceFile>, IngestError> {
  let nested = corpus.join(MATLAB_FILES);
  let dir = if nested.is_dir() { nested } else { corpus.to_path_buf() };
  let entries = fs::read_dir(&dir).map_err(|source| IngestError::io(&dir, source))?;

  let mut files = Vec::new();
  for entry in entries {
    let entry = entry.map_err(|source| IngestError::io(&dir, source))?;
    let name = entry.file_name().to_string_lossy().into_owned();
    let Some((subject, task)) = parse_name(&name) else {
      continue;
    };
    let path = entry.path();
    let meta = fs::metadata(&path).map_err(|source| IngestError::io(&path, source))?;
    if meta.is_file() {
      files.push(SourceFile {
        name,
        subject,
        task,
        path,
        bytes: meta.len(),
      });
    }
  }
  if files.is_empty() {
    return Err(IngestError::NoFiles(dir));
  }
  files.sort_by(|a, b| a.name.cmp(&b.name));

  Ok(files)
}

/// The recipe of a file's L2 artifact: its source's content hash and the layout version, nothing about where it is.
///
/// # Errors
///
/// [`IngestError::Store`] if the store refuses the parameters, which these always serialize to.
pub fn l2_recipe(source: Key) -> Result<Recipe, IngestError> {
  Ok(
    Recipe::new(L2_KIND, producer!("zte-ingest/l2", LAYOUT_VERSION)).params(&serde_json::json!({
      "source_blake3": source,
      "layout": LAYOUT_VERSION,
    }))?,
  )
}

// Bump whenever the digest of the same L2 changes (2: a zero-byte `[]` digests as `1 x 0`, as scipy loads it).
/// Version of the digest specification.
pub const DIGEST_SPEC: u32 = 2;

/// The recipe of an L2 artifact's digest.
///
/// # Errors
///
/// [`IngestError::Store`] if the store refuses the parameters, which these always serialize to.
pub fn digest_recipe(l2: Key) -> Result<Recipe, IngestError> {
  Ok(
    Recipe::new(DIGEST_KIND, producer!("zte-ingest/digest", DIGEST_SPEC))
      .input(l2)
      .params(&serde_json::json!({ "spec": DIGEST_SPEC }))?,
  )
}

/// The recipe of a parity check: our digest artifact against a reference digest, by the reference's content hash.
///
/// # Errors
///
/// [`IngestError::Store`] if the store refuses the parameters, which these always serialize to.
pub fn parity_recipe(digest: Key, reference: Key) -> Result<Recipe, IngestError> {
  Ok(
    Recipe::new(PARITY_KIND, producer!("zte-ingest/parity", 1))
      .input(digest)
      .params(&serde_json::json!({ "reference_blake3": reference }))?,
  )
}

/// Wall time per stage of one file's parse.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StageTimes {
  /// Hashing the source (zero when its fingerprint was cached).
  pub hash: Duration,
  /// Inflating (reading the compressed input included).
  pub inflate: Duration,
  /// Decoding values from the inflated stream.
  pub parse: Duration,
  /// Encoding and writing L2 (sample files, blocks, tables).
  pub write: Duration,
  /// Computing the digest from L2.
  pub digest: Duration,
}

impl std::ops::AddAssign for StageTimes {
  fn add_assign(&mut self, other: Self) {
    self.hash += other.hash;
    self.inflate += other.inflate;
    self.parse += other.parse;
    self.write += other.write;
    self.digest += other.digest;
  }
}

/// Parses one `.mat` file into an L2 artifact in `dir`; returns the streamed files' entries, the report and stage times.
///
/// Input bytes consumed are reported through `progress`, and `cancel` is polled once per sentence. A file holding
/// any variable besides `sentenceData` is refused, since L2 would not keep it.
///
/// # Errors
///
/// [`IngestError::Mat`] if the file cannot be read, [`IngestError::NotZuco`] if it holds no `sentenceData` or
/// another variable besides it, [`IngestError::Cancelled`] if `cancel` fires, and any error of [`L2Writer`].
pub fn write_l2(
  source: &Path,
  dir: &Path,
  cancel: &Cancel,
  progress: &mut dyn FnMut(u64),
) -> Result<(Vec<FileEntry>, FileReport, StageTimes), IngestError> {
  let mut file = MatFile::open(source)?;
  let others: Vec<String> = file
    .list()?
    .into_iter()
    .map(|header| header.name)
    .filter(|name| name != VARIABLE)
    .collect();
  if !others.is_empty() {
    return Err(IngestError::NotZuco {
      path: source.to_path_buf(),
      reason: format!("holds variables besides {VARIABLE:?} that L2 would not keep: {others:?}"),
    });
  }

  let Some(variable) = file.find(VARIABLE)? else {
    return Err(IngestError::NotZuco {
      path: source.to_path_buf(),
      reason: format!("no variable {VARIABLE:?}"),
    });
  };
  let dims = variable.header().dims.clone();
  let mut reader = variable.into_struct_array()?;
  let mut writer = L2Writer::create(dir, VARIABLE, &dims, reader.fields())?;

  let (mut read, mut write) = (Duration::ZERO, Duration::ZERO);
  loop {
    if cancel.is_cancelled() {
      return Err(IngestError::Cancelled);
    }

    let started = Instant::now();
    let Some(element) = reader.next_element()? else { break };
    read += started.elapsed();

    let started = Instant::now();
    writer.push(element)?;
    write += started.elapsed();
    progress(reader.position().input);
  }
  let inflate = reader.inflate_time();

  let started = Instant::now();
  let (entries, report) = writer.finish()?;
  write += started.elapsed();

  Ok((
    entries,
    report,
    StageTimes {
      inflate,
      parse: read.saturating_sub(inflate),
      write,
      ..StageTimes::default()
    },
  ))
}

/// How a corpus file's parity stands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ParityStatus {
  /// No reference digest was compared yet.
  Unchecked,
  /// Every pattern matched the reference.
  Pass {
    /// The parity artifact.
    key: Key,
    /// Patterns compared.
    patterns: u64,
  },
  /// Some pattern did not match.
  Fail {
    /// The parity artifact.
    key: Key,
    /// Patterns compared.
    patterns: u64,
    /// Patterns that did not match.
    mismatched: u64,
  },
}

/// A file's parity outcome without its evidence: all the corpus gate decides on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParityState {
  /// No reference digest was compared yet.
  Unchecked,
  /// Every pattern matched the reference.
  Pass,
  /// Some pattern did not match.
  Fail,
}

impl std::str::FromStr for ParityState {
  type Err = IngestError;

  fn from_str(text: &str) -> Result<Self, Self::Err> {
    match text {
      "unchecked" => Ok(Self::Unchecked),
      "pass" => Ok(Self::Pass),
      "fail" => Ok(Self::Fail),
      other => Err(IngestError::UnknownParityState(other.to_owned())),
    }
  }
}

impl ParityStatus {
  /// The outcome alone, as the corpus gate reads it.
  #[must_use]
  pub fn state(&self) -> ParityState {
    match self {
      Self::Unchecked => ParityState::Unchecked,
      Self::Pass { .. } => ParityState::Pass,
      Self::Fail { .. } => ParityState::Fail,
    }
  }

  /// The parity artifact, if a check ran.
  #[must_use]
  pub fn key(&self) -> Option<Key> {
    match self {
      Self::Unchecked => None,
      Self::Pass { key, .. } | Self::Fail { key, .. } => Some(*key),
    }
  }

  fn of(key: Key, parity: &Parity) -> Self {
    let patterns = parity.matched + parity.mismatched;
    if parity.pass {
      Self::Pass { key, patterns }
    } else {
      Self::Fail {
        key,
        patterns,
        mismatched: parity.mismatched,
      }
    }
  }
}

/// One file of the corpus index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusFile {
  /// The file name.
  pub name: String,
  /// The subject code.
  pub subject: String,
  /// The task.
  pub task: Task,
  /// BLAKE3 of the source file.
  pub source_blake3: Key,
  /// The source's size.
  pub source_bytes: u64,
  /// The L2 artifact.
  pub l2: Key,
  /// Group hash of each column group (`samples/`, `index/`, `fields/`): what a downstream recipe takes as input.
  pub groups: BTreeMap<String, Key>,
  /// Bytes per group, and `report.json` under its own name.
  pub bytes: BTreeMap<String, u64>,
  /// The first row of this file's sentence EEG if every file's `samples/eeg.npy` were concatenated in index order.
  pub eeg_offset: u64,
  /// Sentences.
  pub sentences: u64,
  /// Sentences with a `105 x T` single `rawData`.
  pub sentences_with_raw: u64,
  /// Words.
  pub words: u64,
  /// Values of the whole tree.
  pub values: u64,
  /// Sample rows.
  pub samples: SampleCounts,
  /// Fixation slots by kind and alignment.
  pub segments: SegmentCounts,
  /// The digest artifact.
  pub digest: Key,
  /// The parity check against the reference digest.
  pub parity: ParityStatus,
}

/// The corpus index: one entry per file, sorted by name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusIndex {
  /// The layout version of every L2 artifact listed.
  pub layout: u32,
  // Absent from indexes written before the field existed, which therefore read as unverified.
  /// Whether every file passed its parity check when the index was published: the gate later phases require.
  #[serde(default)]
  pub verified: bool,
  /// The files.
  pub files: Vec<CorpusFile>,
}

impl CorpusIndex {
  /// Whether every file passed its parity check.
  #[must_use]
  pub fn all_pass(&self) -> bool {
    self.files.iter().all(|f| matches!(f.parity, ParityStatus::Pass { .. }))
  }

  /// The gate every consumer of the corpus calls: an error unless every file passed its parity check.
  ///
  /// # Errors
  ///
  /// [`IngestError::Unverified`] if the index is not marked verified or a file's parity is unchecked or failed.
  pub fn require_verified(&self) -> Result<(), IngestError> {
    require_verified(
      self.verified,
      self.files.iter().map(|f| (f.name.as_str(), f.parity.state())),
    )
  }
}

// One definition for every host: the Python package calls this too, so its gate never drifts from Rust's.
/// The corpus gate over each file's name and parity state: an error unless `verified` and every file passed.
///
/// # Errors
///
/// [`IngestError::Unverified`], listing the unchecked and failed files, unless `verified` is set and every
/// file passed.
pub fn require_verified<'a>(
  verified: bool,
  files: impl IntoIterator<Item = (&'a str, ParityState)>,
) -> Result<(), IngestError> {
  let mut unchecked = Vec::new();
  let mut failed = Vec::new();
  for (name, state) in files {
    match state {
      ParityState::Unchecked => unchecked.push(name.to_owned()),
      ParityState::Fail => failed.push(name.to_owned()),
      ParityState::Pass => {}
    }
  }
  if verified && unchecked.is_empty() && failed.is_empty() {
    return Ok(());
  }

  Err(IngestError::Unverified { unchecked, failed })
}

/// What one file's job found or did.
#[derive(Debug, Clone)]
pub struct FileOutcome {
  /// The file name.
  pub name: String,
  /// How the L2 artifact was obtained.
  pub l2: Outcome,
  /// How the digest artifact was obtained.
  pub digest: Outcome,
  /// Time per stage (zero for stages that were hits).
  pub times: StageTimes,
}

/// What `parse` did.
#[derive(Debug, Clone)]
pub struct ParseSummary {
  /// The corpus index artifact.
  pub key: Key,
  /// How the index was obtained.
  pub outcome: Outcome,
  /// The index.
  pub index: CorpusIndex,
  /// Per file, in index order.
  pub files: Vec<FileOutcome>,
  /// Staging entries of interrupted runs removed at the start.
  pub swept: usize,
  /// Wall time.
  pub elapsed: Duration,
}

impl ParseSummary {
  /// Files whose L2 artifact was produced by this run.
  #[must_use]
  pub fn created(&self) -> usize {
    self
      .files
      .iter()
      .filter(|f| matches!(f.l2, Outcome::Created | Outcome::Raced))
      .count()
  }

  /// Files whose digest was computed by this run.
  #[must_use]
  pub fn digested(&self) -> usize {
    self
      .files
      .iter()
      .filter(|f| matches!(f.digest, Outcome::Created | Outcome::Raced))
      .count()
  }

  /// Whether the run did no work at all: every artifact, the index included, was already in the store.
  #[must_use]
  pub fn nothing_done(&self) -> bool {
    self.created() == 0 && self.digested() == 0 && self.outcome == Outcome::Hit
  }

  /// Time per stage, summed over files.
  #[must_use]
  pub fn times(&self) -> StageTimes {
    let mut total = StageTimes::default();
    for file in &self.files {
      total += file.times;
    }

    total
  }
}

struct Done {
  file: SourceFile,
  source: Key,
  l2: Artifact,
  digest: Artifact,
  outcome: FileOutcome,
}

/// Parses every results file in `corpus` into the store (each once, ever), digests each, and pins the corpus index.
///
/// Files run largest first on `options.jobs` threads; a file already in the store costs one fingerprint check. A
/// cancelled run returns [`IngestError::Cancelled`] after its in-flight files stop; what finished stays published.
/// The index stays unverified (see [`CorpusIndex::require_verified`]) until [`verify`] passes for every file.
///
/// # Errors
///
/// - [`IngestError::NoFiles`] or [`IngestError::Io`] if the corpus cannot be listed.
/// - [`IngestError::Pool`] if the worker threads cannot start.
/// - [`IngestError::Cancelled`] if the run was cancelled.
/// - [`IngestError::Files`] if any file failed; the others are published, but no index is pinned.
/// - [`IngestError::Store`] if the store fails.
pub fn parse(store: &Store, corpus: &Path, options: &Options) -> Result<ParseSummary, IngestError> {
  let started = Instant::now();
  let swept = store.sweep_staging()?;
  let mut files = discover(corpus)?;
  // Largest first, so the longest file does not start last.
  files.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.name.cmp(&b.name)));
  let total: u64 = files.iter().map(|f| f.bytes).sum();
  info!(
    files = files.len(),
    bytes = total,
    jobs = options.jobs,
    "ingesting the corpus"
  );

  let overall = info_span!("ingest", files = files.len(), indicatif.pb_show = Empty);
  overall.pb_set_length(total);
  let entered = overall.enter();

  let results = run_jobs(&files, options, |file| {
    ingest_file(store, file, &options.cancel, &overall)
  })?;
  drop(entered);

  let attempted = results.len();
  let mut done = Vec::new();
  let mut failures = Vec::new();
  let mut cancelled = options.cancel.is_cancelled();
  for (index, result) in results {
    match result {
      Ok(file) => done.push(file),
      Err(error) if error.is_cancelled() => cancelled = true,
      Err(error) => failures.push((files[index].name.clone(), error.to_string())),
    }
  }
  if cancelled {
    warn!(
      finished = done.len(),
      files = files.len(),
      "cancelled; finished files are kept, a rerun parses only the rest"
    );
    return Err(IngestError::Cancelled);
  }
  if !failures.is_empty() {
    return Err(IngestError::Files {
      total: attempted.max(files.len()),
      failures,
    });
  }

  done.sort_by(|a, b| a.file.name.cmp(&b.file.name));
  let parity = carried_parity(store, &done)?;
  let (artifact, outcome, index) = publish_index(store, &done, &parity)?;

  let summary = ParseSummary {
    key: artifact.key(),
    outcome,
    index,
    files: done.into_iter().map(|d| d.outcome).collect(),
    swept,
    elapsed: started.elapsed(),
  };
  let created = summary.created();
  let times = summary.times();
  if summary.nothing_done() {
    info!(
      files = summary.files.len(),
      "every file was already parsed and digested; nothing to do"
    );
  } else {
    info!(
      created,
      digested = summary.digested(),
      hits = summary.files.len() - created,
      seconds = summary.elapsed.as_secs_f64(),
      hash_s = times.hash.as_secs_f64(),
      inflate_s = times.inflate.as_secs_f64(),
      parse_s = times.parse.as_secs_f64(),
      write_s = times.write.as_secs_f64(),
      digest_s = times.digest.as_secs_f64(),
      "corpus parsed"
    );
  }
  if !summary.index.verified {
    info!(
      unchecked = summary
        .index
        .files
        .iter()
        .filter(|f| f.parity == ParityStatus::Unchecked)
        .count(),
      "the corpus index is unverified until `ingest verify` passes for every file"
    );
  }

  Ok(summary)
}

/// Each file's parity from the pinned index, kept while the digest it checked is unchanged; otherwise unchecked.
fn carried_parity(store: &Store, done: &[Done]) -> Result<BTreeMap<String, ParityStatus>, IngestError> {
  // A lost index only costs the carried parity: the files are re-checked by the next `verify`.
  let previous = match pinned_index(store) {
    Ok(pinned) => pinned.map(|(_, index)| index),
    Err(IngestError::LostIndex(key)) => {
      warn!(%key, "the pinned corpus index is gone or failed verification; parity starts unchecked");
      None
    }
    Err(error) => return Err(error),
  };

  Ok(
    done
      .iter()
      .map(|d| {
        let carried = previous
          .as_ref()
          .and_then(|p| {
            p.files
              .iter()
              .find(|f| f.name == d.file.name && f.digest == d.digest.key())
          })
          .map(|f| f.parity.clone())
          .filter(|status| status.key().is_none_or(|key| store.contains(&key)))
          .unwrap_or(ParityStatus::Unchecked);
        (d.file.name.clone(), carried)
      })
      .collect(),
  )
}

/// A job's result with the position of its file.
type Indexed<T> = (usize, Result<T, IngestError>);

// Plain threads, not a rayon pool: a job's source fingerprint (buffered reads hashed with `update_rayon`) then spreads
// over rayon's global pool instead of joining on the busy ingest workers.
/// Runs `job` on every file, in order of the slice, on `options.jobs` threads; stops taking new files once cancelled.
/// Results come back in slice order (files never started are absent).
fn run_jobs<T: Send>(
  files: &[SourceFile],
  options: &Options,
  job: impl Fn(&SourceFile) -> Result<T, IngestError> + Sync,
) -> Result<Vec<Indexed<T>>, IngestError> {
  let jobs = options.jobs.max(1);

  // A shared cursor, so files start strictly in the order given (largest first).
  let next = AtomicUsize::new(0);
  let results = Mutex::new(Vec::with_capacity(files.len()));
  let worker = || {
    while !options.cancel.is_cancelled() {
      let index = next.fetch_add(1, Ordering::Relaxed);
      let Some(file) = files.get(index) else { break };
      let result = job(file);
      if let Ok(mut results) = results.lock() {
        results.push((index, result));
      }
    }
  };
  thread::scope(|scope| {
    for i in 0..jobs {
      thread::Builder::new()
        .name(format!("zte-ingest-{i}"))
        .spawn_scoped(scope, worker)
        .map_err(|error| IngestError::Pool {
          jobs,
          reason: error.to_string(),
        })?;
    }

    Ok::<_, IngestError>(())
  })?;

  let mut results = results.into_inner().unwrap_or_default();
  results.sort_by_key(|(index, _)| *index);

  Ok(results)
}

fn ingest_file(store: &Store, file: &SourceFile, cancel: &Cancel, overall: &Span) -> Result<Done, IngestError> {
  let mut times = StageTimes::default();
  let started = Instant::now();
  let source = store.fingerprint(&file.path)?;
  times.hash = started.elapsed();
  cancel.check()?;

  let recipe = l2_recipe(source)?;
  let (l2, l2_outcome) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    let span = info_span!(parent: overall, "parse", file = %file.name, indicatif.pb_show = Empty);
    span.pb_set_length(file.bytes);
    let _entered = span.enter();
    let mut last = 0;
    let mut progress = |input: u64| {
      span.pb_set_position(input);
      overall.pb_inc(input.saturating_sub(last));
      last = input;
    };
    let (entries, report, stages) = write_l2(&file.path, dir, cancel, &mut progress).map_err(box_error)?;
    overall.pb_inc(file.bytes.saturating_sub(last));
    times.inflate = stages.inflate;
    times.parse = stages.parse;
    times.write = stages.write;
    info!(
      sentences = report.sentences,
      words = report.words,
      mb_in = file.bytes / 1_000_000,
      inflate_s = stages.inflate.as_secs_f64(),
      parse_s = stages.parse.as_secs_f64(),
      write_s = stages.write.as_secs_f64(),
      "parsed"
    );
    Ok(entries)
  })?;
  if l2_outcome == Outcome::Hit {
    overall.pb_inc(file.bytes);
  }

  let (digest, digest_outcome) = store.get_or_create(&digest_recipe(l2.key())?, Determinism::Exact, |dir| {
    let started = Instant::now();
    let computed = digest::digest(&L2File::open(&l2.dir)?, cancel)?;
    let text = digest::to_json(&computed)?;
    let path = dir.join(DIGEST_FILE);
    fs::write(&path, text).map_err(|source| IngestError::io(&path, source))?;
    times.digest = started.elapsed();
    Ok(())
  })?;

  Ok(Done {
    outcome: FileOutcome {
      name: file.name.clone(),
      l2: l2_outcome,
      digest: digest_outcome,
      times,
    },
    file: file.clone(),
    source,
    l2,
    digest,
  })
}

// The store reports a producer's cancellation only when it is its own error type.
fn box_error(error: IngestError) -> BoxError {
  if error.is_cancelled() {
    Box::new(StoreError::Cancelled)
  } else {
    Box::new(error)
  }
}

fn publish_index(
  store: &Store,
  done: &[Done],
  parity: &BTreeMap<String, ParityStatus>,
) -> Result<(Artifact, Outcome, CorpusIndex), IngestError> {
  let mut files = Vec::with_capacity(done.len());
  let mut eeg_offset = 0;
  for d in done {
    let report = L2File::report(&d.l2.dir)?;
    let manifest = &d.l2.manifest;
    let mut bytes: BTreeMap<String, u64> = GROUPS
      .iter()
      .map(|group| {
        let size = manifest
          .files
          .iter()
          .filter(|f| f.path.starts_with(group))
          .map(|f| f.bytes)
          .sum();
        ((*group).to_owned(), size)
      })
      .collect();
    bytes.insert(
      layout::REPORT.to_owned(),
      manifest
        .files
        .iter()
        .filter(|f| f.path == layout::REPORT)
        .map(|f| f.bytes)
        .sum(),
    );
    files.push(CorpusFile {
      name: d.file.name.clone(),
      subject: d.file.subject.clone(),
      task: d.file.task,
      source_blake3: d.source,
      source_bytes: d.file.bytes,
      l2: d.l2.key(),
      groups: GROUPS
        .iter()
        .map(|g| ((*g).to_owned(), manifest.group_hash(g)))
        .collect(),
      bytes,
      eeg_offset,
      sentences: report.sentences,
      sentences_with_raw: report.sentences_with_raw,
      words: report.words,
      values: report.values,
      samples: report.samples,
      segments: report.segments,
      digest: d.digest.key(),
      parity: parity.get(&d.file.name).cloned().unwrap_or(ParityStatus::Unchecked),
    });
    eeg_offset += report.samples.eeg_rows;
  }
  let mut index = CorpusIndex {
    layout: LAYOUT_VERSION,
    verified: false,
    files,
  };
  index.verified = index.all_pass();

  // 2: the index records whether it is verified.
  let mut recipe = Recipe::new(CORPUS_KIND, producer!("zte-ingest/corpus", 2)).params(&serde_json::json!({
    "layout": LAYOUT_VERSION,
    "files": index.files.iter().map(|f| serde_json::json!({
      "name": f.name,
      "subject": f.subject,
      "task": f.task,
      "parity": f.parity.key().is_some(),
    })).collect::<Vec<_>>(),
  }))?;
  for file in &index.files {
    recipe = recipe.input(file.l2).input(file.digest);
    if let Some(key) = file.parity.key() {
      recipe = recipe.input(key);
    }
  }
  let (artifact, outcome) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
    let mut text = serde_json::to_vec_pretty(&index)?;
    text.push(b'\n');
    fs::write(dir.join(CORPUS_FILE), text)?;
    Ok(())
  })?;
  store.pin(CORPUS_PIN, &artifact.key())?;

  Ok((artifact, outcome, index))
}

/// The pinned corpus index and its key, if one is pinned, verified or not (for status and resume).
///
/// A pin whose artifact is gone or failed verification (and was quarantined) is `LostIndex`, not `None`:
/// "never parsed" and "parsed but lost" call for different answers.
///
/// # Errors
///
/// [`IngestError::LostIndex`] if the pinned artifact is gone or quarantined, [`IngestError::Store`] if
/// the store fails, and [`IngestError::Io`] or [`IngestError::Json`] if the index cannot be read.
pub fn pinned_index(store: &Store) -> Result<Option<(Key, CorpusIndex)>, IngestError> {
  let Some((_, key)) = store.pins()?.into_iter().find(|(name, _)| name == CORPUS_PIN) else {
    return Ok(None);
  };
  let Some(artifact) = store.get(&key)? else {
    return Err(IngestError::LostIndex(key));
  };

  Ok(Some((key, read_json(&artifact.path(CORPUS_FILE)?)?)))
}

/// The pinned corpus index, only if every file passed its parity check: what later phases read.
///
/// # Errors
///
/// [`IngestError::NoCorpus`] if no index is pinned and [`IngestError::Unverified`] if it is not verified;
/// else as [`pinned_index`].
pub fn verified_index(store: &Store) -> Result<(Key, CorpusIndex), IngestError> {
  let Some((key, index)) = pinned_index(store)? else {
    return Err(IngestError::NoCorpus(CORPUS_PIN));
  };
  index.require_verified()?;

  Ok((key, index))
}

/// One file's result in `verify`.
#[derive(Debug, Clone)]
pub struct FileParity {
  /// The file name.
  pub name: String,
  /// The reference digest compared, or `None` if the directory has none for this file.
  pub reference: Option<PathBuf>,
  /// The comparison, if one ran.
  pub parity: Option<Parity>,
  /// How the parity artifact was obtained.
  pub outcome: Option<Outcome>,
}

/// What `verify` did.
#[derive(Debug, Clone)]
pub struct VerifySummary {
  /// The new corpus index artifact.
  pub key: Key,
  /// The index.
  pub index: CorpusIndex,
  /// Per file, in index order.
  pub files: Vec<FileParity>,
}

impl VerifySummary {
  /// Files compared in this run.
  #[must_use]
  pub fn checked(&self) -> usize {
    self.files.iter().filter(|f| f.parity.is_some()).count()
  }

  /// Files compared in this run that did not match their reference.
  #[must_use]
  pub fn failed(&self) -> usize {
    self
      .files
      .iter()
      .filter(|f| f.parity.as_ref().is_some_and(|p| !p.pass))
      .count()
  }

  /// Files the reference directory holds no digest for (their earlier status is carried over).
  #[must_use]
  pub fn missing(&self) -> Vec<&str> {
    self
      .files
      .iter()
      .filter(|f| f.reference.is_none())
      .map(|f| f.name.as_str())
      .collect()
  }
}

/// The sidecar `tools/parity` writes beside each reference digest: which source it was computed from.
#[derive(Debug, Clone, Deserialize)]
struct ReferenceSource {
  source_blake3: Key,
}

/// Compares each pinned file's L2 digest with its reference digest `<stem>.json` in `references`, records the parity,
/// and republishes the index, verified only if every file passed.
///
/// A missing directory, or one holding no reference for any indexed file, is an error (a mistyped path must not
/// read as success), and so is a reference whose `<stem>.source.json` names another source than the indexed one.
///
/// # Errors
///
/// - [`IngestError::NoCorpus`] if no index is pinned (else as [`pinned_index`]).
/// - [`IngestError::NoReferences`] if `references` is missing or holds no reference for any indexed file.
/// - [`IngestError::StaleReference`] if a reference was computed from another source file.
/// - [`IngestError::Io`] or [`IngestError::Json`] if a reference cannot be read.
/// - [`IngestError::MissingArtifact`] if a digest the index names is gone, and [`IngestError::Store`] if the
///   store fails.
/// - A cancellation error (see [`IngestError::is_cancelled`]) if `cancel` fires.
pub fn verify(store: &Store, references: &Path, cancel: &Cancel) -> Result<VerifySummary, IngestError> {
  let Some((_, previous)) = pinned_index(store)? else {
    return Err(IngestError::NoCorpus(CORPUS_PIN));
  };
  check_references(&previous, references)?;

  let mut results = Vec::with_capacity(previous.files.len());
  let mut parity = BTreeMap::new();
  for file in &previous.files {
    cancel.check()?;
    let stem = stem(file);
    let reference = references.join(format!("{stem}.json"));
    if !reference.is_file() {
      warn!(file = %file.name, reference = %reference.display(), "no reference digest; parity unchanged");
      parity.insert(file.name.clone(), file.parity.clone());
      results.push(FileParity {
        name: file.name.clone(),
        reference: None,
        parity: None,
        outcome: None,
      });
      continue;
    }

    let bytes = fs::read(&reference).map_err(|source| IngestError::io(&reference, source))?;
    let theirs: Digest = serde_json::from_slice(&bytes).map_err(|source| IngestError::Json {
      path: reference.clone(),
      source,
    })?;
    let recipe = parity_recipe(file.digest, Key::from(blake3::hash(&bytes)))?;
    let (artifact, outcome) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
      let digest = store
        .get(&file.digest)?
        .ok_or(IngestError::MissingArtifact(file.digest))?;
      let ours: Digest = read_json(&digest.path(DIGEST_FILE)?)?;
      let mut text = serde_json::to_vec_pretty(&digest::compare(&ours, &theirs))?;
      text.push(b'\n');
      fs::write(dir.join(PARITY_FILE), text)?;
      Ok(())
    })?;
    let result: Parity = read_json(&artifact.path(PARITY_FILE)?)?;
    if result.pass {
      info!(file = %file.name, patterns = result.matched, "parity: every pattern matches");
    } else {
      warn!(file = %file.name, mismatched = result.mismatched, "parity: patterns differ");
    }
    parity.insert(file.name.clone(), ParityStatus::of(artifact.key(), &result));
    results.push(FileParity {
      name: file.name.clone(),
      reference: Some(reference),
      parity: Some(result),
      outcome: Some(outcome),
    });
  }

  let (artifact, _, index) = publish_index(store, &reopen(store, &previous)?, &parity)?;

  Ok(VerifySummary {
    key: artifact.key(),
    index,
    files: results,
  })
}

// `<stem>` of `<stem>.mat`: the name of its reference digest `<stem>.json`.
fn stem(file: &CorpusFile) -> &str {
  file.name.strip_suffix(".mat").unwrap_or(&file.name)
}

/// Refuses, before any work, a reference directory that does not exist, holds no reference for any indexed file, or
/// holds one computed from another source.
fn check_references(index: &CorpusIndex, references: &Path) -> Result<(), IngestError> {
  if !references.is_dir() {
    return Err(IngestError::NoReferences {
      dir: references.to_path_buf(),
      reason: "it is not a directory".to_owned(),
    });
  }
  for file in &index.files {
    check_reference_source(file, &references.join(format!("{}.source.json", stem(file))))?;
  }
  if index
    .files
    .iter()
    .any(|file| references.join(format!("{}.json", stem(file))).is_file())
  {
    return Ok(());
  }

  Err(IngestError::NoReferences {
    dir: references.to_path_buf(),
    reason: format!(
      "it holds no reference digest <stem>.json for any of the {} indexed files",
      index.files.len()
    ),
  })
}

/// The artifacts an index names, as the jobs that produced them, so the index can be republished.
fn reopen(store: &Store, previous: &CorpusIndex) -> Result<Vec<Done>, IngestError> {
  let mut done = Vec::with_capacity(previous.files.len());
  for file in &previous.files {
    let l2 = store.get(&file.l2)?.ok_or(IngestError::MissingArtifact(file.l2))?;
    let digest = store
      .get(&file.digest)?
      .ok_or(IngestError::MissingArtifact(file.digest))?;
    done.push(Done {
      file: SourceFile {
        name: file.name.clone(),
        subject: file.subject.clone(),
        task: file.task,
        path: PathBuf::new(),
        bytes: file.source_bytes,
      },
      source: file.source_blake3,
      l2,
      digest,
      outcome: FileOutcome {
        name: file.name.clone(),
        l2: Outcome::Hit,
        digest: Outcome::Hit,
        times: StageTimes::default(),
      },
    });
  }

  Ok(done)
}

// A reference digest computed from another source than the indexed one would fail parity for no fault of L2, or
// (were the digests ever to collide) vouch for a file it never read; older references without a sidecar are accepted.
fn check_reference_source(file: &CorpusFile, sidecar: &Path) -> Result<(), IngestError> {
  if !sidecar.is_file() {
    return Ok(());
  }

  let source: ReferenceSource = read_json(sidecar)?;
  if source.source_blake3 == file.source_blake3 {
    return Ok(());
  }

  Err(IngestError::StaleReference {
    file: file.name.clone(),
    sidecar: sidecar.to_path_buf(),
    theirs: source.source_blake3,
    ours: file.source_blake3,
  })
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, IngestError> {
  let text = fs::read(path).map_err(|source| IngestError::io(path, source))?;
  serde_json::from_slice(&text).map_err(|source| IngestError::Json {
    path: path.to_path_buf(),
    source,
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn the_corpus_gate_passes_only_a_verified_index_whose_every_file_passed() {
    let files = [
      ("a", ParityState::Pass),
      ("b", ParityState::Unchecked),
      ("c", ParityState::Fail),
    ];
    assert!(require_verified(true, files[..1].iter().copied()).is_ok());
    assert!(require_verified(false, files[..1].iter().copied()).is_err());
    match require_verified(true, files) {
      Err(IngestError::Unverified { unchecked, failed }) => {
        assert_eq!(unchecked, ["b"]);
        assert_eq!(failed, ["c"]);
      }
      other => panic!("expected Unverified, got {other:?}"),
    }
    assert_eq!("fail".parse::<ParityState>().ok(), Some(ParityState::Fail));
    assert!("passed".parse::<ParityState>().is_err());
  }

  #[test]
  fn the_default_job_count_is_at_least_one_and_at_most_the_cores() {
    let cores = thread::available_parallelism().map_or(DEFAULT_JOBS, std::num::NonZero::get);

    assert!((1..=cores).contains(&default_jobs()));
  }

  #[test]
  fn only_results_files_name_a_subject_and_task() {
    assert_eq!(parse_name("resultsZAB_SR.mat"), Some(("ZAB".to_owned(), Task::Sr)));
    assert_eq!(parse_name("resultsZJS_TSR.mat"), Some(("ZJS".to_owned(), Task::Tsr)));
    assert_eq!(parse_name("resultsZAB_XX.mat"), None);
    assert_eq!(parse_name("results_NR.mat"), None);
    assert_eq!(parse_name("resultsZAB_NR.mat.tmp"), None);
    assert_eq!(parse_name(".DS_Store"), None);
  }
}
