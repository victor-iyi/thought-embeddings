//! The suite's dataset as the engine sees it: an adapter with a native parse and a parity check.
//!
//! A unit is one `<subject>.trials` file ([`format`](super::format)). The three stages do as little as a real
//! adapter's can, so that a benchmark of a build measures the engine around them:
//!
//! - The **native parse** reads the file once, front to back. It writes every sample into one array, hashed as it is
//!   written, and a small table of the trials beside it.
//! - The **lowering** takes that array into the recording as it is, with the hash it already has, and adds one
//!   sentence event per trial.
//! - The **digest** hashes every text and every sample of the native artifact ([`Digester`]).
//!
//! The suite makes the reference digests itself, from the trials as it made them, before they were ever written to a
//! file. So a unit that passes its parity check went through the file and the parse without losing anything.

use std::fs::File;
use std::io::{BufReader, BufWriter, Write as _};
use std::path::Path;

use serde::{Deserialize, Serialize};
use the::adapter::parity::{self, Digest, PatternDigest};
use the::adapter::samples::{Precision, to_f32_le};
use the::adapter::{Adapter, Compared, IngestError, Job, Lowering, Native, Parity, Source, Unit};
use the::ir::{
  DatasetCard, DatasetId, Event, EventKind, Level, Provenance, RecordingId, RecordingWriter, SignalForm, StreamKind,
};
use the::store::{Artifact, Cancel, FileEntry, NpyWriter, Producer};

use super::format::Reader;
use crate::suites::synthetic;

/// The dataset's id.
pub(super) const DATASET: &str = "bench-trials";

/// How the name of every source file ends, after the subject.
pub(super) const EXTENSION: &str = ".trials";

/// The one task every subject did.
const TASK: &str = "reading";

/// The native artifact's samples: every trial's rows, one trial after the other.
const SAMPLES: &str = "samples.npy";

/// The native artifact's table of trials.
const TABLE: &str = "trials.json";

/// The one stream of every recording.
const STREAM: &str = "eeg";

/// Samples per second of that stream.
const RATE_HZ: f64 = 500.0;

/// The digest pattern of the texts.
const TEXTS: &str = "trials.text";

/// The digest pattern of the samples.
const VALUES: &str = "trials.samples";

// A trial's two counts and its text are read through the buffer. Its samples are larger than the buffer, so they
// go straight from the file into the caller's own buffer, without a copy in between.
/// The read buffer on a source file.
const FILE_BUFFER: usize = 64 << 10;

/// The dataset of trials files, as the engine runs it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Trials;

/// One trial in a native artifact's table.
#[derive(Debug, Serialize, Deserialize)]
struct Row {
  /// The sentence.
  text: String,
  /// Rows of samples recorded while it was read.
  rows: u64,
}

/// A native artifact's table: how wide its samples are, and what each run of rows is.
#[derive(Debug, Serialize, Deserialize)]
struct Table {
  /// Samples in one row.
  channels: usize,
  /// The trials, in the order of their rows.
  trials: Vec<Row>,
}

impl Table {
  /// Reads the table of the native artifact `native`.
  fn read(native: &Artifact) -> Result<Self, IngestError> {
    let path = native.path(TABLE)?;
    let file = File::open(&path).map_err(|source| IngestError::io(&path, source))?;

    serde_json::from_reader(BufReader::new(file)).map_err(|source| IngestError::Json { path, source })
  }

  /// Writes the table into the artifact folder `dir`.
  fn write(&self, dir: &Path) -> Result<(), IngestError> {
    let path = dir.join(TABLE);
    let mut file = BufWriter::new(File::create(&path).map_err(|source| IngestError::io(&path, source))?);

    serde_json::to_writer(&mut file, self).map_err(|source| IngestError::Json {
      path: path.clone(),
      source,
    })?;

    file.flush().map_err(|source| IngestError::io(&path, source))
  }
}

/// An error for a unit the adapter was handed in a form it does not read.
fn unrecognised(path: &Path, reason: impl Into<String>) -> IngestError {
  IngestError::Unrecognised {
    path: path.to_path_buf(),
    reason: reason.into(),
  }
}

impl Adapter for Trials {
  fn id(&self) -> &'static DatasetId {
    const { &DatasetId::from_static(DATASET) }
  }

  fn card(&self) -> DatasetCard {
    synthetic::card(const { the::ir::DatasetId::from_static(DATASET) }, "Benchmark trials")
  }

  fn expected(&self) -> &'static str {
    "<subject>.trials"
  }

  /// One unit per `<subject>.trials` file of `root`; anything else in the folder is left alone.
  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
    let mut units = Vec::new();

    for entry in std::fs::read_dir(root).map_err(|source| IngestError::io(root, source))? {
      let entry = entry.map_err(|source| IngestError::io(root, source))?;
      let name = entry.file_name().to_string_lossy().into_owned();

      let Some(subject) = name.strip_suffix(EXTENSION) else {
        continue;
      };

      let meta = entry
        .metadata()
        .map_err(|source| IngestError::io(entry.path(), source))?;

      if meta.is_file() {
        units.push(Unit {
          subject: subject.to_owned(),
          session: None,
          task: Some(TASK.to_owned()),
          files: vec![name.clone()],
          bytes: meta.len(),
          name,
        });
      }
    }

    Ok(units)
  }

  fn native(&self) -> Option<&dyn Native> {
    Some(self)
  }

  fn lowering(&self) -> Producer {
    the::store::producer!("the-bench/trials-lower", 1)
  }

  /// Lowers a unit from its native artifact: the samples as they are, and one sentence event per trial.
  fn lower(
    &self,
    input: &Lowering<'_>,
    _sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    let Some(native) = input.native else {
      return Err(unrecognised(dir, "a trials file is lowered from its native artifact"));
    };

    let table = Table::read(native)?;
    let unit = input.unit;

    let id = RecordingId {
      dataset: const { the::ir::DatasetId::from_static(DATASET) },
      subject: the::ir::SubjectId::new(unit.subject.clone()),
      session: None,
      task: the::ir::TaskId::new(TASK),
      run: None,
      aggregate: false,
    };

    let provenance = Provenance {
      adapter: synthetic::ADAPTER.to_owned(),
      adapter_version: synthetic::ADAPTER_VERSION,
      source: unit.name.clone(),
      omissions: vec![],
      notes: vec![],
    };

    let mut writer = RecordingWriter::create(dir, id, SignalForm::Segmented, provenance, vec![])?;
    let montage = synthetic::cap(table.channels);
    let eeg = writer.add_stream(STREAM, StreamKind::Neural, RATE_HZ, "set by the benchmark", montage)?;

    // The array's own entry carries the hash made while it was written, so the recording does not hash it again.
    let hashed = native.manifest.files.iter().find(|file| file.path == SAMPLES);
    let part = writer.adopt_part(eeg, &native.path(SAMPLES)?, hashed)?;
    let mut start = 0;

    for row in &table.trials {
      job.check()?;

      let span = writer.add_span(eeg, part, start, row.rows, None)?;
      let text = writer.text(Level::Sentence, &row.text)?;

      let event = writer.add_event(Event {
        text: Some(text),
        ..Event::new(EventKind::Sentence)
      })?;

      writer.add_extent(event, eeg, span, 0, row.rows)?;
      start += row.rows;
    }

    Ok(writer.finish()?.1)
  }
}

impl Native for Trials {
  fn kind(&self) -> &'static str {
    "bench-trials.native"
  }

  fn producer(&self) -> Producer {
    the::store::producer!("the-bench/trials-native", 1)
  }

  /// Parses a unit's one file into the samples array and the table of trials, in one pass over the file.
  fn parse(
    &self,
    unit: &Unit,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    let [source] = sources else {
      return Err(unrecognised(
        dir,
        format!("{} has {} files; a unit is one trials file", unit.name, sources.len()),
      ));
    };

    let (path, len) = (source.path().to_path_buf(), source.len());
    let failed = |error| IngestError::io(&path, error);
    let mut reader = Reader::open(BufReader::with_capacity(FILE_BUFFER, source), len).map_err(failed)?;

    let mut samples = NpyWriter::<f32>::create(dir, SAMPLES, &[reader.channels() as u64])?;

    let mut table = Table {
      channels: reader.channels(),
      trials: Vec::with_capacity(reader.left()),
    };

    // One text, one buffer of bytes and one of samples serve every trial of the file.
    let (mut text, mut bytes, mut values) = (String::new(), Vec::new(), Vec::new());

    while let Some(rows) = reader.next_trial(&mut text, &mut bytes).map_err(failed)? {
      job.check()?;

      to_f32_le(&bytes, Precision::Single, &mut values);
      samples.write(&values)?;

      table.trials.push(Row {
        text: text.clone(),
        rows,
      });

      job.progress(reader.consumed());
    }

    table.write(dir)?;

    Ok(vec![samples.finish()?])
  }

  fn parity(&self) -> Option<&dyn Parity> {
    Some(self)
  }
}

impl Parity for Trials {
  fn producer(&self) -> Producer {
    the::store::producer!("the-bench/trials-digest", 1)
  }

  /// The digest of a native artifact, as JSON: its texts from the table, its samples from the mapped array.
  fn digest(&self, native: &Artifact, cancel: &Cancel) -> Result<Vec<u8>, IngestError> {
    let table = Table::read(native)?;
    let samples = native.npy(SAMPLES)?;
    let mut digester = Digester::new();

    cancel.check()?;

    for row in &table.trials {
      digester.text(&row.text);
    }

    digester.samples(samples.data());

    parity::to_json(&digester.finish()).map_err(|source| IngestError::Json {
      path: native.dir.clone(),
      source,
    })
  }

  fn compare(&self, ours: &[u8], theirs: &[u8]) -> Result<Compared, IngestError> {
    parity::compare_json(ours, theirs)
  }
}

// A text goes in with its length before it, so two texts never read as one longer text. The samples go in as the
// bytes a little-endian file holds, and a hash does not depend on how its input is cut into pieces: the digest of
// one mapped array equals the digest of the same samples fed a trial at a time.
/// Makes the digest of a file's trials: one hash over every text, and one over every sample, both in file order.
#[derive(Debug, Default)]
pub(super) struct Digester {
  /// The hash over the texts.
  texts: blake3::Hasher,
  /// Texts fed.
  trials: u64,
  /// The hash over the samples.
  samples: blake3::Hasher,
  /// Samples fed.
  values: u64,
}

impl Digester {
  /// A digester that has been fed nothing.
  pub(super) fn new() -> Self {
    Self::default()
  }

  /// Feeds the next trial's sentence.
  pub(super) fn text(&mut self, text: &str) {
    self.texts.update(&(text.len() as u64).to_le_bytes());
    self.texts.update(text.as_bytes());
    self.trials += 1;
  }

  /// Feeds the next samples, as their little-endian bytes. Large runs are hashed on all cores.
  pub(super) fn samples(&mut self, bytes: &[u8]) {
    self.samples.update_rayon(bytes);
    self.values += (bytes.len() / size_of::<f32>()) as u64;
  }

  /// The digest of everything fed.
  pub(super) fn finish(self) -> Digest {
    let pattern = |hasher: blake3::Hasher, count| PatternDigest {
      blake3: the::store::Key::from(hasher.finalize()),
      count,
    };

    Digest::from([
      (TEXTS.to_owned(), pattern(self.texts, self.trials)),
      (VALUES.to_owned(), pattern(self.samples, self.values)),
    ])
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::testing::TestResult;

  /// The digest of `texts` and of `samples` fed in the pieces given.
  fn digest(texts: &[&str], samples: &[&[u8]]) -> Digest {
    let mut digester = Digester::new();

    for text in texts {
      digester.text(text);
    }

    for piece in samples {
      digester.samples(piece);
    }

    digester.finish()
  }

  #[test]
  fn only_trials_files_are_units_each_named_for_its_subject() -> TestResult {
    let dir = crate::testing::scratch()?;

    std::fs::write(dir.path().join("S01.trials"), [0_u8; 20])?;
    std::fs::write(dir.path().join("S02.trials"), [0_u8; 7])?;
    std::fs::write(dir.path().join("notes.txt"), "not a unit")?;
    std::fs::create_dir(dir.path().join("folder.trials"))?;

    let mut units = Trials.discover(dir.path())?;
    units.sort_by(|a, b| a.name.cmp(&b.name));

    let found: Vec<(&str, &str, u64)> = units
      .iter()
      .map(|unit| (unit.name.as_str(), unit.subject.as_str(), unit.bytes))
      .collect();

    assert_eq!(found, [("S01.trials", "S01", 20), ("S02.trials", "S02", 7)]);
    assert!(units.iter().all(|unit| unit.files == [unit.name.clone()]));

    Ok(())
  }

  #[test]
  fn a_digest_counts_what_it_was_fed_and_does_not_depend_on_how_the_samples_were_cut() {
    let samples: Vec<u8> = (0..64).collect();
    let whole = digest(&["one", "two"], &[&samples]);

    assert_eq!((whole[TEXTS].count, whole[VALUES].count), (2, 16));
    assert_eq!(whole, digest(&["one", "two"], &[&samples[..24], &samples[24..]]));
  }

  #[test]
  fn a_digest_changes_with_any_text_any_sample_and_any_boundary_between_texts() {
    let samples: Vec<u8> = (0..64).collect();
    let digest_a = digest(&["ab", "c"], &[&samples]);

    assert_ne!(digest_a[TEXTS], digest(&["a", "bc"], &[&samples])[TEXTS]);
    assert_ne!(digest_a[TEXTS], digest(&["ab", "d"], &[&samples])[TEXTS]);
    assert_eq!(digest_a[VALUES], digest(&["a", "bc"], &[&samples])[VALUES]);

    let mut other = samples.clone();
    other[63] ^= 1;

    assert_ne!(digest_a[VALUES], digest(&["ab", "c"], &[&other])[VALUES]);
  }

  #[test]
  fn the_adapter_has_a_native_parse_with_a_parity_check() {
    assert!(Trials.native().and_then(Native::parity).is_some());
    assert_eq!(&Trials.card().id, Trials.id());
  }
}
