//! The made-up dataset's adapter: its card, its native parse, its lowering to THE-IR and its parity check.
//!
//! This is the only dataset-specific code in the example; a real dataset keeps the same pieces in its own module of
//! `the-data`.

use std::fs;
use std::io::{BufRead as _, BufReader};
use std::path::Path;

use serde_json::{Value, json};
use the::ingest::{Adapter, Compared, IngestError, Job, Lowering, Native, Parity, Source, Unit};
use the::ir::{
  Access, Channel, ChannelKind, ChannelStatus, DatasetCard, DatasetId, Event, EventKind, Level, Modality, Montage,
  Paradigm, Provenance, RecordingId, RecordingWriter, SignalForm, StreamKind,
};
use the::store::{Artifact, Cancel, FileEntry, Npy, NpyWriter, Producer, producer};

/// The dataset's id; it names the pins `source.pipeline-demo` and `dataset.pipeline-demo`.
pub(super) const DATASET: &str = "pipeline-demo";

// Bump it whenever the parse or the lowering would write something else from the same source: the card, each
// recording's provenance and both producers read it, so their keys move together.
/// The adapter's version.
const ADAPTER_VERSION: u32 = 1;

/// The EEG channels, in the order a source line interleaves them (time-major: every channel's sample at time 0,
/// then at time 1, ...).
pub(super) const CHANNELS: [&str; 2] = ["Fz", "Cz"];

/// The EEG sampling rate, in hertz, as the made-up dataset's documentation states it.
const RATE_HZ: f64 = 250.0;

/// The native artifact's sample table: one row per time step, one column per channel.
const SAMPLES_FILE: &str = "samples.npy";

/// The native artifact's sentence list: each sentence's text and how many sample rows it covers, in order.
const SENTENCES_FILE: &str = "sentences.json";

/// The made-up dataset: one `<subject>.tsv` per subject, each line a sentence, a tab, then its samples.
pub(super) struct Demo;

impl Adapter for Demo {
  fn id(&self) -> &'static DatasetId {
    const { &DatasetId::from_static(DATASET) }
  }

  fn card(&self) -> DatasetCard {
    DatasetCard {
      id: const { the::ir::DatasetId::from_static(DATASET) },
      name: "Pipeline demo".to_owned(),
      version: "1".to_owned(),
      modality: Modality::Eeg,
      paradigm: Paradigm::NaturalReading,
      languages: vec!["en".to_owned()],
      citation: "none: synthetic".to_owned(),
      doi: None,
      license: "CC0-1.0".to_owned(),
      access: Access::Open,
      url: "https://example.org".to_owned(),
      preprocessing: vec![],
      adapter: "the::examples::pipeline".to_owned(),
      adapter_version: ADAPTER_VERSION,
    }
  }

  fn expected(&self) -> &'static str {
    "<subject>.tsv"
  }

  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
    let mut units = Vec::new();

    for entry in fs::read_dir(root).map_err(|source| IngestError::io(root, source))? {
      let entry = entry.map_err(|source| IngestError::io(root, source))?;
      let name = entry.file_name().to_string_lossy().into_owned();

      let Some(subject) = name.strip_suffix(".tsv") else {
        continue;
      };

      let bytes = entry.metadata().map_err(|source| IngestError::io(root, source))?.len();

      units.push(Unit {
        subject: subject.to_owned(),
        session: None,
        task: Some("reading".to_owned()),
        files: vec![name.clone()],
        bytes,
        name,
      });
    }

    Ok(units)
  }

  // With a native parse, the lowering reads the parse's artifact, not the source: the source is read once, by the
  // parse, and a lowering change re-lowers from the cached artifact without touching the source again.
  fn native(&self) -> Option<&dyn Native> {
    Some(&TsvParse)
  }

  fn lowering(&self) -> Producer {
    producer!("example/pipeline-lower", ADAPTER_VERSION)
  }

  fn lower(
    &self,
    input: &Lowering<'_>,
    _sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    let native = input.native.ok_or_else(|| IngestError::Layout {
      dir: dir.to_path_buf(),
      reason: "the lowering needs the native artifact".to_owned(),
    })?;

    let sentences = read_sentences(native)?;
    let table = Npy::open(native.path(SAMPLES_FILE)?)?;
    let samples = table.as_slice::<f32>()?;

    let id = RecordingId {
      dataset: const { the::ir::DatasetId::from_static(DATASET) },
      subject: the::ir::SubjectId::new(input.unit.subject.clone()),
      session: None,
      task: the::ir::TaskId::new("reading"),
      run: None,
      aggregate: false,
    };

    let provenance = Provenance {
      adapter: self.card().adapter,
      adapter_version: ADAPTER_VERSION,
      source: input.unit.name.clone(),
      omissions: vec![],
      notes: vec![],
    };

    let mut writer = RecordingWriter::create(dir, id, SignalForm::Segmented, provenance, vec![])?;
    let eeg = writer.add_stream("eeg", StreamKind::Neural, RATE_HZ, "declared by the example", montage())?;

    // One span per sentence (the source releases only the samples recorded while a sentence was read, so a span has
    // no known start time), and a sentence event covering all of it.
    let mut first_row = 0_usize;

    for (text, rows) in sentences {
      job.check()?;

      let values = samples
        .get(first_row * CHANNELS.len()..(first_row + rows) * CHANNELS.len())
        .ok_or_else(|| IngestError::Layout {
          dir: native.dir.clone(),
          reason: format!("{SENTENCES_FILE} covers more rows than {SAMPLES_FILE} holds"),
        })?;

      first_row += rows;

      let span = writer.append_span(eeg, values, None)?;
      let content = writer.text(Level::Sentence, &text)?;

      let sentence = writer.add_event(Event {
        text: Some(content),
        ..Event::new(EventKind::Sentence)
      })?;

      writer.add_extent(sentence, eeg, span, 0, rows as u64)?;
    }

    Ok(writer.finish()?.1)
  }
}

/// The native parse: a `.tsv` source into an NPY sample table and a JSON sentence list, losslessly.
struct TsvParse;

impl Native for TsvParse {
  fn kind(&self) -> &'static str {
    "pipeline-demo.npy"
  }

  fn producer(&self) -> Producer {
    producer!("example/pipeline-parse", ADAPTER_VERSION)
  }

  fn parse(
    &self,
    unit: &Unit,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    let [source] = sources else {
      return Err(IngestError::Unrecognised {
        path: dir.join(&unit.name),
        reason: format!("expected one source file, got {}", sources.len()),
      });
    };

    let path = source.path().to_path_buf();

    // One streaming pass, which is also the pass that fingerprints the source; the sample table is hashed while it
    // is written, so the store does not read it back to hash it.
    let mut table = NpyWriter::<f32>::create(dir, SAMPLES_FILE, &[CHANNELS.len() as u64])?;
    let mut sentences = Vec::new();
    let (mut line, mut values) = (String::new(), Vec::<f32>::new());
    let mut reader = BufReader::new(source);
    let mut consumed = 0_u64;

    loop {
      job.check()?;
      line.clear();

      let read = reader
        .read_line(&mut line)
        .map_err(|error| IngestError::io(&path, error))?;

      if read == 0 {
        break;
      }

      // Progress is the running total of source bytes read so far, not this line's length: the engine draws the
      // unit's bar at that position and moves the overall bar by the difference.
      consumed += read as u64;
      job.progress(consumed);

      let malformed = |reason: &str| IngestError::Unrecognised {
        path: path.clone(),
        reason: format!("sentence {}: {reason}", sentences.len() + 1),
      };

      let (text, samples) = line.trim_end().split_once('\t').ok_or_else(|| malformed("no tab"))?;
      values.clear();

      for value in samples.split_whitespace() {
        values.push(value.parse().map_err(|_| malformed("a sample is not a number"))?);
      }

      if values.is_empty() || !values.len().is_multiple_of(CHANNELS.len()) {
        return Err(malformed("the samples do not fill whole time steps"));
      }

      table.write(&values)?;
      sentences.push(json!({ "text": text, "rows": values.len() / CHANNELS.len() }));
    }

    let entry = table.finish()?;
    let list = dir.join(SENTENCES_FILE);

    let bytes = serde_json::to_vec(&sentences).map_err(|source| IngestError::Json {
      path: list.clone(),
      source,
    })?;

    fs::write(&list, bytes).map_err(|source| IngestError::io(&list, source))?;

    Ok(vec![entry])
  }

  // Recorded in the source index, so a reader learns the counts without opening the artifact.
  fn summary(&self, artifact: &Artifact) -> Result<Value, IngestError> {
    let sentences = read_sentences(artifact)?;
    let rows: usize = sentences.iter().map(|(_, rows)| rows).sum();

    Ok(json!({ "sentences": sentences.len(), "rows": rows }))
  }

  fn parity(&self) -> Option<&dyn Parity> {
    Some(&ValueParity)
  }
}

/// The parity check: the native parse's values against an independent reader's, sentence texts and samples apart.
///
/// A real dataset digests its values (a BLAKE3 per value pattern, `the::adapter::parity`); the toy is small enough
/// for the digest to be the values themselves.
struct ValueParity;

impl Parity for ValueParity {
  fn producer(&self) -> Producer {
    producer!("example/pipeline-digest", ADAPTER_VERSION)
  }

  fn digest(&self, native: &Artifact, cancel: &Cancel) -> Result<Vec<u8>, IngestError> {
    cancel.check()?;

    let texts: Vec<String> = read_sentences(native)?.into_iter().map(|(text, _)| text).collect();
    let table = Npy::open(native.path(SAMPLES_FILE)?)?;
    let digest = json!({ "texts": texts, "samples": table.as_slice::<f32>()? });

    serde_json::to_vec(&digest).map_err(|source| IngestError::Json {
      path: native.dir.clone(),
      source,
    })
  }

  fn compare(&self, ours: &[u8], theirs: &[u8]) -> Result<Compared, IngestError> {
    let parse = |bytes: &[u8]| {
      serde_json::from_slice::<Value>(bytes).map_err(|source| IngestError::Json {
        path: "digest".into(),
        source,
      })
    };

    let (ours, theirs) = (parse(ours)?, parse(theirs)?);
    let patterns = ["texts", "samples"].map(|pattern| (pattern, ours.get(pattern) == theirs.get(pattern)));
    let matched = patterns.iter().filter(|(_, same)| *same).count() as u64;
    let mismatched = patterns.len() as u64 - matched;

    // `verify` reads `pass`, `matched` and `mismatched` back from the report it keeps as the parity artifact.
    let agreement: serde_json::Map<String, Value> = patterns
      .iter()
      .map(|(name, same)| ((*name).to_owned(), json!(same)))
      .collect();

    let report = json!({
      "pass": mismatched == 0,
      "matched": matched,
      "mismatched": mismatched,
      "patterns": agreement,
    });

    Ok(Compared {
      pass: mismatched == 0,
      matched,
      mismatched,
      report: serde_json::to_vec_pretty(&report).map_err(|source| IngestError::Json {
        path: "report".into(),
        source,
      })?,
    })
  }
}

/// The cap every recording uses: [`CHANNELS`], no positions.
fn montage() -> Montage {
  Montage {
    name: "two-electrode demo cap".to_owned(),
    frame: None,
    provenance: None,
    positions_source: "none: synthetic".to_owned(),
    reference: Some("average".to_owned()),
    channels: CHANNELS
      .map(|name| Channel {
        name: name.to_owned(),
        kind: ChannelKind::Eeg,
        unit: the::ir::Unit::Microvolt,
        position: None,
        orientation: None,
        status: ChannelStatus::Good,
      })
      .into(),
  }
}

/// The native artifact's sentences: each text and the sample rows it covers.
///
/// # Errors
///
/// [`IngestError::Io`] or [`IngestError::Json`] if the list cannot be read, [`IngestError::Layout`] if an entry is
/// not a text and a row count.
fn read_sentences(native: &Artifact) -> Result<Vec<(String, usize)>, IngestError> {
  let path = native.path(SENTENCES_FILE)?;
  let bytes = fs::read(&path).map_err(|source| IngestError::io(&path, source))?;

  let list: Vec<Value> = serde_json::from_slice(&bytes).map_err(|source| IngestError::Json {
    path: path.clone(),
    source,
  })?;

  list
    .iter()
    .map(|entry| {
      let text = entry["text"].as_str();
      let rows = entry["rows"].as_u64().and_then(|rows| usize::try_from(rows).ok());

      text
        .zip(rows)
        .map(|(text, rows)| (text.to_owned(), rows))
        .ok_or_else(|| IngestError::Layout {
          dir: native.dir.clone(),
          reason: format!("{SENTENCES_FILE} holds an entry that is not a text and a row count: {entry}"),
        })
    })
    .collect()
}
