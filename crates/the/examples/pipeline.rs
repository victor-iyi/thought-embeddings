//! The whole data pipeline, end to end, through the `the` facade: how the workspace members work together.
//!
//! A made-up dataset (two subjects reading sentences, two EEG channels) goes through every stage a real one does,
//! and each stage prints what it made and how long it took:
//!
//! 1. `store`: open a content-addressed store (`the::store`); every later stage is an artifact in it.
//! 2. `source`: write the dataset's files, as `the ingest fetch` would leave them in its source folder.
//! 3. `adapter`: ask the adapter (`the::ingest::Adapter`, the only dataset-specific code) which units it sees.
//! 4. `build`: the engine (`the::ingest::build`) reads each source once, parses it natively into an NPY artifact,
//!    lowers that to a THE-IR recording (`the::ir`), indexes source and dataset, and pins both.
//! 5. `verify`: an independent reader's digests of the source are compared with the native parse's
//!    (`the::ingest::verify`), and the dataset index is republished as verified.
//! 6. `rebuild`: the same build again finds every artifact in the store and does nothing.
//! 7. `open`: the pinned dataset index is opened by name (`the::ingest::pinned_dataset`), as any reader starts.
//! 8. `read`: each recording's streams, spans, samples and sentence events are read back, copying nothing.
//!
//! Run it with `cargo run -p the --example pipeline`. It needs no data: everything is written into a temporary
//! folder under `res/tmp` that is removed on exit. The smaller `csv_dataset` example of `the-ingest` is the template
//! for an adapter without a native parse; ZuCo's adapters (`the::data::zuco1`, `the::data::zuco2`) are the real thing.

use std::error::Error;
use std::fmt::{Display, Write as _};
use std::fs;
use std::io::{BufRead as _, BufReader};
use std::path::Path;
use std::time::Instant;

use serde_json::{Value, json};
use the::ingest::{
  Adapter, BuildSummary, Compared, IngestError, Job, Lowering, Native, Options, Parity, ParityStatus, Source, Unit,
  build, dataset_pin, pinned_dataset, verify,
};
use the::ir::layout::{event, event_text, extent, span};
use the::ir::{
  Access, Channel, ChannelKind, ChannelStatus, ContentId, Dataset, DatasetCard, Event, EventKind, Level, Modality,
  Montage, Paradigm, Provenance, RecordingId, RecordingWriter, SignalForm, StreamKind,
};
use the::store::{Artifact, Cancel, FileEntry, Npy, NpyWriter, Producer, Store, producer};

/// The dataset's id; it names the pins `source.pipeline-demo` and `dataset.pipeline-demo`.
const DATASET: &str = "pipeline-demo";

// Bump it whenever the parse or the lowering would write something else from the same source: the card, each
// recording's provenance and both producers read it, so their keys move together.
/// The adapter's version.
const ADAPTER_VERSION: u32 = 1;

/// The EEG channels, in the order a source line interleaves them (time-major: every channel's sample at time 0,
/// then at time 1, ...).
const CHANNELS: [&str; 2] = ["Fz", "Cz"];

/// The EEG sampling rate, in hertz, as the made-up dataset's documentation states it.
const RATE_HZ: f64 = 250.0;

/// The native artifact's sample table: one row per time step, one column per channel.
const SAMPLES_FILE: &str = "samples.npy";

/// The native artifact's sentence list: each sentence's text and how many sample rows it covers, in order.
const SENTENCES_FILE: &str = "sentences.json";

/// What each subject read, and the samples recorded: `(subject, [(sentence, rows)])`. Both read the first sentence,
/// so the dataset index finds one text shared across subjects.
const SUBJECTS: [(&str, &[(&str, u16)]); 2] = [
  ("S01", &[("The cat sat on the mat.", 5), ("A dog ran home.", 3)]),
  ("S02", &[("The cat sat on the mat.", 4)]),
];

/// The made-up dataset: one `<subject>.tsv` per subject, each line a sentence, a tab, then its samples.
struct Demo;

impl Adapter for Demo {
  fn id(&self) -> &'static str {
    DATASET
  }

  fn card(&self) -> DatasetCard {
    DatasetCard {
      id: DATASET.to_owned(),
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
      dataset: DATASET.to_owned(),
      subject: input.unit.subject.clone(),
      session: None,
      task: "reading".to_owned(),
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

    while {
      job.check()?;
      line.clear();

      reader
        .read_line(&mut line)
        .map_err(|error| IngestError::io(&path, error))?
        > 0
    } {
      job.progress(line.len() as u64);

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

/// The made-up samples of `subject`'s `sentence`-th sentence at time step `row` on `channel`, in microvolts.
fn sample(subject: usize, sentence: usize, row: u16, channel: usize) -> f32 {
  let offset = u16::try_from(100 * subject + 10 * sentence + channel).unwrap_or(u16::MAX);

  f32::from(offset) + f32::from(row) / 4.0
}

/// Writes each subject's `.tsv` into `root`, and the independent reader's digest of it into `references`.
///
/// The reader shares no code with the native parse: it knows the values from how they were made, and writes them as
/// `<stem>.json`, the name `verify` looks for.
fn write_source(root: &Path, references: &Path) -> Result<u64, Box<dyn Error>> {
  let mut bytes = 0;

  for (subject, (name, sentences)) in SUBJECTS.iter().enumerate() {
    let (mut text, mut texts, mut samples) = (String::new(), Vec::new(), Vec::new());

    for (sentence, (words, rows)) in sentences.iter().enumerate() {
      let values: Vec<f32> = (0..*rows)
        .flat_map(|row| (0..CHANNELS.len()).map(move |channel| sample(subject, sentence, row, channel)))
        .collect();

      let line: Vec<String> = values.iter().map(f32::to_string).collect();
      writeln!(text, "{words}\t{}", line.join(" "))?;
      texts.push(*words);
      samples.extend(values);
    }

    fs::write(root.join(format!("{name}.tsv")), &text)?;

    fs::write(
      references.join(format!("{name}.json")),
      serde_json::to_vec(&json!({ "texts": texts, "samples": samples }))?,
    )?;

    bytes += text.len() as u64;
  }

  Ok(bytes)
}

/// Runs one stage, printing its number, name, wall time and one-line result.
///
/// # Errors
///
/// Whatever `work` returns.
fn stage<T, S: Display>(
  number: u8,
  name: &str,
  work: impl FnOnce() -> Result<(T, S), Box<dyn Error>>,
) -> Result<T, Box<dyn Error>> {
  let started = Instant::now();
  let (value, said) = work()?;

  println!(
    "[{number}] {name:<8} {:>8.2} ms  {said}",
    started.elapsed().as_secs_f64() * 1e3
  );

  Ok(value)
}

/// Reads every recording of `dataset` back: its EEG stream, each span's samples and each sentence event's extent.
///
/// Returns one line per stream, span and sentence, and the stage's one-line result.
///
/// # Errors
///
/// Any error opening a recording or reading its tables, or a recording without an `eeg` stream.
fn read_back(store: &Store, dataset: &Dataset) -> Result<(Vec<String>, String), Box<dyn Error>> {
  let mut lines = Vec::new();
  let (mut spans_read, mut samples_read) = (0, 0);

  for entry in &dataset.index().recordings {
    // Opening maps every table and checks its invariants once; the reads below copy nothing.
    let recording = dataset.recording(store, entry)?;
    let eeg = recording.stream_index("eeg").ok_or("an eeg stream")?;
    let stream = &recording.streams()[eeg].meta;

    lines.push(format!(
      "{}: stream {} at {} Hz, {} channels, {} rows in {} span(s)",
      entry.id.subject,
      stream.name,
      stream.rate_hz,
      stream.montage.channels.len(),
      stream.rows,
      stream.spans
    ));

    for (index, row) in recording.spans(eeg)?.iter().enumerate() {
      let samples = recording.span_samples(eeg, index)?;
      let first: Vec<String> = samples.iter().take(CHANNELS.len()).map(f32::to_string).collect();

      lines.push(format!(
        "  span {index}: rows {}..{}, first time step [{}]",
        row[span::START],
        row[span::START] + row[span::ROWS],
        first.join(", ")
      ));

      spans_read += 1;
      samples_read += samples.len();
    }

    // An event names its text by content id; the dataset's text table resolves it.
    let (events, texts) = (recording.events()?, recording.event_texts()?);

    for row in recording.extents()? {
      let event = usize::try_from(row[extent::EVENT])?;

      if events[event][event::KIND] != EventKind::Sentence.code() {
        continue;
      }

      let id = ContentId(texts[event][event_text::TEXT]);
      let (_, sentence) = dataset.texts().get(id).ok_or("the sentence's text")?;
      let samples = recording.extent_samples(row)?;

      lines.push(format!(
        "  sentence {sentence:?} ({:016x}): {} time steps x {} channels",
        id.0,
        samples.len() / CHANNELS.len(),
        CHANNELS.len()
      ));
    }
  }

  let said = format!(
    "{} recordings, {spans_read} spans, {samples_read} samples",
    dataset.index().recordings.len()
  );

  Ok((lines, said))
}

/// The build's one-line result: what ran, how long each stage took, what the index found.
fn describe_build(summary: &BuildSummary) -> String {
  let times = summary.times();

  format!(
    "{} parsed, {} lowered (over all units: parse {:.2} ms, lower {:.2} ms); {} texts, {} shared; verified: {}",
    summary.parsed(),
    summary.lowered(),
    times.native.as_secs_f64() * 1e3,
    times.lower.as_secs_f64() * 1e3,
    summary.index.texts.values().sum::<u64>(),
    summary.index.shared_texts,
    summary.index.verified,
  )
}

/// A fresh folder under the workspace's `res/tmp`, removed when dropped.
fn scratch() -> Result<tempfile::TempDir, Box<dyn Error>> {
  let tmp = the::store::workspace_res()?
    .ok_or("run inside the thought-embeddings workspace, whose res/tmp holds the scratch")?
    .join("tmp");

  fs::create_dir_all(&tmp)?;

  Ok(tempfile::tempdir_in(&tmp)?)
}

fn main() -> Result<(), Box<dyn Error>> {
  let work = scratch()?;
  let (root, references) = (work.path().join(DATASET), work.path().join("references"));
  let options = Options::default();

  let store = stage(1, "store", || {
    let store = Store::open(work.path().join("store"))?;
    let status = store.status()?;
    let said = format!("{} artifacts, {} pins in a new store", status.artifacts, status.pins);

    Ok((store, said))
  })?;

  stage(2, "source", || {
    fs::create_dir_all(&root)?;
    fs::create_dir_all(&references)?;

    let bytes = write_source(&root, &references)?;

    Ok((
      (),
      format!(
        "{} subjects, {bytes} bytes of .tsv, one reference digest each",
        SUBJECTS.len()
      ),
    ))
  })?;

  stage(3, "adapter", || {
    let mut units = Demo.discover(&root)?;
    units.sort_by(|a, b| a.name.cmp(&b.name));

    let listed: Vec<String> = units
      .iter()
      .map(|unit| format!("{} ({} B)", unit.name, unit.bytes))
      .collect();

    Ok(((), format!("{} discovers {}", Demo.id(), listed.join(", "))))
  })?;

  let first = stage(4, "build", || {
    let summary = build(&store, &Demo, &root, &options)?;
    let said = describe_build(&summary);

    Ok((summary, said))
  })?;

  for unit in &first.source.units {
    println!(
      "      {}: source {} B, BLAKE3 {:.16}..., native {:.16}..., summary {}",
      unit.name,
      unit.sources[0].bytes,
      unit.sources[0].blake3.to_hex(),
      unit.native.map(|key| key.to_hex()).unwrap_or_default(),
      unit.summary
    );
  }

  let pins: Vec<String> = store
    .pins()?
    .into_iter()
    .map(|(name, key)| format!("{name} -> {:.16}...", key.to_hex()))
    .collect();

  println!("      pins: {}", pins.join(", "));

  stage(5, "verify", || {
    let summary = verify(&store, &Demo, &references, &options)?;

    let units: Vec<String> = summary
      .units
      .iter()
      .map(|unit| match &unit.status {
        ParityStatus::Pass { patterns, .. } => format!("{} pass ({patterns} patterns)", unit.name),
        ParityStatus::Fail { mismatched, .. } => format!("{} FAIL ({mismatched} differ)", unit.name),
        ParityStatus::Unchecked => format!("{} unchecked", unit.name),
      })
      .collect();

    let said = format!(
      "{}; {} of {} failed",
      units.join(", "),
      summary.failed(),
      summary.checked()
    );

    Ok(((), said))
  })?;

  stage(6, "rebuild", || {
    let again = build(&store, &Demo, &root, &options)?;

    let said = format!(
      "nothing done: {}, {} parsed, {} lowered",
      again.nothing_done(),
      again.parsed(),
      again.lowered()
    );

    Ok(((), said))
  })?;

  let dataset = stage(7, "open", || {
    let (key, dataset) = pinned_dataset(&store, DATASET)?.ok_or("the build pinned the dataset index")?;
    let index = dataset.index();
    let capabilities: Vec<&str> = index.capabilities.iter().map(|capability| capability.name()).collect();

    let said = format!(
      "{} -> {:.16}...: subjects {:?}, verified: {} ({}), capabilities {}",
      dataset_pin(DATASET),
      key.to_hex(),
      index.subjects,
      index.verified,
      index.verification,
      capabilities.join(", ")
    );

    Ok((dataset, said))
  })?;

  let lines = stage(8, "read", || read_back(&store, &dataset))?;

  for line in lines {
    println!("      {line}");
  }

  Ok(())
}
