//! A walkthrough of the engine with the smallest useful adapter: a dataset of `<subject>.csv` files.
//!
//! Each line of a file is one sentence read aloud and the EEG samples recorded over it (`The cat sat.;1 2 3 4`). The
//! adapter has no native parse, so each file is read once, hashed in the same pass, and lowered straight into a THE-IR
//! recording. A second build finds every artifact in the store and does nothing.
//!
//! Run it with `cargo run -p the-ingest --example csv_dataset`; it works in a temporary folder and leaves nothing behind.

use std::error::Error;
use std::fs;
use std::io::Read as _;
use std::path::Path;

use the_ingest::{Adapter, IngestError, Job, Lowering, Options, Source, Unit, build};
use the_ir::{
  Access, Channel, ChannelKind, ChannelStatus, DatasetCard, Event, EventKind, Level, Modality, Montage, Paradigm,
  Provenance, RecordingId, RecordingWriter, SignalForm, StreamKind,
};
use the_store::{FileEntry, Producer, Store, producer};

/// The toy dataset: one `<subject>.csv` per subject, one EEG channel at 100 Hz.
struct Csv;

impl Adapter for Csv {
  fn id(&self) -> &'static str {
    "csv-demo"
  }

  fn card(&self) -> DatasetCard {
    DatasetCard {
      id: "csv-demo".to_owned(),
      name: "CSV demo".to_owned(),
      version: "1".to_owned(),
      modality: Modality::Eeg,
      paradigm: Paradigm::NaturalReading,
      languages: vec!["en".to_owned()],
      citation: "none".to_owned(),
      doi: None,
      license: "CC0".to_owned(),
      access: Access::Open,
      url: "https://example.org".to_owned(),
      preprocessing: vec![],
      adapter: "csv-demo".to_owned(),
      adapter_version: 1,
    }
  }

  fn expected(&self) -> &'static str {
    "<subject>.csv"
  }

  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
    let mut units = Vec::new();
    for entry in fs::read_dir(root).map_err(|source| IngestError::io(root, source))? {
      let entry = entry.map_err(|source| IngestError::io(root, source))?;
      let name = entry.file_name().to_string_lossy().into_owned();
      let Some(subject) = name.strip_suffix(".csv") else {
        continue;
      };
      let bytes = entry.metadata().map_err(|source| IngestError::io(root, source))?.len();
      units.push(Unit {
        subject: subject.to_owned(),
        session: None,
        task: Some("read".to_owned()),
        files: vec![name.clone()],
        bytes,
        name,
      });
    }

    Ok(units)
  }

  // Bump the version whenever the lowering would write something else from the same file.
  fn lowering(&self) -> Producer {
    producer!("example/csv-demo-lower", 1)
  }

  fn lower(
    &self,
    input: &Lowering<'_>,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    // Reading the source is what fingerprints it: the engine never reads it a second time to hash it.
    let mut text = String::new();
    sources[0]
      .read_to_string(&mut text)
      .map_err(|source| IngestError::io(sources[0].path(), source))?;
    job.progress(sources[0].len());

    let id = RecordingId {
      dataset: self.id().to_owned(),
      subject: input.unit.subject.clone(),
      session: None,
      task: "read".to_owned(),
      run: None,
      aggregate: false,
    };
    let provenance = Provenance {
      adapter: self.id().to_owned(),
      adapter_version: 1,
      source: input.unit.name.clone(),
      omissions: vec![],
      notes: vec![],
    };
    let mut writer = RecordingWriter::create(dir, id, SignalForm::Segmented, provenance, vec![])?;
    let montage = Montage {
      name: "one channel".to_owned(),
      frame: None,
      provenance: None,
      positions_source: "none".to_owned(),
      reference: None,
      channels: vec![Channel {
        name: "Cz".to_owned(),
        kind: ChannelKind::Eeg,
        unit: the_ir::Unit::Microvolt,
        position: None,
        orientation: None,
        status: ChannelStatus::Good,
      }],
    };
    let eeg = writer.add_stream("eeg", StreamKind::Neural, 100.0, "declared", montage)?;
    for (number, line) in text.lines().enumerate() {
      job.check()?;
      let malformed = |reason: &str| IngestError::Unrecognised {
        path: sources[0].path().to_path_buf(),
        reason: format!("line {}: {reason}", number + 1),
      };
      let (sentence, samples) = line.split_once(';').ok_or_else(|| malformed("no `;`"))?;
      let samples = samples
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<Vec<f32>, _>>()
        .map_err(|_| malformed("a sample is not a number"))?;
      let span = writer.append_span(eeg, &samples, None)?;
      let text = writer.text(Level::Sentence, sentence)?;
      let event = writer.add_event(Event {
        text: Some(text),
        ..Event::new(EventKind::Sentence)
      })?;
      writer.add_extent(event, eeg, span, 0, samples.len() as u64)?;
    }
    writer.finish()?;

    Ok(Vec::new())
  }
}

fn main() -> Result<(), Box<dyn Error>> {
  let work = tempfile::tempdir()?;
  let root = work.path().join("csv-demo");
  fs::create_dir_all(&root)?;
  fs::write(root.join("S1.csv"), "The cat sat.;1 2 3 4\nA dog ran.;5 6 7\n")?;
  fs::write(root.join("S2.csv"), "The cat sat.;9 8 7 6\n")?;
  let store = Store::open(work.path().join("store"))?;

  let first = build(&store, &Csv, &root, &Options::default())?;
  println!(
    "first build: {} recordings lowered, {} sentences shared across subjects, verified: {}",
    first.lowered(),
    first.index.shared_texts,
    first.index.verified
  );
  println!("  why: {}", first.index.verification);
  for unit in &first.source.units {
    println!(
      "  {} -> {} bytes, BLAKE3 {}",
      unit.name, unit.sources[0].bytes, unit.sources[0].blake3
    );
  }

  let again = build(&store, &Csv, &root, &Options::default())?;
  println!(
    "second build: nothing done = {}, same dataset index = {}",
    again.nothing_done(),
    again.key == first.key
  );

  Ok(())
}
