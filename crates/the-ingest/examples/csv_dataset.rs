//! Adding a dataset, worked end to end: the smallest complete adapter, run through the engine twice.
//!
//! The dataset is a folder of `<subject>.csv` files. Each line is one sentence read aloud and the EEG samples recorded
//! over it (`The cat sat.;1 2 3 4`), one channel at 100 Hz. Writing an adapter for it takes four steps, marked below:
//!
//! 1. the dataset's identity: its id, its card and one adapter version;
//! 2. discovery: which files make up which unit (here one file, one subject, one recording);
//! 3. the lowering's producer, which keys every recording it writes;
//! 4. the lowering itself: one pass over the source into a THE-IR recording with `RecordingWriter`.
//!
//! The source is easy to read, so this adapter has no native parse: the engine opens each file, hashes it in the
//! same pass the lowering reads it in, and never reads it again. A binary format adds `Adapter::native` (a lossless
//! parse cached per unit) and its `Parity` check; the facade's `pipeline` example shows both. A real adapter lives in
//! its own submodule of `the-data`, is listed in `the_data::ADAPTERS`, and gets a synthetic fixture test.
//!
//! Run it with `cargo run -p the-ingest --example csv_dataset`. It needs no data: it writes two tiny files into a
//! temporary folder, builds them, builds again, and leaves nothing behind. It prints what the first build lowered,
//! each source's size and BLAKE3, and that the second build did nothing and found the same dataset index.

use std::error::Error;
use std::fs;
use std::io::{BufRead as _, BufReader};
use std::path::Path;

use the_ingest::{Adapter, IngestError, Job, Lowering, Options, Source, Unit, build};
use the_ir::{
  Access, Channel, ChannelKind, ChannelStatus, DatasetCard, Event, EventKind, Level, Modality, Montage, Paradigm,
  Provenance, RecordingId, RecordingWriter, SignalForm, StreamKind,
};
use the_store::{FileEntry, Producer, Store, producer};

// Step 1: the dataset's identity.

/// The dataset's id, as `datasets/registry.toml` would list it; it names the pins `source.<id>` and `dataset.<id>`.
const DATASET: &str = "csv-demo";

// Bump it whenever the lowering would write something else from the same file: the card, every recording's
// provenance and the lowering's producer all read this one constant, so they cannot disagree and a stale key
// cannot survive a change.
/// The adapter's version.
const ADAPTER_VERSION: u32 = 1;

/// The EEG sampling rate, in hertz: the made-up source states it in its documentation, not in its files.
const RATE_HZ: f64 = 100.0;

/// The toy dataset: one `<subject>.csv` per subject, one EEG channel at [`RATE_HZ`].
struct Csv;

impl Adapter for Csv {
  fn id(&self) -> &'static str {
    DATASET
  }

  /// Provenance, licence and what the source already did to the data (nothing, here).
  fn card(&self) -> DatasetCard {
    DatasetCard {
      id: DATASET.to_owned(),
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
      adapter: DATASET.to_owned(),
      adapter_version: ADAPTER_VERSION,
    }
  }

  // Step 2: discovery.

  fn expected(&self) -> &'static str {
    "<subject>.csv"
  }

  /// One unit per `<subject>.csv`; the engine sorts the units and starts the largest first.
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

  // Step 3: the lowering's producer. Its name and version, with the source's bytes, are the recording's recipe.

  fn lowering(&self) -> Producer {
    producer!("example/csv-demo-lower", ADAPTER_VERSION)
  }

  // Step 4: the lowering, one streaming pass over the unit's only file.

  fn lower(
    &self,
    input: &Lowering<'_>,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    let [source] = sources else {
      return Err(IngestError::Unrecognised {
        path: dir.to_path_buf(),
        reason: format!("expected one source file, got {}", sources.len()),
      });
    };

    let path = source.path().to_path_buf();

    let id = RecordingId {
      dataset: DATASET.to_owned(),
      subject: input.unit.subject.clone(),
      session: None,
      task: "read".to_owned(),
      run: None,
      aggregate: false,
    };

    let provenance = Provenance {
      adapter: DATASET.to_owned(),
      adapter_version: ADAPTER_VERSION,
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

    let eeg = writer.add_stream("eeg", StreamKind::Neural, RATE_HZ, "declared", montage)?;

    // Reading the source is what fingerprints it, so it is read exactly once, front to back. One line buffer and one
    // sample buffer are reused for every line: memory is bounded by the longest line, not by the file, which is what
    // keeps a copy of this adapter usable on a source of hundreds of megabytes.
    let mut reader = BufReader::new(source);
    let (mut line, mut samples) = (String::new(), Vec::<f32>::new());
    let mut number = 0_usize;

    loop {
      job.check()?;
      line.clear();

      let read = reader
        .read_line(&mut line)
        .map_err(|error| IngestError::io(&path, error))?;

      if read == 0 {
        break;
      }

      number += 1;
      job.progress(read as u64);

      let malformed = |reason: &str| IngestError::Unrecognised {
        path: path.clone(),
        reason: format!("line {number}: {reason}"),
      };

      let (sentence, values) = line.trim_end().split_once(';').ok_or_else(|| malformed("no `;`"))?;
      samples.clear();

      for value in values.split_whitespace() {
        samples.push(value.parse().map_err(|_| malformed("a sample is not a number"))?);
      }

      // A sentence event over the span of samples recorded while it was read.
      let span = writer.append_span(eeg, &samples, None)?;
      let text = writer.text(Level::Sentence, sentence)?;

      let event = writer.add_event(Event {
        text: Some(text),
        ..Event::new(EventKind::Sentence)
      })?;

      writer.add_extent(event, eeg, span, 0, samples.len() as u64)?;
    }

    writer.finish()?;

    // Every file in `dir` is hashed by the store; none was hashed while written.
    Ok(Vec::new())
  }
}

fn main() -> Result<(), Box<dyn Error>> {
  let tmp = the_store::workspace_res()?
    .ok_or("run inside the thought-embeddings workspace, whose res/tmp holds the scratch")?
    .join("tmp");

  std::fs::create_dir_all(&tmp)?;

  let work = tempfile::tempdir_in(&tmp)?;
  let root = work.path().join(DATASET);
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

  // Nothing changed, so every stage is a store hit: nothing is parsed or lowered again.
  let again = build(&store, &Csv, &root, &Options::default())?;

  println!(
    "second build: nothing done = {}, same dataset index = {}",
    again.nothing_done(),
    again.key == first.key
  );

  Ok(())
}
