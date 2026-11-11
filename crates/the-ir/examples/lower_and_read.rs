//! A walkthrough of the IR: lower two subjects reading the same sentence, publish each recording in a store, build
//! the dataset index, and read the cross-subject positive back out of it.
//!
//! `cargo run -p the-ir --example lower_and_read`
//!
//! Everything is written into a temporary directory under the workspace's `res/tmp` that is removed on exit.

use std::path::Path;

use the_ir::layout::{event, event_text, extent};
use the_ir::{
  Access, Capability, Channel, ChannelKind, ChannelStatus, ContentId, Dataset, DatasetBuilder, DatasetCard, Event,
  EventKind, FeatureSpec, Frame, Level, Modality, Montage, Paradigm, PositionsProvenance, Provenance, Recording,
  RecordingId, RecordingWriter, Requirement, SignalForm, StreamKind, Timing, Unit,
};
use the_store::{Determinism, FileEntry, Producer, Recipe, Store};

/// The sentence both subjects read.
const SENTENCE: &str = "The  cat sat on the mat.";

/// EEG sampling rate of the made-up cap, in hertz.
const RATE_HZ: f64 = 250.0;

/// Electrodes of the made-up cap, with template positions in head metres.
const ELECTRODES: [(&str, [f64; 3]); 3] = [
  ("Fz", [0.0, 0.07, 0.07]),
  ("Cz", [0.0, 0.0, 0.095]),
  ("Pz", [0.0, -0.07, 0.07]),
];

/// The dataset's card: what an adapter states once, in code.
fn card() -> DatasetCard {
  DatasetCard {
    id: "walkthrough".to_owned(),
    name: "IR walkthrough".to_owned(),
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
    adapter: "the_ir::examples::lower_and_read".to_owned(),
    adapter_version: 1,
  }
}

/// The cap every recording uses.
fn montage() -> Montage {
  Montage {
    name: "three-electrode demo cap".to_owned(),
    frame: Some(Frame::HeadMetres),
    provenance: Some(PositionsProvenance::Template),
    positions_source: "made up for the example".to_owned(),
    reference: Some("average".to_owned()),
    channels: ELECTRODES
      .map(|(name, position)| Channel {
        name: name.to_owned(),
        kind: ChannelKind::Eeg,
        unit: Unit::Microvolt,
        position: Some(position),
        orientation: None,
        status: ChannelStatus::Good,
      })
      .into(),
  }
}

/// Lowers one subject's reading of [`SENTENCE`] into `dir`: a sentence event over one second of EEG, a word event
/// per word with its gaze duration, and one fixation per word, a tenth of a second each.
fn lower(dir: &Path, subject: &str) -> Result<Vec<FileEntry>, Box<dyn std::error::Error + Send + Sync>> {
  let id = RecordingId {
    dataset: card().id,
    subject: subject.to_owned(),
    session: None,
    task: "reading".to_owned(),
    run: None,
    aggregate: false,
  };

  let provenance = Provenance {
    adapter: card().adapter,
    adapter_version: 1,
    source: format!("synthetic/{subject}"),
    omissions: vec![],
    notes: vec![],
  };

  let gaze_duration = FeatureSpec {
    name: "GD".to_owned(),
    event: EventKind::Word,
    unit: "ms".to_owned(),
    description: "gaze duration".to_owned(),
  };

  let mut writer = RecordingWriter::create(dir, id, SignalForm::Continuous, provenance, vec![gaze_duration])?;
  let eeg = writer.add_stream("eeg", StreamKind::Neural, RATE_HZ, "declared by the example", montage())?;

  // One second of a slow ramp per channel, time-major: row r holds every channel's sample at time r.
  let rows = 250_u16;

  let samples: Vec<f32> = (0..rows)
    .flat_map(|row| {
      (0..ELECTRODES.len()).map(move |channel| f32::from(row) + f32::from(u8::try_from(channel).unwrap_or(0)))
    })
    .collect();

  let span = writer.append_span(eeg, &samples, Some(0))?;

  let text = writer.text(Level::Sentence, SENTENCE)?;

  let sentence = writer.add_event(Event {
    text: Some(text),
    timing: Timing::Trigger,
    ..Event::new(EventKind::Sentence)
  })?;

  writer.add_extent(sentence, eeg, span, 0, u64::from(rows))?;

  for (index, word) in SENTENCE.split_whitespace().enumerate() {
    let word_id = writer.text(Level::Word, word)?;

    let word_event = writer.add_event(Event {
      parent: Some(sentence),
      text: Some(text),
      word_index: Some(u32::try_from(index)?),
      word: Some(word_id),
      ..Event::new(EventKind::Word)
    })?;

    writer.set_feature(word_event, 0, 180.0)?;

    let fixation = writer.add_event(Event {
      parent: Some(word_event),
      text: Some(text),
      word_index: Some(u32::try_from(index)?),
      word: Some(word_id),
      timing: Timing::EyeTracker,
      ..Event::new(EventKind::Fixation)
    })?;

    writer.add_extent(fixation, eeg, span, 25 * u64::try_from(index)?, 25)?;
  }

  Ok(writer.finish()?.1)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let tmp = the_store::workspace_res()?
    .ok_or("run inside the thought-embeddings workspace, whose res/tmp holds the scratch")?
    .join("tmp");

  std::fs::create_dir_all(&tmp)?;

  let root = tempfile::tempdir_in(&tmp)?;
  let store = Store::open(root.path().join("store"))?;

  // Each recording is a store artifact, keyed by its recipe; a second run would be a cache hit.
  let mut builder = DatasetBuilder::new(card());

  for subject in ["S01", "S02"] {
    let recipe = Recipe::new("walkthrough.recording", Producer::built_in("the-ir-example", "1"))
      .params(&serde_json::json!({ "subject": subject }))?;

    let (artifact, outcome) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| lower(dir, subject))?;
    println!("{subject}: {outcome:?} {}", recipe.key());
    builder.add(recipe.key(), &Recording::open(&artifact.dir)?)?;
  }

  let dataset_dir = root.path().join("dataset");
  std::fs::create_dir_all(&dataset_dir)?;

  let (index, _) = builder.finish(&dataset_dir, false, "synthetic data: nothing to verify")?;
  let names: Vec<_> = index.capabilities.iter().map(|capability| capability.name()).collect();
  println!("capabilities: {}", names.join(", "));

  println!(
    "texts: {:?}, shared with two or more subjects: {}",
    index.texts, index.shared_texts
  );

  // A recipe states what it needs; the dataset says what it lacks before anything runs.
  let needs = [
    Requirement::parse("stimuli.shared")?,
    Requirement::parse("neural.trial|neural.word_onset")?,
  ];

  for unmet in index.unmet(&needs) {
    println!("unmet requirement: {unmet}");
  }

  assert!(index.has(Capability::StimuliShared));

  // The cross-subject positive is a join on the sentence's content id.
  let dataset = Dataset::open(&dataset_dir)?;

  for entry in &dataset.index().recordings {
    let recording = dataset.recording(&store, entry)?;
    let (events, texts) = (recording.events()?, recording.event_texts()?);
    let mut sentence_extent = None;

    for row in recording.extents()? {
      let event = usize::try_from(row[extent::EVENT])?;

      if events[event][event::KIND] == EventKind::Sentence.code() {
        sentence_extent = Some((event, row));
      }
    }

    let (event, row) = sentence_extent.ok_or("a sentence extent")?;
    let samples = recording.extent_samples(row)?;
    let id = ContentId(texts[event][event_text::TEXT]);
    let (_, sentence) = dataset.texts().get(id).ok_or("the sentence text")?;

    println!(
      "{}: {sentence:?} ({:016x}), {} samples x {} channels",
      entry.id.subject,
      id.0,
      samples.len() / ELECTRODES.len(),
      ELECTRODES.len()
    );
  }

  Ok(())
}
