//! The life of a dataset in THE-IR: lower two subjects who read one sentence, index them, and read the pair back.
//!
//! `cargo run -p the-ir --example lower_and_read`
//!
//! Two subjects reading the same sentence are the cross-subject positive that subject-invariant training needs. The
//! example shows that the IR finds the pair with a join on a content id, not with a guess. Every step prints what
//! happened and asserts it. Everything is written into a temporary directory under the workspace's `res/tmp` that is
//! removed on exit.

use std::path::Path;

use the_ir::layout::{event, event_text, extent};
use the_ir::{
  Access, Capability, Channel, ChannelKind, ContentId, Dataset, DatasetBuilder, DatasetCard, Event, EventKind,
  FeatureSpec, Frame, Level, Modality, Montage, Paradigm, PositionsProvenance, Provenance, Recording, RecordingId,
  RecordingWriter, Requirement, SignalForm, StreamKind, Timing, Unit,
};
use the_store::{Determinism, FileEntry, Outcome, Producer, Recipe, Store};

/// The sentence both subjects read. Texts are stored normalised, so its double space does not make a second text.
const SENTENCE: &str = "The  cat sat on the mat.";

/// EEG sampling rate of the made-up cap, in hertz.
const RATE_HZ: f64 = 250.0;

/// Electrodes of the made-up cap, with template positions in head metres.
const ELECTRODES: [(&str, [f64; 3]); 3] = [
  ("Fz", [0.0, 0.07, 0.07]),
  ("Cz", [0.0, 0.0, 0.095]),
  ("Pz", [0.0, -0.07, 0.07]),
];

/// Runs each step in a fresh store under a temporary directory in `res/tmp`, removed at the end.
fn main() -> Result<(), Box<dyn std::error::Error>> {
  let tmp = the_store::workspace_res()?
    .ok_or("run inside the thought-embeddings workspace, whose res/tmp holds the scratch")?
    .join("tmp");

  std::fs::create_dir_all(&tmp)?;

  let root = tempfile::tempdir_in(&tmp)?;
  let store = Store::open(root.path().join("store"))?;

  // 1. The card says what the dataset is. An adapter states it once, in code; nothing in it is inferred.
  let card = card();

  println!(
    "1. dataset {:?}: {} recorded during {}",
    card.id,
    card.modality.name(),
    card.paradigm.name()
  );

  // 2. Each recording is lowered once, as a store artifact keyed by its recipe. Asking again is a hit.
  let mut builder = DatasetBuilder::new(card.clone());

  for subject in ["S01", "S02"] {
    let recipe = Recipe::new("walkthrough.recording", Producer::built_in("the-ir-example", "1"))
      .params(&serde_json::json!({ "subject": subject }))?;

    let (artifact, outcome) =
      store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| lower(dir, &card, subject))?;

    assert_eq!(outcome, Outcome::Created);

    let (_, again) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| lower(dir, &card, subject))?;
    assert_eq!(again, Outcome::Hit);

    // Opening maps every table and checks every invariant once. The builder then reads what the index needs.
    let recording = Recording::open(&artifact.dir)?;
    let counts = &recording.meta().counts;

    println!(
      "2. {subject}: {outcome:?} as {}, then {again:?}; events {:?}, {} extents",
      recipe.key(),
      counts.events,
      counts.extents
    );

    builder.add(recipe.key(), &recording)?;
  }

  // 3. The index is a fold over the recordings. What the data allows is computed from the tables, never declared.
  let dataset_dir = root.path().join("dataset");
  std::fs::create_dir_all(&dataset_dir)?;

  let (index, _) = builder.finish(&dataset_dir, false, "synthetic data: nothing to verify")?;
  let names: Vec<_> = index.capabilities.iter().map(|capability| capability.name()).collect();

  assert!(index.has(Capability::StimuliShared) && index.has(Capability::SubjectsMulti));
  assert_eq!(index.shared_texts, 1, "the sentence, read by both subjects");

  println!("3. capabilities: {}", names.join(", "));

  println!(
    "   texts: {:?}, shared by two or more subjects: {}",
    index.texts, index.shared_texts
  );

  // 4. A recipe states what it needs. The dataset says what it lacks before anything runs.
  let needs = [
    Requirement::parse("stimuli.shared")?,
    Requirement::parse("neural.trial|neural.word_onset")?,
  ];

  let unmet = index.unmet(&needs);
  assert_eq!(unmet, [&needs[1]], "a reading dataset has no trials and no word onsets");

  println!("4. needs {} and {}: unmet {}", needs[0], needs[1], unmet[0]);

  // 5. Reading. The dataset opens from its folder and each recording from the store, by the key in the index.
  //    The cross-subject positive is a join: both subjects' sentence events name one content id.
  let dataset = Dataset::open(&dataset_dir)?;
  let mut sentences = Vec::new();

  for entry in &dataset.index().recordings {
    let recording = dataset.recording(&store, entry)?;
    let (events, texts) = (recording.events()?, recording.event_texts()?);

    // The first extent that belongs to a sentence event: the samples recorded while the sentence was read.
    let row = recording
      .extents()?
      .iter()
      .find(|row| event::kind(&events[extent::event(row)]) == Some(EventKind::Sentence))
      .ok_or("a sentence extent")?;

    let samples = recording.extent_samples(row)?;
    let id = ContentId(texts[extent::event(row)][event_text::TEXT]);
    let (_, sentence) = dataset.texts().get(id).ok_or("the sentence text")?;

    println!(
      "5. {}: {sentence:?} ({:016x}), {} samples x {} channels",
      entry.id.subject,
      id.0,
      samples.len() / ELECTRODES.len(),
      ELECTRODES.len()
    );

    sentences.push(id);
  }

  assert_eq!(sentences[0], sentences[1], "one sentence, one id, two subjects");
  assert_eq!(sentences[0], ContentId::of(Level::Sentence, "The cat sat on the mat."));

  Ok(())
}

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

/// The cap every recording uses: each electrode with its template position, in head coordinates.
fn montage() -> Montage {
  let channels = ELECTRODES
    .map(|(name, position)| Channel::new(name, ChannelKind::Eeg, Unit::Microvolt).at(position))
    .into();

  Montage {
    reference: Some("average".to_owned()),
    ..Montage::new("three-electrode demo cap", channels).positioned(
      Frame::HeadMetres,
      PositionsProvenance::Template,
      "made up for the example",
    )
  }
}

/// Lowers one subject's reading of [`SENTENCE`] into `dir`, and returns the entries of the files written.
///
/// The recording holds a sentence event over one second of EEG, a word event per word with its gaze duration, and
/// one fixation per word, a tenth of a second each.
fn lower(
  dir: &Path,
  card: &DatasetCard,
  subject: &str,
) -> Result<Vec<FileEntry>, Box<dyn std::error::Error + Send + Sync>> {
  let id = RecordingId::new(&card.id, subject, "reading");
  let provenance = Provenance::new(&card.adapter, card.adapter_version, format!("synthetic/{subject}"));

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

  // The sentence, over the whole second.
  let text = writer.text(Level::Sentence, SENTENCE)?;

  let sentence = writer.add_event(Event {
    text: Some(text),
    timing: Timing::Trigger,
    ..Event::new(EventKind::Sentence)
  })?;

  writer.add_extent(sentence, eeg, span, 0, u64::from(rows))?;

  // Each word under the sentence, and one fixation under each word.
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
