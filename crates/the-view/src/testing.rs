//! Synthetic datasets that name no real one, built straight into a store with THE-IR's writer, for tests and
//! examples (feature `testing`).
//!
//! - [`trials`]: cued trials with class labels, one continuous 64-channel EEG stream at 1 kHz, no gaze, three subjects
//!   sharing the labels (the shape of an imagined-speech dataset).
//! - [`reading`]: sentences of words, each word fixated zero to three times, segmented EEG (8 channels) and gaze at
//!   500 Hz, a per-word feature, two subjects reading the same sentences, and one fixation whose EEG lies in the
//!   previous sentence's buffer.
//! - [`readers`]: six subjects in two tasks with shared and near-duplicate stimuli, one aggregate recording and a
//!   sentence without text: what splits are tested on.
//! - [`blocks`]: trials nested in block trials that have samples of their own, each level with its own value of one
//!   trial feature, and one trial with two extents.
//!
//! Every sample is a distinct function of (recording, row, channel), exact in f32, so a view that reads the wrong
//! rows or the wrong channel stride is caught.

use std::path::Path;

use rayon::prelude::*;

use the_ir::{
  Access, Channel, ChannelKind, ChannelStatus, DatasetBuilder, DatasetCard, Event, EventId, EventKind, FeatureSpec,
  IrError, Level, Modality, Montage, Paradigm, Provenance, Recording, RecordingId, RecordingWriter, SignalForm,
  StreamKind, Unit, dataset_pin,
};
use the_store::{BoxError, Determinism, Key, Producer, Recipe, Store};

/// The labels [`trials`] cycles through.
pub const LABELS: [&str; 4] = ["alpha", "beta", "gamma", "delta"];

/// The sentences [`reading`] presents, each word on its own.
pub const SENTENCES: [&str; 3] = ["the cat sat", "a dog ran far away", "birds sing"];

/// The stimuli [`readers`] presents: task `read` the first four, task `listen` the last four (two shared); the first
/// two are near-duplicates (word-set Jaccard 5/6).
pub const STIMULI: [&str; 6] = [
  "the cat sat on the mat",
  "the cat sat on a mat",
  "rain fell all night",
  "she sold sea shells",
  "green ideas sleep",
  "time flies like an arrow",
];

/// A sample value that differs for every (recording, row, channel) a fixture writes: distinct and exact in f32 for
/// `recording` below 12, `row` below 20,000 and `channel` below 64, the bounds every fixture keeps.
///
/// # Arguments
///
/// * `recording` - the recording's ordinal in its fixture (gaze streams add 5).
/// * `row` - the row within the stream.
/// * `channel` - the channel.
#[must_use]
#[expect(
  clippy::cast_precision_loss,
  reason = "every value is below 2^24, so it is an exact f32"
)]
pub fn sample(recording: usize, row: usize, channel: usize) -> f32 {
  // At most (11 * 20,000 + 19,999) * 64 + 63 < 2^24, so every value is an exact, distinct f32.
  ((recording * 20_000 + row) * 64 + channel) as f32
}

/// `count` channels of `kind` named `prefix1..`, all good.
///
/// # Arguments
///
/// * `prefix` - the name prefix.
/// * `count` - how many.
/// * `kind` - what they measure.
/// * `unit` - their unit.
fn montage(prefix: &str, count: usize, kind: ChannelKind, unit: Unit) -> Montage {
  Montage {
    name: format!("{prefix}-{count}"),
    frame: None,
    provenance: None,
    positions_source: "none".into(),
    reference: None,
    channels: (1..=count)
      .map(|n| Channel {
        name: format!("{prefix}{n}"),
        kind,
        unit,
        position: None,
        orientation: None,
        status: ChannelStatus::Good,
      })
      .collect(),
  }
}

/// `rows x channels` samples of recording `ordinal`, starting at row `first`.
///
/// # Arguments
///
/// * `ordinal` - the recording's ordinal.
/// * `first` - the stream row of the first sample.
/// * `rows` - how many rows.
/// * `channels` - how many channels.
fn samples(ordinal: usize, first: usize, rows: usize, channels: usize) -> Vec<f32> {
  (first..first + rows)
    .flat_map(|row| (0..channels).map(move |channel| sample(ordinal, row, channel)))
    .collect()
}

/// A dataset card for fixture `id`.
///
/// # Arguments
///
/// * `id` - the dataset id.
/// * `paradigm` - its paradigm.
fn card(id: &str, paradigm: Paradigm) -> DatasetCard {
  DatasetCard {
    id: id.into(),
    name: format!("synthetic {id}"),
    version: "1".into(),
    modality: Modality::Eeg,
    paradigm,
    languages: vec!["en".into()],
    citation: "synthetic".into(),
    doi: None,
    license: "CC0".into(),
    access: Access::Open,
    url: "https://example.org".into(),
    preprocessing: vec![],
    adapter: "the-view/testing".into(),
    adapter_version: 1,
  }
}

/// The provenance every fixture recording carries.
fn provenance() -> Provenance {
  Provenance {
    adapter: "the-view/testing".into(),
    adapter_version: 1,
    source: "synthetic".into(),
    omissions: vec![],
    notes: vec![],
  }
}

/// A recording's identity.
///
/// # Arguments
///
/// * `dataset` - the dataset id.
/// * `subject` - the subject.
/// * `task` - the task.
fn id(dataset: &str, subject: &str, task: &str) -> RecordingId {
  RecordingId {
    dataset: dataset.into(),
    subject: subject.into(),
    session: None,
    task: task.into(),
    run: None,
    aggregate: false,
  }
}

/// Publishes recordings written by `write` (one call per identity), builds and pins the dataset index, and returns
/// its key.
///
/// # Arguments
///
/// * `store` - the store to publish into.
/// * `card` - the dataset's card.
/// * `ids` - the recordings' identities, in order; `write` receives each with its ordinal.
/// * `form` - the recordings' signal form.
/// * `features` - the features every recording declares.
/// * `write` - fills one recording.
///
/// # Errors
///
/// [`IrError`] if a recording or the index cannot be written, read or published.
fn publish(
  store: &Store,
  card: DatasetCard,
  ids: Vec<RecordingId>,
  form: SignalForm,
  features: &[FeatureSpec],
  write: impl Fn(usize, &mut RecordingWriter) -> Result<(), IrError> + Sync,
) -> Result<Key, IrError> {
  let dataset = card.id.clone();

  let published = ids
    .into_par_iter()
    .enumerate()
    .map(|(ordinal, id)| {
      let recipe = Recipe::new("testing.recording", Producer::built_in("the-view/testing", "1")).params(&(
        &dataset,
        &id.subject,
        &id.task,
        ordinal,
      ))?;

      let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir: &Path| {
        let mut writer = RecordingWriter::create(dir, id, form, provenance(), features.to_vec())?;
        write(ordinal, &mut writer)?;
        writer.finish()?;

        Ok::<_, BoxError>(Vec::new())
      })?;

      Ok((recipe.key(), Recording::open(&artifact.dir)?))
    })
    .collect::<Result<Vec<_>, IrError>>()?;

  let mut builder = DatasetBuilder::new(card);

  for (key, recording) in &published {
    builder.add(*key, recording)?;
  }

  let recipe = Recipe::new("testing.dataset", Producer::built_in("the-view/testing", "1")).params(&dataset)?;

  let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    let (_, entries) = builder.finish(dir, false, "synthetic")?;
    Ok::<_, BoxError>(entries)
  })?;

  store.pin(&dataset_pin(&dataset), &artifact.key())?;

  Ok(artifact.key())
}

/// Builds and pins dataset `id`: three subjects, one recording each (task `cued` for two, `overt` for the third), one
/// continuous 64-channel EEG span at 1 kHz; trials of 500 to 800 rows every 1,000 rows, labelled from [`LABELS`];
/// the last trial has no samples.
///
/// # Arguments
///
/// * `store` - the store to build into.
/// * `id` - the dataset id.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn trials(store: &Store, id: &str) -> Result<Key, IrError> {
  const CHANNELS: usize = 64;
  const TRIALS: usize = 12;

  let ids = [("P01", "cued"), ("P02", "cued"), ("P03", "overt")]
    .iter()
    .map(|(subject, task)| self::id(id, subject, task))
    .collect();

  publish(
    store,
    card(id, Paradigm::ImaginedSpeech),
    ids,
    SignalForm::Continuous,
    &[],
    |ordinal, writer| {
      let eeg = writer.add_stream(
        "eeg",
        StreamKind::Neural,
        1000.0,
        "synthetic",
        montage("E", CHANNELS, ChannelKind::Eeg, Unit::Microvolt),
      )?;

      let rows = TRIALS * 1000;
      let span = writer.append_span(eeg, &samples(ordinal, 0, rows, CHANNELS), Some(0))?;

      for trial in 0..TRIALS {
        let label = writer.text(Level::Label, LABELS[trial % LABELS.len()])?;

        let event = writer.add_event(Event {
          text: Some(label),
          ..Event::new(EventKind::Trial)
        })?;

        if trial + 1 < TRIALS {
          writer.add_extent(
            event,
            eeg,
            span,
            (trial * 1000 + 100) as u64,
            (500 + (trial % 4) * 100) as u64,
          )?;
        }
      }

      Ok(())
    },
  )
}

/// Builds and pins dataset `id`: two subjects each read [`SENTENCES`] in task `read`, one EEG and one gaze span per
/// sentence (segmented, 500 Hz); a sentence's EEG extent is its span; word `w` of a sentence is fixated `w % 4`
/// times on both streams, fixation `k` starting 60 x `k` rows after the word's slot and lasting 40 rows for `k = 0`,
/// else 50 (so a word's later fixations tie); feature `fixations` counts a word's fixations. A word's fixations are
/// written last ordinal first, so ordinal order is not event order. Last of all (event row 23), the last sentence's
/// first word gets one fixation whose gaze is in its own buffer and whose EEG starts (rows 10..50) in the previous
/// sentence's, as a source may store it, and goes on for 30 rows in an EEG span of its own (span 3).
///
/// # Arguments
///
/// * `store` - the store to build into.
/// * `id` - the dataset id.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn reading(store: &Store, id: &str) -> Result<Key, IrError> {
  const EEG: usize = 8;
  const GAZE: usize = 4;

  let ids = ["R01", "R02"]
    .iter()
    .map(|subject| self::id(id, subject, "read"))
    .collect();

  let feature = FeatureSpec {
    name: "fixations".into(),
    event: EventKind::Word,
    unit: "count".into(),
    description: "times the word was fixated".into(),
  };

  publish(
    store,
    card(id, Paradigm::NaturalReading),
    ids,
    SignalForm::Segmented,
    &[feature],
    |ordinal, writer| {
      let eeg = writer.add_stream(
        "eeg",
        StreamKind::Neural,
        500.0,
        "synthetic",
        montage("E", EEG, ChannelKind::Eeg, Unit::Microvolt),
      )?;

      let gaze = writer.add_stream(
        "gaze",
        StreamKind::Gaze,
        500.0,
        "synthetic",
        montage("G", GAZE, ChannelKind::GazeX, Unit::Pixel),
      )?;

      let mut first = 0;
      let (mut eeg_spans, mut gaze_spans, mut first_words) = (Vec::new(), Vec::new(), Vec::new());

      for sentence in SENTENCES {
        let words: Vec<&str> = sentence.split(' ').collect();
        let rows = 50 + 200 * words.len();
        let eeg_span = writer.append_span(eeg, &samples(ordinal, first, rows, EEG), None)?;
        let gaze_span = writer.append_span(gaze, &samples(ordinal + 5, first, rows, GAZE), None)?;
        first += rows;
        eeg_spans.push(eeg_span);
        gaze_spans.push(gaze_span);

        let text = writer.text(Level::Sentence, sentence)?;

        let parent = writer.add_event(Event {
          text: Some(text),
          ..Event::new(EventKind::Sentence)
        })?;

        writer.add_extent(parent, eeg, eeg_span, 0, rows as u64)?;

        for (w, word) in words.iter().enumerate() {
          let text = writer.text(Level::Word, word)?;

          let word_event = writer.add_event(Event {
            parent: Some(parent),
            text: Some(text),
            word_index: u32::try_from(w).ok(),
            word: Some(text),
            ..Event::new(EventKind::Word)
          })?;

          if w == 0 {
            first_words.push((word_event, text));
          }

          let fixations = w % 4;
          writer.set_feature(word_event, 0, f32::from(u8::try_from(fixations).unwrap_or(u8::MAX)))?;

          for f in (0..fixations).rev() {
            let fixation = writer.add_event(Event {
              parent: Some(word_event),
              word: Some(text),
              ordinal: u32::try_from(f).unwrap_or(u32::MAX),
              ..Event::new(EventKind::Fixation)
            })?;

            let onset = (50 + 200 * w + 60 * f) as u64;
            let duration = if f == 0 { 40 } else { 50 };
            writer.add_extent(fixation, eeg, eeg_span, onset, duration)?;
            writer.add_extent(fixation, gaze, gaze_span, onset, duration)?;
          }
        }
      }

      // As a source may store a fixation's EEG in a neighbouring sentence's buffer: one more fixation, of the last
      // sentence's first word, written last, its gaze in its own buffer and its EEG in the previous sentence's.
      let (word, text) = first_words[2];

      let fixation = writer.add_event(Event {
        parent: Some(word),
        word: Some(text),
        ..Event::new(EventKind::Fixation)
      })?;

      writer.add_extent(fixation, eeg, eeg_spans[1], 10, 40)?;
      writer.add_extent(fixation, gaze, gaze_spans[2], 50, 40)?;
      writer.set_feature(word, 0, 1.0)?;

      // Its EEG goes on in a span of its own (rows 2,150..2,180 of the part), which nothing judges: an anchor whose
      // head lies in another event's samples and whose tail cannot be checked.
      let tail = writer.append_span(eeg, &samples(ordinal, first, 30, EEG), None)?;
      writer.add_extent(fixation, eeg, tail, 0, 30)?;

      Ok(())
    },
  )
}

/// Builds and pins dataset `id`: one subject, one continuous 4-channel EEG span at 250 Hz; two block trials of 400
/// rows (rows 0 and 400 on), each holding three trials of 100 rows (from 100 x trial into its block); the last trial
/// has two extents of 50 rows, written later one first; feature `rt` is 10 x block on a block and 10 x block + trial
/// on a trial. Samples are NaN on rows 150..160 and 600..700 (every channel) and at row 520, channel 2. Last (event 8),
/// a fourth trial of block 1 (rt 14) has its extent at rows 450..470, in block 2's rows: outside its own block.
///
/// # Arguments
///
/// * `store` - the store to build into.
/// * `id` - the dataset id.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn blocks(store: &Store, id: &str) -> Result<Key, IrError> {
  const CHANNELS: usize = 4;

  let feature = FeatureSpec {
    name: "rt".into(),
    event: EventKind::Trial,
    unit: "ms".into(),
    description: "response time".into(),
  };

  let ids = vec![self::id(id, "B01", "cued")];

  publish(
    store,
    card(id, Paradigm::ImaginedSpeech),
    ids,
    SignalForm::Continuous,
    &[feature],
    |ordinal, writer| {
      let eeg = writer.add_stream(
        "eeg",
        StreamKind::Neural,
        250.0,
        "synthetic",
        montage("E", CHANNELS, ChannelKind::Eeg, Unit::Microvolt),
      )?;

      let mut values = samples(ordinal, 0, 800, CHANNELS);

      // NaN as a source records it: rows 150..160 on every channel, one element (row 520, channel 2), and rows
      // 600..700 (trial 6) entirely.
      for row in (150..160).chain(600..700) {
        values[row * CHANNELS..(row + 1) * CHANNELS].fill(f32::NAN);
      }

      values[520 * CHANNELS + 2] = f32::NAN;

      let span = writer.append_span(eeg, &values, Some(0))?;

      for block in 1..=2_u8 {
        let parent = writer.add_event(Event::new(EventKind::Trial))?;
        writer.set_feature(parent, 0, f32::from(10 * block))?;
        writer.add_extent(parent, eeg, span, u64::from(block - 1) * 400, 400)?;

        for trial in 1..=3_u8 {
          let label = writer.text(Level::Label, LABELS[usize::from(trial)])?;

          let event = writer.add_event(Event {
            parent: Some(parent),
            text: Some(label),
            ordinal: u32::from(trial - 1),
            ..Event::new(EventKind::Trial)
          })?;

          writer.set_feature(event, 0, f32::from(10 * block + trial))?;

          let onset = u64::from(block - 1) * 400 + u64::from(trial) * 100;

          if (block, trial) == (2, 3) {
            writer.add_extent(event, eeg, span, onset + 50, 50)?;
            writer.add_extent(event, eeg, span, onset, 50)?;
          } else {
            writer.add_extent(event, eeg, span, onset, 100)?;
          }
        }
      }

      // Written last (event 8): a trial of block 1 whose samples lie in block 2's rows, outside its own block.
      let label = writer.text(Level::Label, LABELS[0])?;

      let stray = writer.add_event(Event {
        parent: Some(EventId(0)),
        text: Some(label),
        ordinal: 3,
        ..Event::new(EventKind::Trial)
      })?;

      writer.set_feature(stray, 0, 14.0)?;
      writer.add_extent(stray, eeg, span, 450, 20)?;

      Ok(())
    },
  )
}

/// Builds and pins dataset `id`: subjects S1 to S6 each in tasks `read` ([`STIMULI`] 0..4) and `listen` (2..6), and
/// one aggregate `read` recording (subject `grand`); one continuous 4-channel EEG span at 250 Hz per recording, one
/// sentence event of 100 rows per stimulus; in S1's `read` recording one more sentence, without text, and in S2's
/// `listen` recording one more, of stimulus 5, without samples.
///
/// # Arguments
///
/// * `store` - the store to build into.
/// * `id` - the dataset id.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn readers(store: &Store, id: &str) -> Result<Key, IrError> {
  readers_shaped(store, id, Shape::default())
}

/// [`readers`] without S6's `listen` recording: a subject that never did one task.
///
/// # Arguments
///
/// * `store` - the store to build into.
/// * `id` - the dataset id.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn partial_readers(store: &Store, id: &str) -> Result<Key, IrError> {
  readers_shaped(
    store,
    id,
    Shape {
      partial: true,
      ..Shape::default()
    },
  )
}

/// [`readers`] lowered again with every sentence one row later in a span one row longer: other extents, the same
/// units with samples.
///
/// # Arguments
///
/// * `store` - the store to build into.
/// * `id` - the dataset id.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn shifted_readers(store: &Store, id: &str) -> Result<Key, IrError> {
  readers_shaped(
    store,
    id,
    Shape {
      shift: 1,
      ..Shape::default()
    },
  )
}

/// [`readers`] with S1 to S3 also reading [`TWINS`] 0 and S4 to S6 [`TWINS`] 1 (texts equal only once normalised,
/// sharing no word), and S7, whose `read` recording has its sentences but no samples.
///
/// # Arguments
///
/// * `store` - the store to build into.
/// * `id` - the dataset id.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn odd_readers(store: &Store, id: &str) -> Result<Key, IrError> {
  readers_shaped(
    store,
    id,
    Shape {
      odd: true,
      ..Shape::default()
    },
  )
}

/// Two stimuli with distinct content ids and one canonical text, and no word: twins only by text.
pub const TWINS: [&str; 2] = ["!!!", "\u{ff01}\u{ff01}\u{ff01}"];

/// How a [`readers`] variant differs.
#[derive(Debug, Clone, Copy, Default)]
struct Shape {
  /// Whether S6's `listen` recording is left out.
  partial: bool,
  /// Rows every sentence starts later.
  shift: usize,
  /// Whether [`odd_readers`]' additions are made.
  odd: bool,
}

/// [`readers`], shaped by `shape`.
///
/// # Arguments
///
/// * `store` - the store to build into.
/// * `id` - the dataset id.
/// * `shape` - the variant.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
fn readers_shaped(store: &Store, id: &str, shape: Shape) -> Result<Key, IrError> {
  const CHANNELS: usize = 4;

  let mut ids: Vec<RecordingId> = (1..=6)
    .flat_map(|n| ["read", "listen"].map(|task| self::id(id, &format!("S{n}"), task)))
    .filter(|r| !(shape.partial && r.subject == "S6" && r.task == "listen"))
    .collect();

  if shape.odd {
    ids.push(self::id(id, "S7", "read"));
  }

  ids.push(RecordingId {
    aggregate: true,
    ..self::id(id, "grand", "read")
  });

  let tasks: Vec<(String, String)> = ids.iter().map(|r| (r.task.clone(), r.subject.clone())).collect();

  publish(
    store,
    card(id, Paradigm::NaturalReading),
    ids,
    SignalForm::Continuous,
    &[],
    move |ordinal, writer| {
      let eeg = writer.add_stream(
        "eeg",
        StreamKind::Neural,
        250.0,
        "synthetic",
        montage("E", CHANNELS, ChannelKind::Eeg, Unit::Microvolt),
      )?;

      let (task, subject) = &tasks[ordinal];

      let mut stimuli: Vec<&str> = if task == "read" {
        STIMULI[..4].to_vec()
      } else {
        STIMULI[2..].to_vec()
      };

      if shape.odd && task == "read" && subject != "S7" {
        stimuli.push(TWINS[usize::from(subject.as_str() > "S3")]);
      }

      let extra = usize::from(task == "read" && subject == "S1");

      let span = writer.append_span(
        eeg,
        &samples(ordinal % 12, 0, 100 * (stimuli.len() + extra) + shape.shift, CHANNELS),
        Some(0),
      )?;

      for (s, stimulus) in stimuli.iter().enumerate() {
        let text = writer.text(Level::Sentence, stimulus)?;

        let sentence = writer.add_event(Event {
          text: Some(text),
          ..Event::new(EventKind::Sentence)
        })?;

        if subject != "S7" {
          writer.add_extent(sentence, eeg, span, (s * 100 + shape.shift) as u64, 100)?;
        }
      }

      if extra == 1 {
        let sentence = writer.add_event(Event::new(EventKind::Sentence))?;
        writer.add_extent(sentence, eeg, span, (stimuli.len() * 100 + shape.shift) as u64, 100)?;
      }

      if task == "listen" && subject == "S2" {
        // Presented again, but recorded without samples: a unit no fold can use.
        let text = writer.text(Level::Sentence, STIMULI[5])?;

        writer.add_event(Event {
          text: Some(text),
          ..Event::new(EventKind::Sentence)
        })?;
      }

      Ok(())
    },
  )
}
