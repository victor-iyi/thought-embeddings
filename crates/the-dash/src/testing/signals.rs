//! [`signals`]: one dataset of continuous recordings on a positioned EEG cap, with sentences and their words.

use the_ir::{
  Access, Channel, ChannelKind, DatasetBuilder, DatasetCard, DatasetId, Event, EventKind, Frame, IrError, Level,
  Modality, Montage, Paradigm, PositionsProvenance, Provenance, Recording, RecordingId, RecordingWriter, SignalForm,
  StreamKind, SubjectId, TaskId, Unit,
};
use the_store::{Determinism, Key, Producer, Recipe, Store};
use the_verdict::Stream;

use super::{noise, small};
use crate::error::DashError;

/// The name of every recording's one stream.
pub const SIGNALS_STREAM: &str = "eeg";

/// The sentences the readers read, round and round.
const SENTENCES: [&str; 6] = [
  "the quick brown fox jumps over the lazy dog",
  "a small boat drifted slowly toward the quiet harbour",
  "she painted the old fence a bright shade of green",
  "rain fell softly on the roof all through the night",
  "the children laughed as the kite rose into the sky",
  "he opened the letter and read it twice in silence",
];

// Word onsets of a reader who looks at each word once, at a calm pace.
/// Seconds from one word's onset to the next.
const WORD_SECONDS: f64 = 0.3;

/// Seconds between two sentences.
const SENTENCE_GAP_SECONDS: f64 = 1.0;

/// The size and shape of a [`signals`] dataset.
///
/// # Examples
///
/// ```
/// use the_dash::testing::SignalsSpec;
///
/// let spec = SignalsSpec::default();
/// assert_eq!((spec.channels, spec.rate_hz, spec.seconds), (105, 500.0, 60.0));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct SignalsSpec {
  /// The dataset's id.
  pub dataset: String,
  /// Subjects, one recording each.
  pub subjects: usize,
  /// EEG channels, placed on the upper half of the unit sphere.
  pub channels: usize,
  /// Samples per second.
  pub rate_hz: f64,
  /// Seconds of each recording.
  pub seconds: f64,
}

impl Default for SignalsSpec {
  fn default() -> Self {
    Self {
      dataset: "synthetic".to_owned(),
      subjects: 2,
      channels: 105,
      rate_hz: 500.0,
      seconds: 60.0,
    }
  }
}

/// Builds and pins the dataset `spec` describes, and returns its recordings' keys.
///
/// Each channel carries an alpha rhythm strongest at the back of the head, a slower theta wave strongest at the front,
/// a drift and noise; a word's onset adds an evoked bump. Every value is a function of the seed, so a rebuild finds
/// the same artifacts.
///
/// # Errors
///
/// A dataset id THE-IR refuses, and the errors of writing and storing the recordings.
///
/// # Examples
///
/// ```
/// use the_dash::testing::{SignalsSpec, signals};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
/// let spec = SignalsSpec { subjects: 1, channels: 8, seconds: 4.0, ..SignalsSpec::default() };
///
/// assert_eq!(signals(&store, &spec)?.len(), 1);
/// # Ok(())
/// # }
/// ```
pub fn signals(store: &Store, spec: &SignalsSpec) -> Result<Vec<Key>, DashError> {
  let id =
    DatasetId::try_from(spec.dataset.as_str()).map_err(|error| IrError::invalid(store.root(), error.to_string()))?;
  let recordings: Vec<Key> = (1..=spec.subjects)
    .map(|subject| recording(store, &id, spec, subject))
    .collect::<Result<_, DashError>>()?;
  let opened: Vec<(Key, Recording)> = recordings
    .iter()
    .map(|key| {
      let artifact = store
        .get(key)?
        .ok_or_else(|| IrError::invalid(store.root(), format!("recording {key} is not in the store")))?;

      Ok((*key, Recording::open(&artifact.dir)?))
    })
    .collect::<Result<_, DashError>>()?;
  let recipe =
    Recipe::new("testing.dataset", Producer::built_in("the-dash/testing", "1")).params(&spec_params(spec))?;

  store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    let mut builder = DatasetBuilder::new(card(&id));

    for (key, recording) in &opened {
      builder.add(*key, recording)?;
    }

    Ok(builder.finish(dir, false, "synthetic")?.1)
  })?;
  store.pin(&id.pin(), &recipe.key())?;

  Ok(recordings)
}

/// What keys a [`signals`] artifact: every field of the spec.
fn spec_params(spec: &SignalsSpec) -> serde_json::Value {
  serde_json::json!({
    "dataset": spec.dataset, "subjects": spec.subjects, "channels": spec.channels, "rate_hz": spec.rate_hz,
    "seconds": spec.seconds,
  })
}

/// The card of a synthetic dataset `id`.
fn card(id: &DatasetId) -> DatasetCard {
  DatasetCard {
    id: id.clone(),
    name: format!("{id} (synthetic)"),
    version: "1".to_owned(),
    modality: Modality::Eeg,
    paradigm: Paradigm::NaturalReading,
    languages: vec!["en".to_owned()],
    citation: "synthetic".to_owned(),
    doi: None,
    license: "CC0".to_owned(),
    access: Access::Open,
    url: "https://example.org".to_owned(),
    preprocessing: vec![],
    adapter: "the-dash/testing".to_owned(),
    adapter_version: 1,
  }
}

/// Channel `index` of `count` on a golden-angle spiral over the upper half of the unit sphere (z up, +y the nose).
fn position(index: usize, count: usize) -> [f64; 3] {
  let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
  let z = 1.0 - (f64::from(small(index)) + 0.5) / f64::from(small(count));
  let radius = (1.0 - z * z).sqrt();
  let angle = golden * f64::from(small(index));

  [radius * angle.cos(), radius * angle.sin(), z]
}

/// Stores subject `subject`'s recording and returns its key.
fn recording(store: &Store, id: &DatasetId, spec: &SignalsSpec, subject: usize) -> Result<Key, DashError> {
  let recipe = Recipe::new("testing.recording", Producer::built_in("the-dash/testing", "1"))
    .params(&serde_json::json!({ "spec": spec_params(spec), "subject": subject }))?;
  let (artifact, _) =
    store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| Ok(write(dir, id, spec, subject)?))?;

  Ok(artifact.key())
}

/// Writes subject `subject`'s recording into `dir`.
fn write(
  dir: &std::path::Path,
  id: &DatasetId,
  spec: &SignalsSpec,
  subject: usize,
) -> Result<Vec<the_store::FileEntry>, IrError> {
  let recording = RecordingId::new(
    id.clone(),
    SubjectId::new(format!("S{subject:02}")),
    TaskId::new("read"),
  );
  let mut writer = RecordingWriter::create(
    dir,
    recording,
    SignalForm::Continuous,
    Provenance::new("the-dash/testing", 1, "memory"),
    vec![],
  )?;
  let placed: Vec<[f64; 3]> = (0..spec.channels).map(|c| position(c, spec.channels)).collect();
  let channels = placed
    .iter()
    .enumerate()
    .map(|(c, &at)| Channel::new(format!("E{}", c + 1), ChannelKind::Eeg, Unit::Microvolt).at(at))
    .collect();
  let montage = Montage::new(format!("spiral-{}", spec.channels), channels).positioned(
    Frame::HeadUnitSphere,
    PositionsProvenance::Template,
    "a golden-angle spiral",
  );
  let stream = writer.add_stream(SIGNALS_STREAM, StreamKind::Neural, spec.rate_hz, "declared", montage)?;

  // The rows are whole samples of the span, so the truncation is the intended floor.
  #[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a positive count of samples"
  )]
  let rows = (spec.seconds * spec.rate_hz) as usize;
  let onsets = onsets(spec.seconds, spec.rate_hz, rows);
  let samples = samples(spec, subject, &placed, rows, &onsets);
  let span = writer.append_span(stream, &samples, Some(0))?;

  for (sentence, words) in onsets {
    let text = SENTENCES[sentence.index % SENTENCES.len()];
    let content = writer.text(Level::Sentence, text)?;
    let parent = writer.add_event(Event {
      text: Some(content),
      ordinal: u32::try_from(sentence.ordinal).unwrap_or(u32::MAX),
      ..Event::new(EventKind::Sentence)
    })?;
    let last = words.last().copied().unwrap_or(sentence.row);

    writer.add_extent(
      parent,
      stream,
      span,
      as_u64(sentence.row),
      as_u64(last - sentence.row + word_rows(spec)),
    )?;

    for (at, (&row, word)) in words.iter().zip(text.split(' ')).enumerate() {
      let word = writer.text(Level::Word, word)?;
      let index = u32::try_from(at).unwrap_or(u32::MAX);
      let event = writer.add_event(Event {
        parent: Some(parent),
        text: Some(content),
        word: Some(word),
        word_index: Some(index),
        ordinal: index,
        ..Event::new(EventKind::Word)
      })?;

      writer.add_extent(event, stream, span, as_u64(row), as_u64(word_rows(spec)))?;
    }
  }

  Ok(writer.finish()?.1)
}

/// A count as the IR's `u64`.
fn as_u64(count: usize) -> u64 {
  u64::try_from(count).unwrap_or(u64::MAX)
}

/// Rows of one word's extent.
fn word_rows(spec: &SignalsSpec) -> usize {
  #[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a positive count of samples"
  )]
  let rows = (WORD_SECONDS * spec.rate_hz) as usize;

  rows.max(1)
}

/// A sentence's place: which sentence, its order in the recording, its first row.
#[derive(Clone, Copy, Debug)]
struct Sentence {
  /// Which of [`SENTENCES`].
  index: usize,
  /// Its order in the recording.
  ordinal: usize,
  /// Its first word's row.
  row: usize,
}

/// Each sentence that fits in `rows` and the onset row of each of its words.
fn onsets(seconds: f64, rate_hz: f64, rows: usize) -> Vec<(Sentence, Vec<usize>)> {
  let mut out = Vec::new();
  let mut t = SENTENCE_GAP_SECONDS / 2.0;
  let mut ordinal = 0;

  loop {
    let index = ordinal % SENTENCES.len();
    let words = SENTENCES[index].split(' ').count();
    let end = t + f64::from(small(words)) * WORD_SECONDS;

    if end > seconds {
      break;
    }

    #[expect(
      clippy::cast_possible_truncation,
      clippy::cast_sign_loss,
      reason = "a positive time within the recording"
    )]
    let rows_of = |seconds: f64| ((seconds * rate_hz) as usize).min(rows.saturating_sub(1));
    let starts = (0..words)
      .map(|word| rows_of(t + f64::from(small(word)) * WORD_SECONDS))
      .collect();

    out.push((
      Sentence {
        index,
        ordinal,
        row: rows_of(t),
      },
      starts,
    ));
    t = end + SENTENCE_GAP_SECONDS;
    ordinal += 1;
  }

  out
}

/// The recording's samples, time-major: `rows` rows of one value per channel.
fn samples(
  spec: &SignalsSpec,
  subject: usize,
  placed: &[[f64; 3]],
  rows: usize,
  onsets: &[(Sentence, Vec<usize>)],
) -> Vec<f32> {
  let width = placed.len();
  let mut stream = Stream::new(0x0516_1a15 ^ as_u64(subject), 0);
  let rate = spec.rate_hz;
  // Alpha is strongest at the back (low y), theta at the front (high y); both a few microvolts.
  #[expect(clippy::cast_possible_truncation, reason = "weights near 1, stored in f32")]
  let weights: Vec<(f32, f32, f32)> = placed
    .iter()
    .enumerate()
    .map(|(c, &[_, y, z])| {
      let phase = f64::from(small(c)) * 0.37 + f64::from(small(subject));

      (
        (6.0 * (1.0 - y) / 2.0 + 2.0) as f32,
        (3.0 * (1.0 + y) / 2.0 + 1.0) as f32,
        phase as f32 + z as f32,
      )
    })
    .collect();
  let mut evoked = vec![0.0_f32; rows];
  let bump = word_rows(spec);

  // An evoked response after each word's onset: a negative dip near 100 ms and a positive wave near 300 ms.
  for &row in onsets.iter().flat_map(|(_, words)| words) {
    for k in 0..bump.min(rows.saturating_sub(row)) {
      let t = f64::from(small(k)) / rate;
      #[expect(clippy::cast_possible_truncation, reason = "microvolts in f32")]
      let value = (-4.0 * (-((t - 0.1) / 0.03).powi(2)).exp() + 3.0 * (-((t - 0.3) / 0.06).powi(2)).exp()) as f32;

      evoked[row + k] += value;
    }
  }

  let mut out = Vec::with_capacity(rows * width);

  for (row, &evoked) in evoked.iter().enumerate() {
    #[expect(clippy::cast_possible_truncation, reason = "seconds in f32")]
    let t = (f64::from(small(row)) / rate) as f32;
    let drift = 4.0 * (std::f32::consts::TAU * 0.05 * t).sin();

    for &(alpha, theta, phase) in &weights {
      let rhythm = alpha * (std::f32::consts::TAU * 10.0 * t + phase).sin()
        + theta * (std::f32::consts::TAU * 6.0 * t + 0.5 * phase).sin();

      out.push(rhythm + drift + evoked + 1.5 * noise(&mut stream));
    }
  }

  out
}
