//! One sentence of a dataset, logged: its text, the signal recorded while it was read, and each word with the
//! samples of its fixations.
//!
//! `cargo run -p the --example sentence_eeg`
//!
//! With no arguments it runs on a small synthetic reading dataset and needs no data. For a real dataset, built and
//! pinned in the workspace's store (`the ingest build --dataset <id>`), name it and pick a sentence:
//! `cargo run --release -p the --example sentence_eeg -- --dataset <id> --recording 3 --sentence 7 --stream gaze`.
//! `--help` lists every argument and the values each accepts.
//!
//! The example reads only THE-IR, so it never names a dataset's format: any dataset with sentence events works.
//! Every sample it reads is a slice of a memory-mapped file. Nothing is copied, except to join a sentence whose
//! samples are stored in several pieces. Everything it prints goes through `the::telemetry`, as the `the` binary's
//! own output does, so `THE_LOG`, `-v` and `-q` apply. What it does:
//!
//! 1. Opens the pinned dataset and one of its recordings.
//! 2. Picks the stream to show: the one `--stream` names, else the dataset's one neural stream (its EEG or MEG).
//! 3. Finds the sentence among the recording's events, and logs its text.
//! 4. Reads the samples recorded while the sentence was read. It logs their shape, rate and duration, the first rows
//!    of the first channels as a table, each channel's mean, standard deviation and range, and one channel as a
//!    sparkline.
//! 5. Walks the sentence's words. For each it logs the word's fixations and how many samples each covers.
//!
//! Steps 1 to 5 are `main`. The functions below it look rows up in THE-IR's tables; the ones at the bottom only
//! format numbers.

#[path = "common/mod.rs"]
mod common;

use std::borrow::Cow;
use std::collections::HashMap;
use std::error::Error;
use std::fmt::Write as _;

use clap::Parser;
use the::ir::layout::{event, event_text, extent};
use the::ir::{ContentId, Dataset, EventKind, Recording, StreamKind};
use the::view::{View, testing};

use crate::common::{Common, TARGET};

/// Logs one sentence: its text, its samples in one stream, and each word's fixation samples.
fn main() -> Result<(), Box<dyn Error>> {
  let args = Arguments::parse();

  // Held until `main` returns: dropping it flushes the logs.
  let _guard = args.common.telemetry()?;

  // 1. Open the pinned dataset and one recording. The synthetic dataset is two subjects reading three short
  //    sentences, with EEG and gaze, each word fixated zero to three times.
  let opened = args.common.open("reading", testing::reading)?;
  let store = &opened.store;

  let (_, dataset) = Dataset::pinned(store, &opened.dataset.parse()?)?.ok_or_else(|| {
    format!(
      "no pinned {0} in this store: run `the ingest build --dataset {0}`",
      opened.dataset
    )
  })?;

  let entries = &dataset.index().recordings;

  let entry = entries
    .get(args.recording)
    .ok_or_else(|| format!("--recording {} is past the last of {}", args.recording, entries.len()))?;

  // Opening maps every table of the recording once; the reads below copy nothing.
  let recording = dataset.recording(store, entry)?;

  // 2. The stream to show, by name. No name is written here: the dataset says what its neural stream is called.
  let view = View::open(store, &opened.dataset)?;

  let stream_name = match &args.stream {
    Some(name) => name.as_str(),
    None => view.stream(StreamKind::Neural)?,
  };

  let stream = recording
    .stream_index(stream_name)
    .ok_or_else(|| format!("{} {} has no stream {stream_name:?}", entry.id.subject, entry.id.task))?;

  let channels = recording.streams()[stream].meta.montage.channels.len();

  // 3. The sentence: the n-th sentence event, wherever it sits in the events table.
  let events = recording.events()?;
  let texts = recording.event_texts()?;
  let extents = recording.extents()?;

  let sentences: Vec<usize> = (0..events.len())
    .filter(|&row| events[row][event::KIND] == EventKind::Sentence.code())
    .collect();

  let &row = sentences
    .get(args.sentence)
    .ok_or_else(|| format!("--sentence {} is past the last of {}", args.sentence, sentences.len()))?;

  tracing::info!(
    target: TARGET,
    dataset = %dataset.index().card.id,
    recordings = entries.len(),
    recording = args.recording,
    subject = %entry.id.subject,
    task = %entry.id.task,
    sentence = args.sentence,
    sentences = sentences.len(),
    event_row = row,
    "sentence: {:?}",
    text_of(&dataset, texts[row][event_text::TEXT])
  );

  // One pass over each table instead of a scan per word. An extent says where an event's samples are in a stream;
  // an event normally has one, and a segment stored in two places has several, read end to end in table order.
  let extent_of = by_event(extents, stream);
  let samples_of = |row: usize| extent_of.get(&i64::try_from(row).unwrap_or(-1));

  // Every event names its parent: words are children of a sentence, fixations of a word.
  let mut children: HashMap<i64, Vec<usize>> = HashMap::new();

  for (child, e) in events.iter().enumerate() {
    children.entry(e[event::PARENT]).or_default().push(child);
  }

  let children_of = |parent: usize, kind: EventKind| {
    children
      .get(&i64::try_from(parent).unwrap_or(-1))
      .into_iter()
      .flatten()
      .copied()
      .filter(move |&r| events[r][event::KIND] == kind.code())
  };

  // 4. The samples recorded while the sentence was read.
  match samples_of(row) {
    Some(found) => {
      let report = block_report(&recording, stream, &joined(&recording, found)?, &args);
      tracing::info!(target: TARGET, stream = stream_name, "{report}");
    }
    None => {
      tracing::warn!(target: TARGET, stream = stream_name, "no samples for this sentence (the source left them out)");
    }
  }

  // 5. The sentence's words, each with the samples of its fixations.
  let words: Vec<usize> = children_of(row, EventKind::Word).collect();
  let mut report = String::new();

  for (position, &word) in words.iter().enumerate() {
    let mut lengths = Vec::new();

    for fixation in children_of(word, EventKind::Fixation) {
      if let Some(found) = samples_of(fixation) {
        lengths.push(rows_of(&recording, found, channels)?);
      }
    }

    let text = text_of(&dataset, texts[word][event_text::WORD]);

    let detail = if lengths.is_empty() {
      "not fixated".to_owned()
    } else {
      let parts: Vec<String> = lengths.iter().map(ToString::to_string).collect();

      format!("{} fixation(s): {} samples", lengths.len(), parts.join(" + "))
    };

    // Writing into a `String` cannot fail.
    let _ = write!(report, "\n{position:>3}  {text:<16}{detail}");
  }

  tracing::info!(
    target: TARGET,
    stream = stream_name,
    words = words.len(),
    "words, each with its fixations' samples:{report}"
  );

  Ok(())
}

/// Logs one sentence of a dataset: its text, its samples in one stream, and each word's fixation samples.
#[derive(Debug, Parser)]
struct Arguments {
  /// The dataset and the log level.
  #[command(flatten)]
  common: Common,
  /// The recording's position in the dataset index, from 0.
  #[arg(long, default_value_t = 0)]
  recording: usize,
  /// The sentence's position among the recording's sentence events, from 0.
  #[arg(long, default_value_t = 0)]
  sentence: usize,
  /// The stream to show, by name [default: the dataset's one neural stream].
  #[arg(long)]
  stream: Option<String>,
  /// Channels in the table and the statistics, at least 1.
  #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u16).range(1..))]
  channels: u16,
  /// Sample rows in the table, at least 1.
  #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u16).range(1..))]
  rows: u16,
}

/// Each event's extents in `stream`, in table order.
fn by_event(extents: &[[i64; extent::WIDTH]], stream: usize) -> HashMap<i64, Vec<&[i64; extent::WIDTH]>> {
  let mut found: HashMap<i64, Vec<&[i64; extent::WIDTH]>> = HashMap::new();

  for e in extents
    .iter()
    .filter(|e| e[extent::STREAM] == i64::try_from(stream).unwrap_or(-1))
  {
    found.entry(e[extent::EVENT]).or_default().push(e);
  }

  found
}

/// How many sample rows an event's extents cover.
fn rows_of(recording: &Recording, extents: &[&[i64; extent::WIDTH]], channels: usize) -> Result<usize, Box<dyn Error>> {
  let mut rows = 0;

  for e in extents {
    rows += recording.extent_samples(e)?.len() / channels;
  }

  Ok(rows)
}

/// An event's samples over its extents, end to end in table order: in place for one extent, a copy for several.
fn joined<'a>(recording: &'a Recording, extents: &[&[i64; extent::WIDTH]]) -> Result<Cow<'a, [f32]>, Box<dyn Error>> {
  if let [one] = extents {
    return Ok(Cow::Borrowed(recording.extent_samples(one)?));
  }

  let pieces = extents
    .iter()
    .map(|e| recording.extent_samples(e))
    .collect::<Result<Vec<_>, _>>()?;

  Ok(Cow::Owned(pieces.concat()))
}

/// The text a content id names, or a placeholder when the event has none.
fn text_of(dataset: &Dataset, id: u64) -> &str {
  dataset.texts().get(ContentId(id)).map_or("(no text)", |(_, text)| text)
}

/// The report of a sentence's samples: their shape, a table of the first rows, each channel's statistics, and the
/// first channel as a sparkline.
fn block_report(recording: &Recording, stream: usize, samples: &[f32], args: &Arguments) -> String {
  let meta = &recording.streams()[stream].meta;
  let names: Vec<&str> = meta.montage.channels.iter().map(|c| c.name.as_str()).collect();
  let channels = names.len();
  let rows = samples.len() / channels;

  #[expect(clippy::cast_precision_loss, reason = "a sample count far below 2^52")]
  let seconds = rows as f64 / meta.rate_hz;

  let unit = meta
    .montage
    .channels
    .first()
    .map(|c| format!("{:?}", c.unit).to_lowercase());

  // `write!` into a `String` cannot fail, so its results are dropped throughout.
  let mut out = String::new();

  let _ = writeln!(
    out,
    "{} block: {rows} samples x {channels} channels at {} Hz = {seconds:.3} s ({})",
    meta.name,
    meta.rate_hz,
    unit.as_deref().unwrap_or("no unit")
  );

  // The first rows of the first channels, one row per time step.
  let shown = usize::from(args.channels).min(channels);
  let _ = write!(out, "{:>8}", "t (s)");

  for name in &names[..shown] {
    let _ = write!(out, "{name:>9}");
  }

  out.push('\n');

  for (row, values) in samples.chunks_exact(channels).take(args.rows.into()).enumerate() {
    #[expect(clippy::cast_precision_loss, reason = "a row index far below 2^52")]
    let _ = write!(out, "{:>8.3}", row as f64 / meta.rate_hz);

    for value in &values[..shown] {
      let _ = write!(out, "{value:>9.3}");
    }

    out.push('\n');
  }

  let _ = writeln!(
    out,
    "{:>8}  ({} more rows, {} more channels)",
    "...",
    rows.saturating_sub(args.rows.into()),
    channels - shown
  );

  let _ = writeln!(
    out,
    "\n{:<8}{:>10}{:>10}{:>10}{:>10}",
    "channel", "mean", "std", "min", "max"
  );

  for (channel, name) in names.iter().enumerate().take(shown) {
    let [mean, std, min, max] = channel_stats(samples, channels, channel);
    let _ = writeln!(out, "{name:<8}{mean:>10.3}{std:>10.3}{min:>10.3}{max:>10.3}");
  }

  let _ = write!(
    out,
    "\n{} over the sentence:\n{}",
    names[0],
    sparkline(samples, channels, 0)
  );

  out
}

/// One channel of time-major `samples`: every `channels`-th value from `channel` on, read in place.
fn channel_of(samples: &[f32], channels: usize, channel: usize) -> impl Iterator<Item = f32> + Clone {
  samples.iter().skip(channel).step_by(channels).copied()
}

/// Mean, standard deviation, minimum and maximum of one channel's finite samples; NaN when there are none.
///
/// Two passes over the samples in place: the mean, then the spread around it. The channel is never copied.
fn channel_stats(samples: &[f32], channels: usize, channel: usize) -> [f64; 4] {
  let finite = channel_of(samples, channels, channel)
    .map(f64::from)
    .filter(|v| v.is_finite());

  let (count, sum) = finite.clone().fold((0_usize, 0.0), |(n, sum), v| (n + 1, sum + v));

  if count == 0 {
    return [f64::NAN; 4];
  }

  #[expect(clippy::cast_precision_loss, reason = "a sample count far below 2^52")]
  let n = count as f64;

  let mean = sum / n;

  let (squares, min, max) = finite.fold(
    (0.0, f64::INFINITY, f64::NEG_INFINITY),
    |(squares, min, max): (f64, f64, f64), v| (squares + (v - mean).powi(2), min.min(v), max.max(v)),
  );

  [mean, (squares / n).sqrt(), min, max]
}

/// A sparkline's levels, lowest first.
const LEVELS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// The sparkline's width in characters: each one is the mean of an equal share of the sentence's samples.
const SPARK_WIDTH: usize = 72;

/// One channel as a line of block characters: each the mean of its share of the samples, scaled min to max.
///
/// The channel is read in place, one share after the other; only the line's own means are kept.
fn sparkline(samples: &[f32], channels: usize, channel: usize) -> String {
  let rows = channel_of(samples, channels, channel).count();
  let width = SPARK_WIDTH.min(rows).max(1);
  let mut column = channel_of(samples, channels, channel);

  // Share `i` is rows `i * rows / width .. (i + 1) * rows / width`: taken in order, they use the channel up exactly.
  let means: Vec<f32> = (0..width)
    .map(|i| {
      let share = (i + 1) * rows / width - i * rows / width;

      let (count, sum) = column
        .by_ref()
        .take(share)
        .filter(|v| v.is_finite())
        .fold((0_usize, 0.0), |(n, sum), v| (n + 1, sum + v));

      // No finite sample in the share (or no sample at all) gives NaN, drawn as a gap below.
      #[expect(clippy::cast_precision_loss, reason = "a share of a few hundred samples")]
      let mean = sum / count as f32;

      mean
    })
    .collect();

  let (low, high) = means
    .iter()
    .filter(|v| v.is_finite())
    .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
      (lo.min(v), hi.max(v))
    });

  means
    .iter()
    .map(|&v| {
      if !v.is_finite() {
        return ' ';
      }

      #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "a level in 0..8"
      )]
      let level = (((v - low) / (high - low).max(f32::EPSILON)) * (LEVELS.len() - 1) as f32).round() as usize;

      LEVELS[level.min(LEVELS.len() - 1)]
    })
    .collect()
}
