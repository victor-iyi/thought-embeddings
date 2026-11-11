//! One sentence of a real dataset, logged: its text, the signal recorded while it was read, and each word with the
//! samples of its fixations.
//!
//! It opens the dataset pinned in the default store (`the ingest build --dataset <id>` made it) and reads only
//! THE-IR, so it never names a dataset's format: any dataset with sentence events works, and `--stream` picks the
//! recording's first stream of a kind (`neural` is the EEG or MEG). Every sample is a slice of a memory-mapped part;
//! nothing is copied. Everything goes through `the::telemetry`, as the `the` binary's own output does, so `THE_LOG`,
//! `-v` and `-q` apply.
//!
//! What it logs: the sentence's text; the block's shape, rate and duration; the first rows of the first channels as a
//! table; per-channel mean, standard deviation and range; one channel as a sparkline over the sentence; then every
//! word with its fixations and how many samples they cover.
//!
//! `cargo run --release -p the --example sentence_eeg -- --help` lists every argument and the values each accepts;
//! for example `-- --dataset zuco2 --recording 3 --sentence 7 --stream gaze`.

use std::borrow::Cow;
use std::collections::HashMap;
use std::error::Error;
use std::fmt::Write as _;

use clap::builder::PossibleValuesParser;
use clap::{ArgAction, Parser, ValueEnum};
use the::ir::layout::{event, event_text, extent};
use the::ir::{ContentId, Dataset, EventKind, Recording, StreamKind};
use the::store::Store;
use the::telemetry::{self, Options, Verbosity};

// The default filters show the workspace's own targets at info and dependencies at warn; an example's module path is
// its file name, so its events name a workspace target to be shown like a library crate's.
/// The `tracing` target of every event here.
const TARGET: &str = "the::example";

/// A sparkline's levels, lowest first.
const LEVELS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// The sparkline's width in characters: each one is the mean of an equal share of the sentence's samples.
const SPARK_WIDTH: usize = 72;

/// What a stream carries: the closed set of THE-IR's stream kinds, as `--stream` accepts them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Kind {
  /// Brain activity: EEG, MEG, iEEG.
  Neural,
  /// Eye tracking.
  Gaze,
  /// Sound: the stimulus waveform or its envelope.
  Audio,
  /// Anything else recorded alongside.
  Auxiliary,
}

impl From<Kind> for StreamKind {
  fn from(kind: Kind) -> Self {
    match kind {
      Kind::Neural => Self::Neural,
      Kind::Gaze => Self::Gaze,
      Kind::Audio => Self::Audio,
      Kind::Auxiliary => Self::Auxiliary,
    }
  }
}

/// Logs one sentence of a pinned dataset: its text, its samples in one stream, and each word's fixation samples.
#[derive(Debug, Parser)]
struct Arguments {
  /// The dataset: one with an adapter, built and pinned in the default store (`the ingest build --dataset <id>`).
  #[arg(long, default_value = the::data::DEFAULT, value_parser = PossibleValuesParser::new(the::data::IMPLEMENTED))]
  dataset: String,
  /// The recording's position in the dataset index, from 0.
  #[arg(long, default_value_t = 0)]
  recording: usize,
  /// The sentence's position among the recording's sentence events, from 0.
  #[arg(long, default_value_t = 0)]
  sentence: usize,
  /// The kind of stream to show; the recording's first stream of that kind.
  #[arg(long, value_enum, default_value_t = Kind::Neural)]
  stream: Kind,
  /// Channels in the table and the statistics, at least 1.
  #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u16).range(1..))]
  channels: u16,
  /// Sample rows in the table, at least 1.
  #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u16).range(1..))]
  rows: u16,
  /// More detail (`-v` debug, `-vv` trace); `THE_LOG` overrides it.
  #[arg(short, long, action = ArgAction::Count, conflicts_with = "quiet")]
  verbose: u8,
  /// Warnings and errors only; `THE_LOG` overrides it.
  #[arg(short, long)]
  quiet: bool,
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

/// The sample rows an event's extents cover.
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

/// Mean, standard deviation, minimum and maximum of one channel's finite samples; NaN when there are none.
fn channel_stats(samples: &[f32], channels: usize, channel: usize) -> [f64; 4] {
  let values: Vec<f64> = samples
    .iter()
    .skip(channel)
    .step_by(channels)
    .map(|&v| f64::from(v))
    .filter(|v| v.is_finite())
    .collect();

  if values.is_empty() {
    return [f64::NAN; 4];
  }

  #[expect(clippy::cast_precision_loss, reason = "a sample count far below 2^52")]
  let n = values.len() as f64;

  let mean = values.iter().sum::<f64>() / n;
  let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
  let min = values.iter().copied().fold(f64::INFINITY, f64::min);
  let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);

  [mean, variance.sqrt(), min, max]
}

/// One channel as a line of block characters: each the mean of its share of the samples, scaled min to max.
fn sparkline(samples: &[f32], channels: usize, channel: usize) -> String {
  let column: Vec<f32> = samples.iter().skip(channel).step_by(channels).copied().collect();
  let width = SPARK_WIDTH.min(column.len()).max(1);

  let means: Vec<f32> = (0..width)
    .map(|i| {
      let bin = &column[i * column.len() / width..(i + 1) * column.len() / width];
      let finite: Vec<f32> = bin.iter().copied().filter(|v| v.is_finite()).collect();

      #[expect(clippy::cast_precision_loss, reason = "a bin of a few hundred samples")]
      let mean = finite.iter().sum::<f32>() / finite.len() as f32;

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

/// The sentence's block: shape, a table of its first rows, per-channel statistics and a sparkline, one line each.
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

fn main() -> Result<(), Box<dyn Error>> {
  let args = Arguments::parse();

  // Held until `main` returns: dropping it flushes the logs.
  let _guard = telemetry::init(Options {
    verbosity: Verbosity::from_flags(args.quiet, args.verbose),
    ..Options::default()
  })?;

  let store = Store::open(the::store::default_root()?)?;

  let (_, dataset) = the::ingest::pinned_dataset(&store, &args.dataset)?.ok_or_else(|| {
    format!(
      "no pinned {0} in this store: run `the ingest build --dataset {0}`",
      args.dataset
    )
  })?;

  let entries = &dataset.index().recordings;

  let entry = entries
    .get(args.recording)
    .ok_or_else(|| format!("--recording {} is past the last of {}", args.recording, entries.len()))?;

  let recording = dataset.recording(&store, entry)?;
  let kind = StreamKind::from(args.stream);

  let stream = recording
    .streams()
    .iter()
    .position(|s| s.meta.kind == kind)
    .ok_or_else(|| format!("{} {} has no {kind:?} stream", entry.id.subject, entry.id.task))?;

  let stream_name = recording.streams()[stream].meta.name.as_str();

  let events = recording.events()?;
  let texts = recording.event_texts()?;
  let extents = recording.extents()?;

  // The sentence: the n-th sentence event, wherever it sits in the table.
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

  // One pass over each table instead of a scan per word: every event's extents in the stream (normally one; a segment
  // stored in two places is several, read end to end in table order), and every event's children (words are children
  // of a sentence, fixations of a word), in event order.
  let extent_of = by_event(extents, stream);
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

  let samples_of = |row: usize| extent_of.get(&i64::try_from(row).unwrap_or(-1));

  match samples_of(row) {
    Some(found) => {
      let report = block_report(&recording, stream, &joined(&recording, found)?, &args);
      tracing::info!(target: TARGET, stream = stream_name, "{report}");
    }
    None => {
      tracing::warn!(target: TARGET, stream = stream_name, "no samples for this sentence (the source left them out)");
    }
  }

  let channels = recording.streams()[stream].meta.montage.channels.len();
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
