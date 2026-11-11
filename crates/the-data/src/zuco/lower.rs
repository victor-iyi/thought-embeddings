//! Lowers one ZuCo file's L2 artifact into one THE-IR recording: sentence EEG whole, fixation EEG as views into it
//! where L2 found it there, eye tracking as a stream, and sentences, words and fixations as events.
//!
//! ZuCo 1.0 and ZuCo 2.0 share the results-file schema, so one lowering serves both; the [`Corpus`] says which
//! dataset, adapter, EEG rate and montage a recording belongs to ([`crate::zuco1::ZUCO1`], [`crate::zuco2::ZUCO2`]).
//! Single-precision sample columns of L2 (ZuCo 1.0) are adopted as stream parts, the recording reusing their bytes
//! and hashes; double-precision ones (ZuCo 2.0) are rounded to the IR's `f32` and written, the rounding counted among
//! the omissions. Texts and word measures come from the small frame of value blocks alone. Every L2 content left out
//! is counted, with its reason, in the recording's provenance.
//!
//! # Examples
//!
//! ```
//! # use the_adapter::mat::testing::{WriteOptions, write_mat};
//! # use the_adapter::mat::{Char, Data, Numeric, Struct, Value};
//! # let sentences = Value::Struct(Struct {
//! #   dims: [1, 1].into(),
//! #   fields: vec!["content".to_owned(), "rawData".to_owned()],
//! #   values: vec![
//! #     Value::Char(Char::from_text("Hello there")),
//! #     Value::Numeric(Numeric::new([105, 2], Data::F32(vec![0.5; 210]))),
//! #   ],
//! # });
//! # let bytes = write_mat(&[("sentenceData", &sentences)], WriteOptions::default())?;
//! # let work = tempfile::tempdir()?;
//! # let l2_dir = work.path().join("l2");
//! # the_data::zuco1::write_l2(std::io::Cursor::new(bytes), "resultsZAB_NR.mat".as_ref(), &l2_dir, &the_store::Cancel::new(), &mut |_| {})?;
//! use the_adapter::Unit;
//! use the_data::zuco::{L2File, lower_file};
//! use the_data::zuco1::ZUCO1;
//!
//! let unit = Unit {
//!   name: "resultsZAB_NR.mat".to_owned(),
//!   subject: "ZAB".to_owned(),
//!   session: None,
//!   task: Some("NR".to_owned()),
//!   files: vec!["resultsZAB_NR.mat".to_owned()],
//!   bytes: 0,
//! };
//! let l2 = L2File::open(&l2_dir)?;
//! let (meta, _entries) = lower_file(&ZUCO1, &l2, &unit, &[], &work.path().join("ir"), &the_store::Cancel::new())?;
//! assert_eq!((meta.id.dataset.as_str(), meta.provenance.adapter.as_str()), ("zuco1", "the_data::zuco1"));
//! assert_eq!(meta.streams[0].rate_hz, ZUCO1.eeg_rate_hz);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use the_adapter::mat::ArrayClass;
use the_adapter::samples::{Precision, RoundingLoss, rounding_loss, to_f32_le};
use the_adapter::{IngestError, Unit};
use the_ir::{
  ContentId, Event, EventId, EventKind, FeatureSpec, Level, Omission, Provenance, RecordingId, RecordingMeta,
  RecordingWriter, SpanId, StreamId, StreamKind,
};
use the_store::{Cancel, FileEntry};

use super::adapter::Corpus;
use super::l2::L2File;
use super::layout::{self, ET_CHANNELS, EtKind, SegmentKind, node, segment, sentence};

/// One per-word eye-tracking measure ZuCo supplies.
struct Measure {
  /// The field name under `sentenceData.word`, and the feature's name.
  name: &'static str,
  /// The feature's unit.
  unit: &'static str,
  /// What it measures.
  description: &'static str,
}

// Meanings as the ZuCo 1.0 descriptor defines them (ZuCo 2.0's results files hold the same fields); a field absent
// from a file's schema is not declared for it.
/// The word measures lowered as word features, in feature order.
const MEASURES: [Measure; 12] = [
  Measure {
    name: "nFixations",
    unit: "count",
    description: "number of fixations on the word",
  },
  Measure {
    name: "FFD",
    unit: "ms",
    description: "first fixation duration: the duration of the first fixation on the word",
  },
  Measure {
    name: "TRT",
    unit: "ms",
    description: "total reading time: the sum of all fixation durations on the word, regressions included",
  },
  Measure {
    name: "GD",
    unit: "ms",
    description: "gaze duration: the sum of the word's fixations in the first pass, before the eyes leave it",
  },
  Measure {
    name: "GPT",
    unit: "ms",
    description: "go-past time: the sum of fixations from first entering the word until the eyes move past it to \
      the right, regressions to earlier words included",
  },
  Measure {
    name: "SFD",
    unit: "ms",
    description: "single fixation duration: the duration of the word's fixation when it was fixated exactly once in \
      the first pass",
  },
  Measure {
    name: "meanPupilSize",
    unit: "arbitrary",
    description: "mean pupil size over all fixations on the word",
  },
  Measure {
    name: "FFD_pupilsize",
    unit: "arbitrary",
    description: "pupil size during the first fixation (FFD)",
  },
  Measure {
    name: "TRT_pupilsize",
    unit: "arbitrary",
    description: "mean pupil size over the fixations of the total reading time (TRT)",
  },
  Measure {
    name: "GD_pupilsize",
    unit: "arbitrary",
    description: "mean pupil size over the fixations of the gaze duration (GD)",
  },
  Measure {
    name: "GPT_pupilsize",
    unit: "arbitrary",
    description: "mean pupil size over the fixations of the go-past time (GPT)",
  },
  Measure {
    name: "SFD_pupilsize",
    unit: "arbitrary",
    description: "pupil size during the single fixation (SFD)",
  },
];

/// What the lowering does with the values of one path pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
  /// Lowered through the sample and segment tables (rawData, rawEEG, rawET and their containers).
  Samples,
  /// `sentenceData.content`.
  SentenceText,
  /// `sentenceData.word`.
  Words,
  /// `sentenceData.word.content`.
  WordText,
  /// A word measure, by index into [`MEASURES`].
  Measure(usize),
  /// Not lowered; the index into [`OMITTED`], or past its end for a pattern no group names.
  Omitted(usize),
}

/// A group of fields left in L2, with why.
struct Omitted {
  /// What a pattern must be (or start with) to belong.
  matches: fn(&str) -> bool,
  /// The group, as a reader sees it.
  what: &'static str,
  /// Why it is not lowered.
  reason: &'static str,
}

/// The frequency bands ZuCo names: theta, alpha, beta and gamma, each split in two.
const BANDS: [&str; 8] = ["t1", "t2", "a1", "a2", "b1", "b2", "g1", "g2"];

/// Whether word field `name` is a band power (`FFD_t1`, `TRT_g2_diff`): its last `_` part, after any `_diff`, is a
/// [`BANDS`] name.
fn band_power(name: &str) -> bool {
  let name = name.strip_suffix("_diff").unwrap_or(name);
  name.rsplit_once('_').is_some_and(|(_, band)| BANDS.contains(&band))
}

/// The groups of fields the lowering leaves in L2, each with its reason.
const OMITTED: [Omitted; 6] = [
  Omitted {
    matches: |p| p.strip_prefix("sentenceData.mean_").is_some(),
    what: "sentence band power (sentenceData.mean_*)",
    reason: "per-sentence EEG band power the ZuCo authors derived from rawData; recomputable from the eeg stream",
  },
  Omitted {
    matches: |p| p.strip_prefix("sentenceData.word.").is_some_and(band_power),
    what: "word band power (sentenceData.word.{FFD,TRT,GD,GPT,SFD}_{t,a,b,g}{1,2}[_diff])",
    reason: "per-word EEG band power the ZuCo authors derived from the fixation EEG; recomputable from the eeg stream",
  },
  Omitted {
    matches: |p| p == "sentenceData.word.fixPositions",
    what: "fixation order (sentenceData.word.fixPositions)",
    reason: "each of a word's fixations' position in the sentence's fixation sequence; fixation events keep the cell \
      order instead",
  },
  Omitted {
    matches: |p| p.starts_with("sentenceData.allFixations"),
    what: "sentence fixation sequence (sentenceData.allFixations)",
    reason: "every fixation of the sentence in reading order, with positions and durations",
  },
  Omitted {
    matches: |p| p == "sentenceData.wordbounds",
    what: "word boxes (sentenceData.wordbounds)",
    reason: "each word's bounding box on screen",
  },
  Omitted {
    matches: |p| p == "sentenceData.omissionRate",
    what: "omission rate (sentenceData.omissionRate)",
    reason: "the fraction of the sentence's words never fixated; recomputable from word and fixation events",
  },
];

/// What the lowering does with the values of path `pattern`: samples, text, words, a measure, or an omission.
fn role(pattern: &str) -> Role {
  match pattern {
    "sentenceData"
    | "sentenceData.rawData"
    | "sentenceData.word.rawEEG"
    | "sentenceData.word.rawEEG{}"
    | "sentenceData.word.rawET"
    | "sentenceData.word.rawET{}" => Role::Samples,
    "sentenceData.content" => Role::SentenceText,
    "sentenceData.word" => Role::Words,
    "sentenceData.word.content" => Role::WordText,
    _ => {
      if let Some(field) = pattern.strip_prefix("sentenceData.word.")
        && let Some(index) = MEASURES.iter().position(|m| m.name == field)
      {
        return Role::Measure(index);
      }

      Role::Omitted(
        OMITTED
          .iter()
          .position(|o| (o.matches)(pattern))
          .unwrap_or(OMITTED.len()),
      )
    }
  }
}

/// One word's text and measures, as the fields index holds them.
#[derive(Debug, Clone)]
struct Word {
  /// The word's `content`, or `None` when it is not char.
  text: Option<String>,
  /// Each measure's value, when the source holds a scalar (NaN included, bit for bit); `None` reads as NaN.
  measures: [Option<f32>; MEASURES.len()],
}

/// One sentence's text and words.
#[derive(Debug, Clone, Default)]
struct Sentence {
  /// The sentence's `content`, or `None` when it is not char.
  text: Option<String>,
  /// Its words, in struct-array order.
  words: Vec<Word>,
  /// Whether its `word` field is a struct array.
  word_struct: bool,
}

/// Everything read from `fields/` before any file is written.
struct Fields {
  /// Every sentence, by index.
  sentences: Vec<Sentence>,
  /// Measures whose pattern the file's schema has, by index into [`MEASURES`].
  measures: Vec<usize>,
  /// Values per group of [`OMITTED`], in its order.
  omitted: Vec<u64>,
  /// Values of patterns no group names, by pattern.
  unnamed: BTreeMap<String, u64>,
  /// Measure values with more than one element (not a scalar), left NaN.
  non_scalar: u64,
}

// Polled this often while scanning the fields index.
/// Fields-index rows between two cancellation checks.
const CANCEL_EVERY: usize = 1 << 14;

/// Reads the texts and measures of `sentences` sentences from the fields index of `l2`, counting every value it
/// skips; polls `cancel` every [`CANCEL_EVERY`] rows. Values of sentences past `sentences` are ignored.
fn read_fields(l2: &L2File, sentences: usize, cancel: &Cancel) -> Result<Fields, IngestError> {
  let roles: Vec<Role> = l2.patterns().iter().map(|p| role(p)).collect();

  let mut measures: Vec<usize> = roles
    .iter()
    .filter_map(|role| match role {
      Role::Measure(index) => Some(*index),
      _ => None,
    })
    .collect();

  measures.sort_unstable();
  measures.dedup();

  let mut fields = Fields {
    sentences: vec![Sentence::default(); sentences],
    measures,
    omitted: vec![0; OMITTED.len()],
    unnamed: BTreeMap::new(),
    non_scalar: 0,
  };

  let nodes = l2.nodes()?;
  let kinds = l2.kinds()?;

  for (index, (row, kinds)) in nodes.iter().zip(kinds).enumerate() {
    if index % CANCEL_EVERY == 0 {
      cancel.check()?;
    }

    let path = row[node::PATH] as usize;

    let role = *roles
      .get(path)
      .ok_or_else(|| l2.layout(format!("path id {path} out of range")))?;

    if let Role::Omitted(group) = role {
      match fields.omitted.get_mut(group) {
        Some(count) => *count += 1,
        None => *fields.unnamed.entry(l2.patterns()[path].clone()).or_default() += 1,
      }

      continue;
    }

    let Some(sentence) = fields.sentences.get_mut(row[node::SENTENCE] as usize) else {
      continue;
    };

    let element = row[node::ELEMENT] as usize;

    match role {
      Role::SentenceText => sentence.text = l2.text(row, *kinds)?,
      Role::Words if kinds[layout::kind::CLASS] == ArrayClass::Struct.code() => {
        let words = l2.dims_of(row)?.iter().map(|&d| d as usize).product();

        sentence.words = vec![
          Word {
            text: None,
            measures: [None; MEASURES.len()],
          };
          words
        ];

        sentence.word_struct = true;
      }
      Role::WordText => {
        if let Some(word) = sentence.words.get_mut(element) {
          word.text = l2.text(row, *kinds)?;
        }
      }
      Role::Measure(measure) => {
        let Some(word) = sentence.words.get_mut(element) else {
          continue;
        };

        match l2.scalar(row, *kinds)? {
          #[expect(clippy::cast_possible_truncation, reason = "features are stored as f32")]
          Some(value) => word.measures[measure] = Some(value as f32),
          None if l2.dims_of(row)?.iter().all(|&d| d > 0) && row[node::NDIMS] > 0 => fields.non_scalar += 1,
          None => {}
        }
      }
      Role::Words | Role::Samples | Role::Omitted(_) => {}
    }
  }

  Ok(fields)
}

/// `text` if it is a stimulus: not missing, not empty or whitespace once normalised ([`the_ir::normalize`]).
fn stimulus(text: Option<&String>) -> Option<&str> {
  text.map(String::as_str).filter(|t| !the_ir::normalize(t).is_empty())
}

/// The count or offset in `column` of segment-table `row`, with [`NONE`](layout::NONE) (or any negative) read as
/// 0.
fn count(row: &[i64; segment::WIDTH], column: usize) -> u64 {
  u64::try_from(row[column]).unwrap_or(0)
}

/// What one pass over the eye-tracking time column finds.
#[derive(Debug, Clone, Copy, Default)]
struct GazeScan {
  /// The tracker's rate: (rate in Hz, median step in ms, steps), or `None` when no segment has two samples or the
  /// median step is not positive and finite.
  rate: Option<(f64, f64, usize)>,
  /// What rounding the time column's doubles to `f32` changes; nothing for a single-precision file.
  time_loss: RoundingLoss,
}

/// Scans the time column of the eye-tracking segments `rows` once: measures the tracker's rate from the steps within
/// each segment (never across two) at full precision, and for a double-precision file what rounding each time to `f32`
/// loses.
fn scan_gaze(l2: &L2File, rows: &[&[i64; segment::WIDTH]], precision: Precision) -> Result<GazeScan, IngestError> {
  let samples: u64 = rows.iter().map(|row| count(row, segment::ET_ROWS)).sum();
  let mut steps = Vec::with_capacity(usize::try_from(samples).unwrap_or(0));
  let mut scan = GazeScan::default();
  let row_bytes = ET_CHANNELS * precision.bytes();

  for row in rows {
    let bytes = l2.et_bytes(count(row, segment::ET_START), count(row, segment::ET_ROWS))?;
    let mut previous = None;

    for sample in bytes.chunks_exact(row_bytes) {
      // The time column, at full precision: a double's step is not rounded before it is measured.
      let time = match precision {
        Precision::Single => f64::from(f32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]])),
        Precision::Double => {
          let time = &sample[..8];
          let lost = rounding_loss(time);
          scan.time_loss.changed += lost.changed;
          scan.time_loss.max_abs = scan.time_loss.max_abs.max(lost.max_abs);

          f64::from_le_bytes([time[0], time[1], time[2], time[3], time[4], time[5], time[6], time[7]])
        }
      };

      if let Some(previous) = previous {
        steps.push(time - previous);
      }

      previous = Some(time);
    }
  }

  if steps.is_empty() {
    return Ok(scan);
  }

  let middle = steps.len() / 2;
  let (_, &mut median, _) = steps.select_nth_unstable_by(middle, f64::total_cmp);
  scan.rate = (median.is_finite() && median > 0.0).then(|| (1000.0 / median, median, steps.len()));

  Ok(scan)
}

/// The eye tracker's four channels, in `rawET` row order: time (ms), gaze x and y (pixels) and pupil (arbitrary).
fn gaze_montage() -> the_ir::Montage {
  let channel = |name: &str, kind, unit| the_ir::Channel {
    name: name.to_owned(),
    kind,
    unit,
    position: None,
    orientation: None,
    status: the_ir::ChannelStatus::Good,
  };

  the_ir::Montage {
    name: "ZuCo eye tracking (rawET rows)".to_owned(),
    frame: None,
    provenance: None,
    positions_source: "eye-tracker channels have no electrode position".to_owned(),
    reference: None,
    channels: vec![
      channel("time", the_ir::ChannelKind::Time, the_ir::Unit::Millisecond),
      channel("gaze_x", the_ir::ChannelKind::GazeX, the_ir::Unit::Pixel),
      channel("gaze_y", the_ir::ChannelKind::GazeY, the_ir::Unit::Pixel),
      channel("pupil", the_ir::ChannelKind::Pupil, the_ir::Unit::Arbitrary),
    ],
  }
}

/// An ordinal or index `value` as a `u32`, saturating.
fn small(value: usize) -> u32 {
  u32::try_from(value).unwrap_or(u32::MAX)
}

/// Lowers `l2`, the L2 artifact of results file `unit` of `corpus`, into a recording written in `dir` (a store
/// producer's staging directory), polling `cancel` once per sentence; returns the description and the entries of the
/// files it hashed.
///
/// `entries` are the L2 artifact's manifest entries: the sample files adopted as stream parts reuse their hashes.
/// Every L2 content not lowered is listed, with a count and a reason, in the provenance's omissions.
///
/// # Arguments
///
/// * `corpus` - the corpus the file belongs to: the recording carries its dataset id, adapter, EEG rate and montage.
/// * `l2` - the unit's L2 artifact; only its small frame of value blocks is decompressed.
/// * `unit` - the results file it was parsed from: its subject, task and name go into the recording's id and
///   provenance.
/// * `entries` - the L2 artifact's manifest entries, so an adopted sample column reuses its hash instead of being
///   hashed again; an empty slice makes the writer hash every part.
/// * `dir` - the directory to write the recording into (a store producer's staging directory).
/// * `cancel` - polled every 16,384 fields-index rows and once per sentence.
///
/// # Returns
///
/// The recording's [`RecordingMeta`] and the manifest entries of the files it wrote.
///
/// # Errors
///
/// [`IngestError::Layout`] if the L2 tables do not hold together, [`IngestError::Ir`] if the IR refuses a write,
/// [`IngestError::Vendored`] if the montage does not parse, and a cancellation error (see
/// [`IngestError::is_cancelled`]) if `cancel` fires.
pub fn lower_file(
  corpus: &Corpus,
  l2: &L2File,
  unit: &Unit,
  entries: &[FileEntry],
  dir: &Path,
  cancel: &Cancel,
) -> Result<(RecordingMeta, Vec<FileEntry>), IngestError> {
  lower_polling(corpus, l2, unit, entries, dir, cancel, cancel)
}

/// The fixation slots of `segments` by (sentence, word): their segment rows, in cell order.
fn fixation_slots(segments: &[[i64; segment::WIDTH]]) -> BTreeMap<(i64, i64), Vec<usize>> {
  let mut slots: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();

  for (index, row) in segments.iter().enumerate() {
    slots
      .entry((row[segment::SENTENCE], row[segment::WORD]))
      .or_default()
      .push(index);
  }

  for rows in slots.values_mut() {
    rows.sort_by_key(|&r| segments[r][segment::CELL]);
  }

  slots
}

// Split from `lower_file` so a test can fire each poll alone: the fields scan polls first, so one flag fired before
// the call never reaches the per-sentence poll, and a flag cannot be fired from inside the lowering.
/// [`lower_file`], polling `scan` while reading the fields index and `sentences` once per sentence written.
fn lower_polling(
  corpus: &Corpus,
  l2: &L2File,
  unit: &Unit,
  entries: &[FileEntry],
  dir: &Path,
  scan: &Cancel,
  sentences: &Cancel,
) -> Result<(RecordingMeta, Vec<FileEntry>), IngestError> {
  let precision = l2.precision()?;
  let sentence_rows = l2.sentences()?;
  let segments = l2.segments()?;
  let fields = read_fields(l2, sentence_rows.len(), scan)?;

  let has_raw = |s: usize| {
    sentence_rows
      .get(s)
      .is_some_and(|r| r[sentence::HAS_RAW] == 1 && r[sentence::ROWS] > 0)
  };

  let et_kind = |row: &[i64; segment::WIDTH]| EtKind::from_code(row[segment::ET_KIND]);

  let slots = fixation_slots(segments);

  let orphans: usize = slots
    .iter()
    .filter(|((s, w), _)| {
      usize::try_from(*s)
        .ok()
        .and_then(|s| fields.sentences.get(s))
        .is_none_or(|sentence| usize::try_from(*w).map_or(true, |w| w >= sentence.words.len()))
    })
    .map(|(_, rows)| rows.len())
    .sum();

  let mut et_rows: Vec<usize> = (0..segments.len())
    .filter(|&r| et_kind(&segments[r]) == Some(EtKind::Samples))
    .collect();

  et_rows.sort_by_key(|&r| segments[r][segment::ET_START]);

  let gaze = scan_gaze(
    l2,
    &et_rows.iter().map(|&r| &segments[r]).collect::<Vec<_>>(),
    precision,
  )?;

  let gaze_rate = gaze.rate;

  let mut omissions = omissions(
    &fields,
    sentence_rows.len(),
    segments,
    &has_raw,
    orphans,
    gaze_rate.is_none() && !et_rows.is_empty(),
    precision,
  );

  let id = RecordingId {
    dataset: corpus.dataset.to_owned(),
    subject: unit.subject.clone(),
    session: None,
    task: unit.task.clone().unwrap_or_default(),
    run: None,
    aggregate: false,
  };

  omissions.extend(rounding_omissions(
    l2,
    precision,
    gaze_rate.is_some().then_some(gaze.time_loss),
  )?);

  let provenance = Provenance {
    adapter: corpus.adapter.to_owned(),
    adapter_version: corpus.adapter_version,
    source: unit.name.clone(),
    omissions,
    notes: shifted_note(segments),
  };

  let specs = fields
    .measures
    .iter()
    .map(|&m| FeatureSpec {
      name: MEASURES[m].name.to_owned(),
      event: EventKind::Word,
      unit: MEASURES[m].unit.to_owned(),
      description: MEASURES[m].description.to_owned(),
    })
    .collect();

  let mut writer = RecordingWriter::create(dir, id, the_ir::SignalForm::Segmented, provenance, specs)?;
  let mut streams = Streams::default();
  // One conversion buffer for every double run of the lowering; it grows to the longest span and stays.
  let mut scratch = Vec::new();
  write_eeg(&mut writer, corpus, l2, entries, precision, &mut streams, &mut scratch)?;

  if let Some(rate) = gaze_rate {
    write_gaze(
      &mut writer,
      l2,
      entries,
      &et_rows,
      rate,
      precision,
      &mut streams,
      &mut scratch,
    )?;
  }

  for (s, sentence) in fields.sentences.iter().enumerate() {
    sentences.check()?;

    let fixations = |w: usize| {
      slots.get(&(
        i64::try_from(s).unwrap_or(i64::MAX),
        i64::try_from(w).unwrap_or(i64::MAX),
      ))
    };

    write_sentence(&mut writer, l2, &fields, &streams, s, sentence, fixations)?;
  }

  Ok(writer.finish()?)
}

/// The L2 manifest entry of `name` among `entries`, so an adopted part reuses its hash; `None` if it has none.
fn entry<'a>(entries: &'a [FileEntry], name: &str) -> Option<&'a FileEntry> {
  entries.iter().find(|e| e.path == name)
}

/// The omissions a double-precision file's lowering adds: the values it rounds to single, and, with a gaze stream, the
/// gaze time values that rounding changes (`gaze`: what rounding the time column loses); none for a single-precision
/// file.
fn rounding_omissions(
  l2: &L2File,
  precision: Precision,
  gaze: Option<RoundingLoss>,
) -> Result<Vec<Omission>, IngestError> {
  let mut omissions = Vec::new();
  let (rounded, time_error) = rounded_values(l2, precision, gaze)?;

  if rounded > 0 {
    omissions.push(Omission {
      count: rounded,
      what: "IR stream values rounded to nearest single from the double samples of L2 (every lowered EEG value, a \
        prefix slice's head with its slice, and every gaze value): THE-IR streams are f32; the doubles are kept in L2"
        .to_owned(),
    });
  }

  if let Some((times, error)) = time_error.filter(|&(_, error)| error > 0.0) {
    // Named by its power-of-two bound (half the f32 step at the largest time), so recordings at the same magnitude
    // share one omission text and a summary over recordings stays one line per magnitude.
    let error = 2_f64.powf(error.log2().ceil());

    omissions.push(Omission {
      count: times,
      what: format!(
        "gaze time values (ms, the tracker's clock: millions of ms) whose single rounding loses precision: it errs \
         by up to {error} ms (an eye-tracker sample is 2 ms); the doubles are kept in L2"
      ),
    });
  }

  Ok(omissions)
}

/// Values the lowering rounds from double to single (none for a single-precision file, else every EEG value it lowers
/// and, with a gaze stream, every eye-tracking value), and with a gaze stream (`gaze`, what rounding its time column
/// loses) the time values whose rounding changes them, with the largest change in ms.
fn rounded_values(
  l2: &L2File,
  precision: Precision,
  gaze: Option<RoundingLoss>,
) -> Result<(u64, Option<(u64, f64)>), IngestError> {
  if precision == Precision::Single {
    return Ok((0, None));
  }

  let sentence_rows: u64 = l2
    .sentences()?
    .iter()
    .filter(|r| r[sentence::HAS_RAW] == 1)
    .map(|r| r[sentence::ROWS])
    .sum();

  let (mut segment_rows, mut et_rows) = (0, 0);

  for row in l2.segments()? {
    segment_rows += match SegmentKind::from_code(row[segment::KIND]) {
      Some(SegmentKind::Own) => count(row, segment::OWN_ROWS),
      Some(SegmentKind::PrefixSlice) => count(row, segment::ROWS_IN) + count(row, segment::OWN_ROWS),
      _ => 0,
    };

    if gaze.is_some() && EtKind::from_code(row[segment::ET_KIND]) == Some(EtKind::Samples) {
      et_rows += count(row, segment::ET_ROWS);
    }
  }

  let values = (sentence_rows + segment_rows) * layout::EEG_CHANNELS as u64 + et_rows * ET_CHANNELS as u64;

  Ok((values, gaze.map(|loss| (loss.changed, loss.max_abs))))
}

/// The spans of `rows` (start, count) of one L2 sample column, in order, as part of `stream`: the column adopted
/// whole as one part (reusing its hash from `entries`) when it is single, else each run rounded to `f32` through
/// `scratch` and appended.
fn add_spans(
  writer: &mut RecordingWriter,
  stream: StreamId,
  l2: &L2File,
  entries: &[FileEntry],
  (column, precision): (&str, Precision),
  rows: &[(u64, u64)],
  scratch: &mut Vec<f32>,
) -> Result<Vec<SpanId>, IngestError> {
  if precision == Precision::Single {
    let part = writer.adopt_part(stream, &l2.dir().join(column), entry(entries, column))?;

    return rows
      .iter()
      .map(|&(start, count)| Ok(writer.add_span(stream, part, start, count, None)?))
      .collect();
  }

  rows
    .iter()
    .map(|&(start, count)| {
      let bytes = match column {
        layout::EEG => l2.eeg_bytes(start, count)?,
        layout::EEG_OWN => l2.eeg_own_bytes(start, count)?,
        layout::EEG_PREFIX => l2.eeg_prefix_bytes(start, count)?,
        _ => l2.et_bytes(start, count)?,
      };

      to_f32_le(bytes, precision, scratch);

      Ok(writer.append_span(stream, scratch, None)?)
    })
    .collect()
}

/// Writes the `eeg` stream into `writer`: the sentence buffers, own segments and whole prefix slices of `l2`, each
/// L2 column a part ([`add_spans`]); records in `streams` the stream (if any EEG exists), each sentence's span and
/// each own or prefix segment's span. `scratch` converts double runs.
fn write_eeg(
  writer: &mut RecordingWriter,
  corpus: &Corpus,
  l2: &L2File,
  entries: &[FileEntry],
  precision: Precision,
  streams: &mut Streams,
  scratch: &mut Vec<f32>,
) -> Result<(), IngestError> {
  let sentence_rows = l2.sentences()?;
  let segments = l2.segments()?;
  let has_raw = |row: &[u64; sentence::WIDTH]| row[sentence::HAS_RAW] == 1 && row[sentence::ROWS] > 0;

  let of_kind = |kind: SegmentKind| {
    (0..segments.len()).filter(move |&r| SegmentKind::from_code(segments[r][segment::KIND]) == Some(kind))
  };

  let mut own: Vec<usize> = of_kind(SegmentKind::Own).collect();
  own.sort_by_key(|&r| segments[r][segment::OWN_START]);

  let mut prefix: Vec<usize> = of_kind(SegmentKind::PrefixSlice).collect();
  prefix.sort_by_key(|&r| segments[r][segment::PREFIX_START]);

  let any_raw = sentence_rows.iter().any(has_raw);
  streams.sentence_spans = vec![None; sentence_rows.len()];

  if !any_raw && own.is_empty() && prefix.is_empty() {
    return Ok(());
  }

  let eeg = writer.add_stream(
    "eeg",
    StreamKind::Neural,
    corpus.eeg_rate_hz,
    corpus.eeg_rate_source,
    (corpus.montage)()?,
  )?;

  // Spans of a part come in row order, and parts in order: buffers, own segments, then prefix slices.
  if any_raw {
    let raw: Vec<usize> = (0..sentence_rows.len())
      .filter(|&s| has_raw(&sentence_rows[s]))
      .collect();

    let runs: Vec<(u64, u64)> = raw
      .iter()
      .map(|&s| (sentence_rows[s][sentence::EEG_START], sentence_rows[s][sentence::ROWS]))
      .collect();

    for (s, span) in raw.into_iter().zip(add_spans(
      writer,
      eeg,
      l2,
      entries,
      (layout::EEG, precision),
      &runs,
      scratch,
    )?) {
      streams.sentence_spans[s] = Some(span);
    }
  }

  if !own.is_empty() {
    let runs: Vec<(u64, u64)> = own
      .iter()
      .map(|&r| {
        (
          count(&segments[r], segment::OWN_START),
          count(&segments[r], segment::OWN_ROWS),
        )
      })
      .collect();

    let spans = add_spans(writer, eeg, l2, entries, (layout::EEG_OWN, precision), &runs, scratch)?;
    streams.segment_spans.extend(own.iter().copied().zip(spans));
  }

  if !prefix.is_empty() {
    let runs: Vec<(u64, u64)> = prefix
      .iter()
      .map(|&r| {
        let row = &segments[r];

        (
          count(row, segment::PREFIX_START),
          count(row, segment::ROWS_IN) + count(row, segment::OWN_ROWS),
        )
      })
      .collect();

    let spans = add_spans(
      writer,
      eeg,
      l2,
      entries,
      (layout::EEG_PREFIX, precision),
      &runs,
      scratch,
    )?;

    streams.segment_spans.extend(prefix.iter().copied().zip(spans));
  }

  streams.eeg = Some(eeg);

  Ok(())
}

// L2 writes segments one after another, so an overlap would be new; it is reassembled into a written part rather
// than refused.
/// Writes the `gaze` stream into `writer` at `rate` (Hz, median step in ms, steps): `et.npy` of `l2` as one part
/// ([`add_spans`]), one span per segment row of `et_rows` (sorted by start); records the stream and each segment's
/// span in `streams`. A segment overlapping an earlier one is copied into a part of its own, converted through
/// `scratch`.
#[expect(
  clippy::too_many_arguments,
  reason = "one lowering's state, threaded through its steps"
)]
fn write_gaze(
  writer: &mut RecordingWriter,
  l2: &L2File,
  entries: &[FileEntry],
  et_rows: &[usize],
  (rate, median, steps): (f64, f64, usize),
  precision: Precision,
  streams: &mut Streams,
  scratch: &mut Vec<f32>,
) -> Result<(), IngestError> {
  let segments = l2.segments()?;
  let source = format!("measured: median step {median} ms over {steps} steps of the eye-tracking time column");
  let gaze = writer.add_stream("gaze", StreamKind::Gaze, rate, &source, gaze_montage())?;
  let mut end = 0;
  let (mut placed, mut overlapping) = (Vec::new(), Vec::new());

  for &r in et_rows {
    let row = &segments[r];
    let (start, rows) = (count(row, segment::ET_START), count(row, segment::ET_ROWS));

    if start < end {
      overlapping.push(r);
      continue;
    }

    placed.push((r, (start, rows)));
    end = start + rows;
  }

  let runs: Vec<(u64, u64)> = placed.iter().map(|&(_, run)| run).collect();
  let spans = add_spans(writer, gaze, l2, entries, (layout::ET, precision), &runs, scratch)?;
  streams.gaze_spans.extend(placed.iter().map(|&(r, _)| r).zip(spans));

  for r in overlapping {
    let row = &segments[r];

    to_f32_le(
      l2.et_bytes(count(row, segment::ET_START), count(row, segment::ET_ROWS))?,
      precision,
      scratch,
    );

    streams.gaze_spans.insert(r, writer.append_span(gaze, scratch, None)?);
  }

  streams.gaze = Some(gaze);

  Ok(())
}

/// The streams and spans events are placed in.
#[derive(Default)]
struct Streams {
  /// The `eeg` stream, when the file has EEG.
  eeg: Option<StreamId>,
  /// The `gaze` stream, when the tracker's rate could be measured.
  gaze: Option<StreamId>,
  /// Each sentence's EEG span, by sentence index.
  sentence_spans: Vec<Option<SpanId>>,
  /// Each own or prefix segment's EEG span, by segment row.
  segment_spans: HashMap<usize, SpanId>,
  /// Each segment's gaze span, by segment row.
  gaze_spans: HashMap<usize, SpanId>,
}

/// Writes sentence `s`'s event (with its EEG extent), then each of its words' events, measures and fixations;
/// `fixations` gives a word's fixation slots (segment rows, in cell order) by word index.
fn write_sentence<'a>(
  writer: &mut RecordingWriter,
  l2: &L2File,
  fields: &Fields,
  streams: &Streams,
  s: usize,
  sentence: &Sentence,
  fixations: impl Fn(usize) -> Option<&'a Vec<usize>>,
) -> Result<(), IngestError> {
  let segments = l2.segments()?;
  let sentence_rows = l2.sentences()?;

  let text = stimulus(sentence.text.as_ref())
    .map(|t| writer.text(Level::Sentence, t))
    .transpose()?;

  let event = writer.add_event(Event {
    text,
    ordinal: small(s),
    ..Event::new(EventKind::Sentence)
  })?;

  if let (Some(eeg), Some(span)) = (streams.eeg, streams.sentence_spans[s]) {
    let rows = sentence_rows[s][sentence::ROWS];
    writer.add_extent(event, eeg, span, 0, rows)?;
  }

  for (w, word) in sentence.words.iter().enumerate() {
    let word_id: Option<ContentId> = stimulus(word.text.as_ref())
      .map(|t| writer.text(Level::Word, t))
      .transpose()?;

    let word_event = writer.add_event(Event {
      parent: Some(event),
      text,
      word_index: Some(small(w)),
      word: word_id,
      ordinal: small(w),
      ..Event::new(EventKind::Word)
    })?;

    for (column, &measure) in fields.measures.iter().enumerate() {
      if let Some(value) = word.measures[measure] {
        writer.set_feature(word_event, column, value)?;
      }
    }

    for &r in fixations(w).map_or(&[][..], Vec::as_slice) {
      let row = &segments[r];

      let fixation = writer.add_event(Event {
        parent: Some(word_event),
        text,
        word_index: Some(small(w)),
        word: word_id,
        ordinal: u32::try_from(row[segment::CELL]).unwrap_or(u32::MAX),
        // ZuCo's fixations are measured by the EyeLink, synchronised to the EEG by EYE-EEG (error up to 2 ms).
        timing: the_ir::Timing::EyeTracker,
        ..Event::new(EventKind::Fixation)
      })?;

      place_fixation(writer, l2, streams, fixation, r, row, sentence_rows)?;
    }
  }

  Ok(())
}

/// Adds to event `fixation` the EEG extents of segment row `r` (a slice: one view into its buffer sentence's span; a
/// prefix slice: its head there and its tail in its own span; an own segment: its own span) and its gaze extent, if
/// the streams have them.
fn place_fixation(
  writer: &mut RecordingWriter,
  l2: &L2File,
  streams: &Streams,
  fixation: EventId,
  r: usize,
  row: &[i64; segment::WIDTH],
  sentence_rows: &[[u64; sentence::WIDTH]],
) -> Result<(), IngestError> {
  if let Some(eeg) = streams.eeg {
    match SegmentKind::from_code(row[segment::KIND]) {
      Some(kind @ (SegmentKind::Slice | SegmentKind::PrefixSlice)) => {
        let buffer = usize::try_from(row[segment::BUFFER]).unwrap_or(usize::MAX);

        let (Some(Some(span)), Some(buffer_row)) = (streams.sentence_spans.get(buffer), sentence_rows.get(buffer))
        else {
          return Err(l2.layout(format!("segment {r} slices sentence {buffer}, which has no EEG")));
        };

        let onset = count(row, segment::START)
          .checked_sub(buffer_row[sentence::EEG_START])
          .ok_or_else(|| l2.layout(format!("segment {r} starts before its buffer")))?;

        let head = count(row, segment::ROWS_IN);
        writer.add_extent(fixation, eeg, *span, onset, head)?;

        // A prefix slice's head is the end of its buffer (verified in L2), so it is placed there, where it was
        // recorded, and its tail in its own span, whose first rows repeat the head and are left unreferenced.
        if kind == SegmentKind::PrefixSlice {
          let own = *streams
            .segment_spans
            .get(&r)
            .ok_or_else(|| l2.layout(format!("segment {r} has no span")))?;

          let rows = writer
            .span_rows(eeg, own)
            .ok_or_else(|| l2.layout(format!("prefix slice {r}'s own span is not in the eeg stream")))?;

          let tail = rows
            .checked_sub(head)
            .filter(|&tail| tail > 0)
            .ok_or_else(|| l2.layout(format!("prefix slice {r} has no tail past its {head}-row head")))?;

          writer.add_extent(fixation, eeg, own, head, tail)?;
        }
      }
      Some(SegmentKind::Own) => {
        let span = *streams
          .segment_spans
          .get(&r)
          .ok_or_else(|| l2.layout(format!("segment {r} has no span")))?;

        let rows = writer.span_rows(eeg, span).unwrap_or(0);
        writer.add_extent(fixation, eeg, span, 0, rows)?;
      }
      Some(SegmentKind::Absent | SegmentKind::Other) | None => {}
    }
  }

  if let (Some(gaze), Some(&span)) = (streams.gaze, streams.gaze_spans.get(&r)) {
    let rows = writer.span_rows(gaze, span).unwrap_or(0);
    writer.add_extent(fixation, gaze, span, 0, rows)?;
  }

  Ok(())
}

/// A note on the fixation segments ZuCo stores in a neighbouring sentence's buffer (L2's alignment column), so a view
/// that pairs a sentence's text with EEG knows which sentences' fixations sit one buffer away; empty when none do.
fn shifted_note(segments: &[[i64; segment::WIDTH]]) -> Vec<String> {
  let shifted: Vec<(i64, i64)> = segments
    .iter()
    .filter(|row| matches!(row[segment::ALIGNMENT], -1 | 1))
    .map(|row| (row[segment::SENTENCE], row[segment::ALIGNMENT]))
    .collect();

  if shifted.is_empty() {
    return Vec::new();
  }

  let sentences: std::collections::BTreeSet<i64> = shifted.iter().map(|&(sentence, _)| sentence).collect();
  let next = shifted.iter().filter(|&&(_, alignment)| alignment == 1).count();
  let list: Vec<String> = sentences.iter().map(i64::to_string).collect();

  vec![format!(
    "{} fixation EEG segments lie in a neighbouring sentence's buffer as ZuCo stores them ({next} in the next one, \
     {} in the previous one), in {} sentences (ordinals {}): each fixation's EEG extent lies in that buffer's span (a \
     prefix slice's head there and its tail in a span of its own), while the sentence event keeps its own buffer, so \
     a view pairing these sentences' text with their own buffer must decide how to treat them",
    shifted.len(),
    shifted.len() - next,
    sentences.len(),
    list.join(", ")
  )]
}

/// Fixation slots whose EEG is not a sample matrix, whose eye tracking is not one, and whose eye tracking is one.
fn slot_kinds(segments: &[[i64; segment::WIDTH]]) -> (usize, usize, usize) {
  let eeg = |kind| {
    segments
      .iter()
      .filter(|r| SegmentKind::from_code(r[segment::KIND]) == Some(kind))
      .count()
  };

  let et = |kind| {
    segments
      .iter()
      .filter(|r| EtKind::from_code(r[segment::ET_KIND]) == Some(kind))
      .count()
  };

  (eeg(SegmentKind::Other), et(EtKind::Other), et(EtKind::Samples))
}

/// Every L2 content the recording leaves out, each as `<count> <what and why>`: the omitted field groups, then each
/// kind of value or slot the events cannot carry. `has_raw` says whether a sentence has EEG, `orphans` counts the
/// fixation slots outside any word, and `unmeasured_gaze` that the tracker's rate could not be measured. A count of
/// 0 is left out.
fn omissions(
  fields: &Fields,
  sentences: usize,
  segments: &[[i64; segment::WIDTH]],
  has_raw: &dyn Fn(usize) -> bool,
  orphans: usize,
  unmeasured_gaze: bool,
  precision: Precision,
) -> Vec<Omission> {
  let class = precision.class_name();
  let kept = "kept in L2";
  let mut out = Vec::new();

  for (group, &values) in OMITTED.iter().zip(&fields.omitted) {
    if values > 0 {
      out.push(Omission {
        count: values,
        what: format!("values of {} not lowered: {}; {kept}", group.what, group.reason),
      });
    }
  }

  for (pattern, values) in &fields.unnamed {
    out.push(Omission {
      count: *values,
      what: format!("values of {pattern} not lowered: this adapter version does not read it; {kept}"),
    });
  }

  let no_raw = (0..sentences).filter(|&s| !has_raw(s)).count();

  let no_text = fields
    .sentences
    .iter()
    .filter(|s| stimulus(s.text.as_ref()).is_none())
    .count();

  let no_words = fields.sentences.iter().filter(|s| !s.word_struct).count();

  let empty_words = fields
    .sentences
    .iter()
    .flat_map(|s| &s.words)
    .filter(|w| stimulus(w.text.as_ref()).is_none())
    .count();

  let (eeg_other, et_other, et_samples) = slot_kinds(segments);

  for (n, what) in [
    (
      no_raw,
      format!(
        "sentences whose rawData is not a 105 x T {class} matrix (a NaN placeholder, say): their sentence events \
         have no EEG extent; the value is kept in L2"
      )
      .as_str(),
    ),
    (
      no_text,
      "sentences whose content is missing, empty or whitespace: their events carry no text",
    ),
    (
      no_words,
      "sentences whose word field is not a struct array: they have no word or fixation events; the value is kept \
       in L2",
    ),
    (
      empty_words,
      "words whose content is missing, empty or whitespace: their word and fixation events carry no word id",
    ),
    (
      eeg_other,
      format!(
        "fixation EEG cells that are not a 105 x T {class} matrix (a NaN placeholder, say): their fixation events \
         have no EEG extent; the value is kept in L2"
      )
      .as_str(),
    ),
    (
      et_other,
      format!(
        "fixation eye-tracking cells that are not a 4 x T {class} matrix: their fixation events have no gaze \
         extent; the value is kept in L2"
      )
      .as_str(),
    ),
    (
      usize::try_from(fields.non_scalar).unwrap_or(usize::MAX),
      "word measure values with more than one element: left NaN; the value is kept in L2",
    ),
    (
      orphans,
      "fixation slots outside any word of the word struct array: no event; kept in L2",
    ),
    (
      if unmeasured_gaze { et_samples } else { 0 },
      "eye-tracking segments: no segment has two samples to measure the tracker's rate from, so no gaze stream; \
       kept in L2",
    ),
  ] {
    if n > 0 {
      out.push(Omission {
        count: n as u64,
        what: what.to_owned(),
      });
    }
  }

  out
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::zuco1::ZUCO1;

  #[test]
  fn band_power_fields_are_recognised_by_their_band_suffix_only() {
    for name in ["FFD_t1", "TRT_g2", "GD_a1_diff", "SFD_b2_diff", "GPT_t2"] {
      assert!(band_power(name), "{name} is a band power");
    }

    for name in [
      "FFD",
      "FFD_pupilsize",
      "nFixations",
      "TRT_x1",
      "t1",
      "FFD_t3",
      "FFD_t1_diff_diff",
    ] {
      assert!(!band_power(name), "{name} is not a band power");
    }
  }

  #[test]
  fn every_pattern_gets_the_role_its_name_gives_it() {
    let omitted = |what: &str| OMITTED.iter().position(|o| o.what.contains(what)).map(Role::Omitted);

    assert_eq!(role("sentenceData.rawData"), Role::Samples);
    assert_eq!(role("sentenceData.word.rawET{}"), Role::Samples);
    assert_eq!(role("sentenceData.content"), Role::SentenceText);
    assert_eq!(role("sentenceData.word"), Role::Words);
    assert_eq!(role("sentenceData.word.content"), Role::WordText);
    assert_eq!(role("sentenceData.word.nFixations"), Role::Measure(0));

    assert_eq!(
      role("sentenceData.word.SFD_pupilsize"),
      Role::Measure(MEASURES.len() - 1)
    );

    assert_eq!(Some(role("sentenceData.mean_t1")), omitted("sentence band power"));
    assert_eq!(Some(role("sentenceData.word.TRT_g2_diff")), omitted("word band power"));
    assert_eq!(Some(role("sentenceData.word.fixPositions")), omitted("fixation order"));

    assert_eq!(
      Some(role("sentenceData.allFixations.x")),
      omitted("sentence fixation sequence")
    );

    assert_eq!(Some(role("sentenceData.wordbounds")), omitted("word boxes"));
    assert_eq!(Some(role("sentenceData.omissionRate")), omitted("omission rate"));
    // A measure name outside `word`, and anything unknown, is an unnamed omission.
    assert_eq!(role("sentenceData.FFD"), Role::Omitted(OMITTED.len()));
    assert_eq!(role("sentenceData.word.newField"), Role::Omitted(OMITTED.len()));
  }

  #[test]
  fn a_whitespace_or_missing_text_is_no_stimulus() {
    let text = |s: &str| Some(s.to_owned());

    assert_eq!(stimulus(text("cat").as_ref()), Some("cat"));
    assert_eq!(stimulus(text(" \t ").as_ref()), None);
    assert_eq!(stimulus(text("").as_ref()), None);
    assert_eq!(stimulus(None), None);
  }

  #[test]
  fn the_shifted_note_counts_each_direction_and_lists_each_sentence_once() {
    let row = |sentence: i64, alignment: i64| {
      let mut row = [layout::NONE; segment::WIDTH];
      row[segment::SENTENCE] = sentence;
      row[segment::ALIGNMENT] = alignment;

      row
    };

    assert_eq!(
      shifted_note(&[row(0, 0), row(1, layout::ALIGNMENT_NONE)]),
      Vec::<String>::new()
    );

    let note = shifted_note(&[row(7, 1), row(7, 1), row(3, -1), row(4, 0)]);

    assert_eq!(note.len(), 1);
    assert!(note[0].starts_with("3 fixation EEG segments"), "{}", note[0]);

    assert!(
      note[0].contains("(2 in the next one, 1 in the previous one), in 2 sentences (ordinals 3, 7)"),
      "{}",
      note[0]
    );
  }

  /// What a unit test returns, so setup failures surface through `?`.
  type TestResult = Result<(), Box<dyn std::error::Error>>;

  /// Parses a two-sentence results file (each with rawData and one fixated word) into L2 under `work`.
  fn two_sentences(work: &Path) -> Result<L2File, Box<dyn std::error::Error>> {
    use the_adapter::mat::testing::{WriteOptions, write_mat};
    use the_adapter::mat::{Cell, Char, Data, Numeric, Struct, Value};

    // Distinct, exactly representable values, so no fixation can be found in a buffer it was not cut from.
    let samples = |rows: u16, seed: f32| {
      let data: Vec<f32> = (0..rows * 105).map(|i| seed + f32::from(i)).collect();
      Value::Numeric(Numeric::new([105, u32::from(rows)], Data::F32(data)))
    };

    let structure = |fields: &[&str], values: Vec<Value>| {
      Value::Struct(Struct {
        dims: [1, u32::try_from(values.len() / fields.len()).unwrap_or(0)].into(),
        fields: fields.iter().map(|&f| f.to_owned()).collect(),
        values,
      })
    };

    let sentence = |text: &str, seed: f32| {
      let words = structure(
        &["content", "rawEEG"],
        vec![
          Value::Char(Char::from_text(text)),
          Value::Cell(Cell {
            dims: [1, 1].into(),
            items: vec![samples(2, seed + 0.5)],
          }),
        ],
      );

      vec![Value::Char(Char::from_text(text)), samples(4, seed), words]
    };

    let value = structure(
      &["content", "rawData", "word"],
      [sentence("one", 0.0), sentence("two", 1000.0)].concat(),
    );

    let source = work.join("resultsZAA_NR.mat");

    std::fs::write(
      &source,
      write_mat(&[("sentenceData", &value)], WriteOptions::default())?,
    )?;

    let dir = work.join("l2");

    crate::zuco1::write_l2(
      std::fs::File::open(&source)?,
      &source,
      &dir,
      &Cancel::new(),
      &mut |_| {},
    )?;

    Ok(L2File::open(&dir)?)
  }

  /// The unit the two-sentence file stands for.
  fn unit() -> Unit {
    Unit {
      name: "resultsZAA_NR.mat".to_owned(),
      subject: "ZAA".to_owned(),
      session: None,
      task: Some("NR".to_owned()),
      files: vec!["resultsZAA_NR.mat".to_owned()],
      bytes: 0,
    }
  }

  /// A flag that has fired.
  fn fired() -> Cancel {
    let cancel = Cancel::new();
    cancel.cancel();

    cancel
  }

  #[test]
  fn the_fields_scan_alone_stops_on_a_fired_cancel() -> TestResult {
    let work = tempfile::tempdir()?;
    let l2 = two_sentences(work.path())?;

    assert_eq!(read_fields(&l2, 2, &Cancel::new())?.sentences.len(), 2);

    let Err(error) = read_fields(&l2, 2, &fired()) else {
      panic!("a fired cancel lets the scan finish");
    };

    assert!(error.is_cancelled(), "{error}");

    Ok(())
  }

  #[test]
  fn a_cancel_that_fires_after_the_scan_stops_the_sentence_writes_and_finishes_no_recording() -> TestResult {
    let work = tempfile::tempdir()?;
    let l2 = two_sentences(work.path())?;
    let (finished, cancelled) = (work.path().join("finished"), work.path().join("cancelled"));

    // Unfired, both polls let the lowering finish, so the refusal below is the per-sentence poll's alone.
    lower_polling(&ZUCO1, &l2, &unit(), &[], &finished, &Cancel::new(), &Cancel::new())?;
    assert!(finished.join(the_ir::layout::RECORDING_JSON).is_file());

    let Err(error) = lower_polling(&ZUCO1, &l2, &unit(), &[], &cancelled, &Cancel::new(), &fired()) else {
      panic!("a fired per-sentence cancel lets the lowering finish");
    };

    assert!(error.is_cancelled(), "{error}");

    assert!(
      !cancelled.join(the_ir::layout::RECORDING_JSON).exists(),
      "a cancelled lowering finishes no recording"
    );

    Ok(())
  }

  #[test]
  fn a_negative_count_or_offset_reads_as_zero() {
    let mut row = [layout::NONE; segment::WIDTH];
    row[segment::OWN_ROWS] = 5;

    assert_eq!(count(&row, segment::OWN_ROWS), 5);
    assert_eq!(count(&row, segment::OWN_START), 0);
  }
}
