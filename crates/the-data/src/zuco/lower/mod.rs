//! Lowers one ZuCo file's L2 artifact into one THE-IR recording.
//!
//! The recording holds sentence EEG whole, fixation EEG as views into it where L2 found it there, eye tracking as a
//! stream, and sentences, words and fixations as events.
//!
//! ZuCo 1.0 and ZuCo 2.0 share the results-file schema, so one lowering serves both. The [`Corpus`] says which
//! dataset, adapter, EEG rate and montage a recording belongs to ([`crate::zuco1::ZUCO1`], [`crate::zuco2::ZUCO2`]).
//!
//! - Single-precision sample columns of L2 (ZuCo 1.0) are adopted as stream parts: the recording reuses their bytes
//!   and hashes.
//! - Double-precision ones (ZuCo 2.0) are rounded to the IR's `f32` and written. The rounding is counted among the
//!   omissions.
//! - Texts and word measures come from the small frame of value blocks alone.
//! - Every L2 content left out is counted, with its reason, in the recording's provenance.
//!
//! # Examples
//!
//! Parse a one-sentence file into L2, then lower it:
//!
//! ```
//! use the_data::zuco::lower_file;
//! use the_data::zuco::testing::{one_sentence, parsed, unit};
//! use the_data::zuco1::ZUCO1;
//!
//! let work = tempfile::tempdir()?;
//! let l2 = parsed(&ZUCO1, &one_sentence("Hello there", 2), work.path())?;
//!
//! let cancel = the_store::Cancel::new();
//! let (meta, _entries) = lower_file(&ZUCO1, &l2, &unit("resultsZAB_NR.mat"), &work.path().join("ir"), &cancel)?;
//! assert_eq!((meta.id.dataset.as_str(), meta.provenance.adapter.as_str()), ("zuco1", "the_data::zuco1"));
//! assert_eq!((meta.id.subject.as_str(), meta.id.task.as_str()), ("ZAB", "NR"));
//! assert_eq!(meta.streams[0].rate_hz, ZUCO1.eeg_rate_hz);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod events;
mod fields;
mod omissions;
mod plan;
mod streams;
#[cfg(test)]
mod tests;

use std::path::Path;

use the_adapter::{IngestError, Unit};
use the_ir::{
  EventKind, FeatureSpec, Provenance, RecordingId, RecordingMeta, RecordingWriter, SpanId, StreamId, SubjectId, TaskId,
};
use the_store::{Cancel, FileEntry};

use events::write_sentence;
use fields::{MEASURES, read_fields};
use omissions::{omissions, rounding_omissions, shifted_note};
use plan::Plan;
use streams::{scan_gaze, write_eeg, write_gaze};

use super::adapter::Corpus;
use super::l2::L2File;
use super::layout::{segment, sentence};

/// Lowers `l2`, the L2 artifact of results file `unit` of `corpus`, into a recording written in `dir`. Returns the
/// recording's description and the entries of the files it hashed.
///
/// The recording carries the corpus's dataset id, adapter, EEG rate and montage, and the unit's subject, task and
/// name. Every L2 content not lowered is listed, with a count and a reason, in the provenance's omissions.
///
/// A single-precision sample column is adopted as a stream part. When `l2` was opened from the store
/// ([`L2File::from_artifact`]) the part reuses the column's hash; else the IR writer hashes it. Only the small frame
/// of `l2`'s value blocks is decompressed.
///
/// `cancel` is polled every 16,384 fields-index rows, once per stream part or batch of converted samples, and once
/// per sentence.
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
  dir: &Path,
  cancel: &Cancel,
) -> Result<(RecordingMeta, Vec<FileEntry>), IngestError> {
  let polls = Polls {
    scan: cancel,
    streams: cancel,
    sentences: cancel,
  };

  lower_polling(corpus, l2, unit, dir, &polls)
}

// One flag per stage, so a test can fire each poll alone: the fields scan polls first, so one flag fired before the
// call never reaches the later polls, and a flag cannot be fired from inside the lowering.
/// The cancellation flag each stage of the lowering polls; [`lower_file`] gives every stage the same one.
struct Polls<'a> {
  /// Polled while the fields index is read.
  scan: &'a Cancel,
  /// Polled while the streams are written.
  streams: &'a Cancel,
  /// Polled once per sentence written.
  sentences: &'a Cancel,
}

/// [`lower_file`], each stage polling its own flag of `polls`.
fn lower_polling(
  corpus: &Corpus,
  l2: &L2File,
  unit: &Unit,
  dir: &Path,
  polls: &Polls<'_>,
) -> Result<(RecordingMeta, Vec<FileEntry>), IngestError> {
  let precision = l2.precision();
  let sentence_rows = l2.sentences();
  let plan = Plan::of(l2.segments());

  // Both only read the mapped L2, so they run side by side; the fields' error is the one reported when both fail,
  // as when the fields were read first.
  let (fields, gaze) = rayon::join(
    || read_fields(l2, sentence_rows.len(), polls.scan),
    || scan_gaze(l2, &plan),
  );

  let (fields, gaze) = (fields?, gaze?);

  let has_raw = |s: usize| {
    sentence_rows
      .get(s)
      .is_some_and(|r| r[sentence::HAS_RAW] == 1 && r[sentence::ROWS] > 0)
  };

  let orphans = plan.orphans(|s, w| {
    usize::try_from(s)
      .ok()
      .and_then(|s| fields.sentences.get(s))
      .is_some_and(|sentence| usize::try_from(w).is_ok_and(|w| w < sentence.words.len()))
  });

  let mut omissions = omissions(
    &fields,
    sentence_rows.len(),
    &plan,
    &has_raw,
    orphans,
    gaze.rate.is_none() && !plan.et.is_empty(),
    precision,
  );

  omissions.extend(rounding_omissions(
    sentence_rows,
    &plan,
    precision,
    gaze.rate.is_some().then_some(gaze.time_loss),
  ));

  let id = RecordingId {
    dataset: corpus.dataset.clone(),
    subject: SubjectId::new(unit.subject.clone()),
    session: None,
    task: TaskId::new(unit.task.clone().unwrap_or_default()),
    run: None,
    aggregate: false,
  };

  let provenance = Provenance {
    adapter: corpus.adapter.to_owned(),
    adapter_version: corpus.adapter_version,
    source: unit.name.clone(),
    omissions,
    notes: shifted_note(&plan.shifted),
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
  let mut streams = Streams::of(sentence_rows.len(), l2.segments().len());

  // One conversion buffer for every double run of the lowering: it holds a batch of runs, or one run when a run is
  // longer than a batch, and is reused from batch to batch.
  let mut scratch = Vec::new();

  write_eeg(
    &mut writer,
    corpus,
    l2,
    &plan,
    &mut streams,
    &mut scratch,
    polls.streams,
  )?;

  if let Some(rate) = gaze.rate {
    write_gaze(&mut writer, l2, &plan, rate, &mut streams, &mut scratch, polls.streams)?;
  }

  for (s, sentence) in fields.sentences.iter().enumerate() {
    polls.sentences.check()?;
    write_sentence(&mut writer, l2, &fields, &streams, &plan, s, sentence)?;
  }

  Ok(writer.finish()?)
}

/// The streams and spans events are placed in.
struct Streams {
  /// The `eeg` stream, when the file has EEG.
  eeg: Option<StreamId>,
  /// The `gaze` stream, when the tracker's rate could be measured.
  gaze: Option<StreamId>,
  /// Each sentence's EEG span, by sentence index.
  sentence_spans: Vec<Option<SpanId>>,
  /// Each own or prefix segment's EEG span, by segment row.
  segment_spans: Vec<Option<SpanId>>,
  /// Each segment's gaze span, by segment row.
  gaze_spans: Vec<Option<SpanId>>,
}

impl Streams {
  /// No stream yet, and no span for any of `sentences` sentences or `segments` segment rows.
  fn of(sentences: usize, segments: usize) -> Self {
    Self {
      eeg: None,
      gaze: None,
      sentence_spans: vec![None; sentences],
      segment_spans: vec![None; segments],
      gaze_spans: vec![None; segments],
    }
  }

  /// The EEG span of own or prefix segment row `r`, if it has one.
  fn segment_span(&self, r: usize) -> Option<SpanId> {
    self.segment_spans.get(r).copied().flatten()
  }

  /// The gaze span of segment row `r`, if it has one.
  fn gaze_span(&self, r: usize) -> Option<SpanId> {
    self.gaze_spans.get(r).copied().flatten()
  }
}

/// The count or offset in `column` of segment-table `row`, with [`NONE`](super::layout::NONE) (or any negative)
/// read as 0.
fn count(row: &[i64; segment::WIDTH], column: usize) -> u64 {
  u64::try_from(row[column]).unwrap_or(0)
}
