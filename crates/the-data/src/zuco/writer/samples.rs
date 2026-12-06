//! The sample side of the writer: the sample columns, the sentence buffers kept in memory, and the placement of each
//! fixation's EEG segment against them.

use std::path::{Path, PathBuf};

use the_adapter::IngestError;
use the_adapter::mat::{Data, Numeric};
use the_adapter::samples::Precision;
use the_store::{FileEntry, NpyWriter, StoreError};

use super::emit::Special;
use super::{L2Writer, signed};
use crate::zuco::dense;
use crate::zuco::layout::{ALIGNMENT_NONE, EEG_CHANNELS, ET_CHANNELS, EtKind, NONE, SegmentKind, Source, segment};
use crate::zuco::placement::{Bits, Placement, RowIndex, place_indexed};

/// One sample matrix's values, time-major, in the file's [`Precision`].
pub(super) enum Samples {
  /// `single` values.
  Single(Vec<f32>),
  /// `double` values.
  Double(Vec<f64>),
}

impl Samples {
  /// Values held.
  pub(super) fn len(&self) -> usize {
    match self {
      Self::Single(v) => v.len(),
      Self::Double(v) => v.len(),
    }
  }
}

/// A sentence buffer's [`RowIndex`], of the buffer's precision.
enum Rows {
  /// The index of `single` values.
  Single(RowIndex<f32>),
  /// The index of `double` values.
  Double(RowIndex<f64>),
}

impl Rows {
  /// Indexes `data`, rows of [`EEG_CHANNELS`] values.
  fn of(data: &Samples) -> Self {
    match data {
      Samples::Single(v) => Self::Single(RowIndex::of(v, EEG_CHANNELS)),
      Samples::Double(v) => Self::Double(RowIndex::of(v, EEG_CHANNELS)),
    }
  }
}

/// `buffer`, if it is sentence `wanted`'s.
fn of_sentence(buffer: Option<&Buffer>, wanted: Option<u32>) -> Option<&Buffer> {
  buffer.filter(|b| Some(b.sentence) == wanted)
}

/// Where `segment` lies in `buffers` (own, next, previous), each read through `values`, which gives a buffer's samples
/// and their index when they are of the segment's type.
fn placed<T: Bits>(
  segment: &[T],
  buffers: [Option<&Buffer>; 3],
  values: impl Fn(&Buffer) -> Option<(&[T], &RowIndex<T>)>,
) -> Placement {
  place_indexed(segment, &buffers.map(|buffer| buffer.and_then(&values)), EEG_CHANNELS)
}

/// A sample column being written, in the file's [`Precision`].
pub(super) enum Column {
  /// `f32` rows.
  Single(NpyWriter<f32>),
  /// `f64` rows.
  Double(NpyWriter<f64>),
}

impl Column {
  /// Starts the `(rows, channels)` column `relative` in `dir`.
  pub(super) fn create(dir: &Path, relative: &str, channels: usize, precision: Precision) -> Result<Self, StoreError> {
    let shape = [channels as u64];

    Ok(match precision {
      Precision::Single => Self::Single(NpyWriter::create(dir, relative, &shape)?),
      Precision::Double => Self::Double(NpyWriter::create(dir, relative, &shape)?),
    })
  }

  /// Appends `samples`; they are of the column's precision, as [`L2Writer::samples`] only admits those.
  fn write(&mut self, samples: &Samples) -> Result<(), StoreError> {
    match (self, samples) {
      (Self::Single(column), Samples::Single(data)) => column.write(data),
      (Self::Double(column), Samples::Double(data)) => column.write(data),
      _ => Err(StoreError::Npy {
        path: PathBuf::from("samples"),
        reason: "a sample matrix of the other precision".to_owned(),
      }),
    }
  }

  /// Finishes the column; returns its manifest entry.
  pub(super) fn finish(self) -> Result<FileEntry, StoreError> {
    match self {
      Self::Single(column) => column.finish(),
      Self::Double(column) => column.finish(),
    }
  }
}

/// A sentence's EEG rows, kept while its neighbours' segments are placed.
pub(super) struct Buffer {
  /// The sentence index.
  sentence: u32,
  /// Its first row in `samples/eeg.npy`.
  start: u64,
  /// Its samples, time-major (105 per row).
  pub(super) data: Samples,
  /// Its rows' first values, built once: every segment of three sentences is searched in this buffer.
  rows: Rows,
}

impl Buffer {
  /// Sentence `sentence`'s buffer of `data`, its first row at `start` in `samples/eeg.npy`, indexed.
  fn new(sentence: u32, start: u64, data: Samples) -> Self {
    let rows = Rows::of(&data);

    Self {
      sentence,
      start,
      data,
      rows,
    }
  }

  /// The samples and their index, when they are `single`.
  fn single(&self) -> Option<(&[f32], &RowIndex<f32>)> {
    match (&self.data, &self.rows) {
      (Samples::Single(v), Rows::Single(rows)) => Some((v, rows)),
      _ => None,
    }
  }

  /// The samples and their index, when they are `double`.
  fn double(&self) -> Option<(&[f64], &RowIndex<f64>)> {
    match (&self.data, &self.rows) {
      (Samples::Double(v), Rows::Double(rows)) => Some((v, rows)),
      _ => None,
    }
  }
}

/// A segment of the current or previous sentence waiting for the next sentence's buffer.
pub(super) struct Pending {
  /// The segment's row in the segment table.
  row: usize,
  /// Its samples, time-major (105 per row).
  data: Samples,
}

impl L2Writer {
  /// Writes a non-empty numeric array to a sample file if its pattern and shape say it belongs there; otherwise
  /// hands it back for a value block.
  ///
  /// A sentence's `rawData` goes to `samples/eeg.npy` at once; a fixation's EEG waits in `pending` to be placed; its
  /// eye tracking goes to `samples/et.npy` at once. `sentence`, `owner` and `cell` key the fixation slot (sentence,
  /// word, cell index); `id` is the value's fields-index row.
  pub(super) fn samples(
    &mut self,
    numeric: Numeric,
    special: Special,
    sentence: u32,
    owner: u32,
    cell: u32,
    id: u32,
  ) -> Result<Result<(Source, u32), Numeric>, IngestError> {
    let channels = match special {
      Special::Sentence | Special::Eeg => EEG_CHANNELS,
      Special::Et => ET_CHANNELS,
      Special::None => return Ok(Err(numeric)),
    };

    let shaped = numeric.imag.is_none() && numeric.dims.len() == 2 && numeric.dims[0] as usize == channels;

    let data = match (numeric.real, self.precision) {
      (Data::F32(data), Precision::Single) if shaped => Samples::Single(data),
      (Data::F64(data), Precision::Double) if shaped => Samples::Double(data),
      (real, _) => return Ok(Err(Numeric { real, ..numeric })),
    };

    let rows = (data.len() / channels) as u64;

    Ok(Ok(match special {
      Special::Sentence => {
        self.eeg.write(&data)?;

        self.current = Some(Buffer::new(sentence, self.eeg_rows, data));

        self.eeg_rows += rows;

        (Source::Sentence, sentence)
      }
      Special::Eeg => {
        let slot = self.slot(sentence, owner, cell);
        self.segments[slot][segment::EEG_NODE] = i64::from(id);
        self.segment_rows += rows;
        self.pending.push(Pending { row: slot, data });

        (Source::Segment, dense(slot))
      }
      Special::Et | Special::None => {
        let slot = self.slot(sentence, owner, cell);
        let entry = &mut self.segments[slot];
        entry[segment::ET_KIND] = EtKind::Samples as i64;
        entry[segment::ET_START] = signed(self.et_rows);
        entry[segment::ET_ROWS] = signed(rows);
        entry[segment::ET_NODE] = i64::from(id);
        self.et.write(&data)?;
        self.et_rows += rows;

        (Source::Et, dense(slot))
      }
    }))
  }

  /// Records a segment slot whose value is not a sample matrix (a NaN placeholder, say), as kind `other` with its
  /// fields-index row `id`; the slot is keyed by (`sentence`, `owner`, `cell`) as in [`samples`](Self::samples).
  pub(super) fn note_other(&mut self, special: Special, sentence: u32, owner: u32, cell: u32, id: u32) {
    match special {
      Special::Eeg => {
        let slot = self.slot(sentence, owner, cell);
        self.segments[slot][segment::KIND] = SegmentKind::Other as i64;
        self.segments[slot][segment::EEG_NODE] = i64::from(id);
      }
      Special::Et => {
        let slot = self.slot(sentence, owner, cell);
        self.segments[slot][segment::ET_KIND] = EtKind::Other as i64;
        self.segments[slot][segment::ET_NODE] = i64::from(id);
      }
      Special::Sentence | Special::None => {}
    }
  }

  /// The segment row of (`word`, `cell`) in the current sentence (`sentence`), created on first use with every
  /// column absent.
  fn slot(&mut self, sentence: u32, word: u32, cell: u32) -> usize {
    if let Some(&slot) = self.slots.get(&(word, cell)) {
      return slot;
    }

    let mut row = [NONE; segment::WIDTH];
    row[segment::SENTENCE] = i64::from(sentence);
    row[segment::WORD] = i64::from(word);
    row[segment::CELL] = i64::from(cell);
    row[segment::KIND] = SegmentKind::Absent as i64;
    row[segment::ROWS_IN] = 0;
    row[segment::OWN_ROWS] = 0;
    row[segment::ALIGNMENT] = ALIGNMENT_NONE;
    row[segment::ET_KIND] = EtKind::Absent as i64;
    row[segment::ET_ROWS] = 0;

    let slot = self.segments.len();
    self.segments.push(row);
    self.slots.insert((word, cell), slot);

    slot
  }

  /// Places sentence `index`'s `waiting` segments: its own buffer is `previous`, the next is `current`, the one before
  /// `older`.
  pub(super) fn place_all(&mut self, waiting: Vec<Pending>, index: u32) -> Result<(), IngestError> {
    if waiting.is_empty() {
      return Ok(());
    }

    let (own, next, before) = (self.previous.take(), self.current.take(), self.older.take());
    let result = self.place_with(waiting, index, [own.as_ref(), next.as_ref(), before.as_ref()]);
    (self.previous, self.current, self.older) = (own, next, before);

    result
  }

  /// Places the `waiting` segments of sentence `index` in `buffers` (own, next, previous, each ignored unless it
  /// really is that sentence's), writing what no buffer holds: an own segment to `eeg_own`, a prefix slice whole to
  /// `eeg_prefix`.
  pub(super) fn place_with(
    &mut self,
    waiting: Vec<Pending>,
    index: u32,
    buffers: [Option<&Buffer>; 3],
  ) -> Result<(), IngestError> {
    // A buffer counts only if it really is sentence i, i + 1 or i - 1 (a sentence without rawData has none).
    let [own, next, before] = buffers;

    let buffers = [
      of_sentence(own, Some(index)),
      of_sentence(next, index.checked_add(1)),
      of_sentence(before, index.checked_sub(1)),
    ];

    // One segment at a time: a search walks one word per buffer row through its index, too little to pay for a
    // hand-off to another thread.
    for Pending { row, data } in waiting {
      let rows = data.len() / EEG_CHANNELS;

      let placement = match &data {
        Samples::Single(segment) => placed(segment, buffers, Buffer::single),
        Samples::Double(segment) => placed(segment, buffers, Buffer::double),
      };

      let (found, start, rows_in) = match placement {
        Placement::Slice { buffer, start } => (buffers[buffer], start, rows),
        Placement::PrefixSlice { buffer, start, rows_in } => (buffers[buffer], start, rows_in),
        Placement::Own => (None, 0, 0),
      };

      let entry = &mut self.segments[row];

      if let Some(found) = found {
        let alignment = i64::from(found.sentence) - i64::from(index);

        entry[segment::KIND] = if rows_in == rows {
          SegmentKind::Slice
        } else {
          SegmentKind::PrefixSlice
        } as i64;

        entry[segment::BUFFER] = i64::from(found.sentence);
        entry[segment::START] = signed(found.start + start as u64);
        entry[segment::ROWS_IN] = signed(rows_in as u64);
        entry[segment::ALIGNMENT] = alignment;

        if alignment != 0 {
          let shifted = self.shifted.entry(alignment).or_default();

          if shifted.last() != Some(&u64::from(index)) {
            shifted.push(u64::from(index));
          }
        }
      } else {
        entry[segment::KIND] = SegmentKind::Own as i64;
      }

      // A slice stores nothing; an own segment goes to `eeg_own`, a prefix slice whole (head included) to `eeg_prefix`.
      if rows_in < rows {
        entry[segment::OWN_ROWS] = signed((rows - rows_in) as u64);

        if rows_in == 0 {
          entry[segment::OWN_START] = signed(self.own_rows);
          self.own.write(&data)?;
          self.own_rows += rows as u64;
        } else {
          entry[segment::PREFIX_START] = signed(self.prefix_rows);
          self.prefix.write(&data)?;
          self.prefix_rows += rows as u64;
        }
      }
    }

    Ok(())
  }
}
