//! Reads rows of the sample columns (sentence EEG, own segments, prefix slices, eye tracking) as bytes.

use the_adapter::IngestError;
use the_store::Npy;

use super::{L2File, to_usize};
use crate::zuco::layout::{self, EEG_CHANNELS, ET_CHANNELS};

impl L2File {
  /// Rows `start..start + rows` of sentence EEG ([`layout::EEG`]), as little-endian bytes of the file's
  /// [`precision`](Self::precision), time-major: 105 values per row.
  ///
  /// A sentence row gives `start` as its [`EEG_START`](layout::sentence::EEG_START), a slice's segment row as its
  /// [`START`](layout::segment::START). No rows give an empty slice.
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the rows lie outside the column.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco::layout::{EEG_CHANNELS, sentence};
  /// use the_data::zuco::testing::{one_sentence, parsed};
  /// use the_data::zuco1::ZUCO1;
  ///
  /// let work = tempfile::tempdir()?;
  /// let l2 = parsed(&ZUCO1, &one_sentence("Hi", 3), work.path())?;
  ///
  /// let row = l2.sentences()[0];
  /// let eeg = l2.eeg_bytes(row[sentence::EEG_START], row[sentence::ROWS])?;
  /// assert_eq!(eeg.len(), 3 * EEG_CHANNELS * 4, "three rows of 105 singles");
  /// assert!(l2.eeg_bytes(0, 4).is_err(), "the column has three rows");
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn eeg_bytes(&self, start: u64, rows: u64) -> Result<&[u8], IngestError> {
    self.rows(&self.eeg, EEG_CHANNELS, start, rows, layout::EEG)
  }

  /// Rows `start..start + rows` of own segment EEG ([`layout::EEG_OWN`]), as little-endian bytes of the file's
  /// precision, 105 values per row.
  ///
  /// An own segment's row gives `start` as its [`OWN_START`](layout::segment::OWN_START) and `rows` as its
  /// [`OWN_ROWS`](layout::segment::OWN_ROWS).
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the rows lie outside the column.
  pub fn eeg_own_bytes(&self, start: u64, rows: u64) -> Result<&[u8], IngestError> {
    self.rows(&self.eeg_own, EEG_CHANNELS, start, rows, layout::EEG_OWN)
  }

  /// Rows `start..start + rows` of whole prefix slices ([`layout::EEG_PREFIX`]), as little-endian bytes of the
  /// file's precision, 105 values per row.
  ///
  /// A prefix slice's row gives `start` as its [`PREFIX_START`](layout::segment::PREFIX_START). Its rows are its
  /// [`ROWS_IN`](layout::segment::ROWS_IN) plus its [`OWN_ROWS`](layout::segment::OWN_ROWS): head, then tail.
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the rows lie outside the column.
  pub fn eeg_prefix_bytes(&self, start: u64, rows: u64) -> Result<&[u8], IngestError> {
    self.rows(&self.eeg_prefix, EEG_CHANNELS, start, rows, layout::EEG_PREFIX)
  }

  /// Rows `start..start + rows` of eye tracking ([`layout::ET`]), as little-endian bytes of the file's precision, 4
  /// values per row: time in ms, gaze x, gaze y, pupil.
  ///
  /// A segment row with eye-tracking samples gives `start` as its [`ET_START`](layout::segment::ET_START) and `rows`
  /// as its [`ET_ROWS`](layout::segment::ET_ROWS).
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the rows lie outside the column.
  pub fn et_bytes(&self, start: u64, rows: u64) -> Result<&[u8], IngestError> {
    self.rows(&self.et, ET_CHANNELS, start, rows, layout::ET)
  }

  /// Rows `start..start + rows` of a `(n, width)` float column, as bytes; a layout error naming `name` if out of
  /// range.
  fn rows<'a>(
    &'a self,
    npy: &'a Npy,
    width: usize,
    start: u64,
    rows: u64,
    name: &str,
  ) -> Result<&'a [u8], IngestError> {
    let out_of_range = || self.layout(format!("{name} rows {start}+{rows} out of range"));
    let row_bytes = (width * self.precision.bytes()) as u64;
    let from = start.checked_mul(row_bytes).ok_or_else(out_of_range)?;

    let to = start
      .checked_add(rows)
      .and_then(|end| end.checked_mul(row_bytes))
      .ok_or_else(out_of_range)?;

    npy.data().get(to_usize(from)..to_usize(to)).ok_or_else(out_of_range)
  }
}
