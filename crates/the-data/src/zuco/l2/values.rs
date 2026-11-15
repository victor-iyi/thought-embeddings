//! Reads one value of the fields index: its bytes wherever its source keeps them, as text, or as a scalar.

use the_adapter::IngestError;
use the_adapter::mat::{ArrayClass, NumericClass, decode_utf16_le};

use super::L2File;
use crate::zuco::layout::{EtKind, SegmentKind, Source, kind, node, segment, sentence};

impl L2File {
  /// A leaf value's data bytes, borrowed from wherever its source keeps them, always one contiguous slice.
  ///
  /// Numbers are in the class's type (little-endian), logicals one byte each, chars UTF-16 code units. `row` and
  /// `kinds` are the value's rows of [`nodes`](Self::nodes) and [`kinds`](Self::kinds): the same index in both.
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the row names a source, block, sentence or segment that does not exist, a segment
  /// whose kind holds no samples, or one whose start or count is negative; as [`L2File::block`] for a block.
  ///
  /// # Examples
  ///
  /// A sentence's `rawData` is read from the sample column, not copied:
  ///
  /// ```
  /// use the_data::zuco::layout::{EEG_CHANNELS, RAW_DATA, node};
  /// use the_data::zuco::testing::{one_sentence, parsed};
  /// use the_data::zuco1::ZUCO1;
  ///
  /// let work = tempfile::tempdir()?;
  /// let l2 = parsed(&ZUCO1, &one_sentence("Hi", 3), work.path())?;
  ///
  /// let path = l2.patterns().iter().position(|p| p == RAW_DATA).ok_or("no rawData")?;
  /// let at = l2.nodes().iter().position(|row| row[node::PATH] as usize == path).ok_or("no value")?;
  /// let bytes = l2.value_bytes(&l2.nodes()[at], l2.kinds()[at])?;
  /// assert_eq!(bytes.len(), 3 * EEG_CHANNELS * 4, "three rows of 105 singles");
  /// assert_eq!(bytes, l2.eeg_bytes(0, 3)?);
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn value_bytes(&self, row: &[u32; node::WIDTH], kinds: [u8; kind::WIDTH]) -> Result<&[u8], IngestError> {
    let reference = row[node::REF];
    let source = Source::from_code(kinds[kind::SOURCE]).ok_or_else(|| self.layout("unknown source code".into()))?;

    let segment_row = || {
      self
        .segments()
        .get(reference as usize)
        .ok_or_else(|| self.layout(format!("segment {reference} out of range")))
    };

    match source {
      Source::None => Ok(&[]),
      Source::Block => self.block(reference),
      Source::Sentence => {
        let s = self
          .sentences()
          .get(reference as usize)
          .ok_or_else(|| self.layout(format!("sentence {reference} out of range")))?;

        self.eeg_bytes(s[sentence::EEG_START], s[sentence::ROWS])
      }
      Source::Segment => {
        let s = segment_row()?;
        let count = |column: usize| self.segment_count(reference, s, column);

        match SegmentKind::from_code(s[segment::KIND]) {
          Some(SegmentKind::Slice) => self.eeg_bytes(count(segment::START)?, count(segment::ROWS_IN)?),
          Some(SegmentKind::Own) => self.eeg_own_bytes(count(segment::OWN_START)?, count(segment::OWN_ROWS)?),
          Some(SegmentKind::PrefixSlice) => self.eeg_prefix_bytes(
            count(segment::PREFIX_START)?,
            count(segment::ROWS_IN)?.saturating_add(count(segment::OWN_ROWS)?),
          ),
          _ => Err(self.layout(format!("segment {reference} holds no samples"))),
        }
      }
      Source::Et => {
        let s = segment_row()?;

        if EtKind::from_code(s[segment::ET_KIND]) != Some(EtKind::Samples) {
          return Err(self.layout(format!("segment {reference} holds no eye tracking")));
        }

        let count = |column: usize| self.segment_count(reference, s, column);

        self.et_bytes(count(segment::ET_START)?, count(segment::ET_ROWS)?)
      }
    }
  }

  /// A char value as text (lone surrogates as U+FFFD), or `None` for a value of another class or a zero-byte `[]`.
  ///
  /// `row` and `kinds` are the value's rows, as [`value_bytes`](Self::value_bytes) takes them.
  ///
  /// # Errors
  ///
  /// As [`L2File::value_bytes`].
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco::testing::{parsed, scalar, structure, text};
  /// use the_data::zuco1::ZUCO1;
  ///
  /// let work = tempfile::tempdir()?;
  /// let sentences = structure(&["content", "omissionRate"], vec![vec![text("Hi"), scalar(0.5)]]);
  /// let l2 = parsed(&ZUCO1, &sentences, work.path())?;
  ///
  /// // Rows in file order: the root struct, then each field's value.
  /// let texts: Vec<Option<String>> =
  ///   l2.nodes().iter().zip(l2.kinds()).map(|(row, &kinds)| l2.text(row, kinds)).collect::<Result<_, _>>()?;
  /// assert_eq!(texts, [None, Some("Hi".to_owned()), None]);
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn text(&self, row: &[u32; node::WIDTH], kinds: [u8; kind::WIDTH]) -> Result<Option<String>, IngestError> {
    if kinds[kind::CLASS] != ArrayClass::Char.code() {
      return Ok(None);
    }

    let mut text = String::new();
    decode_utf16_le(self.value_bytes(row, kinds)?, &mut text);

    Ok(Some(text))
  }

  /// A real numeric or logical value of exactly one element, as `f64`; `None` for any other value.
  ///
  /// "Any other" is `[]`, `1 x 0`, a vector, a char, a container or a complex number. A logical reads as 0 or 1. A
  /// 64-bit integer beyond 2^53 rounds. `row` and `kinds` are the value's rows, as
  /// [`value_bytes`](Self::value_bytes) takes them.
  ///
  /// # Errors
  ///
  /// As [`L2File::value_bytes`], and [`IngestError::Layout`] if the bytes do not hold one element of the class.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco::testing::{double, parsed, scalar, structure, text};
  /// use the_data::zuco1::ZUCO1;
  ///
  /// let work = tempfile::tempdir()?;
  /// let fields = ["content", "omissionRate", "wordbounds"];
  /// let sentences = structure(&fields, vec![vec![text("Hi"), scalar(0.5), double([1, 2], vec![3.0, 4.0])]]);
  /// let l2 = parsed(&ZUCO1, &sentences, work.path())?;
  ///
  /// let scalars: Vec<Option<f64>> =
  ///   l2.nodes().iter().zip(l2.kinds()).map(|(row, &kinds)| l2.scalar(row, kinds)).collect::<Result<_, _>>()?;
  /// assert_eq!(scalars, [None, None, Some(0.5), None], "only the 1 x 1 double is a scalar");
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn scalar(&self, row: &[u32; node::WIDTH], kinds: [u8; kind::WIDTH]) -> Result<Option<f64>, IngestError> {
    let dims = self.dims_of(row)?;
    let single = row[node::NDIMS] > 0 && dims.iter().all(|&d| d == 1);

    let Some(class) = NumericClass::from_code(kinds[kind::CLASS]) else {
      return Ok(None);
    };

    if !single || kinds[kind::FLAGS] & kind::COMPLEX != 0 {
      return Ok(None);
    }

    let bytes = self.value_bytes(row, kinds)?;

    let wrong = || {
      self.layout(format!(
        "a scalar of path {} holds {} bytes",
        row[node::PATH],
        bytes.len()
      ))
    };

    if kinds[kind::FLAGS] & kind::LOGICAL != 0 {
      return bytes.first().map(|&b| Some(f64::from(b))).ok_or_else(wrong);
    }

    let value = match class {
      NumericClass::Double => bytes.try_into().map(f64::from_le_bytes).ok(),
      NumericClass::Single => bytes.try_into().map(|b| f64::from(f32::from_le_bytes(b))).ok(),
      NumericClass::Int8 => bytes.try_into().map(|b| f64::from(i8::from_le_bytes(b))).ok(),
      NumericClass::UInt8 => bytes.try_into().map(|b| f64::from(u8::from_le_bytes(b))).ok(),
      NumericClass::Int16 => bytes.try_into().map(|b| f64::from(i16::from_le_bytes(b))).ok(),
      NumericClass::UInt16 => bytes.try_into().map(|b| f64::from(u16::from_le_bytes(b))).ok(),
      NumericClass::Int32 => bytes.try_into().map(|b| f64::from(i32::from_le_bytes(b))).ok(),
      NumericClass::UInt32 => bytes.try_into().map(|b| f64::from(u32::from_le_bytes(b))).ok(),
      // 64-bit integers wider than 2^53 round; ZuCo stores none.
      #[expect(clippy::cast_precision_loss, reason = "an f64 view of a 64-bit integer")]
      NumericClass::Int64 => bytes.try_into().map(|b| i64::from_le_bytes(b) as f64).ok(),
      #[expect(clippy::cast_precision_loss, reason = "an f64 view of a 64-bit integer")]
      NumericClass::UInt64 => bytes.try_into().map(|b| u64::from_le_bytes(b) as f64).ok(),
    };

    value.map(Some).ok_or_else(wrong)
  }

  /// Column `column` of segment row `s` (segment `reference`) as a start or count; a [`IngestError::Layout`] when it
  /// is negative, as [`NONE`](crate::zuco::layout::NONE) is, since a sample-bearing segment must name where its
  /// samples are.
  fn segment_count(&self, reference: u32, s: &[i64; segment::WIDTH], column: usize) -> Result<u64, IngestError> {
    u64::try_from(s[column])
      .map_err(|_| self.layout(format!("segment {reference} has {} in column {column}", s[column])))
  }
}
