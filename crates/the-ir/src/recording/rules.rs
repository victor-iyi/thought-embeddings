//! The rules a writer enforces as it writes and a reader checks again on open.
//!
//! They cover stream names and rates, feature names, span order and extent bounds. The conversion to the tables'
//! i64 that both sides use is here too.

use std::collections::BTreeSet;
use std::path::Path;

use super::meta::{FeatureSpec, StreamMeta};
use crate::error::IrError;

/// Whether `name` can name a stream: non-empty and made of `[a-z0-9_]`, so it is a safe folder name everywhere.
fn is_safe_name(name: &str) -> bool {
  !name.is_empty()
    && name
      .chars()
      .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

/// Checks one stream's description as [`RecordingWriter::add_stream`](crate::RecordingWriter::add_stream) does.
///
/// `taken` says whether an earlier stream of the recording already has `name`; `channels` is the montage's channel
/// count. `dir` (the writer's or the artifact's directory) is named in the error.
///
/// # Errors
///
/// [`IrError::Invalid`] at `dir` for a repeated or unsafe name, a rate that is not finite and positive, or no
/// channels, checked in that order.
pub(super) fn check_stream(dir: &Path, name: &str, taken: bool, rate_hz: f64, channels: usize) -> Result<(), IrError> {
  if taken || !is_safe_name(name) {
    return Err(IrError::invalid(
      dir,
      format!("stream name {name:?} is repeated or not [a-z0-9_]+"),
    ));
  }

  if !(rate_hz.is_finite() && rate_hz > 0.0) {
    return Err(IrError::invalid(dir, format!("stream {name} has rate {rate_hz} Hz")));
  }

  if channels == 0 {
    return Err(IrError::invalid(dir, format!("stream {name} has no channels")));
  }

  Ok(())
}

/// Checks every stream of a description read from disk as the writer checked it when the stream was added.
///
/// `streams` are the streams of [`RECORDING_JSON`](crate::layout::RECORDING_JSON), in index order.
///
/// # Errors
///
/// [`IrError::Invalid`] at `dir` for the first stream [`check_stream`] refuses.
pub(super) fn check_stream_descriptions(dir: &Path, streams: &[StreamMeta]) -> Result<(), IrError> {
  let mut names = BTreeSet::new();

  for stream in streams {
    let taken = !names.insert(stream.name.as_str());
    check_stream(dir, &stream.name, taken, stream.rate_hz, stream.montage.channels.len())?;
  }

  Ok(())
}

/// Checks that every feature column has a name and no two share one.
///
/// # Errors
///
/// [`IrError::Invalid`] at `dir` for the first name that is empty or repeated.
pub(super) fn check_features(dir: &Path, features: &[FeatureSpec]) -> Result<(), IrError> {
  let mut seen = BTreeSet::new();

  for feature in features {
    if feature.name.is_empty() || !seen.insert(feature.name.as_str()) {
      return Err(IrError::invalid(
        dir,
        format!("feature name {:?} is empty or repeated", feature.name),
      ));
    }
  }

  Ok(())
}

/// Whether a span starting at row `start` of `part` follows the last span in (part, row) order.
///
/// `last` is the last span's part and end row (exclusive), or `None` before the stream's first span.
pub(super) fn follows(last: Option<(usize, u64)>, part: usize, start: u64) -> bool {
  last.is_none_or(|(last_part, end)| part > last_part || (part == last_part && start >= end))
}

/// Whether `duration` rows from `onset` lie inside a span of `rows` rows.
///
/// `onset` is counted from the span's start. The range must be non-empty, start no earlier than the span and end no
/// later, and its end must not overflow.
pub(super) fn fits_in(onset: i64, duration: i64, rows: i64) -> bool {
  onset >= 0 && duration > 0 && onset.checked_add(duration).is_some_and(|end| end <= rows)
}

// Row counts and indices of anything held in memory or on a 64-bit disk fit in i64.
/// `value` (a row count or an index) as an i64 table entry, saturating (unreachable in practice).
pub(super) fn to_i64(value: u64) -> i64 {
  i64::try_from(value).unwrap_or(i64::MAX)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_span_follows_only_at_or_after_the_last_end() {
    assert!(follows(None, 0, 0));
    assert!(follows(Some((0, 4)), 0, 4), "back to back");
    assert!(!follows(Some((0, 4)), 0, 3), "overlapping");
    assert!(follows(Some((0, 4)), 1, 0), "a later part starts anywhere");
    assert!(!follows(Some((1, 0)), 0, 9), "an earlier part never follows");
  }

  #[test]
  fn an_extent_fits_only_inside_its_span() {
    assert!(fits_in(0, 4, 4));
    assert!(fits_in(3, 1, 4));
    assert!(!fits_in(3, 2, 4));
    assert!(!fits_in(-1, 1, 4));
    assert!(!fits_in(0, 0, 4));
    assert!(!fits_in(i64::MAX, i64::MAX, i64::MAX), "overflow is no fit");
  }

  #[test]
  fn stream_names_are_lowercase_ascii_digits_and_underscores() {
    for name in ["eeg", "meg_2", "_", "0"] {
      assert!(is_safe_name(name), "{name:?}");
    }

    for name in ["", "EEG", "e-g", "e/g", "..", "é"] {
      assert!(!is_safe_name(name), "{name:?}");
    }
  }
}
