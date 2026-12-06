//! What every table and report of the CLI shares when it prints: one way to print JSON, byte counts in binary
//! units, and column clipping.

use std::io::{self, BufWriter, Write};

use serde::Serialize;

/// Prints `value` on stdout as one pretty-printed JSON document followed by a newline: what `--json` means for every
/// command.
///
/// The value is serialised straight into a buffered, locked stdout. So a large index is never held as a string or as
/// a `serde_json::Value` tree first.
///
/// # Errors
///
/// The serialisation or write failure. The caller returns it, so a `--json` run never prints nothing and exits 0.
pub(crate) fn emit<T: Serialize + ?Sized>(value: &T) -> serde_json::Result<()> {
  write_json(BufWriter::new(io::stdout().lock()), value)
}

/// Writes `value` to `out` as pretty-printed JSON and a newline, then flushes.
///
/// # Errors
///
/// The serialisation failure, or the write or flush failure as a JSON I/O error.
fn write_json<T: Serialize + ?Sized>(mut out: impl Write, value: &T) -> serde_json::Result<()> {
  serde_json::to_writer_pretty(&mut out, value)?;

  writeln!(out).and_then(|()| out.flush()).map_err(serde_json::Error::io)
}

/// A byte count in binary units with one decimal, truncated rather than rounded: `512 B`, `1.5 KiB`, `3.0 GiB`.
///
/// Truncation never overstates a size: the printed figure is at most the true one, and less than a tenth of the unit
/// below it. Counts of 1 PiB and more stay in TiB, so the unit never runs past the table.
pub(crate) fn human_bytes(bytes: u64) -> String {
  /// The units, each 1024 times the one before.
  const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];

  let mut unit = 0;

  while unit + 1 < UNITS.len() && bytes >> (10 * (unit + 1)) > 0 {
    unit += 1;
  }

  if unit == 0 {
    return format!("{bytes} B");
  }

  // Tenths of the unit, from the whole count: the remainder of every division counts, not only the last one.
  let tenths = (u128::from(bytes) * 10) >> (10 * unit);

  format!("{}.{} {}", tenths / 10, tenths % 10, UNITS[unit])
}

/// The first `width` characters of `text`: characters, not bytes, so a multi-byte character is never split.
pub(crate) fn clip(text: &str, width: usize) -> String {
  text.chars().take(width).collect()
}

/// The next step for a run that is not finished: where to see it, and how a stopped one continues.
///
/// # Examples
///
/// `the embed` and `the weights export` attach it; the test `unfinished_names_the_run_in_both_commands` shows it.
pub(crate) fn unfinished(run: &the::store::Key) -> String {
  let id = the::runs::pins::id(run);

  format!("`the runs show {id}` says where it stands; a stopped run continues with `the train resume {id}`")
}

#[cfg(test)]
mod tests {
  use proptest::prelude::*;

  use super::{clip, human_bytes, unfinished, write_json};

  #[test]
  fn unfinished_names_the_run_in_both_commands() {
    let run = the::store::Key::from_bytes([7; 32]);
    let hint = unfinished(&run);
    let id = the::runs::pins::id(&run);

    assert!(hint.contains(&format!("the runs show {id}")), "{hint}");
    assert!(hint.contains(&format!("the train resume {id}")), "{hint}");
  }

  #[test]
  fn json_is_pretty_printed_and_ends_with_one_newline() -> serde_json::Result<()> {
    let mut out = Vec::new();
    write_json(&mut out, &serde_json::json!({ "uploaded": 2 }))?;

    assert_eq!(String::from_utf8_lossy(&out), "{\n  \"uploaded\": 2\n}\n");

    Ok(())
  }

  #[test]
  fn a_value_that_cannot_be_json_is_an_error_and_not_an_empty_line() {
    // JSON object keys are strings; a tuple key cannot be one.
    let unprintable = std::collections::BTreeMap::from([((1, 2), 3)]);
    let mut out = Vec::new();

    assert!(write_json(&mut out, &unprintable).is_err());
  }

  #[test]
  fn a_stream_that_cannot_be_written_is_an_error() {
    /// A stream that refuses every byte, as a closed pipe does.
    struct Closed;

    impl std::io::Write for Closed {
      fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
        Err(std::io::ErrorKind::BrokenPipe.into())
      }

      fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
      }
    }

    assert!(write_json(Closed, &[1, 2, 3]).is_err());
  }

  #[test]
  fn bytes_are_human_readable() {
    assert_eq!(human_bytes(0), "0 B");
    assert_eq!(human_bytes(512), "512 B");
    assert_eq!(human_bytes(1023), "1023 B");
    assert_eq!(human_bytes(1024), "1.0 KiB");
    assert_eq!(human_bytes(1536), "1.5 KiB");
    assert_eq!(human_bytes(3 * 1024 * 1024 * 1024), "3.0 GiB");
    assert_eq!(human_bytes(1 << 50), "1024.0 TiB", "past TiB the unit stays");
    assert_eq!(human_bytes(u64::MAX), "16777215.9 TiB");
  }

  #[test]
  fn a_size_just_under_the_next_tenth_is_truncated_not_rounded() {
    // 1.0999... MiB: the remainder below one KiB still counts towards the tenth.
    assert_eq!(human_bytes(1024 * 1024 + 104_857), "1.0 MiB");
    assert_eq!(human_bytes(1024 * 1024 + 104_858), "1.1 MiB");
  }

  #[test]
  fn clip_counts_characters_not_bytes() {
    assert_eq!(clip("électrode", 3), "éle");
    assert_eq!(clip("ab", 10), "ab");
    assert_eq!(clip("", 4), "");
    assert_eq!(clip("abc", 0), "");
  }

  proptest! {
    #[test]
    fn the_printed_size_is_within_a_tenth_of_its_unit_below_the_true_one(bytes in any::<u64>()) {
      let printed = human_bytes(bytes);
      let (number, unit) = printed.split_once(' ').ok_or_else(|| TestCaseError::fail("a number and a unit"))?;

      let scale: u128 = match unit {
        "B" => 1,
        "KiB" => 1 << 10,
        "MiB" => 1 << 20,
        "GiB" => 1 << 30,
        "TiB" => 1 << 40,
        other => return Err(TestCaseError::fail(format!("unknown unit {other}"))),
      };

      // The printed figure in tenths of its unit: `1.5` is 15, and a plain byte count is ten times itself.
      let tenths: u128 = if scale == 1 {
        number.parse::<u128>().map_err(|e| TestCaseError::fail(e.to_string()))? * 10
      } else {
        let (whole, tenth) = number.split_once('.').ok_or_else(|| TestCaseError::fail("one decimal"))?;
        prop_assert_eq!(tenth.len(), 1);

        format!("{whole}{tenth}").parse().map_err(|e: std::num::ParseIntError| TestCaseError::fail(e.to_string()))?
      };

      let exact = u128::from(bytes) * 10;

      prop_assert!(tenths * scale <= exact, "{printed} overstates {bytes}");
      prop_assert!(exact < (tenths + 1) * scale, "{printed} understates {bytes} by a tenth or more");
      prop_assert!(unit == "TiB" || whole_part(number) < 1024, "{printed} should use a larger unit");
    }

    #[test]
    fn clip_is_a_prefix_of_at_most_width_characters(text in ".*", width in 0_usize..40) {
      let clipped = clip(&text, width);

      prop_assert!(text.starts_with(&clipped));
      prop_assert_eq!(clipped.chars().count(), width.min(text.chars().count()));
    }
  }

  /// The integer part of a printed number.
  fn whole_part(number: &str) -> u128 {
    number
      .split('.')
      .next()
      .and_then(|whole| whole.parse().ok())
      .unwrap_or(u128::MAX)
  }
}
