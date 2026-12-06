//! How a table writes a figure: a time, a size, a rate, a count, a date, and a figure that moved over the counted runs.

use crate::measure::{Throughput, to_f64};

/// A heap figure, or the span `low to high` it covered over the counted runs when they disagreed.
pub(super) fn spanned(low: u64, range: u64, show: fn(u64) -> String) -> String {
  if range == 0 {
    show(low)
  } else {
    format!("{} to {}", show(low), show(low.saturating_add(range)))
  }
}

/// `+` or `-`, for a change that is not zero.
pub(super) fn sign(change: i64) -> char {
  if change < 0 { '-' } else { '+' }
}

/// A percentage with one decimal below ten and none from ten up.
pub(super) fn percentage(percent: f64) -> String {
  if percent < 10.0 {
    format!("{percent:.1}%")
  } else {
    format!("{percent:.0}%")
  }
}

/// A figure with two decimals below ten and one from ten up: three or four digits either way.
fn digits(value: f64) -> String {
  if value < 10.0 {
    format!("{value:.2}")
  } else {
    format!("{value:.1}")
  }
}

/// `value` in the largest of `units` that keeps it at one or more; each unit is `step` times the one before.
fn scaled(mut value: f64, step: f64, units: &[&'static str]) -> (f64, &'static str) {
  let mut unit = units.first().copied().unwrap_or("");

  for &next in units.iter().skip(1) {
    if value < step {
      break;
    }

    value /= step;
    unit = next;
  }

  (value, unit)
}

/// A time in nanoseconds, in the unit that reads best: `118.2 ms`, `9.80 ms`, `1.23 µs`.
pub(crate) fn time(ns: f64) -> String {
  let (value, unit) = scaled(ns, 1000.0, &["ns", "µs", "ms", "s"]);

  format!("{} {unit}", digits(value))
}

/// A size in bytes, in binary units: `0 B`, `17.2 KiB`, `24.0 GiB`.
pub(crate) fn bytes(count: u64) -> String {
  if count < 1024 {
    return format!("{count} B");
  }

  let (value, unit) = scaled(to_f64(count), 1024.0, &["B", "KiB", "MiB", "GiB", "TiB"]);

  format!("{value:.1} {unit}")
}

/// A rate: bytes per second in binary units (`2.11 GiB/s`), or items per second in thousands (`312.5 K items/s`).
pub(crate) fn rate(throughput: Throughput, median_ns: f64) -> String {
  let per_second = throughput.per_second(median_ns);

  match throughput {
    Throughput::Bytes(_) => {
      let (value, unit) = scaled(per_second, 1024.0, &["B", "KiB", "MiB", "GiB", "TiB"]);

      format!("{} {unit}/s", digits(value))
    }
    Throughput::Items(_) => {
      let (value, unit) = scaled(per_second, 1000.0, &["", "K ", "M ", "G "]);

      format!("{} {unit}items/s", digits(value))
    }
  }
}

/// A count with a comma between every three digits: `1,204`.
pub(crate) fn count(count: u64) -> String {
  let digits = count.to_string();
  let mut out = String::with_capacity(digits.len() + digits.len() / 3);

  for (index, digit) in digits.chars().enumerate() {
    if index > 0 && (digits.len() - index).is_multiple_of(3) {
      out.push(',');
    }

    out.push(digit);
  }

  out
}

// The days-to-date arithmetic of the proleptic Gregorian calendar, counted from 1 March of year 0 so a leap day is
// the last day of its year.
/// The UTC date of a time in milliseconds since the Unix epoch, as `2026-11-10`.
pub(crate) fn date(unix_ms: u64) -> String {
  let days = unix_ms / 86_400_000 + 719_468;
  let (era, day_of_era) = (days / 146_097, days % 146_097);
  let year_of_era = (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
  let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
  let shifted_month = (5 * day_of_year + 2) / 153;
  let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;

  let month = if shifted_month < 10 {
    shifted_month + 3
  } else {
    shifted_month - 9
  };

  let year = year_of_era + era * 400 + u64::from(month <= 2);

  format!("{year:04}-{month:02}-{day:02}")
}
