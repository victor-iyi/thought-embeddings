//! What a run prints: one table with a row per benchmark, or the same as JSON.
//!
//! The table has a line for the machine, a header, the rows, then a short legend and one line saying where the report
//! was saved and what it was compared with. Every column is left-aligned and as wide as its longest cell.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

use serde::Serialize;
use the::store::Key;

use crate::alloc::Heap;
use crate::error::BenchError;
use crate::machine::Machine;
use crate::measure::{Throughput, to_f64};
use crate::report::{Baseline, Delta, PIN, Report, Verdict};
use crate::run::{Record, Run};
use crate::suite::Measurement;

/// What a cell shows when its figure does not apply to the row.
const NONE: &str = "-";

/// What a heap cell shows when the process does not count allocations.
const NOT_AVAILABLE: &str = "n/a";

/// The gap between two columns.
const GAP: &str = "   ";

// A suite that skipped everything (the corpus suite without a dataset, say) has said why in its notes; a table with
// no rows, a legend and a footer around them would only bury that.
/// The table for `run`, ending in a newline; just the suite's notes when nothing was measured.
pub(crate) fn render(run: &Run) -> String {
  let report = &run.report;

  if report.measurements.is_empty() {
    return if run.notes.is_empty() {
      format!("{}: nothing was measured.\n", report.suite)
    } else {
      run.notes.iter().fold(String::new(), |mut out, note| {
        out.push_str(note);
        out.push('\n');

        out
      })
    };
  }

  let with_process = report.measurements.iter().any(|m| m.process.is_some());
  let compared = matches!(run.baseline, Baseline::Found { .. });

  let deltas: HashMap<&str, &Delta> = run.deltas.iter().map(|delta| (delta.name.as_str(), delta)).collect();
  let mut rows = vec![header(with_process)];

  for measurement in &report.measurements {
    let delta = deltas.get(measurement.name.as_str()).copied();

    rows.push(row(measurement, with_process, versus(delta, compared)));
  }

  let mut out = format!("{}  machine: {}\n", report.suite, headline(&report.machine));

  out.push_str(&aligned(&rows));
  out.push('\n');

  for note in &run.notes {
    out.push_str(note);
    out.push('\n');
  }

  // The notes are a block of their own, between the rows and the legend.
  if !run.notes.is_empty() {
    out.push('\n');
  }

  out.push_str(&legend(report, with_process));
  out.push_str(&footer(run));
  out.push('\n');

  out
}

/// The JSON form of `run`: the report's own fields, then what became of it and how it compares.
///
/// # Errors
///
/// [`BenchError::Json`] if a figure cannot be written as JSON.
pub(crate) fn json(run: &Run) -> Result<String, BenchError> {
  /// A run as one JSON object.
  #[derive(Serialize)]
  struct Form<'run> {
    /// The report, its fields at the top level.
    #[serde(flatten)]
    report: &'run Report,
    /// Whether the report was saved, and where.
    record: &'run Record,
    /// The key of the report this run was compared with.
    compared_with: Option<Key>,
    /// One comparison per benchmark both reports hold.
    comparison: &'run [Delta],
    /// Lines the suite left for the reader.
    notes: &'run [String],
  }

  let compared_with = match &run.baseline {
    Baseline::Found { key, .. } => Some(*key),
    Baseline::Missing { .. } => None,
  };

  let form = Form {
    report: &run.report,
    record: &run.record,
    compared_with,
    comparison: &run.deltas,
    notes: &run.notes,
  };

  Ok(serde_json::to_string_pretty(&form)?)
}

/// The header row; a suite with a process benchmark gets two more columns.
fn header(with_process: bool) -> Vec<String> {
  let mut cells = vec![
    "benchmark",
    "time (median)",
    "spread",
    "throughput",
    "peak heap",
    "allocations",
  ];

  if with_process {
    cells.extend(["max RSS", "cpu time"]);
  }

  cells.push("vs previous");

  cells.into_iter().map(str::to_owned).collect()
}

/// One benchmark's row, ending in the comparison cell `versus`.
fn row(measurement: &Measurement, with_process: bool, versus: String) -> Vec<String> {
  let stats = &measurement.time;

  let spread = if stats.samples > 1 {
    format!("±{:.1}%", stats.spread() * 100.0)
  } else {
    NONE.to_owned()
  };

  let throughput = measurement
    .throughput
    .map_or_else(|| NONE.to_owned(), |throughput| rate(throughput, stats.median_ns));

  let heap = |figure: Option<String>| figure.unwrap_or_else(|| NOT_AVAILABLE.to_owned());
  let range = measurement.heap_range.unwrap_or_default();

  let mut cells = vec![
    measurement.name.clone(),
    time(stats.median_ns),
    spread,
    throughput,
    heap(
      measurement
        .heap
        .map(|heap| spanned(heap.peak_bytes, range.peak_bytes, bytes)),
    ),
    heap(
      measurement
        .heap
        .map(|heap| spanned(heap.allocations, range.allocations, count)),
    ),
  ];

  if with_process {
    let usage = measurement.process;

    cells.push(usage.map_or_else(|| NONE.to_owned(), |usage| bytes(usage.max_rss_bytes)));

    cells.push(usage.map_or_else(
      || NONE.to_owned(),
      |usage| time(to_f64(usage.user_ns + usage.system_ns)),
    ));
  }

  cells.push(versus);

  cells
}

/// A heap figure, or the span `low to high` it covered over the counted runs when they disagreed.
fn spanned(low: u64, range: u64, show: fn(u64) -> String) -> String {
  if range == 0 {
    show(low)
  } else {
    format!("{} to {}", show(low), show(low.saturating_add(range)))
  }
}

/// The comparison cell: the verdict on the time, then any change of the heap figures beyond their own variation.
fn versus(delta: Option<&Delta>, compared: bool) -> String {
  let Some(delta) = delta else {
    // A benchmark the previous report does not hold is new; with no previous report there is nothing to say.
    return if compared { "new" } else { NONE }.to_owned();
  };

  let percent = delta.change.abs() * 100.0;

  let mut cell = match delta.verdict {
    Verdict::Same => "same".to_owned(),
    Verdict::Faster => format!("{} faster", percentage(percent)),
    Verdict::Slower => format!("{} slower", percentage(percent)),
    Verdict::NotJudged => format!(
      "{}{} (too few samples: not judged)",
      if delta.change < 0.0 { '-' } else { '+' },
      percentage(percent)
    ),
  };

  if let Some(change) = delta.peak_bytes.filter(|&change| change != 0) {
    let _ = write!(cell, "; heap {}{}", sign(change), bytes(change.unsigned_abs()));
  }

  if let Some(change) = delta.allocations.filter(|&change| change != 0) {
    let _ = write!(cell, "; allocations {}{}", sign(change), count(change.unsigned_abs()));
  }

  cell
}

/// `+` or `-`, for a change that is not zero.
fn sign(change: i64) -> char {
  if change < 0 { '-' } else { '+' }
}

/// A percentage with one decimal below ten and none from ten up.
fn percentage(percent: f64) -> String {
  if percent < 10.0 {
    format!("{percent:.1}%")
  } else {
    format!("{percent:.0}%")
  }
}

/// The rows as lines, every column but the last padded to its widest cell.
fn aligned(rows: &[Vec<String>]) -> String {
  let columns = rows.iter().map(Vec::len).max().unwrap_or(0);

  let widths: Vec<usize> = (0..columns)
    .map(|column| {
      rows
        .iter()
        .filter_map(|row| row.get(column))
        .map(|cell| cell.chars().count())
        .max()
        .unwrap_or(0)
    })
    .collect();

  let mut out = String::new();

  for row in rows {
    let cells: Vec<String> = row
      .iter()
      .zip(&widths)
      .map(|(cell, &width)| format!("{cell:<width$}"))
      .collect();

    out.push_str(cells.join(GAP).trim_end());
    out.push('\n');
  }

  out
}

/// The machine on one line: system, CPU, cores, memory, build profile and version.
fn headline(machine: &Machine) -> String {
  let memory = if machine.memory_bytes == 0 {
    "memory unknown".to_owned()
  } else {
    bytes(machine.memory_bytes)
  };

  let device = machine
    .accelerator
    .as_ref()
    .map_or_default(|device| format!(" · {} {}", device.backend, device.name));

  format!(
    "{} {} · {} · {} cores{device} · {memory} · {} · the {}",
    machine.os, machine.arch, machine.cpu, machine.logical_cores, machine.profile, machine.version
  )
}

/// The lines under the rows that say how to read the columns.
fn legend(report: &Report, with_process: bool) -> String {
  let mut out = String::from(
    "time: median over the samples, per iteration; spread: median absolute deviation / median.\n\
     heap: how far this process's heap grew at its peak during one iteration, on every thread, and how many\n      \
     allocations that took. Memory-mapped files are not heap and are not counted.\n",
  );

  if report
    .measurements
    .iter()
    .any(|m| m.heap_range.is_some_and(|range| range != Heap::default()))
  {
    out.push_str(
      "      `a to b`: the figure moved over the counted runs, as it can for a body on several threads; a change\n      \
       within that span is not shown under vs previous.\n",
    );
  }

  if report.measurements.iter().any(|m| m.heap.is_none()) {
    out.push_str("      n/a: this process does not use the counting allocator.\n");
  }

  if with_process {
    out.push_str(
      "max RSS: the most memory the benchmark's own timed child process had resident, mapped files and a base of a\n      \
       few MiB included; cpu time: user plus system, over all its threads. One run each, so never judged.\n",
    );
  }

  out
}

/// The last line: where the report was saved and what it was compared with, or why not.
fn footer(run: &Run) -> String {
  match (&run.record, &run.baseline) {
    // One reason for both, as in a quick run, is given once.
    (Record::NotSaved { why }, Baseline::Missing { why: same }) if why == same => {
      format!("not saved or compared: {why}")
    }
    _ => format!("{}; {}", record_line(&run.record), baseline_line(run)),
  }
}

/// Where the report was saved, or why it was not.
fn record_line(record: &Record) -> String {
  match record {
    Record::Saved(saved) => format!("saved: {} (pinned {PIN})", shown(&saved.path)),
    Record::NotSaved { why } => format!("not saved: {why}"),
  }
}

/// What the run was compared with and what changed since, or why it was not compared.
fn baseline_line(run: &Run) -> String {
  match &run.baseline {
    Baseline::Found { key, report } => {
      let mut line = format!("previous: {} ({})", short(key), date(report.measured_unix_ms));
      let changes = run.report.machine.changes_since(&report.machine);

      if !changes.is_empty() {
        let _ = write!(line, ", since then: {}", changes.join(", "));
      }

      line
    }
    Baseline::Missing { why } => format!("not compared: {why}"),
  }
}

/// The first twelve characters of a key, enough to find it with `the store ls`.
fn short(key: &Key) -> String {
  format!("{}...", &key.to_hex()[..12])
}

/// `path` relative to the workspace when it is inside it, so the line reads the same on every machine.
fn shown(path: &Path) -> String {
  let workspace = the::store::workspace_res()
    .ok()
    .flatten()
    .and_then(|res| res.parent().map(Path::to_path_buf));

  workspace
    .and_then(|root| path.strip_prefix(root).ok())
    .unwrap_or(path)
    .display()
    .to_string()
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

#[cfg(test)]
mod tests;
