//! `the ingest probe`: prints one MAT v5 file's field tree, without a store.

use std::path::Path;
use std::process::ExitCode;

use color_eyre::eyre::Result;
use the::ingest::probe_with;
use the::store::Cancel;

use crate::output::{emit, human_bytes};

/// Prints a MAT v5 file's field tree.
///
/// Each variable lists every path pattern, indented by depth, with its count, classes, dims and anomalies (empty,
/// zero-size, missing, NaN, non-ASCII, U+FFFD). With `json`, the whole [`probe_with`] result is printed instead.
///
/// `file` is read once and never written. Once `cancel` is set, the walk stops at the next element.
///
/// # Errors
///
/// Whatever [`probe_with`] returns (the file cannot be read, it is not a MAT v5 file, it is malformed, or the walk
/// was cancelled), or the JSON's write failure.
pub(super) fn probe_file(file: &Path, cancel: &Cancel, json: bool) -> Result<ExitCode> {
  let probe = probe_with(file, cancel)?;

  if json {
    emit(&probe)?;

    return Ok(ExitCode::SUCCESS);
  }

  println!("{}  ({})", probe.header, human_bytes(probe.bytes));

  for variable in &probe.variables {
    println!(
      "\n{} {} {}{}  {} stored",
      variable.name,
      // A zero-byte array (MATLAB `[]`) has no class.
      variable
        .class
        .map_or_else(|| "empty".to_owned(), |class| class.to_string()),
      variable.dims,
      if variable.compressed { " compressed" } else { "" },
      human_bytes(variable.stored_bytes)
    );

    for path in &variable.paths {
      let name = path.pattern.strip_prefix(&variable.name).unwrap_or(&path.pattern);
      let depth = name.matches('.').count() + name.matches("{}").count();
      let short = name.rsplit('.').next().unwrap_or(name);
      let classes: Vec<String> = path.classes.iter().map(|(class, n)| format!("{class} {n}")).collect();

      let dims: Vec<String> = path
        .dims
        .values()
        .map(|range| {
          range
            .min
            .iter()
            .zip(&range.max)
            .map(|(lo, hi)| {
              if lo == hi {
                lo.to_string()
              } else {
                format!("[{lo}..{hi}]")
              }
            })
            .collect::<Vec<_>>()
            .join("x")
        })
        .collect();

      let mut notes = Vec::new();

      for (label, count) in [
        ("empty", path.empty),
        ("zero-size", path.zero),
        ("missing", path.missing),
        ("with NaN", path.with_nan),
        ("non-ASCII", path.non_ascii),
        ("U+FFFD", path.replacement),
      ] {
        if count > 0 {
          notes.push(format!("{count} {label}"));
        }
      }

      println!(
        "{:indent$}{short:<width$} {:>8}  {}  dims {}{}",
        "",
        path.present,
        classes.join(", "),
        dims.join(" | "),
        if notes.is_empty() {
          String::new()
        } else {
          format!("  ({})", notes.join(", "))
        },
        indent = 2 * depth,
        width = 28usize.saturating_sub(2 * depth),
      );
    }
  }

  Ok(ExitCode::SUCCESS)
}
