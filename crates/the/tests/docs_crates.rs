//! The crate status table in `README.md` says exactly what `the::CRATES` says.
//!
//! The table sits between two HTML comment markers, one row per crate in `the::CRATES` order:
//! `` | `name` | phase | yes/no | summary | ``, its columns padded to line up or not.

use std::error::Error;
use std::path::Path;

/// The line just before the table.
const BEGIN: &str = "<!-- crates:begin -->";

/// The line just after the table.
const END: &str = "<!-- crates:end -->";

/// The table row `the::CRATES` implies for one crate, as the README must write it.
fn expected_row(status: &the::CrateStatus) -> String {
  let built = if status.built { "yes" } else { "no" };

  format!(
    "| `{}` | {} | {built} | {} |",
    status.name, status.phase, status.summary
  )
}

/// The body rows of the marked table in `text`, the whole of the README: header and separator dropped, each row
/// [`normalized`].
///
/// # Errors
///
/// A message if either marker is missing, or the table between them has no header and separator.
fn table_rows(text: &str) -> Result<Vec<String>, Box<dyn Error>> {
  let (_, after) = text.split_once(BEGIN).ok_or("no crates:begin marker")?;
  let (table, _) = after.split_once(END).ok_or("no crates:end marker")?;
  let lines: Vec<&str> = table.lines().map(str::trim).filter(|line| !line.is_empty()).collect();

  if lines.len() < 2 || !lines[1].starts_with("| ---") {
    return Err("the crate table needs a header row and a separator row".into());
  }

  Ok(lines[2..].iter().map(|line| normalized(line)).collect())
}

/// The cells of the table row `row`, each trimmed.
///
/// A `\|` inside a cell is a pipe the author escaped, so it stays in the cell as a plain `|`.
fn cells(row: &str) -> Vec<String> {
  row
    .replace("\\|", "\u{1}")
    .trim()
    .trim_matches('|')
    .split('|')
    .map(|cell| cell.trim().replace('\u{1}', "|"))
    .collect()
}

/// The table row `row` with each cell trimmed and one space either side of every `|`, so column padding is not
/// compared.
fn normalized(row: &str) -> String {
  format!("| {} |", cells(row).join(" | "))
}

/// The one page that carries the table, relative to the workspace root.
const README: &str = "README.md";

#[test]
fn the_readme_crate_table_matches_the_crates_list() -> Result<(), Box<dyn Error>> {
  let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
  let expected: Vec<String> = the::CRATES.iter().map(expected_row).collect();

  let text = std::fs::read_to_string(root.join(README))?;
  let rows = table_rows(&text).map_err(|error| format!("{README}: {error}"))?;

  assert_eq!(
    rows,
    expected,
    "{README}'s crate table drifted from the::CRATES; the table should read:\n{}",
    expected.join("\n")
  );

  Ok(())
}

#[test]
fn a_table_without_its_markers_or_separator_is_refused() {
  assert!(table_rows("| a |\n| --- |\n").is_err(), "no markers");
  assert!(table_rows(&format!("{BEGIN}\n| a |\n{END}")).is_err(), "no separator");
  assert!(matches!(table_rows(&format!("{BEGIN}\n| a |\n| --- |\n{END}")), Ok(rows) if rows.is_empty()));
}

#[test]
fn column_padding_is_not_compared() {
  assert_eq!(
    normalized("| `the-ir`   | 1     | yes   | IR    |"),
    "| `the-ir` | 1 | yes | IR |"
  );

  assert_eq!(normalized("| `the-ir` | 1 | yes | IR |"), "| `the-ir` | 1 | yes | IR |");
}
