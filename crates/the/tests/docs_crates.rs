//! The crate status tables in `README.md` and `docs/README.md` say exactly what `the::CRATES` says.
//!
//! Each table sits between two HTML comment markers, one row per crate in `the::CRATES` order:
//! `` | `name` | phase | yes/no | summary | ``, its columns padded to line up or not.

use std::error::Error;
use std::path::Path;

/// The line just before the table.
const BEGIN: &str = "<!-- crates:begin -->";

/// The line just after the table.
const END: &str = "<!-- crates:end -->";

/// The table row `the::CRATES` implies for one crate, as both READMEs must write it.
///
/// # Arguments
///
/// * `status` - one entry of `the::CRATES`.
fn expected_row(status: &the::CrateStatus) -> String {
  let built = if status.built { "yes" } else { "no" };

  format!(
    "| `{}` | {} | {built} | {} |",
    status.name, status.phase, status.summary
  )
}

/// The body rows of the marked table in `text`: header and separator dropped, each row [`normalized`].
///
/// # Arguments
///
/// * `text` - the whole of one README.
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

/// `row` with each cell trimmed and one space either side of every `|`, so column padding is not compared.
///
/// # Arguments
///
/// * `row` - one table row, `|` first and last.
fn normalized(row: &str) -> String {
  let cells: Vec<&str> = row.trim().trim_matches('|').split('|').map(str::trim).collect();

  format!("| {} |", cells.join(" | "))
}

/// The READMEs that carry the table, relative to the workspace root.
const READMES: [&str; 2] = ["README.md", "docs/README.md"];

#[test]
fn every_readme_crate_table_matches_the_crates_list() -> Result<(), Box<dyn Error>> {
  let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
  let expected: Vec<String> = the::CRATES.iter().map(expected_row).collect();

  for readme in READMES {
    let text = std::fs::read_to_string(root.join(readme))?;
    let rows = table_rows(&text).map_err(|error| format!("{readme}: {error}"))?;

    assert_eq!(
      rows,
      expected,
      "{readme}'s crate table drifted from the::CRATES; the table should read:\n{}",
      expected.join("\n")
    );
  }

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
