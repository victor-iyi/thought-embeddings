//! The crate status tables in `README.md` and `docs/README.md` say exactly what `the::CRATES` says, and the two tables
//! of `docs/training/parts.md` say what `the::train::parts::PARTS` and `RESERVED` say.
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
fn expected_row(status: &the::CrateStatus) -> String {
  let built = if status.built { "yes" } else { "no" };

  format!(
    "| `{}` | {} | {built} | {} |",
    status.name, status.phase, status.summary
  )
}

/// The body rows of the marked table in `text`, the whole of one README: header and separator dropped, each row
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

/// The body rows of the first table that follows the heading `heading` in `text`, each cut into its [`cells`].
fn cells_under(text: &str, heading: &str) -> Vec<Vec<String>> {
  let Some((_, after)) = text.split_once(heading) else {
    return Vec::new();
  };

  let rows = after
    .lines()
    .skip_while(|line| !line.starts_with('|'))
    .take_while(|line| line.starts_with('|'))
    .skip(2);

  rows.map(cells).collect()
}

/// What the parts page writes in its needs column for a part that needs `requires` (its escaped pipes read back as `|`).
fn needs_cell(requires: &[&str]) -> String {
  if requires.is_empty() {
    return "nothing".to_owned();
  }

  requires
    .iter()
    .map(|need| format!("`{need}`"))
    .collect::<Vec<_>>()
    .join(", ")
}

#[test]
fn the_parts_page_lists_exactly_the_built_and_the_reserved_parts() -> Result<(), Box<dyn Error>> {
  let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
  let page = std::fs::read_to_string(root.join("docs/training/parts.md"))?;

  let built = cells_under(&page, "## The parts built today");
  let reserved = cells_under(&page, "## Reserved parts");

  let expected_built: Vec<Vec<String>> = the::train::parts::PARTS
    .iter()
    .map(|part| {
      vec![
        format!("`{}`", part.slot),
        format!("`{}`", part.kind),
        part.version.to_string(),
        needs_cell(part.requires),
        part.summary.to_owned(),
      ]
    })
    .collect();

  let expected_reserved: Vec<Vec<String>> = the::train::parts::RESERVED
    .iter()
    .map(|part| {
      vec![
        format!("`{}`", part.slot),
        format!("`{}`", part.kind),
        part.phase.to_owned(),
      ]
    })
    .collect();

  // Each table is compared whole and in code order, so a missing, extra or reworded row fails.
  assert_eq!(
    built, expected_built,
    "docs/training/parts.md: the built parts drifted from the::train::parts::PARTS"
  );

  assert_eq!(
    reserved, expected_reserved,
    "docs/training/parts.md: the reserved parts drifted from the::train::parts::RESERVED"
  );

  Ok(())
}

#[test]
fn a_table_cell_keeps_an_escaped_pipe() {
  let text = "## T\n\n| a | b |\n| - | - |\n| `x\\|y` | 2 |\n\nafter\n";

  assert_eq!(
    cells_under(text, "## T"),
    vec![vec!["`x|y`".to_owned(), "2".to_owned()]]
  );
}
