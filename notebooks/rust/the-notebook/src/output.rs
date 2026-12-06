//! Values that show themselves as a cell's last expression: evcxr calls `evcxr_display(&self)` on it. A frame as an
//! HTML table ([`table`]), a figure with its footer, and a report's cards as the system prints them ([`report`]). A
//! cell shows one value this way: its last expression.

use polars::prelude::DataFrame;
use the::train::Report;

use crate::display::{escape, figure_html, html_table, result_html};
use crate::figures::Figure;
use crate::runs::report_text;

/// The rows a [`Table`] shows unless told otherwise.
pub const TABLE_ROWS: usize = 20;

/// A frame shown as an HTML table of its first rows, its height and width in the caption.
#[derive(Clone, Debug)]
pub struct Table {
  /// The frame (polars shares its columns, so this is no copy of the data).
  frame: DataFrame,
  /// The rows shown.
  rows: usize,
}

impl Table {
  /// The same table showing the first `rows` rows.
  #[must_use]
  pub fn rows(mut self, rows: usize) -> Self {
    self.rows = rows;

    self
  }

  /// The table's HTML.
  #[must_use]
  pub fn html(&self) -> String {
    html_table(&self.frame, self.rows)
  }

  /// Shows the table: evcxr calls this on a cell's last expression.
  pub fn evcxr_display(&self) {
    result_html(&self.html());
  }
}

/// `frame` as a table of its first [`TABLE_ROWS`] rows; `.rows(n)` shows more or fewer.
#[must_use]
pub fn table(frame: &DataFrame) -> Table {
  Table {
    frame: frame.clone(),
    rows: TABLE_ROWS,
  }
}

impl Figure {
  /// Shows the figure with its footer, or the one line that says why it cannot be drawn: evcxr calls this on a cell's
  /// last expression.
  pub fn evcxr_display(&self) {
    match figure_html(self) {
      Ok(html) => result_html(&html),
      Err(error) => result_html(&format!("<pre>{}</pre>", escape(&error.to_string()))),
    }
  }
}

/// A report's cards as the system prints them, never redrawn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Card {
  /// The system's text.
  pub text: String,
}

impl Card {
  /// The card's HTML: its text preformatted.
  #[must_use]
  pub fn html(&self) -> String {
    format!("<pre>{}</pre>", escape(&self.text))
  }

  /// Shows the card: evcxr calls this on a cell's last expression.
  pub fn evcxr_display(&self) {
    result_html(&self.html());
  }
}

impl std::fmt::Display for Card {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.write_str(&self.text)
  }
}

/// Every card of `report` as Verdict prints it, with the floors not computed and the text encoder's parity.
#[must_use]
pub fn report(report: &Report) -> Card {
  Card {
    text: report_text(report),
  }
}

#[cfg(test)]
mod tests {
  use polars::prelude::{NamedFrom, Series};

  use super::*;
  use crate::error::NbResult;
  use crate::frames::frame;

  #[test]
  fn a_table_shows_twenty_rows_unless_told_otherwise() -> NbResult<()> {
    let df = frame(vec![Series::new("u".into(), (0..30_u64).collect::<Vec<_>>()).into()])?;

    assert!(table(&df).html().contains("20 of 30 rows"));
    assert!(table(&df).rows(5).html().contains("5 of 30 rows"));

    Ok(())
  }

  #[test]
  fn a_card_reads_as_the_systems_text() {
    let card = Card {
      text: "top-1 0.25".to_owned(),
    };

    assert_eq!(card.to_string(), "top-1 0.25");
  }
}
