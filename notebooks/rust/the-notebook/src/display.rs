//! Rich cell output as a marked block on stdout: HTML tables, and self-loading plotly figures footed with what they
//! stand on.
//!
//! evcxr reads `EVCXR_BEGIN_CONTENT <mime>` ... `EVCXR_END_CONTENT` blocks itself and keeps the last one of each mime
//! type as the cell's result. A value's `evcxr_display` (a cell's last expression) prints that block ([`content`]).

use std::fmt::Write as _;

use polars::prelude::{AnyValue, DataFrame};

use crate::error::{NbError, NbResult};
use crate::figures::Figure;

/// The plotly.js build the figures load; the figure JSON is written for it.
pub const PLOTLY_JS: &str = "https://cdn.plot.ly/plotly-3.0.1.min.js";

/// The evcxr block of `payload` shown as `mime`: what a cell's last expression prints from `evcxr_display`.
#[must_use]
pub fn content(mime: &str, payload: &str) -> String {
  format!("EVCXR_BEGIN_CONTENT {mime}\n{payload}\nEVCXR_END_CONTENT")
}

/// Shows `html` as a cell's last expression: called from `evcxr_display`, where evcxr keeps one block per mime type.
pub(crate) fn result_html(html: &str) {
  println!("{}", content("text/html", html));
}

/// `text` with `&`, `<`, `>` and `"` escaped for HTML.
#[must_use]
pub fn escape(text: &str) -> String {
  let mut out = String::with_capacity(text.len());

  for c in text.chars() {
    match c {
      '&' => out.push_str("&amp;"),
      '<' => out.push_str("&lt;"),
      '>' => out.push_str("&gt;"),
      '"' => out.push_str("&quot;"),
      other => out.push(other),
    }
  }

  out
}

/// The first `rows` rows of `df` as an HTML table, its height and width in the caption.
#[must_use]
pub fn html_table(df: &DataFrame, rows: usize) -> String {
  let shown = df.head(Some(rows));
  let mut out = format!(
    "<table class=\"the-table\"><caption>{} of {} rows, {} columns</caption><thead><tr>",
    shown.height(),
    df.height(),
    df.width()
  );

  for name in shown.get_column_names() {
    let _ = write!(out, "<th>{}</th>", escape(name));
  }

  out.push_str("</tr></thead><tbody>");

  for row in 0..shown.height() {
    out.push_str("<tr>");

    for column in shown.columns() {
      let cell = column
        .get(row)
        .map_or_else(|_| String::new(), |value| cell_text(&value));
      let _ = write!(out, "<td>{}</td>", escape(&cell));
    }

    out.push_str("</tr>");
  }

  out + "</tbody></table>"
}

/// A cell's text: strings without quotes, null as empty, floats as polars prints them.
fn cell_text(value: &AnyValue<'_>) -> String {
  match value {
    AnyValue::Null => String::new(),
    AnyValue::String(text) => (*text).to_owned(),
    AnyValue::StringOwned(text) => text.to_string(),
    other => other.to_string(),
  }
}

/// The plotly JSON of `figure` as a value: its facts as `layout.meta.the`, and the facts and the status strip as a
/// footer under the plot.
fn figure_value(figure: &Figure) -> NbResult<serde_json::Value> {
  let mut value: serde_json::Value =
    serde_json::from_str(&figure.plot().to_json()).map_err(|error| NbError::Figure(format!("plot JSON: {error}")))?;
  let facts =
    serde_json::to_value(figure.facts()).map_err(|error| NbError::Figure(format!("figure facts: {error}")))?;
  let Some(layout) = value
    .as_object_mut()
    .map(|object| object.entry("layout").or_insert_with(|| serde_json::json!({})))
    .and_then(serde_json::Value::as_object_mut)
  else {
    return Err(NbError::Figure(
      "the plot JSON or its layout is not an object".to_owned(),
    ));
  };

  layout.insert("meta".to_owned(), serde_json::json!({ "the": facts }));

  let text = figure.facts().footer().map(|line| escape(&line)).join("<br>");
  let note = serde_json::json!({
    "name": "footer",
    "text": text,
    "xref": "paper",
    "yref": "paper",
    "x": 0.0,
    "y": -0.14,
    "xanchor": "left",
    "yanchor": "top",
    "align": "left",
    "showarrow": false,
    "font": { "size": 10.5, "color": figure.muted() },
  });

  match layout.get_mut("annotations").and_then(serde_json::Value::as_array_mut) {
    Some(notes) => notes.push(note),
    None => {
      layout.insert("annotations".to_owned(), serde_json::json!([note]));
    }
  }

  layout.insert("margin".to_owned(), serde_json::json!({ "b": 130 }));

  Ok(value)
}

// `Plot::to_html` (a module script with top-level await), `notebook_display` (require.js), a script `src` tag
// followed by an inline call, and the plotly mime type all rendered nothing in classic Jupyter and JupyterLab: an
// output's scripts run as they are inserted, before a `src` has loaded. A script that loads plotly.js itself and plots
// in `onload` rendered in both. A `</` in the JSON (a run name, a basis) would end the script early, so it is written
// `<\/`, which JSON reads back the same.
/// The self-loading `text/html` of `figure` with its footer: it loads plotly.js when the page lacks it, then plots.
///
/// # Errors
///
/// [`NbError::Figure`] when the plot's JSON does not read back as an object.
pub fn figure_html(figure: &Figure) -> NbResult<String> {
  // Random, not a process counter: evcxr links a copy of this crate into every cell, each with its own counter in the
  // same process, so counted ids repeat across cells and a later figure would draw into an earlier one's element.
  let id = format!("the-fig-{}", uuid::Uuid::new_v4().simple());
  let json = figure_value(figure)?.to_string().replace("</", "<\\/");

  Ok(format!(
    r#"<div id="{id}" style="height:480px"></div><script>(function(){{var fig={json};function go(){{window.Plotly.newPlot("{id}",fig.data,fig.layout||{{}},fig.config||{{}});}}if(window.Plotly){{go();}}else{{var s=document.createElement("script");s.src="{PLOTLY_JS}";s.onload=go;document.head.appendChild(s);}}}})();</script>"#
  ))
}

#[cfg(test)]
mod tests {
  use polars::prelude::{NamedFrom, Series};

  use super::*;
  use crate::frames::frame;
  use crate::theme::{Mode, Palette};

  #[test]
  fn a_last_expression_uses_evcxrs_block() {
    assert_eq!(
      content("text/html", "<b>x</b>"),
      "EVCXR_BEGIN_CONTENT text/html\n<b>x</b>\nEVCXR_END_CONTENT"
    );
  }

  #[test]
  fn a_table_escapes_its_cells_and_says_how_many_rows_it_shows() -> NbResult<()> {
    let df = frame(vec![
      Series::new("name".into(), vec!["<a>", "b&c", "d"]).into(),
      Series::new("value".into(), vec![Some(1.5), None, Some(3.0)]).into(),
    ])?;

    let html = html_table(&df, 2);

    assert!(html.contains("2 of 3 rows, 2 columns"));
    assert!(html.contains("<td>&lt;a&gt;</td>"));
    assert!(html.contains("<td>b&amp;c</td>"));
    assert!(html.contains("<td></td>"), "a null cell is empty");
    assert!(!html.contains(">d<"), "rows past the limit are left out");

    Ok(())
  }

  #[test]
  fn two_figures_of_one_process_get_two_ids_and_a_closing_tag_cannot_end_the_script() -> NbResult<()> {
    let scalars = frame(vec![
      Series::new("u".into(), vec![1_u64, 2]).into(),
      Series::new("name".into(), vec!["</script><b>", "</script><b>"]).into(),
      Series::new("value".into(), vec![0.5, 0.25]).into(),
    ])?;
    let status = crate::status::Status::session(Some("flex:0"), true);
    let figure = crate::figures::curves(&scalars, &[], "loss", &status, &Palette::fallback(Mode::Light))?;

    let html = figure_html(&figure)?;

    assert_ne!(html, figure_html(&figure)?);
    assert!(
      !html.contains(&format!("the-fig-{}-", std::process::id())),
      "an id counted per process repeats across evcxr cells, which each link their own copy of this crate"
    );
    assert!(html.contains(PLOTLY_JS));
    assert_eq!(
      html.matches("</script>").count(),
      1,
      "only the figure's own script closes"
    );
    assert!(
      html.contains("not a retrieval number"),
      "the footer is shown under the plot"
    );
    assert!(
      html.contains("fixture: synthetic data"),
      "the status strip is shown under the plot"
    );

    Ok(())
  }
}
