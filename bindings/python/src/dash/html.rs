//! The notebook rendering of runs, plans and scorecards: the dashboard's own score-bar module and stylesheets,
//! embedded as text, drawing the same bars with the same refusals.
//!
//! A page is a box holding a plain-text fallback (what a viewer that runs no script shows), the kit's stylesheets
//! scoped to that box, and one module script. The script turns each embedded module into a blob URL, rewriting the
//! kit's relative imports to those URLs, then draws every item: a heading, a line of text, or a score bar given a
//! whole Verdict metric and the source it was read from, never a bare number.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};
use the::dash::assets;
use the::runs::RunsError;
use the::runs::list::{RunSummary, State};
use the::store::{Key, Store};
use the::train::Plan;
use the::verdict::Scorecard;

use crate::runs::state_name;

/// The kit's modules a score bar needs, in the order each one's imports come before it.
pub(crate) const MODULES: [(&str, &[u8]); 4] = [
  ("dom.js", assets::PARTS_DOM_JS),
  ("words.js", assets::PARTS_WORDS_JS),
  ("chips.js", assets::PARTS_CHIPS_JS),
  ("scorebar.js", assets::PARTS_SCOREBAR_JS),
];

/// The kit's stylesheets a score bar needs: the tokens, the chips and the score parts.
pub(crate) const STYLESHEETS: [(&str, &[u8]); 3] = [
  ("tokens.css", assets::STYLES_TOKENS_CSS),
  ("parts-chips.css", assets::STYLES_PARTS_CHIPS_CSS),
  ("parts-scores.css", assets::STYLES_PARTS_SCORES_CSS),
];

/// The class of the box every rendering draws into; the kit's root tokens are scoped to it.
const BOX: &str = "the-kit";

/// Counts renderings, so each box has an id of its own on a page.
static RENDERED: AtomicU64 = AtomicU64::new(0);

/// One thing a rendering draws.
enum Item {
  /// A heading.
  Heading(String),
  /// A line of text.
  Line(String),
  /// A score bar: a whole metric, the options the kit takes, and whether it is the compact form.
  Bar {
    /// The metric, as Verdict serialises it.
    metric: Value,
    /// The bar's options: `source`, `scorecard`, `role`, `label`.
    options: Value,
    /// Whether to draw the compact form.
    compact: bool,
  },
}

/// A module's or stylesheet's text; the kit's files are UTF-8.
fn text(bytes: &[u8]) -> String {
  String::from_utf8_lossy(bytes).into_owned()
}

/// The kit's stylesheets as one, its root tokens scoped to the rendering's box so a notebook page keeps its own.
pub(crate) fn stylesheet() -> String {
  STYLESHEETS
    .iter()
    .map(|(_, bytes)| text(bytes).replace(":root", &format!(".{BOX}")))
    .collect::<Vec<_>>()
    .join("\n")
}

/// The kit's modules by file name.
pub(crate) fn modules() -> Vec<(&'static str, String)> {
  MODULES.iter().map(|(name, bytes)| (*name, text(bytes))).collect()
}

/// `text` escaped for HTML.
fn escaped(text: &str) -> String {
  text
    .replace('&', "&amp;")
    .replace('<', "&lt;")
    .replace('>', "&gt;")
    .replace('"', "&quot;")
}

/// `value` as JSON that can sit inside a `<script>`: every `<` escaped, so no text closes the element.
fn script_json(value: &Value) -> String {
  value.to_string().replace('<', "\\u003c")
}

/// The page for `items`, with `fallback` as the text a viewer that runs no script shows.
fn page(items: &[Item], fallback: &str) -> String {
  let id = format!(
    "{BOX}-{}-{}",
    std::process::id(),
    RENDERED.fetch_add(1, Ordering::Relaxed)
  );
  let modules: serde_json::Map<String, Value> = modules()
    .into_iter()
    .map(|(name, source)| (name.to_owned(), Value::String(source)))
    .collect();
  let drawn: Vec<Value> = items
    .iter()
    .map(|item| match item {
      Item::Heading(text) => json!({ "heading": text }),
      Item::Line(text) => json!({ "line": text }),
      Item::Bar {
        metric,
        options,
        compact,
      } => json!({ "metric": metric, "options": options, "compact": compact }),
    })
    .collect();

  let mut out = String::new();
  let _ = write!(
    out,
    "<div class=\"{BOX}\" id=\"{id}\"><pre class=\"the-fallback\">{}</pre></div>\n<style>{}</style>\n",
    escaped(fallback),
    stylesheet()
  );
  let _ = write!(
    out,
    "<script type=\"module\">\nconst sources = {};\nconst items = {};\n{}\n</script>\n",
    script_json(&Value::Object(modules)),
    script_json(&Value::Array(drawn)),
    DRAW.replace("@ID@", &id)
  );

  out
}

/// The script that loads the kit from `sources` and draws `items` into the box `@ID@`.
const DRAW: &str = r"const urls = {};
for (const name of ['dom.js', 'words.js', 'chips.js', 'scorebar.js']) {
  const code = sources[name].replace(/from '\.\/([a-z]+\.js)'/g, (_, used) => `from '${urls[used]}'`);
  urls[name] = URL.createObjectURL(new Blob([code], { type: 'text/javascript' }));
}
const { scoreBar, compactScoreBar } = await import(urls['scorebar.js']);
const box = document.getElementById('@ID@');
const drawn = items.map((item) => {
  if (item.heading !== undefined) {
    const heading = document.createElement('h4');
    heading.textContent = item.heading;
    return heading;
  }
  if (item.line !== undefined) {
    const line = document.createElement('p');
    line.textContent = item.line;
    return line;
  }
  return item.compact ? compactScoreBar(item.metric, item.options) : scoreBar(item.metric, item.options);
});
box.replaceChildren(...drawn);";

/// Every metric of `card` as bars, with `options`; one line of text per metric for the fallback.
fn bars(card: &Scorecard, options: &Value, compact: bool, items: &mut Vec<Item>, fallback: &mut String) {
  let value = serde_json::to_value(card).unwrap_or(Value::Null);
  let metrics = value
    .get("metrics")
    .and_then(Value::as_array)
    .cloned()
    .unwrap_or_default();

  for metric in metrics {
    items.push(Item::Bar {
      metric,
      options: options.clone(),
      compact,
    });
  }

  for metric in &card.metrics {
    let _ = writeln!(fallback, "{metric}");
  }
}

/// A scorecard computed in this process: every metric as a full bar. It names no artifact, so the bars' provenance
/// chips say so.
pub(crate) fn scorecard(card: &Scorecard) -> String {
  let mut items = Vec::new();
  let mut fallback = String::new();

  bars(
    card,
    &json!({ "source": { "python": true } }),
    false,
    &mut items,
    &mut fallback,
  );

  page(&items, &fallback)
}

/// One line of a run's state and progress.
fn progress(summary: Option<&RunSummary>) -> String {
  match summary {
    Some(summary) => {
      let total = summary.total.map_or_else(|| "?".to_owned(), |total| total.to_string());

      format!(
        "{}: {} of {total} {}s",
        state_name(summary.state),
        summary.done,
        summary.unit
      )
    }
    None => state_name(State::Pending),
  }
}

/// The held-out cards of the report `key`, by label with each card's key.
///
/// # Errors
///
/// The store's errors, and [`RunsError::Card`] for a report that does not read.
fn report(store: &Store, key: &Key) -> Result<Vec<(String, Key, Scorecard)>, RunsError> {
  let Some(artifact) = store.get(key)? else {
    return Ok(Vec::new());
  };

  let read =
    the::verdict::artifacts::report::read_report(&artifact).map_err(|error| RunsError::Card(error.to_string()))?;

  Ok(
    read
      .cards
      .into_iter()
      .map(|(label, (card_key, card))| (label, card_key, card))
      .collect(),
  )
}

/// A run: its name, state and progress, and each held-out card's metrics as compact bars.
///
/// # Errors
///
/// The errors of reading the run's listing and its report.
pub(crate) fn run(store: &Store, key: &Key, name: &str) -> Result<String, RunsError> {
  let summary = the::runs::list::summary(store, key)?;
  let line = progress(summary.as_ref());
  let mut items = vec![Item::Heading(name.to_owned()), Item::Line(line.clone())];
  let mut fallback = format!("{name}\n{line}\n");

  if let Some(report_key) = summary.as_ref().and_then(|summary| summary.report) {
    for (label, card_key, card) in report(store, &report_key)? {
      items.push(Item::Line(format!("held out, {label}")));
      let _ = writeln!(fallback, "held out, {label}:");

      let options = json!({
        "source": { "artifact": report_key },
        "scorecard": card_key,
        "role": "held_out",
        "label": label,
      });
      bars(&card, &options, true, &mut items, &mut fallback);
    }
  }

  Ok(page(&items, &fallback))
}

/// A plan: each run's state and, once it has a held-out report, its first card's first metric as a compact bar.
///
/// # Errors
///
/// The errors of reading the plan's runs and their reports.
pub(crate) fn plan(store: &Store, plan: &Plan) -> Result<String, RunsError> {
  let rows = the::runs::plan::read(store, &plan.key)?.runs;
  let summaries = the::runs::list::plan(store, &rows)?;

  let title = format!(
    "plan {}/{}/{}: {} run(s)",
    plan.experiment,
    plan.dataset,
    plan.protocol,
    plan.runs.len()
  );
  let mut items = vec![Item::Heading(title.clone())];
  let mut fallback = format!("{title}\n");

  for summary in &summaries {
    let line = format!("{} {}", summary.name, progress(Some(summary)));
    items.push(Item::Line(line.clone()));
    let _ = writeln!(fallback, "{line}");

    let Some(report_key) = summary.report else {
      continue;
    };
    let Some((label, card_key, card)) = report(store, &report_key)?.into_iter().next() else {
      continue;
    };
    let Some(metric) = serde_json::to_value(&card)
      .ok()
      .and_then(|value| value.get("metrics").and_then(|metrics| metrics.get(0)).cloned())
    else {
      continue;
    };

    if let Some(first) = card.metrics.first() {
      let _ = writeln!(fallback, "  held out, {label}: {first}");
    }

    items.push(Item::Bar {
      metric,
      options: json!({
        "source": { "artifact": report_key },
        "scorecard": card_key,
        "role": "held_out",
        "label": label,
      }),
      compact: true,
    });
  }

  Ok(page(&items, &fallback))
}
