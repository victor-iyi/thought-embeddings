//! Themed figures over the helper's frames: training curves, and held-out scores drawn with their interval, chance
//! level and strongest floor on the same basis. A score row without its chance level, basis or interval is refused,
//! never drawn bare. Each [`Figure`] carries its [`FigureFacts`]: the footer shown under it.

use std::collections::{BTreeMap, BTreeSet};

use plotly::common::{ErrorData, ErrorType, Font, Line, Marker, MarkerSymbol, Mode, Title};
use plotly::layout::{Axis, Legend};
use plotly::{Layout, Plot, Scatter};
use polars::prelude::{DataFrame, DataType};
use serde::Serialize;

use crate::error::{NbError, NbResult};
use crate::status::Status;
use crate::theme::Palette;

/// A plot and the facts it stands on, made together so the two cannot be paired wrongly.
// No `Debug`: plotly's `Plot` has none.
#[derive(Clone)]
pub struct Figure {
  /// The plot.
  plot: Plot,
  /// What it stands on.
  facts: FigureFacts,
  /// The footer's colour.
  muted: String,
}

impl Figure {
  /// The plot.
  #[must_use]
  pub fn plot(&self) -> &Plot {
    &self.plot
  }

  /// What the plot stands on.
  #[must_use]
  pub fn facts(&self) -> &FigureFacts {
    &self.facts
  }

  /// The footer's colour.
  pub(crate) fn muted(&self) -> &str {
    &self.muted
  }
}

/// The layout every figure shares: the palette's text and grid on a transparent page, `title`, axis titles.
fn layout(palette: &Palette, title: &str, x: &str, y: &str) -> Layout {
  themed(Layout::new(), palette, title, x, y)
}

/// `base` with the shared theme set over it: what `base` set beside the theme (a bar mode, a range) stays.
fn themed(base: Layout, palette: &Palette, title: &str, x: &str, y: &str) -> Layout {
  let axis = |text: &str| {
    Axis::new()
      .title(Title::with_text(text))
      .grid_color(palette.rule.clone())
      .zero_line_color(palette.rule.clone())
  };

  base
    .title(Title::with_text(title))
    .font(Font::new().color(palette.text.clone()))
    .paper_background_color("rgba(0,0,0,0)")
    .plot_background_color("rgba(0,0,0,0)")
    .legend(Legend::new().font(Font::new().color(palette.muted.clone())))
    .x_axis(axis(x))
    .y_axis(axis(y))
}

/// One line per scalar name (and per run, when the frame has a `run` column) of a long `u`, `name`, `value` frame;
/// only the names in `names` when it lists some. Curves draw no retrieval number: the footer says so, with `status`.
///
/// # Errors
///
/// A polars error when a column is missing or has another type.
pub fn curves(
  scalars: &DataFrame,
  names: &[&str],
  title: &str,
  status: &Status,
  palette: &Palette,
) -> NbResult<Figure> {
  let u = scalars.column("u")?.cast(&DataType::Float64)?;
  let u = u.f64()?;
  let name = scalars.column("name")?.str()?;
  let value = scalars.column("value")?.cast(&DataType::Float64)?;
  let value = value.f64()?;
  let run = scalars.column("run").ok().map(|column| column.str()).transpose()?;
  let mut lines: BTreeMap<String, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
  let mut runs = BTreeSet::new();

  for row in 0..scalars.height() {
    let (Some(x), Some(n), Some(y)) = (u.get(row), name.get(row), value.get(row)) else {
      continue;
    };

    if !names.is_empty() && !names.contains(&n) {
      continue;
    }

    let key = match run.and_then(|run| run.get(row)) {
      Some(run) => {
        runs.insert(run.to_owned());
        format!("{n} | {run}")
      }
      None => n.to_owned(),
    };
    let line = lines.entry(key).or_default();
    line.0.push(x);
    line.1.push(y);
  }

  let mut plot = Plot::new();

  for (index, (key, (x, y))) in lines.into_iter().enumerate() {
    let colour = palette.series(index).to_owned();

    plot.add_trace(
      Scatter::new(x, y)
        .mode(Mode::Lines)
        .name(key)
        .line(Line::new().color(colour)),
    );
  }

  plot.set_layout(layout(palette, title, "update", "value"));

  let facts = FigureFacts {
    kind: CURVES_KIND.to_owned(),
    status: status.to_string(),
    run: (runs.len() == 1).then(|| runs.into_iter().collect()),
    scratch: status.scratch(),
    fixture: status.fixture(),
    ..FigureFacts::default()
  };

  Ok(Figure {
    plot,
    facts,
    muted: palette.muted.clone(),
  })
}

// Borrowed, not taken: a cell that moved its plot into the figure could not keep its own variables, since the kernel
// carries each cell's variables to the next one.
/// A copy of `plot`, built in a cell from plotly's own traces, themed like every other figure: `title`, the axis
/// titles `x` and `y`, and the footer from `status`; what the cell set on the layout (a bar mode) stays. Its facts are of [`DATA_KIND`]: a chart of data draws no
/// retrieval number.
///
/// # Examples
///
/// ```
/// use the_notebook as nb;
/// use nb::plotly::{Bar, Plot};
///
/// let mut plot = Plot::new();
/// plot.add_trace(Bar::new(vec!["S1", "S2"], vec![3, 4]));
///
/// let status = nb::Status::new(None, true);
/// let figure = nb::figures::chart(&plot, "recordings", "subject", "count", &status, &nb::theme::Palette::current());
///
/// assert!(figure.facts().fixture);
/// ```
#[must_use]
pub fn chart(plot: &Plot, title: &str, x: &str, y: &str, status: &Status, palette: &Palette) -> Figure {
  let mut plot = plot.clone();
  let theme = themed(plot.layout().clone(), palette, title, x, y);

  plot.set_layout(theme);

  let facts = FigureFacts {
    kind: DATA_KIND.to_owned(),
    status: status.to_string(),
    scratch: status.scratch(),
    fixture: status.fixture(),
    ..FigureFacts::default()
  };

  Figure {
    plot,
    facts,
    muted: palette.muted.clone(),
  }
}

/// The held-out scores of `metric` on gallery `label`, one point per run with its interval, its chance level (a
/// bar), and, when `floors` is given, the strongest brain-free floor of that run on the same queries (a diamond); its
/// facts name the dataset, basis, chance, denominator and `status`, with the scratch and fixture marks of the rows.
///
/// # Errors
///
/// [`NbError::Figure`] when no row matches, or a matching row lacks its chance level, basis, value or interval; a
/// polars error when a column is missing.
pub fn scores(
  scores: &DataFrame,
  floors: Option<&DataFrame>,
  label: &str,
  metric: &str,
  status: &Status,
  palette: &Palette,
) -> NbResult<Figure> {
  let rows = score_rows(scores, label, metric)?;
  let strongest = match floors {
    Some(floors) => strongest_floors(floors, label, metric)?,
    None => BTreeMap::new(),
  };
  let facts = score_facts(&rows, label, status);

  let x: Vec<String> = rows.iter().map(|row| row.axis.clone()).collect();
  let marks: Vec<&str> = [(facts.fixture, "fixture"), (facts.scratch, "scratch")]
    .into_iter()
    .filter_map(|(on, mark)| on.then_some(mark))
    .collect();
  let title = if marks.is_empty() {
    format!("{label}: {metric}, held out")
  } else {
    format!("{label}: {metric}, held out ({})", marks.join(", "))
  };

  let model = Scatter::new(x.clone(), rows.iter().map(|row| row.value).collect())
    .mode(Mode::Markers)
    .name("model (held out)")
    .marker(Marker::new().color(palette.model.clone()).size(10))
    .error_y(
      ErrorData::new(ErrorType::Data)
        .array(rows.iter().map(|row| row.high - row.value).collect())
        .array_minus(rows.iter().map(|row| row.value - row.low).collect())
        .color(palette.model.clone()),
    );
  let chance = Scatter::new(x, rows.iter().map(|row| row.chance).collect())
    .mode(Mode::Markers)
    .name("chance")
    .marker(
      Marker::new()
        .symbol(MarkerSymbol::LineEW)
        .size(26)
        .line(Line::new().color(palette.chance.clone()).width(3.0)),
    );

  let mut plot = Plot::new();
  plot.add_trace(model);
  plot.add_trace(chance);

  let floored: Vec<(String, f64)> = rows
    .iter()
    .filter_map(|row| strongest.get(&row.run).map(|value| (row.axis.clone(), *value)))
    .collect();

  if !floored.is_empty() {
    let (floor_x, floor_y): (Vec<String>, Vec<f64>) = floored.into_iter().unzip();

    plot.add_trace(
      Scatter::new(floor_x, floor_y)
        .mode(Mode::Markers)
        .name("strongest floor")
        .marker(
          Marker::new()
            .symbol(MarkerSymbol::DiamondOpen)
            .size(11)
            .color(palette.floor.clone()),
        ),
    );
  }

  plot.set_layout(layout(palette, &title, "run", metric));

  Ok(Figure {
    plot,
    facts,
    muted: palette.muted.clone(),
  })
}

/// One run's point of a score figure.
struct ScoreRow {
  /// The run id.
  run: String,
  /// The axis label: held-out subject, arm and seed, with the run id when one of them is unknown.
  axis: String,
  /// The value.
  value: f64,
  /// The interval's low end.
  low: f64,
  /// The interval's high end.
  high: f64,
  /// The chance level.
  chance: f64,
  /// The basis, as Verdict prints it.
  basis: String,
  /// The dataset.
  dataset: Option<String>,
  /// The scored queries.
  denominator: Option<u64>,
  /// The held-out fold, when known.
  held_out: Option<String>,
  /// The seed, when known.
  seed: Option<u64>,
  /// Whether the run is a scratch run.
  scratch: bool,
  /// Whether the run ran on synthetic data.
  fixture: bool,
}

/// The rows of `scores` for `label` and `metric`, each with its chance level, basis, value and interval, or the reason
/// one lacks them.
fn score_rows(scores: &DataFrame, label: &str, metric: &str) -> NbResult<Vec<ScoreRow>> {
  let text = |name: &str| scores.column(name).and_then(|column| column.str().cloned());
  let float = |name: &str| scores.column(name).and_then(|column| column.f64().cloned());
  let flag = |name: &str| scores.column(name).and_then(|column| column.bool().cloned());
  let (labels, metrics, runs, held_out, arms, datasets) = (
    text("label")?,
    text("metric")?,
    text("run")?,
    text("held_out")?,
    text("arm")?,
    text("dataset")?,
  );
  let (basis, value, low, high, chance) = (
    text("basis")?,
    float("value")?,
    float("ci_low")?,
    float("ci_high")?,
    float("chance")?,
  );
  let (scratch, fixture) = (flag("scratch")?, flag("fixture")?);
  let seeds = scores.column("seed")?.cast(&DataType::UInt64)?;
  let seeds = seeds.u64()?;
  let denominators = scores.column("denominator")?.cast(&DataType::UInt64)?;
  let denominators = denominators.u64()?;
  let finite = |column: &polars::prelude::Float64Chunked, row: usize| column.get(row).filter(|x| x.is_finite());
  let mut rows = Vec::new();

  for row in 0..scores.height() {
    if labels.get(row) != Some(label) || metrics.get(row) != Some(metric) {
      continue;
    }

    let run = runs.get(row).unwrap_or_default().to_owned();
    let refuse = |what: &str| {
      NbError::Figure(format!(
        "run {run} has no {what} for {label} {metric}: a score is not drawn without it"
      ))
    };

    let chance = finite(&chance, row).ok_or_else(|| refuse("chance level"))?;
    let basis = basis
      .get(row)
      .filter(|basis| !basis.is_empty())
      .ok_or_else(|| refuse("basis"))?;
    let value = finite(&value, row).ok_or_else(|| refuse("value"))?;
    let (low, high) = finite(&low, row)
      .zip(finite(&high, row))
      .ok_or_else(|| refuse("interval"))?;
    let known = [
      held_out.get(row).map(str::to_owned),
      arms.get(row).map(str::to_owned),
      seeds.get(row).map(|seed| format!("s{seed}")),
    ];
    let mut axis: Vec<String> = known.iter().flatten().cloned().collect();

    if known.iter().any(Option::is_none) {
      axis.push(run.clone());
    }

    rows.push(ScoreRow {
      axis: axis.join(" "),
      run,
      value,
      low,
      high,
      chance,
      basis: basis.to_owned(),
      dataset: datasets.get(row).map(str::to_owned),
      denominator: denominators.get(row),
      held_out: held_out.get(row).map(str::to_owned),
      seed: seeds.get(row),
      scratch: scratch.get(row) == Some(true),
      fixture: fixture.get(row) == Some(true),
    });
  }

  if rows.is_empty() {
    return Err(NbError::Figure(format!("no score of {metric} on gallery {label}")));
  }

  Ok(rows)
}

/// The highest floor value of each run for `label` and `metric`.
fn strongest_floors(floors: &DataFrame, label: &str, metric: &str) -> NbResult<BTreeMap<String, f64>> {
  let labels = floors.column("label")?.str()?;
  let metrics = floors.column("metric")?.str()?;
  let runs = floors.column("run")?.str()?;
  let values = floors.column("floor_value")?.f64()?;
  let mut strongest: BTreeMap<String, f64> = BTreeMap::new();

  for row in 0..floors.height() {
    if labels.get(row) != Some(label) || metrics.get(row) != Some(metric) {
      continue;
    }

    let (Some(run), Some(value)) = (runs.get(row), values.get(row).filter(|v| v.is_finite())) else {
      continue;
    };
    let entry = strongest.entry(run.to_owned()).or_insert(value);
    *entry = entry.max(value);
  }

  Ok(strongest)
}

/// The kind of a figure of retrieval numbers: its facts carry a dataset, gallery, basis, chance level and query count.
pub const SCORE_KIND: &str = "score";

/// The kind of a figure of training curves, which draws no retrieval number.
pub const CURVES_KIND: &str = "curves";

/// The kind of a figure of data a cell built: counts, lengths, samples; it draws no retrieval number.
pub const DATA_KIND: &str = "data";

/// What a figure stands on, shown under it and carried in its JSON as `layout.meta.the`: its kind and, for retrieval
/// numbers, the dataset, gallery, basis, chance level and query count, the status strip, and the scratch and fixture
/// marks.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct FigureFacts {
  /// [`SCORE_KIND`], [`CURVES_KIND`] or [`DATA_KIND`].
  pub kind: String,
  /// The dataset the numbers were measured on.
  #[serde(skip_serializing_if = "Option::is_none")]
  pub dataset: Option<String>,
  /// The gallery label.
  #[serde(skip_serializing_if = "Option::is_none")]
  pub gallery: Option<String>,
  /// The basis as Verdict prints it (or a note that the runs differ in it).
  #[serde(skip_serializing_if = "Option::is_none")]
  pub basis: Option<String>,
  /// The chance level, or the range of chance levels across the runs drawn.
  #[serde(skip_serializing_if = "Option::is_none")]
  pub chance: Option<String>,
  /// The queries per run (the denominator, or its range), then the folds, seeds and runs drawn: never a sum over runs.
  #[serde(skip_serializing_if = "Option::is_none")]
  pub n: Option<String>,
  /// The status strip's text.
  pub status: String,
  /// The run drawn, when the figure shows one.
  #[serde(skip_serializing_if = "Option::is_none")]
  pub run: Option<String>,
  /// Whether a drawn run is a scratch run.
  pub scratch: bool,
  /// Whether a drawn run ran on synthetic data.
  pub fixture: bool,
}

impl FigureFacts {
  /// The footer's two lines, as the Python renderer writes them: what the numbers stand on, then the status strip.
  #[must_use]
  pub fn footer(&self) -> [String; 2] {
    let or = |field: &Option<String>, missing: &str| field.clone().unwrap_or_else(|| missing.to_owned());

    [
      format!(
        "dataset {} | gallery {} | basis {} | chance {} | n {}",
        or(&self.dataset, "n/a"),
        or(&self.gallery, "n/a"),
        or(&self.basis, "not a retrieval number"),
        or(&self.chance, "n/a"),
        or(&self.n, "n/a"),
      ),
      self.status.clone(),
    ]
  }
}

/// `count` of `noun`, singular at one (`1 fold`, `2 folds`), as the Python footers write it.
fn counted(count: usize, noun: &str) -> String {
  if count == 1 {
    format!("1 {noun}")
  } else {
    format!("{count} {noun}s")
  }
}

/// The facts of a score figure over `rows`: dataset, gallery, basis, chance and denominator, `status`, and the marks
/// of the rows or the strip.
fn score_facts(rows: &[ScoreRow], label: &str, status: &Status) -> FigureFacts {
  let dataset: BTreeSet<&str> = rows.iter().filter_map(|row| row.dataset.as_deref()).collect();
  let basis: BTreeSet<&str> = rows.iter().map(|row| row.basis.as_str()).collect();
  let n: BTreeSet<u64> = rows.iter().filter_map(|row| row.denominator).collect();
  // Counted as the Python footer counts them: an unknown fold or seed is one more distinct value.
  let folds: BTreeSet<Option<&str>> = rows.iter().map(|row| row.held_out.as_deref()).collect();
  let seeds: BTreeSet<Option<u64>> = rows.iter().map(|row| row.seed).collect();
  let runs: BTreeSet<&str> = rows.iter().map(|row| row.run.as_str()).collect();
  let per_run = match (n.first(), n.last()) {
    (Some(first), Some(last)) if first != last => format!("{first} to {last}"),
    (Some(first), _) => first.to_string(),
    _ => "unknown".to_owned(),
  };
  let low = rows.iter().map(|row| row.chance).fold(f64::INFINITY, f64::min);
  let high = rows.iter().map(|row| row.chance).fold(f64::NEG_INFINITY, f64::max);
  let joined = |set: &BTreeSet<&str>| set.iter().copied().collect::<Vec<_>>().join(", ");

  FigureFacts {
    kind: SCORE_KIND.to_owned(),
    dataset: Some(joined(&dataset)),
    gallery: Some(label.to_owned()),
    basis: Some(match basis.len() {
      1 => joined(&basis),
      count => format!("{count} bases (one per run; the table has each)"),
    }),
    chance: Some(if (high - low).abs() < f64::EPSILON {
      format!("{low:.4}")
    } else {
      format!("{low:.4} to {high:.4}")
    }),
    n: Some(format!(
      "{per_run} queries per run, {}, {}, {}",
      counted(folds.len(), "fold"),
      counted(seeds.len(), "seed"),
      counted(runs.len(), "run")
    )),
    status: status.to_string(),
    run: (rows.len() == 1).then(|| rows[0].run.clone()),
    scratch: status.scratch() || rows.iter().any(|row| row.scratch),
    fixture: status.fixture() || rows.iter().any(|row| row.fixture),
  }
}

#[cfg(test)]
mod tests;
