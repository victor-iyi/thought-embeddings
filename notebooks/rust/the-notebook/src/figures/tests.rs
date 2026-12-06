//! Score figures: what they draw, refuse and carry; built from frames shaped like `runs::report_rows` writes, so no
//! run is needed.

use polars::df;
use polars::prelude::{DataFrame, DataType, NamedFrom, Series};

use super::{DATA_KIND, SCORE_KIND, chart, counted, scores};
use crate::display;
use crate::error::{NbError, NbResult};
use crate::metrics;
use crate::status::Status;
use crate::theme::{Mode, Palette};

/// Two runs of two held-out subjects, each scored on `top-1` and `MRR` for gallery `text`, chance and interval said.
fn score_frame() -> NbResult<DataFrame> {
  Ok(df!(
    "run" => ["r1", "r1", "r2", "r2"],
    "arm" => ["base", "base", "base", "base"],
    "seed" => [1_u64, 1, 1, 1],
    "held_out" => ["S1", "S1", "S2", "S2"],
    "scratch" => [false, false, false, false],
    "fixture" => [true, true, true, true],
    "label" => ["text", "text", "text", "text"],
    "metric" => [metrics::TOP_1, metrics::MRR, metrics::TOP_1, metrics::MRR],
    "value" => [0.25, 0.4, 0.5, 0.6],
    "ci_low" => [0.1, 0.3, 0.3, 0.5],
    "ci_high" => [0.4, 0.5, 0.7, 0.7],
    "chance" => [0.17, 0.3, 0.17, 0.3],
    "dataset" => ["demo", "demo", "demo", "demo"],
    "denominator" => [8_u64, 8, 8, 8],
    "basis" => ["8 queries", "8 queries", "8 queries", "8 queries"],
  )?)
}

/// Two floors per run for `top-1`, the strongest being the second.
fn floor_frame() -> NbResult<DataFrame> {
  Ok(df!(
    "run" => ["r1", "r1", "r2", "r2"],
    "label" => ["text", "text", "text", "text"],
    "metric" => [metrics::TOP_1, metrics::TOP_1, metrics::TOP_1, metrics::TOP_1],
    "floor_value" => [0.1, 0.2, 0.15, 0.22],
  )?)
}

/// The status strip of a fixture session on the CPU backend.
fn status() -> Status {
  Status::new(Some("flex:0"), true)
}

/// `figure`'s plot as JSON.
fn plot_json(figure: &super::Figure) -> NbResult<serde_json::Value> {
  serde_json::from_str(&figure.plot().to_json()).map_err(|error| NbError::Figure(error.to_string()))
}

#[test]
fn a_footer_count_is_singular_at_one_and_plural_otherwise() {
  assert_eq!(counted(1, "fold"), "1 fold");
  assert_eq!(counted(2, "seed"), "2 seeds");
  assert_eq!(counted(0, "run"), "0 runs");
}

#[test]
fn a_score_figure_draws_model_chance_and_floor_and_refuses_a_row_without_chance_or_interval() -> NbResult<()> {
  let (frame, floors, status, palette) = (score_frame()?, floor_frame()?, status(), Palette::fallback(Mode::Light));

  let figure = scores(&frame, Some(&floors), "text", metrics::TOP_1, &status, &palette)?;

  assert_eq!(
    plot_json(&figure)?["data"].as_array().map(Vec::len),
    Some(3),
    "model, chance and floor"
  );

  for column in ["chance", "ci_low", "ci_high"] {
    let mut bare = frame.clone();
    bare.replace(
      column,
      Series::full_null(column.into(), frame.height(), &DataType::Float64).into(),
    )?;

    assert!(
      matches!(
        scores(&bare, None, "text", metrics::TOP_1, &status, &palette),
        Err(NbError::Figure(_))
      ),
      "a row without {column} is drawn"
    );
  }

  Ok(())
}

#[test]
fn a_metric_the_frame_has_no_score_of_is_refused_with_its_name() -> NbResult<()> {
  let refused = scores(
    &score_frame()?,
    None,
    "text",
    "top_1",
    &status(),
    &Palette::fallback(Mode::Light),
  );

  let Err(NbError::Figure(text)) = refused else {
    return Err(NbError::Figure("a metric without a score was drawn".to_owned()));
  };

  assert_eq!(text, "no score of top_1 on gallery text");

  Ok(())
}

#[test]
fn a_score_figure_carries_its_facts_and_shows_them_with_the_strip() -> NbResult<()> {
  let figure = scores(
    &score_frame()?,
    None,
    "text",
    metrics::TOP_1,
    &status(),
    &Palette::fallback(Mode::Light),
  )?;
  let facts = serde_json::to_value(figure.facts()).map_err(|error| NbError::Figure(error.to_string()))?;
  let html = display::figure_html(&figure)?;

  assert_eq!(facts["kind"], SCORE_KIND);
  assert_eq!(facts["gallery"], "text");
  assert_eq!(facts["n"], "8 queries per run, 2 folds, 1 seed, 2 runs");

  for field in ["dataset", "basis", "chance", "n", "status"] {
    assert!(
      facts[field].as_str().is_some_and(|text| !text.is_empty()),
      "{field} is missing"
    );
  }

  assert_eq!(facts["fixture"], true, "the rows' fixture mark reaches the facts");
  assert_eq!(facts["scratch"], false, "no row is a scratch run");
  assert_eq!(
    plot_json(&figure)?["data"].as_array().map(Vec::len),
    Some(2),
    "model and chance"
  );

  for line in figure.facts().footer() {
    assert!(
      html.contains(&display::escape(&line)),
      "the shown figure carries `{line}`"
    );
  }

  Ok(())
}

#[test]
fn one_scratch_row_makes_the_figures_facts_scratch() -> NbResult<()> {
  let mut frame = score_frame()?;
  frame.replace(
    "scratch",
    Series::new("scratch".into(), [true, false, false, false]).into(),
  )?;

  let figure = scores(
    &frame,
    None,
    "text",
    metrics::TOP_1,
    &status(),
    &Palette::fallback(Mode::Light),
  )?;

  assert!(figure.facts().scratch);

  Ok(())
}

#[test]
fn every_score_metric_is_one_of_the_constants() -> NbResult<()> {
  let frame = score_frame()?;
  let column = frame.column("metric")?.str()?;

  for row in 0..column.len() {
    let name = column.get(row).unwrap_or_default();

    assert!(metrics::ALL.contains(&name), "{name}");
  }

  Ok(())
}

#[test]
fn a_chart_keeps_the_cells_traces_and_bar_mode_takes_the_theme_and_claims_no_retrieval_number() -> NbResult<()> {
  let mut plot = plotly::Plot::new();
  plot.add_trace(plotly::Bar::new(vec!["S1", "S2"], vec![3, 4]).name("recordings"));
  plot.add_trace(plotly::Bar::new(vec!["S1", "S2"], vec![1, 2]).name("tasks"));
  plot.set_layout(plotly::Layout::new().bar_mode(plotly::layout::BarMode::Stack));

  let figure = chart(
    &plot,
    "per subject",
    "subject",
    "count",
    &status(),
    &Palette::fallback(Mode::Light),
  );
  let json = plot_json(&figure)?;
  let facts = figure.facts();
  let html = display::figure_html(&figure)?;

  assert_eq!(
    json["data"].as_array().map(Vec::len),
    Some(2),
    "both traces of the cell"
  );
  assert_eq!(json["layout"]["title"]["text"], "per subject");
  assert_eq!(json["layout"]["xaxis"]["title"]["text"], "subject");
  assert_eq!(json["layout"]["yaxis"]["title"]["text"], "count");
  assert_eq!(
    json["layout"]["barmode"], "stack",
    "the cell's bar mode survives the theme"
  );

  assert_eq!(facts.kind, DATA_KIND);
  assert!(facts.fixture, "the status strip's fixture mark reaches the facts");
  assert!(
    [&facts.dataset, &facts.gallery, &facts.basis, &facts.chance, &facts.n]
      .iter()
      .all(|field| field.is_none()),
    "a chart of data names no basis, chance or denominator"
  );

  for line in facts.footer() {
    assert!(
      html.contains(&display::escape(&line)),
      "the shown chart carries `{line}`"
    );
  }

  Ok(())
}
