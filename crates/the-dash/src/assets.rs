//! Every asset of the dashboard, embedded in the binary: one named constant for each file under `assets/`, and
//! [`FILES`], the table the server answers from, both written by one list; and how a page names its stylesheets.

/// How a page opens the link to a stylesheet, up to the stylesheet's path.
pub const STYLESHEET_LINK: &str = "<link rel=\"stylesheet\" href=\"";

/// The paths `page` links as stylesheets under `folder` (`"assets/"` for `index.html`, `""` for the kit), in
/// document order and without the folder; a link whose path is not closed by a quote is not listed.
///
/// # Examples
///
/// ```
/// let page = concat!(
///   r#"<link rel="stylesheet" href="assets/styles/tokens.css">"#,
///   r#"<link rel="stylesheet" href="assets/styles/pages.css">"#,
/// );
///
/// assert_eq!(the_dash::assets::stylesheets(page, "assets/"), ["styles/tokens.css", "styles/pages.css"]);
/// ```
#[must_use]
pub fn stylesheets<'a>(page: &'a str, folder: &str) -> Vec<&'a str> {
  let opening = format!("{STYLESHEET_LINK}{folder}");

  page
    .split(opening.as_str())
    .skip(1)
    .filter_map(|rest| rest.split_once('"').map(|(path, _)| path))
    .collect()
}

/// Declares one constant per `(name, path)` pair and [`FILES`] over all of them, in the list's order.
macro_rules! embed {
  ($($name:ident => $path:literal,)+) => {
    $(
      #[doc = concat!("The bytes of `assets/", $path, "`.")]
      pub const $name: &[u8] = include_bytes!(concat!("../assets/", $path));
    )+

    /// Every embedded file: its path under `assets/` (and under `/assets/` on the server) and its bytes. A static,
    /// so its slices have one address the server's answers share.
    pub static FILES: &[(&str, &[u8])] = &[$(($path, $name)),+];
  };
}

embed! {
  INDEX_HTML => "index.html",
  KIT_HTML => "kit.html",
  KIT_VISUALS_JS => "kit/visuals.js",
  STYLES_TOKENS_CSS => "styles/tokens.css",
  STYLES_BASE_CSS => "styles/base.css",
  STYLES_SHELL_CSS => "styles/shell.css",
  STYLES_PARTS_CONTROLS_CSS => "styles/parts/controls.css",
  STYLES_PARTS_CHIPS_CSS => "styles/parts/chips.css",
  STYLES_PARTS_SCORES_CSS => "styles/parts/scores.css",
  STYLES_PARTS_TABLES_CSS => "styles/parts/tables.css",
  STYLES_PARTS_CARDS_CSS => "styles/parts/cards.css",
  STYLES_PARTS_FORMS_CSS => "styles/parts/forms.css",
  STYLES_PARTS_OPS_CSS => "styles/parts/ops.css",
  STYLES_PAGES_CSS => "styles/pages.css",
  APP_JS => "app.js",
  API_JS => "api.js",
  COLUMNS_JS => "columns.js",
  SNAPSHOT_JS => "snapshot.js",
  PARTS_SCOREBAR_JS => "parts/scorebar.js",
  PARTS_WORDS_JS => "parts/words.js",
  PARTS_SERIES_JS => "parts/series.js",
  PARTS_CURVE_JS => "parts/curve.js",
  PARTS_PLOTTED_JS => "parts/plotted.js",
  PARTS_MATRIX_JS => "parts/matrix.js",
  PARTS_STRIP_JS => "parts/strip.js",
  PARTS_LINEAGE_JS => "parts/lineage.js",
  PARTS_TABLE_JS => "parts/table.js",
  PARTS_CHIPS_JS => "parts/chips.js",
  PARTS_DOM_JS => "parts/dom.js",
  PARTS_ICONS_JS => "parts/icons.js",
  PARTS_FORMS_JS => "parts/forms.js",
  PARTS_PALETTE_JS => "parts/palette.js",
  PARTS_FLOW_JS => "parts/flow.js",
  PARTS_JOBS_JS => "parts/jobs.js",
  PARTS_LAUNCH_JS => "parts/launch.js",
  PARTS_BINARY_JS => "parts/binary.js",
  PARTS_WAVE_JS => "parts/wave.js",
  PARTS_SPECTROGRAM_JS => "parts/spectrogram.js",
  PARTS_TOPOMAP_JS => "parts/topomap.js",
  PARTS_HEATMAP_JS => "parts/heatmap.js",
  PARTS_GL_MATH_JS => "parts/gl/math.js",
  PARTS_GL_COLORMAP_JS => "parts/gl/colormap.js",
  PARTS_GL_CONTEXT_JS => "parts/gl/context.js",
  PARTS_GL_CAMERA_JS => "parts/gl/camera.js",
  PARTS_GL_OVERLAY_JS => "parts/gl/overlay.js",
  PARTS_GL_SPLINE_JS => "parts/gl/spline.js",
  PARTS_GL_HEAD_JS => "parts/gl/head.js",
  PARTS_GL_POINTS_JS => "parts/gl/points.js",
  VIEWS_NOW_JS => "views/now.js",
  VIEWS_NOW_PULSE_JS => "views/now/pulse.js",
  VIEWS_NOW_SECTIONS_JS => "views/now/sections.js",
  VIEWS_NOW_STYLE_JS => "views/now/style.js",
  VIEWS_RUNS_JS => "views/runs.js",
  VIEWS_RUNS_ROWS_JS => "views/runs/rows.js",
  VIEWS_RUNS_STRIP_JS => "views/runs/strip.js",
  VIEWS_RUN_JS => "views/run.js",
  VIEWS_RUN_DATA_JS => "views/run/data.js",
  VIEWS_RUN_HEADER_JS => "views/run/header.js",
  VIEWS_RUN_OVERVIEW_JS => "views/run/overview.js",
  VIEWS_RUN_GLANCE_JS => "views/run/glance.js",
  VIEWS_RUN_KIT_JS => "views/run/kit.js",
  VIEWS_RUN_CURVES_JS => "views/run/curves.js",
  VIEWS_RUN_SCORES_JS => "views/run/scores.js",
  VIEWS_RUN_SYSTEM_JS => "views/run/system.js",
  VIEWS_RUN_CHECKPOINTS_JS => "views/run/checkpoints.js",
  VIEWS_RUN_RECIPE_JS => "views/run/recipe.js",
  VIEWS_RUN_LOG_JS => "views/run/log.js",
  VIEWS_RUN_PROPERTIES_JS => "views/run/properties.js",
  VIEWS_RUN_PROBES_JS => "views/run/probes.js",
  VIEWS_COMMON_JS => "views/common.js",
  VIEWS_MATRIX_JS => "views/matrix.js",
  VIEWS_MATRIX_COMPARE_JS => "views/matrix/compare.js",
  VIEWS_MATRIX_HEAT_JS => "views/matrix/heat.js",
  VIEWS_MATRIX_STYLE_JS => "views/matrix/style.js",
  VIEWS_COMPARE_JS => "views/compare.js",
  VIEWS_COMPARE_PICKER_JS => "views/compare/picker.js",
  VIEWS_COMPARE_SPACE_JS => "views/compare/space.js",
  VIEWS_DEVICES_JS => "views/devices.js",
  VIEWS_DEVICES_GAUGE_JS => "views/devices/gauge.js",
  VIEWS_MODELS_JS => "views/models.js",
  VIEWS_MODELS_STYLE_JS => "views/models/style.js",
  VIEWS_OPS_JS => "views/ops.js",
  VIEWS_OPS_TRAIN_JS => "views/ops/train.js",
  VIEWS_OPS_FORMS_JS => "views/ops/forms.js",
  VIEWS_SYNC_JS => "views/sync.js",
  VIEWS_SYNC_STYLE_JS => "views/sync/style.js",
  VIEWS_LIBRARY_JS => "views/library.js",
  VIEWS_LIBRARY_STYLE_JS => "views/library/style.js",
  VIEWS_STORE_JS => "views/store.js",
  VIEWS_STORE_EXPLORER_JS => "views/store/explorer.js",
  VIEWS_STORE_INSPECTOR_JS => "views/store/inspector.js",
  VIEWS_STORE_OVERVIEW_JS => "views/store/overview.js",
  VIEWS_STORE_STYLE_JS => "views/store/style.js",
  VIEWS_STORE_SPACE_JS => "views/store/space.js",
  VIEWS_STORE_PEEK_JS => "views/store/peek.js",
  VIEWS_SIGNALS_JS => "views/signals.js",
  VIEWS_SIGNALS_LANES_JS => "views/signals/lanes.js",
  VIEWS_SIGNALS_OUTLINE_JS => "views/signals/outline.js",
  VIEWS_SIGNALS_STYLE_JS => "views/signals/style.js",
  VIEWS_SIGNALS_PANELS_JS => "views/signals/panels.js",
  VIEWS_SPACE_JS => "views/space.js",
  VIEWS_SPACE_STYLE_JS => "views/space/style.js",
  VIEWS_SPACE_REPORT_JS => "views/space/report.js",
  VIEWS_SPACE_PROPERTIES_JS => "views/space/properties.js",
  VIEWS_SPACE_COLOUR_JS => "views/space/colour.js",
  VIEWS_SPACE_PANELS_JS => "views/space/panels.js",
  VENDOR_VENDOR_MD => "vendor/VENDOR.md",
  VENDOR_UPLOT_IIFE_MIN_JS => "vendor/uPlot.iife.min.js",
  VENDOR_UPLOT_MIN_CSS => "vendor/uPlot.min.css",
}
