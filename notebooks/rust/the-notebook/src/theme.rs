//! The figure palette: the dashboard's colour tokens, read from its stylesheet at run time, with a built-in copy for a
//! workspace that lacks the file.

use std::path::Path;

/// The dashboard's stylesheet of tokens, relative to the repository workspace.
pub const TOKENS_CSS: &str = "crates/the-dash/assets/styles/tokens.css";

/// Which of a token's two values to use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
  /// The light value.
  #[default]
  Light,
  /// The dark value.
  Dark,
}

/// The colours a figure uses: roles carry meaning, series tell arms or runs apart.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Palette {
  /// The model's marks.
  pub model: String,
  /// The held-out subject's marks.
  pub held_out: String,
  /// The chance level.
  pub chance: String,
  /// A brain-free floor.
  pub floor: String,
  /// A warning (a fixture or scratch mark).
  pub caution: String,
  /// Body text.
  pub text: String,
  /// Secondary text.
  pub muted: String,
  /// Grid lines.
  pub rule: String,
  /// Series colours, in order.
  pub series: Vec<String>,
  /// Whether the colours came from the stylesheet (else the built-in copy).
  pub from_tokens: bool,
}

/// The built-in copy of the tokens, `(name, light, dark)`, used when the stylesheet cannot be read.
const FALLBACK: [(&str, &str, &str); 16] = [
  ("role-model", "#0E9488", "#2DD4A7"),
  ("role-held-out", "#D9455F", "#FB7185"),
  ("role-chance", "#5D6871", "#667183"),
  ("role-floor", "#49505D", "#BAC4D6"),
  ("role-caution", "#BB8005", "#D99A2B"),
  ("text", "#161A26", "#E8ECF4"),
  ("text-muted", "#5A6478", "#9AA3B5"),
  ("rule", "#E4E8F0", "#262C3A"),
  ("series-1", "#0B74B5", "#3286C8"),
  ("series-2", "#B94700", "#D55E00"),
  ("series-3", "#009369", "#009E73"),
  ("series-4", "#C3719F", "#DA86B5"),
  ("series-5", "#B57600", "#E69F00"),
  ("series-6", "#2994C7", "#56B4E9"),
  ("series-7", "#70478A", "#82589D"),
  ("series-8", "#B94D8D", "#CD60A0"),
];

impl Palette {
  /// The palette of the stylesheet under the repository workspace `root`, else the built-in copy.
  #[must_use]
  pub fn load(root: &Path, mode: Mode) -> Self {
    std::fs::read_to_string(root.join(TOKENS_CSS))
      .map_or_else(|_| Self::fallback(mode), |css| Self::from_css(&css, mode))
  }

  // The crate's folder is known when it is compiled, so the palette is found whatever folder a notebook opens from.
  /// The palette of the repository workspace that holds this crate, else the built-in copy, in light mode.
  #[must_use]
  pub fn current() -> Self {
    match the::store::find_workspace(Path::new(env!("CARGO_MANIFEST_DIR"))) {
      Some(root) => Self::load(root, Mode::Light),
      None => Self::fallback(Mode::Light),
    }
  }

  /// The built-in copy.
  #[must_use]
  pub fn fallback(mode: Mode) -> Self {
    Self::build(|name| pick(name, mode), false)
  }

  // A token the stylesheet lacks or writes in another form takes the built-in value, so a renamed token degrades one
  // colour, not the figure.
  /// The palette of the stylesheet text `css`; a token it lacks takes the built-in value.
  #[must_use]
  pub fn from_css(css: &str, mode: Mode) -> Self {
    let mut read_any = false;
    let palette = Self::build(
      |name| match token(css, name, mode) {
        Some(value) => {
          read_any = true;
          value
        }
        None => pick(name, mode),
      },
      false,
    );

    Self {
      from_tokens: read_any,
      ..palette
    }
  }

  /// A palette whose colour `name` is `colour(name)`.
  fn build(mut colour: impl FnMut(&str) -> String, from_tokens: bool) -> Self {
    Self {
      model: colour("role-model"),
      held_out: colour("role-held-out"),
      chance: colour("role-chance"),
      floor: colour("role-floor"),
      caution: colour("role-caution"),
      text: colour("text"),
      muted: colour("text-muted"),
      rule: colour("rule"),
      series: (1..=8).map(|index| colour(&format!("series-{index}"))).collect(),
      from_tokens,
    }
  }

  /// Series colour `index`, cycling.
  #[must_use]
  pub fn series(&self, index: usize) -> &str {
    self
      .series
      .get(index % self.series.len().max(1))
      .map_or(self.model.as_str(), String::as_str)
  }
}

/// The built-in value of `name`; black for a name it lacks.
fn pick(name: &str, mode: Mode) -> String {
  FALLBACK
    .iter()
    .find(|(token, _, _)| *token == name)
    .map_or(
      "#000000",
      |(_, light, dark)| if mode == Mode::Light { light } else { dark },
    )
    .to_owned()
}

/// The value of `--name: light-dark(#light, #dark);` in `css`, for `mode`.
fn token(css: &str, name: &str, mode: Mode) -> Option<String> {
  let wanted = format!("--{name}:");
  let line = css.lines().map(str::trim).find(|line| line.starts_with(&wanted))?;
  let inner = line.get(wanted.len()..)?.trim().strip_prefix("light-dark(")?;
  let inner = inner.get(..inner.find(')')?)?;
  let (light, dark) = inner.split_once(',')?;
  let value = if mode == Mode::Light { light } else { dark }.trim();

  value.starts_with('#').then(|| value.to_owned())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn tokens_are_read_by_mode_and_a_missing_one_falls_back() {
    let css = ":root {\n  --role-model: light-dark(#111111, #222222);\n  --series-1: light-dark(#333333, #444444);\n}";

    let light = Palette::from_css(css, Mode::Light);
    let dark = Palette::from_css(css, Mode::Dark);

    assert!(light.from_tokens);
    assert_eq!(light.model, "#111111");
    assert_eq!(dark.model, "#222222");
    assert_eq!(dark.series(0), "#444444");
    assert_eq!(
      light.chance, "#5D6871",
      "a token the sheet lacks takes the built-in value"
    );
    assert_eq!(light.series(8), light.series(0), "series colours cycle");
  }

  #[test]
  fn the_workspace_palette_is_read_from_the_dashboards_sheet() {
    let root = the::store::find_workspace(Path::new(env!("CARGO_MANIFEST_DIR")));

    assert!(
      root.is_some_and(|root| root.join(TOKENS_CSS).is_file()),
      "{TOKENS_CSS} is where the dashboard keeps its tokens"
    );
    assert!(Palette::current().from_tokens, "not the built-in copy");
  }

  #[test]
  fn a_sheet_with_no_token_is_marked_as_the_built_in_copy() {
    assert!(!Palette::from_css("body {}", Mode::Light).from_tokens);
    assert_eq!(
      Palette::load(Path::new("/nonexistent"), Mode::Light),
      Palette::fallback(Mode::Light)
    );
  }
}
