//! [`GallerySpec`]: which candidates a query is ranked against, and [`Positives`]: which of them are correct.

use std::fmt;

use serde::{Deserialize, Serialize};

/// The gallery a query is ranked in, hashed into the gallery's key.
///
/// | Spec | Candidates of query `i` | Positives |
/// | --- | --- | --- |
/// | [`CrossReader`](Self::CrossReader) | every gallery reading of another subject | readings of the same stimulus |
/// | [`CrossReaderLengthBand`](Self::CrossReaderLengthBand) | the same, word counts within `tol` | the same |
/// | [`Text`](Self::Text) | every text | the text of the query's stimulus |
/// | [`TextLengthBand`](Self::TextLengthBand) | texts whose gallery length is within `tol` | the same |
///
/// # Examples
///
/// ```
/// use the_verdict::{GallerySpec, Positives};
///
/// let spec = GallerySpec::TextLengthBand { tol: 1 };
///
/// assert_eq!(spec.positives(), Positives::OneText);
/// assert_eq!(spec.band(), Some(1));
/// assert_eq!(spec.to_string(), "text, length band +-1");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GallerySpec {
  /// Other subjects' readings; positives are their readings of the query's stimulus.
  CrossReader,
  /// Other subjects' readings whose word count is within `tol` of the query's.
  CrossReaderLengthBand {
    /// The largest word-count difference a candidate may have.
    tol: u32,
  },
  /// Distinct texts, one vector each; the positive is the query's own text.
  Text,
  /// Texts whose gallery length (the median word count of their readings) is within `tol` of the query's.
  TextLengthBand {
    /// The largest word-count difference a candidate may have.
    tol: u32,
  },
}

impl GallerySpec {
  /// Which candidates are correct for a query of this gallery.
  #[must_use]
  pub const fn positives(self) -> Positives {
    match self {
      Self::CrossReader | Self::CrossReaderLengthBand { .. } => Positives::OtherReaders,
      Self::Text | Self::TextLengthBand { .. } => Positives::OneText,
    }
  }

  /// The word-count tolerance of a length band, `None` for a full gallery.
  #[must_use]
  pub const fn band(self) -> Option<u32> {
    match self {
      Self::CrossReaderLengthBand { tol } | Self::TextLengthBand { tol } => Some(tol),
      Self::CrossReader | Self::Text => None,
    }
  }

  /// Whether the candidates are texts rather than readings.
  #[must_use]
  pub const fn is_text(self) -> bool {
    matches!(self, Self::Text | Self::TextLengthBand { .. })
  }

  /// The fewest candidates a query needs to be scored: two for a text gallery (a choice), one for readers.
  #[must_use]
  pub const fn min_candidates(self) -> usize {
    if self.is_text() { 2 } else { 1 }
  }
}

impl fmt::Display for GallerySpec {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let name = if self.is_text() { "text" } else { "cross-reader" };

    match self.band() {
      Some(tol) => write!(f, "{name}, length band +-{tol}"),
      None => f.write_str(name),
    }
  }
}

/// Which candidates count as correct.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Positives {
  /// Exactly one: the text the query read.
  OneText,
  /// Every other subject's reading of the same stimulus.
  OtherReaders,
}

impl fmt::Display for Positives {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(match self {
      Self::OneText => "the one text read",
      Self::OtherReaders => "other readers of the same stimulus",
    })
  }
}
