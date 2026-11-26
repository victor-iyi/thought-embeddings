//! [`GallerySpec`]: which candidates a query is ranked against, and [`Positives`]: which of them are correct.

use std::fmt;
use std::str::FromStr;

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
/// assert_eq!(spec.label(), "text_length_band:1");
/// assert_eq!("text_length_band:1".parse(), Ok(spec));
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

  /// The spec's kind, without its band.
  #[must_use]
  pub const fn kind(self) -> GalleryKind {
    match self {
      Self::CrossReader => GalleryKind::CrossReader,
      Self::CrossReaderLengthBand { .. } => GalleryKind::CrossReaderLengthBand,
      Self::Text => GalleryKind::Text,
      Self::TextLengthBand { .. } => GalleryKind::TextLengthBand,
    }
  }

  /// The kind's serde name: `cross_reader`, `cross_reader_length_band`, `text` or `text_length_band`.
  #[must_use]
  pub const fn kind_name(self) -> &'static str {
    self.kind().name()
  }

  /// The name a caller picks the gallery by (`text-band`), and its band.
  #[must_use]
  pub const fn name(self) -> (GalleryName, Option<u32>) {
    match self {
      Self::CrossReader => (GalleryName::CrossReader, None),
      Self::CrossReaderLengthBand { tol } => (GalleryName::CrossReaderBand, Some(tol)),
      Self::Text => (GalleryName::Text, None),
      Self::TextLengthBand { tol } => (GalleryName::TextBand, Some(tol)),
    }
  }

  /// The label a gallery's card goes by: its kind, and its band after a colon (`text_length_band:1`).
  ///
  /// [`FromStr`] reads it back.
  #[must_use]
  pub fn label(self) -> String {
    match self.band() {
      Some(tol) => format!("{}:{tol}", self.kind_name()),
      None => self.kind_name().to_owned(),
    }
  }
}

/// A gallery label [`GallerySpec::label`] did not write.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("unknown gallery label {0:?}; use cross_reader, cross_reader_length_band:TOL, text or text_length_band:TOL")]
pub struct UnknownGallery(pub String);

impl FromStr for GallerySpec {
  type Err = UnknownGallery;

  fn from_str(text: &str) -> Result<Self, Self::Err> {
    let (kind, tol) = match text.split_once(':') {
      Some((kind, tol)) => (
        kind,
        Some(tol.parse::<u32>().map_err(|_| UnknownGallery(text.to_owned()))?),
      ),
      None => (text, None),
    };

    match (GalleryKind::from_name(kind), tol) {
      (Some(GalleryKind::CrossReader), None) => Ok(Self::CrossReader),
      (Some(GalleryKind::Text), None) => Ok(Self::Text),
      (Some(GalleryKind::CrossReaderLengthBand), Some(tol)) => Ok(Self::CrossReaderLengthBand { tol }),
      (Some(GalleryKind::TextLengthBand), Some(tol)) => Ok(Self::TextLengthBand { tol }),
      _ => Err(UnknownGallery(text.to_owned())),
    }
  }
}

/// A [`GallerySpec`]'s kind without its band; its name is the spec's serde tag, which a gallery's label opens with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, the_store::Closed)]
#[closed(rename_all = "snake_case")]
pub enum GalleryKind {
  /// [`GallerySpec::CrossReader`].
  CrossReader,
  /// [`GallerySpec::CrossReaderLengthBand`].
  CrossReaderLengthBand,
  /// [`GallerySpec::Text`].
  Text,
  /// [`GallerySpec::TextLengthBand`].
  TextLengthBand,
}

/// A gallery as the command line and the Python package name it: `cross-reader`, `cross-reader-band`, `text` or
/// `text-band`; the banded ones also take a tolerance in words.
///
/// # Examples
///
/// ```
/// use the_verdict::{GalleryName, GallerySpec};
///
/// let name: GalleryName = "text-band".parse()?;
///
/// assert_eq!(name.spec(Some(1)), Ok(GallerySpec::TextLengthBand { tol: 1 }));
/// assert!(name.spec(None).is_err(), "a band needs its tolerance");
/// assert_eq!(GallerySpec::TextLengthBand { tol: 1 }.name(), (name, Some(1)));
/// # Ok::<(), the_store::UnknownName>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, the_store::Closed)]
#[closed(rename_all = "kebab-case", kind = "gallery")]
pub enum GalleryName {
  /// Every other subject's reading of every stimulus.
  CrossReader,
  /// The same, narrowed to readings within a length band.
  CrossReaderBand,
  /// One candidate per stimulus text.
  Text,
  /// The same, narrowed to texts within a length band.
  TextBand,
}

impl GalleryName {
  /// Whether the gallery is narrowed to a length band, and so takes a tolerance.
  #[must_use]
  pub const fn is_band(self) -> bool {
    matches!(self, Self::CrossReaderBand | Self::TextBand)
  }

  /// The spec this name and tolerance give.
  ///
  /// # Errors
  ///
  /// [`BandMismatch`] for a band without a tolerance, or a tolerance on a gallery that has no band.
  pub const fn spec(self, tol: Option<u32>) -> Result<GallerySpec, BandMismatch> {
    match (self, tol) {
      (Self::CrossReader, None) => Ok(GallerySpec::CrossReader),
      (Self::Text, None) => Ok(GallerySpec::Text),
      (Self::CrossReaderBand, Some(tol)) => Ok(GallerySpec::CrossReaderLengthBand { tol }),
      (Self::TextBand, Some(tol)) => Ok(GallerySpec::TextLengthBand { tol }),
      (Self::CrossReaderBand | Self::TextBand, None) => Err(BandMismatch::NeedsTolerance(self)),
      (Self::CrossReader | Self::Text, Some(_)) => Err(BandMismatch::NoBand(self)),
    }
  }
}

/// A gallery name and a tolerance that do not go together; each front end adds how its users write a tolerance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum BandMismatch {
  /// A banded gallery was named without its tolerance.
  #[error("the gallery `{0}` needs a tolerance")]
  NeedsTolerance(GalleryName),
  /// A tolerance was given to a gallery that has no length band.
  #[error("the gallery `{0}` has no length band, so it takes no tolerance")]
  NoBand(GalleryName),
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, the_store::Closed)]
#[serde(rename_all = "snake_case")]
#[closed(no_display, no_from_str)]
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
