//! [`GallerySpec`]: which candidates a query is ranked against, and [`Positives`]: which of them are correct.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// The gallery a query is ranked in, hashed into the gallery's key.
///
/// | Spec | Candidates of query `i` | Positives |
/// | --- | --- | --- |
/// | [`CrossReader`](Self::CrossReader) | every gallery reading of another subject | readings of the same stimulus |
/// | [`CrossReaderLengthBand`](Self::CrossReaderLengthBand) | the same, whose stimulus is in the query's length bin | the same |
/// | [`Text`](Self::Text) | every text | the text of the query's stimulus |
/// | [`TextLengthBand`](Self::TextLengthBand) | texts whose gallery length is in the query's length bin | the same |
/// | [`Vocab`](Self::Vocab) | the `top` most frequent words of the training text | the query's own word |
///
/// A length bin ([`GallerySpec::length_bin`]) is one cell of a fixed partition of lengths into bins of `2 tol + 1`
/// words, so a bin holds as many lengths as a window of `+-tol` would, but is not centred on the query.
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
/// assert_eq!(spec.to_string(), "text, length bins of 3 words");
/// assert_eq!(spec.label(), "text_length_band:1");
/// assert_eq!("text_length_band:1".parse(), Ok(spec));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GallerySpec {
  /// Other subjects' readings; positives are their readings of the query's stimulus.
  CrossReader,
  /// Other subjects' readings whose stimulus length is in the query's stimulus's length bin.
  CrossReaderLengthBand {
    /// The half-width of a bin: bins are `2 tol + 1` words wide.
    tol: u32,
  },
  /// Distinct texts, one vector each; the positive is the query's own text.
  Text,
  /// Texts whose gallery length (the median word count of their readings) is in the query's length bin.
  TextLengthBand {
    /// The half-width of a bin: bins are `2 tol + 1` words wide.
    tol: u32,
  },
  /// The `top` most frequent words of the training text, one vector each ([`Gallery::vocab`]); the positive is the
  /// query's own word, and a query whose word is outside them is dropped and counted. Every word of the training
  /// text, uncut, is [`Text`](Self::Text) over word texts, labelled `vocab:all`.
  ///
  /// [`Gallery::vocab`]: crate::Gallery::vocab
  Vocab {
    /// How many words: the most frequent first, a tie broken by the smaller content id.
    top: u32,
  },
}

impl GallerySpec {
  /// Which candidates are correct for a query of this gallery.
  #[must_use]
  pub const fn positives(self) -> Positives {
    match self {
      Self::CrossReader | Self::CrossReaderLengthBand { .. } => Positives::OtherReaders,
      Self::Text | Self::TextLengthBand { .. } | Self::Vocab { .. } => Positives::OneText,
    }
  }

  /// The bin half-width of a banded gallery, `None` for a full gallery.
  #[must_use]
  pub const fn band(self) -> Option<u32> {
    match self {
      Self::CrossReaderLengthBand { tol } | Self::TextLengthBand { tol } => Some(tol),
      Self::CrossReader | Self::Text | Self::Vocab { .. } => None,
    }
  }

  /// The stratum a length falls in on a banded gallery: the length itself at `tol` 0, otherwise
  /// `floor(length / (2 tol + 1))`; `None` for an unknown (NaN) length and on a full gallery, which has no strata.
  ///
  /// A query's candidates are the entries of its own stratum, so the reported chance is the exact chance of a scorer
  /// that knows the gallery but not the query's place in its bin.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::GallerySpec;
  ///
  /// let spec = GallerySpec::TextLengthBand { tol: 1 };
  ///
  /// assert_eq!(spec.length_bin(5.0), Some(1.0), "3, 4 and 5 words");
  /// assert_eq!(spec.length_bin(6.0), Some(2.0), "6, 7 and 8 words");
  /// assert_eq!(GallerySpec::TextLengthBand { tol: 0 }.length_bin(4.5), Some(4.5), "exact at tol 0");
  /// assert_eq!(spec.length_bin(f64::NAN), None);
  /// assert_eq!(GallerySpec::Text.length_bin(5.0), None);
  /// ```
  #[must_use]
  pub fn length_bin(self, length: f64) -> Option<f64> {
    let tol = self.band()?;

    if !length.is_finite() {
      return None;
    }

    if tol == 0 {
      return Some(length);
    }

    Some((length / f64::from(2 * tol + 1)).floor())
  }

  /// Whether the candidates are texts rather than readings.
  #[must_use]
  pub const fn is_text(self) -> bool {
    matches!(self, Self::Text | Self::TextLengthBand { .. } | Self::Vocab { .. })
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
      Self::Vocab { .. } => GalleryKind::Vocab,
    }
  }

  /// The kind's serde name: `cross_reader`, `cross_reader_length_band`, `text`, `text_length_band` or `vocab`.
  #[must_use]
  pub const fn kind_name(self) -> &'static str {
    self.kind().name()
  }

  /// The name a caller picks the gallery by (`text-band`), and its band, or a vocabulary's size.
  #[must_use]
  pub const fn name(self) -> (GalleryName, Option<u32>) {
    match self {
      Self::CrossReader => (GalleryName::CrossReader, None),
      Self::CrossReaderLengthBand { tol } => (GalleryName::CrossReaderBand, Some(tol)),
      Self::Text => (GalleryName::Text, None),
      Self::TextLengthBand { tol } => (GalleryName::TextBand, Some(tol)),
      Self::Vocab { top } => (GalleryName::Vocab, Some(top)),
    }
  }

  /// The label a gallery's card goes by: its kind, and its band or a vocabulary's size after a colon
  /// (`text_length_band:1`, `vocab:250`).
  ///
  /// [`FromStr`] reads it back, and reads `vocab:all` as [`Text`](Self::Text).
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::GallerySpec;
  ///
  /// assert_eq!(GallerySpec::Vocab { top: 250 }.label(), "vocab:250");
  /// assert_eq!("vocab:250".parse(), Ok(GallerySpec::Vocab { top: 250 }));
  /// assert_eq!("vocab:all".parse(), Ok(GallerySpec::Text), "every word: the text gallery over words");
  /// ```
  #[must_use]
  pub fn label(self) -> String {
    match (self.band(), self) {
      (Some(tol), _) => format!("{}:{tol}", self.kind_name()),
      (None, Self::Vocab { top }) => format!("{}:{top}", self.kind_name()),
      (None, _) => self.kind_name().to_owned(),
    }
  }
}

/// The label `FromStr` reads as [`GallerySpec::Text`]: every word of the text, as a vocabulary.
pub const VOCAB_ALL: &str = "vocab:all";

/// A gallery label [`GallerySpec::label`] did not write.
///
/// # Examples
///
/// ```
/// use the_verdict::GallerySpec;
///
/// let error = "everyone".parse::<GallerySpec>().unwrap_err();
/// assert!(error.to_string().starts_with(r#"unknown gallery label "everyone"; choose one of cross_reader"#));
/// ```
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
  "unknown gallery label {0:?}; choose one of cross_reader, cross_reader_length_band:TOL, text, \
   text_length_band:TOL, vocab:TOP, vocab:all"
)]
pub struct UnknownGallery(pub String);

impl FromStr for GallerySpec {
  type Err = UnknownGallery;

  fn from_str(text: &str) -> Result<Self, Self::Err> {
    if text == VOCAB_ALL {
      return Ok(Self::Text);
    }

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
      (Some(GalleryKind::Vocab), Some(top)) => Ok(Self::Vocab { top }),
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
  /// [`GallerySpec::Vocab`].
  Vocab,
}

/// A gallery as the command line and the Python package name it: `cross-reader`, `cross-reader-band`, `text`,
/// `text-band` or `vocab`; the banded ones also take a tolerance in words, and `vocab` a number of words (none: every
/// word, the text gallery).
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
  /// The same, narrowed to readings of the query's length bin.
  CrossReaderBand,
  /// One candidate per stimulus text.
  Text,
  /// The same, narrowed to texts of the query's length bin.
  TextBand,
  /// The most frequent words of the training text, or every word.
  Vocab,
}

impl GalleryName {
  /// Whether the gallery is narrowed to a length band, and so takes a tolerance.
  #[must_use]
  pub const fn is_band(self) -> bool {
    matches!(self, Self::CrossReaderBand | Self::TextBand)
  }

  /// The spec this name and tolerance give; for `vocab`, the number is the vocabulary's size.
  ///
  /// # Errors
  ///
  /// [`BandMismatch`] for a band without a tolerance, or a tolerance on a gallery that has no band.
  pub const fn spec(self, tol: Option<u32>) -> Result<GallerySpec, BandMismatch> {
    match (self, tol) {
      (Self::CrossReader, None) => Ok(GallerySpec::CrossReader),
      (Self::Text | Self::Vocab, None) => Ok(GallerySpec::Text),
      (Self::CrossReaderBand, Some(tol)) => Ok(GallerySpec::CrossReaderLengthBand { tol }),
      (Self::TextBand, Some(tol)) => Ok(GallerySpec::TextLengthBand { tol }),
      (Self::Vocab, Some(top)) => Ok(GallerySpec::Vocab { top }),
      (Self::CrossReaderBand | Self::TextBand, None) => Err(BandMismatch::NeedsTolerance(self)),
      (Self::CrossReader | Self::Text, Some(_)) => Err(BandMismatch::NoBand(self)),
    }
  }
}

/// A gallery name and a tolerance that do not go together; each front end adds how its users write a tolerance.
///
/// # Examples
///
/// ```
/// use the_verdict::GalleryName;
///
/// let missing = GalleryName::TextBand.spec(None).unwrap_err();
/// assert_eq!(missing.to_string(), "the gallery `text-band` needs a tolerance");
///
/// let extra = GalleryName::Text.spec(Some(2)).unwrap_err();
/// assert_eq!(extra.to_string(), "the gallery `text` has no length band, so it takes no tolerance");
/// ```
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
    if let Self::Vocab { top } = self {
      return write!(f, "the {top} most frequent training words");
    }

    let name = if self.is_text() { "text" } else { "cross-reader" };

    match self.band() {
      Some(0) => write!(f, "{name}, exact length"),
      Some(tol) => write!(f, "{name}, length bins of {} words", 2 * tol + 1),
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
