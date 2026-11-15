//! Content ids, and the normal form of a text that they hash.

use std::borrow::Cow;
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};
use unicode_normalization::{IsNormalized, UnicodeNormalization as _, is_nfc_quick};

use super::level::Level;

/// Domain separation for content ids; changing it changes every id.
const CONTENT_CONTEXT: &str = "thought-embeddings 2026-11 text content id v2";

// Deriving the context key is a full BLAKE3 hash of the context string; cloning a hasher that already holds it skips
// that work on every id (the ids are unchanged: the clone is the same hasher state).
/// A hasher in derive-key mode for [`CONTENT_CONTEXT`], cloned for each id.
static CONTENT_HASHER: LazyLock<blake3::Hasher> = LazyLock::new(|| blake3::Hasher::new_derive_key(CONTENT_CONTEXT));

// 64 bits: a corpus of a million distinct texts collides with probability about 3e-8, and every table that merges ids
// checks for collisions anyway, so a collision is an error, never a silent merge.
/// A text unit's identity: a hash of its [`Level`] and its [`normalize`]d text, never 0.
///
/// The value is the first eight bytes (little-endian) of a BLAKE3 derive-key hash of the level code and the
/// normalised UTF-8 text; 0 is reserved for [`NO_TEXT`](crate::layout::NO_TEXT) and remapped to 1.
///
/// # Examples
///
/// ```
/// use the_ir::{ContentId, Level};
///
/// let id = ContentId::of(Level::Sentence, "The cat sat.");
/// assert_eq!(id, ContentId::of(Level::Sentence, " The  cat\tsat. "));
/// assert_ne!(id, ContentId::of(Level::Word, "The cat sat."));
/// assert_ne!(id.0, 0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ContentId(pub u64);

impl ContentId {
  /// The id of `text` at `level`; equal texts (after [`normalize`]) at one level always get the same id.
  ///
  /// The level is part of the id. The text is taken as the source gives it and normalised before hashing, so
  /// whitespace and the encoding of accented letters do not matter.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{ContentId, Level};
  ///
  /// assert_eq!(ContentId::of(Level::Word, "caf\u{e9}"), ContentId::of(Level::Word, "cafe\u{301}"));
  /// ```
  #[must_use]
  pub fn of(level: Level, text: &str) -> Self {
    Self::of_normalized(level, &normalized(text))
  }

  /// The id of a text already in [`normalize`]d form; skips the normalisation [`of`](Self::of) would repeat.
  ///
  /// The level is hashed with the text, so one text at two levels has two ids. A text in any other form than the
  /// identity form gives an id no reader will match.
  pub(super) fn of_normalized(level: Level, normalized: &str) -> Self {
    let mut hasher = CONTENT_HASHER.clone();
    hasher.update(&[level.code()]);
    hasher.update(normalized.as_bytes());

    let bytes = hasher.finalize();
    let mut first = [0; 8];
    first.copy_from_slice(&bytes.as_bytes()[..8]);

    // 0 is the tables' "no text"; remapping it costs one id of 2^64.
    Self(u64::from_le_bytes(first).max(1))
  }
}

/// The identity form of a text: Unicode NFC, each run of whitespace made one space, and the ends trimmed.
///
/// Case and punctuation are kept. Sources differ in whitespace and in how they encode an accented letter (precomposed
/// or combining), not in what was read. Case and punctuation are what was on the screen, so two sentences that differ
/// only there stay two stimuli. Whitespace is every character Unicode calls white space (tabs, newlines, no-break and
/// ideographic spaces).
///
/// A text that holds only whitespace normalises to the empty text.
///
/// # Examples
///
/// ```
/// assert_eq!(the_ir::normalize("  The  cat\n sat. "), "The cat sat.");
/// assert_eq!(the_ir::normalize("cafe\u{301}"), "caf\u{e9}");
/// assert_eq!(the_ir::normalize("\u{3000}\t"), "");
/// ```
#[must_use]
pub fn normalize(text: &str) -> String {
  normalized(text).into_owned()
}

/// [`normalize`], borrowing `text` when it is already in identity form.
///
/// That is the common case for ASCII stimuli, so a lookup of a known text allocates nothing.
pub(super) fn normalized(text: &str) -> Cow<'_, str> {
  if is_identity_spacing(text) && (text.is_ascii() || is_nfc_quick(text.chars()) == IsNormalized::Yes) {
    return Cow::Borrowed(text);
  }

  // NFC first: two canonically equivalent texts must collapse to the same whitespace (U+2000 decomposes to U+2002).
  // One pass over the composed characters: a run of whitespace becomes one space, written only when a word follows it
  // and one came before it, so nothing is trimmed afterwards and no intermediate text is built.
  let mut out = String::with_capacity(text.len());
  let mut gap = false;

  for c in text.nfc() {
    if c.is_whitespace() {
      gap = !out.is_empty();

      continue;
    }

    if gap {
      out.push(' ');
      gap = false;
    }

    out.push(c);
  }

  Cow::Owned(out)
}

/// Whether `text`'s whitespace is already in identity form: single ASCII spaces between non-space characters.
///
/// The empty text is in identity form.
fn is_identity_spacing(text: &str) -> bool {
  let mut previous_space = true;

  for c in text.chars() {
    let space = c.is_whitespace();

    if space && (c != ' ' || previous_space) {
      return false;
    }

    previous_space = space;
  }

  !previous_space || text.is_empty()
}

#[cfg(test)]
mod tests;
