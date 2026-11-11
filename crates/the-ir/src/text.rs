//! Stimulus text, identified by content: the same sentence read by twelve people, or in two datasets, is one id.
//!
//! A text unit is a [`Level`] and a [`normalize`]d string; its [`ContentId`] hashes both, so ids agree across
//! recordings, datasets and machines without any shared registry. A [`TextTable`] holds the distinct units of a
//! recording or a dataset and refuses an id that would name two texts.
//!
//! ```
//! use the_ir::{ContentId, Level, TextTable};
//!
//! # fn main() -> Result<(), the_ir::IrError> {
//! let mut table = TextTable::new();
//! let id = table.insert(Level::Sentence, "  The cat\nsat. ")?;
//! assert_eq!(id, ContentId::of(Level::Sentence, "The cat sat."));
//! assert_eq!(table.get(id), Some((Level::Sentence, "The cat sat.")));
//! # Ok(())
//! # }
//! ```

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};
use the_store::{FileEntry, Npy, NpyWriter};
use unicode_normalization::{IsNormalized, UnicodeNormalization as _, is_nfc_quick};

use crate::error::IrError;
use crate::layout::{TEXT_BYTES, TEXT_UNITS, unit};

/// The level of a text unit: what kind of stimulus a [`ContentId`] names.
///
/// The level is part of the id, so the word `Stop` and the one-word sentence `Stop` are two units. Its code is
/// stored in the [`unit::LEVEL`] column of [`TEXT_UNITS`].
///
/// ```
/// use the_ir::Level;
///
/// assert_eq!(Level::from_code(u64::from(Level::Word.code())), Some(Level::Word));
/// assert_eq!(Level::Word.name(), "word");
/// assert_eq!(Level::from_code(6), None);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum Level {
  /// A passage, story or document.
  Passage = 0,
  /// A sentence.
  Sentence = 1,
  /// A word.
  Word = 2,
  /// A label naming what a trial was about (a concept, a cued word, an image class).
  Label = 3,
  /// A character, for scripts whose readers or sources time characters rather than words (Chinese).
  Character = 4,
  /// A phoneme, for listening data aligned below the word.
  Phoneme = 5,
}

impl Level {
  /// Every level, in code order, so `Level::ALL[code]` is the level with that code.
  pub const ALL: [Self; 6] = [
    Self::Passage,
    Self::Sentence,
    Self::Word,
    Self::Label,
    Self::Character,
    Self::Phoneme,
  ];

  /// The level with this code, or `None` for a code no level has.
  ///
  /// # Arguments
  ///
  /// * `code` - a value of the [`unit::LEVEL`] column, as read from [`TEXT_UNITS`].
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::Level;
  ///
  /// assert_eq!(Level::from_code(1), Some(Level::Sentence));
  /// assert_eq!(Level::from_code(u64::MAX), None);
  /// ```
  #[must_use]
  pub fn from_code(code: u64) -> Option<Self> {
    usize::try_from(code).ok().and_then(|code| Self::ALL.get(code)).copied()
  }

  /// The code stored in the [`unit::LEVEL`] column of [`TEXT_UNITS`] and hashed into every [`ContentId`].
  ///
  /// # Examples
  ///
  /// ```
  /// assert_eq!(the_ir::Level::Label.code(), 3);
  /// ```
  #[must_use]
  pub const fn code(self) -> u8 {
    self as u8
  }

  /// The name used in reports and in the per-level counts of recordings and datasets; equal to its serde name.
  ///
  /// # Examples
  ///
  /// ```
  /// assert_eq!(the_ir::Level::Character.name(), "character");
  /// ```
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Passage => "passage",
      Self::Sentence => "sentence",
      Self::Word => "word",
      Self::Label => "label",
      Self::Character => "character",
      Self::Phoneme => "phoneme",
    }
  }
}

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
  /// # Arguments
  ///
  /// * `level` - what kind of unit the text is; part of the id.
  /// * `text` - the text as the source gives it; it is normalised before hashing, so whitespace and the encoding
  ///   of accented letters do not matter.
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
  /// # Arguments
  ///
  /// * `level` - the unit's level, hashed with the text so one text at two levels has two ids.
  /// * `normalized` - the text in identity form; passing any other form gives an id no reader will match.
  fn of_normalized(level: Level, normalized: &str) -> Self {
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

/// The identity form of a text: Unicode NFC, whitespace runs collapsed to one space and trimmed; case and punctuation
/// kept.
///
/// Sources differ in whitespace and in how they encode an accented letter (precomposed or combining), not in what was
/// read; case and punctuation are what was on the screen, so two sentences that differ only there stay two stimuli.
/// Whitespace is every character Unicode calls white space (tabs, newlines, no-break and ideographic spaces).
///
/// # Arguments
///
/// * `text` - any text; the result is empty when it holds only whitespace.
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

/// [`normalize`], borrowing `text` when it is already in identity form (the common case for ASCII stimuli), so a
/// lookup of a known text allocates nothing.
///
/// # Arguments
///
/// * `text` - any text.
fn normalized(text: &str) -> Cow<'_, str> {
  if is_identity_spacing(text) && (text.is_ascii() || is_nfc_quick(text.chars()) == IsNormalized::Yes) {
    return Cow::Borrowed(text);
  }

  // NFC first: two canonically equivalent texts must collapse to the same whitespace (U+2000 decomposes to U+2002).
  let mut out = String::with_capacity(text.len());

  for word in text.nfc().collect::<String>().split_whitespace() {
    if !out.is_empty() {
      out.push(' ');
    }

    out.push_str(word);
  }

  Cow::Owned(out)
}

/// Whether `text`'s whitespace is already in identity form: single ASCII spaces between non-space characters.
///
/// # Arguments
///
/// * `text` - any text; the empty text is in identity form.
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

/// Every distinct text unit of a recording or a dataset, by id.
///
/// Units are kept normalised and in id order, which is the order [`write`](Self::write) stores them in, so two
/// tables with the same units write the same bytes.
///
/// ```
/// use the_ir::{Level, TextTable};
///
/// # fn main() -> Result<(), the_ir::IrError> {
/// let mut recording = TextTable::new();
/// recording.insert(Level::Word, "cat")?;
/// let mut dataset = TextTable::new();
/// dataset.insert(Level::Word, "cat")?;
/// dataset.insert(Level::Word, "dog")?;
/// dataset.merge(&recording)?;
/// assert_eq!((dataset.len(), dataset.count(Level::Word)), (2, 2));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TextTable {
  /// The units by id: each id's level and normalised text.
  units: BTreeMap<ContentId, (Level, String)>,
}

impl TextTable {
  /// An empty table.
  ///
  /// # Examples
  ///
  /// ```
  /// assert!(the_ir::TextTable::new().is_empty());
  /// ```
  #[must_use]
  pub fn new() -> Self {
    Self::default()
  }

  /// Adds `text` at `level` and returns its id; adding it again is free.
  ///
  /// # Arguments
  ///
  /// * `level` - what kind of unit the text is.
  /// * `text` - the text as the source gives it; it is stored [`normalize`]d.
  ///
  /// # Errors
  ///
  /// [`IrError::Collision`] if a different text of the same level already has the id, and [`IrError::Invalid`]
  /// for a text that is empty once normalised (no stimulus is nothing).
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{Level, TextTable};
  ///
  /// # fn main() -> Result<(), the_ir::IrError> {
  /// let mut table = TextTable::new();
  /// let id = table.insert(Level::Word, "cat")?;
  /// assert_eq!(table.insert(Level::Word, " cat ")?, id);
  /// assert!(table.insert(Level::Word, " \n ").is_err());
  /// assert_eq!(table.len(), 1);
  /// # Ok(())
  /// # }
  /// ```
  pub fn insert(&mut self, level: Level, text: &str) -> Result<ContentId, IrError> {
    let normalized = normalized(text);

    if normalized.is_empty() {
      return Err(IrError::invalid("text table", format!("an empty {level:?} text")));
    }

    let id = ContentId::of_normalized(level, &normalized);
    self.insert_normalized(id, level, normalized)?;

    Ok(id)
  }

  /// Adds a unit already normalised and hashed, allocating only when it is new.
  ///
  /// # Arguments
  ///
  /// * `id` - the unit's id, which the caller computed from `level` and `text` (or read and checked).
  /// * `level` - the unit's level.
  /// * `text` - the text in identity form, borrowed when the caller has it so a known unit allocates nothing.
  ///
  /// # Errors
  ///
  /// [`IrError::Collision`] if `id` already names another text or level.
  fn insert_normalized(&mut self, id: ContentId, level: Level, text: Cow<'_, str>) -> Result<(), IrError> {
    match self.units.get(&id) {
      Some((seen_level, seen)) if *seen_level == level && *seen == text => Ok(()),
      Some((_, seen)) => Err(IrError::Collision {
        id: id.0,
        first: seen.clone(),
        second: text.into_owned(),
      }),
      None => {
        self.units.insert(id, (level, text.into_owned()));
        Ok(())
      }
    }
  }

  /// Adds every unit of `other`.
  ///
  /// # Arguments
  ///
  /// * `other` - a table whose units are added; units already present are skipped.
  ///
  /// # Errors
  ///
  /// [`IrError::Collision`] if an id names different texts in the two tables; units before it in id order are
  /// already added.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{Level, TextTable};
  ///
  /// # fn main() -> Result<(), the_ir::IrError> {
  /// let (mut first, mut second) = (TextTable::new(), TextTable::new());
  /// first.insert(Level::Word, "cat")?;
  /// second.insert(Level::Word, "cat")?;
  /// second.insert(Level::Word, "dog")?;
  /// first.merge(&second)?;
  /// assert_eq!(first, second);
  /// # Ok(())
  /// # }
  /// ```
  pub fn merge(&mut self, other: &Self) -> Result<(), IrError> {
    for (&id, (level, text)) in &other.units {
      self.insert_normalized(id, *level, Cow::Borrowed(text))?;
    }

    Ok(())
  }

  /// The level and normalised text of `id`, or `None` when the table does not hold it.
  ///
  /// # Arguments
  ///
  /// * `id` - a unit's id, from [`insert`](Self::insert) or [`ContentId::of`].
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{ContentId, Level, TextTable};
  ///
  /// # fn main() -> Result<(), the_ir::IrError> {
  /// let mut table = TextTable::new();
  /// let id = table.insert(Level::Label, "dog")?;
  /// assert_eq!(table.get(id), Some((Level::Label, "dog")));
  /// assert_eq!(table.get(ContentId(1)), None);
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn get(&self, id: ContentId) -> Option<(Level, &str)> {
    self.units.get(&id).map(|(level, text)| (*level, text.as_str()))
  }

  /// Whether the table holds `id`.
  ///
  /// # Arguments
  ///
  /// * `id` - a unit's id, from [`insert`](Self::insert) or [`ContentId::of`].
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{ContentId, Level, TextTable};
  ///
  /// # fn main() -> Result<(), the_ir::IrError> {
  /// let mut table = TextTable::new();
  /// table.insert(Level::Word, "cat")?;
  /// assert!(table.contains(ContentId::of(Level::Word, " cat")));
  /// assert!(!table.contains(ContentId::of(Level::Label, "cat")), "the level is part of the id");
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn contains(&self, id: ContentId) -> bool {
    self.units.contains_key(&id)
  }

  /// The number of units, over every level.
  ///
  /// # Examples
  ///
  /// See [`count`](Self::count).
  #[must_use]
  pub fn len(&self) -> usize {
    self.units.len()
  }

  /// Whether the table holds no unit.
  ///
  /// # Examples
  ///
  /// See [`count`](Self::count).
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.units.is_empty()
  }

  /// The number of units at `level`.
  ///
  /// # Arguments
  ///
  /// * `level` - the level to count.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{Level, TextTable};
  ///
  /// # fn main() -> Result<(), the_ir::IrError> {
  /// let mut table = TextTable::new();
  /// assert!(table.is_empty());
  /// table.insert(Level::Word, "cat")?;
  /// table.insert(Level::Label, "cat")?;
  /// assert_eq!((table.len(), table.count(Level::Word), table.count(Level::Sentence)), (2, 1, 0));
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn count(&self, level: Level) -> usize {
    self.units.values().filter(|(l, _)| *l == level).count()
  }

  /// Every unit as `(id, level, text)`, in id order.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{Level, TextTable};
  ///
  /// # fn main() -> Result<(), the_ir::IrError> {
  /// let mut table = TextTable::new();
  /// table.insert(Level::Word, "dog")?;
  /// table.insert(Level::Word, "cat")?;
  /// let ids: Vec<_> = table.iter().map(|(id, _, _)| id).collect();
  /// assert!(ids.is_sorted() && ids.len() == 2);
  /// # Ok(())
  /// # }
  /// ```
  pub fn iter(&self) -> impl Iterator<Item = (ContentId, Level, &str)> {
    self
      .units
      .iter()
      .map(|(&id, (level, text))| (id, *level, text.as_str()))
  }

  /// Writes [`TEXT_UNITS`] and [`TEXT_BYTES`] into `dir`, units in id order, and returns their entries.
  ///
  /// # Arguments
  ///
  /// * `dir` - the artifact directory; the `text/` folder is created inside it.
  ///
  /// # Errors
  ///
  /// [`IrError::Store`] if a file cannot be written.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{Level, TextTable};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// let mut table = TextTable::new();
  /// table.insert(Level::Sentence, "The cat sat.")?;
  /// let entries = table.write(dir.path())?;
  /// assert_eq!(entries.len(), 2);
  /// assert_eq!(TextTable::read(dir.path())?, table);
  /// # Ok(())
  /// # }
  /// ```
  pub fn write(&self, dir: &Path) -> Result<Vec<FileEntry>, IrError> {
    let mut units = Vec::with_capacity(self.units.len());
    let mut bytes = Vec::with_capacity(self.units.values().map(|(_, text)| text.len()).sum());

    for (id, level, text) in self.iter() {
      units.push([id.0, u64::from(level.code()), bytes.len() as u64, text.len() as u64]);
      bytes.extend_from_slice(text.as_bytes());
    }

    Ok(vec![
      NpyWriter::write_array(
        dir,
        TEXT_UNITS,
        &[units.len() as u64, unit::WIDTH as u64],
        units.as_flattened(),
      )?,
      NpyWriter::write_array(dir, TEXT_BYTES, &[bytes.len() as u64], &bytes)?,
    ])
  }

  /// Reads the two files [`write`](Self::write) wrote, checking every id against its text.
  ///
  /// # Arguments
  ///
  /// * `dir` - the artifact directory holding [`TEXT_UNITS`] and [`TEXT_BYTES`].
  ///
  /// # Errors
  ///
  /// [`IrError::Store`] if a file is missing or cannot be mapped, and [`IrError::Invalid`] if a table has the wrong
  /// shape, units are not in strictly increasing id order (a repeated or reordered row), a range leaves the bytes, a
  /// text is not UTF-8, a level is unknown, a text is stored unnormalised, or an id does not match its text.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{IrError, Level, TextTable};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// assert!(matches!(TextTable::read(dir.path()), Err(IrError::Store(_))), "nothing written yet");
  /// let mut table = TextTable::new();
  /// table.insert(Level::Label, "house")?;
  /// table.write(dir.path())?;
  /// assert_eq!(TextTable::read(dir.path())?, table);
  /// # Ok(())
  /// # }
  /// ```
  pub fn read(dir: &Path) -> Result<Self, IrError> {
    let units = Npy::open(dir.join(TEXT_UNITS))?;
    let bytes = Npy::open(dir.join(TEXT_BYTES))?;
    let rows: &[[u64; unit::WIDTH]] = typed(dir, TEXT_UNITS, &units)?;
    let data: &[u8] = bytes.as_slice()?;
    let mut table = Self::new();
    let mut previous = None;

    for &[id, level, start, len] in rows {
      // Strictly increasing ids refuse repeated and reordered rows alike, so one table has one byte form.
      if previous.is_some_and(|previous| id <= previous) {
        return Err(IrError::invalid(
          dir,
          format!("text {id:016x} does not follow the previous unit in id order"),
        ));
      }

      previous = Some(id);

      let range = usize::try_from(start)
        .ok()
        .zip(start.checked_add(len).and_then(|end| usize::try_from(end).ok()))
        .filter(|&(_, end)| end <= data.len())
        .ok_or_else(|| IrError::invalid(dir, format!("text {id:016x} leaves {TEXT_BYTES}")))?;

      let text = std::str::from_utf8(&data[range.0..range.1])
        .map_err(|error| IrError::invalid(dir, format!("text {id:016x} is not UTF-8: {error}")))?;

      let level = Level::from_code(level).ok_or_else(|| IrError::invalid(dir, format!("text level {level}")))?;

      if normalized(text) != text {
        return Err(IrError::invalid(dir, format!("text {id:016x} is stored unnormalised")));
      }

      let expected = ContentId::of_normalized(level, text);

      if expected.0 != id {
        return Err(IrError::invalid(
          dir,
          format!("text {id:016x} hashes to {:016x}", expected.0),
        ));
      }

      table.insert_normalized(expected, level, Cow::Borrowed(text))?;
    }

    Ok(table)
  }
}

/// Views a two-dimensional NPY table as rows of `W` values of `T`, without a copy.
///
/// # Arguments
///
/// * `dir` - the artifact directory, named in errors.
/// * `name` - the table's file name, named in errors; formatted only when one is raised, so a caller on a hot path
///   can pass a lazy [`Display`](std::fmt::Display) instead of a built `String`.
/// * `npy` - the mapped table.
///
/// # Errors
///
/// [`IrError::Invalid`] if the table is not `(n, W)`, and [`IrError::Store`] if its dtype is not `T`.
pub(crate) fn typed<'a, T: the_store::NpyDtype, const W: usize>(
  dir: &Path,
  name: impl std::fmt::Display,
  npy: &'a Npy,
) -> Result<&'a [[T; W]], IrError>
where
  [T; W]: bytemuck::Pod,
{
  if npy.shape().len() != 2 || npy.shape()[1] != W as u64 {
    return Err(IrError::invalid(
      dir,
      format!("{name} has shape {:?}, expected (n, {W})", npy.shape()),
    ));
  }

  bytemuck::try_cast_slice(npy.as_slice::<T>()?).map_err(|error| IrError::invalid(dir, format!("{name}: {error:?}")))
}

// Stored codes are read back through `ALL[code]` and counts are named in `ALL` order, so a reordered `ALL` fails the
// build.
/// Checks at compile time that [`Level::ALL`] lists the levels in code order.
const _: () = {
  let mut i = 0;

  while i < Level::ALL.len() {
    assert!(Level::ALL[i] as usize == i, "Level::ALL is out of code order");

    i += 1;
  }
};

#[cfg(test)]
mod tests {
  use proptest::prelude::*;

  use super::*;

  /// The result type of tests that use `?`.
  type TestResult = Result<(), Box<dyn std::error::Error>>;

  /// The original, allocation-heavy definition of [`normalize`]: the oracle the fast path must agree with.
  fn reference_normalize(text: &str) -> String {
    text
      .nfc()
      .collect::<String>()
      .split_whitespace()
      .collect::<Vec<_>>()
      .join(" ")
  }

  #[test]
  fn equal_texts_share_an_id_and_levels_keep_them_apart() {
    let a = ContentId::of(Level::Sentence, "The cat sat.");
    assert_eq!(a, ContentId::of(Level::Sentence, " The  cat\tsat. "));

    assert_ne!(
      a,
      ContentId::of(Level::Sentence, "the cat sat."),
      "case is what was on screen"
    );

    assert_ne!(a, ContentId::of(Level::Word, "The cat sat."));
    assert_ne!(a.0, 0);
  }

  #[test]
  fn content_ids_are_pinned_to_their_published_values() {
    // Every lowered artifact stores these ids; a change to the context, the level byte or the hash must fail here.
    let hasher = || blake3::Hasher::new_derive_key(CONTENT_CONTEXT);
    let mut expected = hasher();
    expected.update(&[Level::Sentence.code()]);
    expected.update(b"The cat sat.");

    let mut first = [0; 8];
    first.copy_from_slice(&expected.finalize().as_bytes()[..8]);

    assert_eq!(
      ContentId::of(Level::Sentence, "The cat sat.").0,
      u64::from_le_bytes(first)
    );

    assert_eq!(ContentId::of(Level::Word, "cat").0, 0x1935_7126_f302_ead3);
  }

  #[test]
  fn identity_spacing_is_single_ascii_spaces_between_words() {
    for text in ["", "a", "a b", "a b c", "caf\u{e9} x"] {
      assert!(is_identity_spacing(text), "{text:?}");
    }

    for text in [" ", " a", "a ", "a  b", "a\tb", "a\u{a0}b", "a\nb", "\u{3000}"] {
      assert!(!is_identity_spacing(text), "{text:?}");
    }
  }

  #[test]
  fn normalising_borrows_text_already_in_identity_form() {
    assert!(matches!(normalized("The cat sat."), Cow::Borrowed(_)));
    assert!(matches!(normalized("caf\u{e9} au lait"), Cow::Borrowed(_)));

    assert!(
      matches!(normalized("cafe\u{301}"), Cow::Owned(_)),
      "a combining accent is recomposed"
    );

    assert!(matches!(normalized("a  b"), Cow::Owned(_)));
  }

  #[test]
  fn canonically_equivalent_whitespace_collapses_like_any_other() {
    // U+2000 EN QUAD decomposes canonically to U+2002 EN SPACE; both are white space.
    assert_eq!(normalize("a\u{2000}\u{2002}b"), "a b");
    assert_eq!(normalize("\u{2000}"), "");
  }

  #[test]
  fn a_table_round_trips_and_rejects_empty_texts() -> TestResult {
    let dir = tempfile::tempdir()?;
    let mut table = TextTable::new();
    let sentence = table.insert(Level::Sentence, "Ünïcode   reads fine.")?;
    let word = table.insert(Level::Word, "fine.")?;

    assert_eq!(table.insert(Level::Word, "fine.")?, word, "a second insert is free");

    assert!(matches!(
      table.insert(Level::Word, " \n "),
      Err(IrError::Invalid { .. })
    ));

    table.write(dir.path())?;

    let read = TextTable::read(dir.path())?;
    assert_eq!(read, table);
    assert_eq!(read.get(sentence), Some((Level::Sentence, "Ünïcode reads fine.")));
    assert_eq!((read.count(Level::Sentence), read.count(Level::Word)), (1, 1));

    Ok(())
  }

  #[test]
  fn an_empty_table_round_trips() -> TestResult {
    let dir = tempfile::tempdir()?;
    let entries = TextTable::new().write(dir.path())?;

    assert_eq!(entries.len(), 2);
    assert!(TextTable::read(dir.path())?.is_empty());

    Ok(())
  }

  #[test]
  fn merging_detects_an_id_that_names_two_texts() -> TestResult {
    let mut a = TextTable::new();
    a.insert(Level::Word, "x")?;

    let mut forged = TextTable::new();
    forged.insert_normalized(ContentId::of(Level::Word, "x"), Level::Word, Cow::Borrowed("y"))?;

    let Err(IrError::Collision { first, second, .. }) = a.merge(&forged) else {
      return Err("a forged id merged".into());
    };

    assert_eq!((first.as_str(), second.as_str()), ("x", "y"));

    Ok(())
  }

  #[test]
  fn the_same_id_at_another_level_is_a_collision() -> TestResult {
    let mut table = TextTable::new();
    let id = table.insert(Level::Word, "x")?;
    let error = table.insert_normalized(id, Level::Label, Cow::Borrowed("x"));

    assert!(matches!(&error, Err(IrError::Collision { .. })), "{error:?}");

    assert!(
      error.is_err_and(|error| error.to_string().ends_with("names both \"x\" and \"x\" at two levels")),
      "the message names the level as the difference"
    );

    Ok(())
  }

  /// Writes a units table and a bytes blob by hand, so tests can store what [`TextTable::write`] never would.
  fn forge(dir: &Path, rows: &[[u64; unit::WIDTH]], bytes: &[u8]) -> TestResult {
    NpyWriter::write_array(
      dir,
      TEXT_UNITS,
      &[rows.len() as u64, unit::WIDTH as u64],
      rows.as_flattened(),
    )?;

    NpyWriter::write_array(dir, TEXT_BYTES, &[bytes.len() as u64], bytes)?;

    Ok(())
  }

  /// Reads a forged table and returns its error's message.
  fn refusal(rows: &[[u64; unit::WIDTH]], bytes: &[u8]) -> Result<String, Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    forge(dir.path(), rows, bytes)?;

    match TextTable::read(dir.path()) {
      Err(IrError::Invalid { reason, .. }) => Ok(reason),
      other => Err(format!("expected an invalid table, got {other:?}").into()),
    }
  }

  #[test]
  fn reading_refuses_every_kind_of_tampered_unit() -> TestResult {
    let id = ContentId::of(Level::Word, "cat").0;
    let word = u64::from(Level::Word.code());

    assert!(refusal(&[[id, word, 0, 4]], b"cat")?.contains("leaves"));
    assert!(refusal(&[[id, word, u64::MAX, 2]], b"cat")?.contains("leaves"));
    assert!(refusal(&[[id, word, 0, 2]], b"\xff\xfe")?.contains("UTF-8"));
    assert!(refusal(&[[id, 9, 0, 3]], b"cat")?.contains("level 9"));
    assert!(refusal(&[[id, word, 0, 4]], b"cat ")?.contains("unnormalised"));
    assert!(refusal(&[[id ^ 1, word, 0, 3]], b"cat")?.contains("hashes to"));
    assert!(refusal(&[[id, word, 0, 3]], b"dog")?.contains("hashes to"));

    // A repeated row and two rows out of id order: each would read back as a valid table if order were not checked.
    let dog = ContentId::of(Level::Word, "dog").0;
    assert!(refusal(&[[id, word, 0, 3], [id, word, 0, 3]], b"cat")?.contains("does not follow"));

    // "cat" is bytes 0..3 and "dog" bytes 3..6; sorting the rows puts them in id order.
    let mut in_order = [[id, word, 0, 3], [dog, word, 3, 3]];
    in_order.sort_unstable();

    let dir = tempfile::tempdir()?;
    forge(dir.path(), &in_order, b"catdog")?;

    assert_eq!(
      TextTable::read(dir.path())?.len(),
      2,
      "the same rows in id order read back"
    );

    assert!(refusal(&[in_order[1], in_order[0]], b"catdog")?.contains("does not follow"));

    let dir = tempfile::tempdir()?;
    NpyWriter::write_array(dir.path(), TEXT_UNITS, &[1, 3], &[id, word, 0])?;
    NpyWriter::write_array(dir.path(), TEXT_BYTES, &[3], b"cat")?;

    assert!(
      matches!(TextTable::read(dir.path()), Err(IrError::Invalid { .. })),
      "three columns"
    );

    Ok(())
  }

  #[test]
  fn reading_a_table_that_was_never_written_is_a_store_error() -> TestResult {
    let dir = tempfile::tempdir()?;
    assert!(matches!(TextTable::read(dir.path()), Err(IrError::Store(_))));

    Ok(())
  }

  /// Short texts mixing words, ASCII and Unicode whitespace, and precomposed and combining accents, so the edges
  /// of the fast path (a trailing space, a lone combining mark) come up in every run.
  fn tricky_text() -> impl Strategy<Value = String> {
    let piece = prop_oneof![
      Just(" ".to_owned()),
      Just("\t".to_owned()),
      Just("\u{a0}".to_owned()),
      Just("\u{2000}".to_owned()),
      Just("\u{301}".to_owned()),
      Just("e\u{301}".to_owned()),
      Just("\u{e9}".to_owned()),
      "[a-z]{1,3}",
      "\\PC",
    ];

    prop::collection::vec(piece, 0..10).prop_map(|pieces| pieces.concat())
  }

  proptest! {
    /// The borrowing fast path normalises every text exactly as the original definition did.
    #[test]
    fn normalize_agrees_with_its_reference(text in tricky_text()) {
      prop_assert_eq!(normalize(&text), reference_normalize(&text));
    }

    /// Normalising is idempotent, and its result is NFC with single ASCII spaces between words and none at the ends.
    #[test]
    fn normalize_is_idempotent_and_leaves_identity_spacing(text in tricky_text()) {
      let once = normalize(&text);
      prop_assert_eq!(normalize(&once), once.clone());
      prop_assert!(unicode_normalization::is_nfc(&once));
      prop_assert!(!once.starts_with(' ') && !once.ends_with(' ') && !once.contains("  "), "{:?}", once);
      prop_assert!(once.chars().all(|c| c == ' ' || !c.is_whitespace()), "{:?}", once);
    }

    /// Whatever is inserted reads back from disk unchanged, with the same ids.
    #[test]
    fn any_table_round_trips_through_its_files(texts in prop::collection::vec(("\\PC{1,12}", 0_u64..6), 0..16)) {
      let dir = tempfile::tempdir().map_err(|e| TestCaseError::fail(e.to_string()))?;
      let mut table = TextTable::new();
      for (text, level) in &texts {
        let level = Level::from_code(*level).ok_or_else(|| TestCaseError::fail("level"))?;
        if let Ok(id) = table.insert(level, text) {
          prop_assert_eq!(id, ContentId::of(level, text));
        }
      }
      table.write(dir.path()).map_err(|e| TestCaseError::fail(e.to_string()))?;
      let read = TextTable::read(dir.path()).map_err(|e| TestCaseError::fail(e.to_string()))?;
      prop_assert_eq!(read, table);
    }
  }
}
