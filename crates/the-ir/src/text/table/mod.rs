//! The text table: the distinct text units of a recording or a dataset, built in memory or read in place from disk.

mod mapped;

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::path::Path;
use std::sync::{Arc, Weak};

use the_store::{FileEntry, NpyWriter};

use self::mapped::Mapped;
use super::content::{ContentId, normalized};
use super::level::Level;
use crate::error::IrError;
use crate::layout::{TEXT_BYTES, TEXT_UNITS};

/// Every distinct text unit of a recording or a dataset, by id.
///
/// Units are kept normalised and in id order, which is the order [`write`](Self::write) stores them in, so two
/// tables with the same units write the same bytes.
///
/// A table that is being built holds its units in memory. A table [`read`](Self::read) from disk keeps the two files
/// mapped and looks units up in place: reading copies no text, however many units there are, and a clone shares the
/// maps. Both answer the same questions; the first [`insert`](Self::insert) or [`merge`](Self::merge) that brings
/// a new unit to a table that was read copies it into memory.
///
/// While a table that was read (or a clone of it, or the [`Recording`](crate::Recording) or
/// [`Dataset`](crate::Dataset) that holds it) is alive, its two files must not be rewritten or truncated. Files in
/// a store never are; a test that rewrites a file drops whatever opened it first.
///
/// # Examples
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
#[derive(Debug, Clone, Default)]
pub struct TextTable {
  /// The units held in memory, by id: each id's level and normalised text. Empty while `mapped` holds the table.
  units: BTreeMap<ContentId, (Level, String)>,
  /// The two files of a table read from disk, checked when they were opened; `None` once the table is in memory.
  mapped: Option<Arc<Mapped>>,
  // A clone of the table that was read may still map those files after this one moved into memory; `write` refuses
  // them while any holder does. Weak, so the files are unmapped when the last holder goes.
  /// The files this table was read from, once it has moved into memory.
  origin: Option<Weak<Mapped>>,
  // Kept as units arrive (and tallied once when a table is read), so a count never scans the table.
  /// Units per level, indexed by [`Level::code`].
  by_level: [u64; Level::ALL.len()],
}

// Two tables are equal when they hold the same units, wherever each holds them.
impl PartialEq for TextTable {
  fn eq(&self, other: &Self) -> bool {
    self.by_level == other.by_level && self.iter().eq(other.iter())
  }
}

impl Eq for TextTable {}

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
  /// The text is stored [`normalize`](crate::normalize)d.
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
  /// `id` must be the id of `level` and `text`, which the caller computed or read and checked; `text` is borrowed
  /// when the caller has it, so a known unit allocates nothing.
  ///
  /// # Errors
  ///
  /// [`IrError::Collision`] if `id` already names another text or level.
  fn insert_normalized(&mut self, id: ContentId, level: Level, text: Cow<'_, str>) -> Result<(), IrError> {
    // A table read from disk answers for the units it holds without leaving its files. Only a unit it lacks moves it
    // into memory: its rows are in id order, so the map is built in one pass, without a search per unit.
    if let Some(mapped) = self.mapped.take() {
      match mapped.get(id) {
        Some((seen_level, seen_text)) if seen_level == level && seen_text == text => {
          self.mapped = Some(mapped);

          return Ok(());
        }
        Some((_, seen_text)) => {
          let first = seen_text.to_owned();
          self.mapped = Some(mapped);

          return Err(IrError::Collision {
            id: id.0,
            first,
            second: text.into_owned(),
          });
        }
        None => {
          self.origin = Some(Arc::downgrade(&mapped));
          self.units = mapped
            .iter()
            .map(|(id, level, text)| (id, (level, text.to_owned())))
            .collect();
        }
      }
    }

    // One descent of the tree, whether the unit is known or new.
    match self.units.entry(id) {
      Entry::Occupied(seen) => {
        let (seen_level, seen_text) = seen.get();

        if *seen_level == level && *seen_text == text {
          return Ok(());
        }

        Err(IrError::Collision {
          id: id.0,
          first: seen_text.clone(),
          second: text.into_owned(),
        })
      }
      Entry::Vacant(slot) => {
        slot.insert((level, text.into_owned()));
        self.by_level[usize::from(level.code())] += 1;

        Ok(())
      }
    }
  }

  /// Adds every unit of `other`; units already present are skipped.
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
    for (id, level, text) in other.iter() {
      self.insert_normalized(id, level, Cow::Borrowed(text))?;
    }

    Ok(())
  }

  /// The level and normalised text of `id`, or `None` when the table does not hold it.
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
    match &self.mapped {
      Some(mapped) => mapped.get(id),
      None => self.units.get(&id).map(|(level, text)| (*level, text.as_str())),
    }
  }

  /// The level of `id`, or `None` when the table does not hold it.
  ///
  /// Cheaper than [`get`](Self::get) when the text is not needed.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{ContentId, Level, TextTable};
  ///
  /// # fn main() -> Result<(), the_ir::IrError> {
  /// let mut table = TextTable::new();
  /// let id = table.insert(Level::Label, "dog")?;
  /// assert_eq!((table.level(id), table.level(ContentId(1))), (Some(Level::Label), None));
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn level(&self, id: ContentId) -> Option<Level> {
    match &self.mapped {
      Some(mapped) => mapped.level(id),
      None => self.units.get(&id).map(|(level, _)| *level),
    }
  }

  /// Whether the table holds `id`.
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
    match &self.mapped {
      Some(mapped) => mapped.contains(id),
      None => self.units.contains_key(&id),
    }
  }

  /// The number of units, over every level.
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
  /// assert_eq!((table.len(), table.is_empty()), (2, false));
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn len(&self) -> usize {
    match &self.mapped {
      Some(mapped) => mapped.len(),
      None => self.units.len(),
    }
  }

  /// Whether the table holds no unit.
  ///
  /// See the [`len`](Self::len) example.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// The number of units at `level`, without a scan.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{Level, TextTable};
  ///
  /// # fn main() -> Result<(), the_ir::IrError> {
  /// let mut table = TextTable::new();
  /// table.insert(Level::Word, "cat")?;
  /// table.insert(Level::Label, "cat")?;
  /// assert_eq!((table.count(Level::Word), table.count(Level::Sentence)), (1, 0));
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn count(&self, level: Level) -> usize {
    // A table holds no more units than fit in memory or in a mapped file, so the count fits.
    usize::try_from(self.by_level[usize::from(level.code())]).unwrap_or(usize::MAX)
  }

  /// The number of units at every level, indexed by [`Level::code`] (the order of [`Level::ALL`]).
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{Level, TextTable};
  ///
  /// # fn main() -> Result<(), the_ir::IrError> {
  /// let mut table = TextTable::new();
  /// table.insert(Level::Word, "cat")?;
  /// table.insert(Level::Word, "dog")?;
  /// table.insert(Level::Label, "cat")?;
  /// let counts = table.level_counts();
  /// assert_eq!(counts[usize::from(Level::Word.code())], 2);
  /// assert_eq!(counts.iter().sum::<u64>(), 3);
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn level_counts(&self) -> [u64; Level::ALL.len()] {
    self.by_level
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
    // Only one side holds units (the map is empty while the files are mapped), so chaining the two yields the table
    // in id order and keeps one concrete iterator type without boxing it.
    self
      .units
      .iter()
      .map(|(&id, (level, text))| (id, *level, text.as_str()))
      .chain(self.mapped.iter().flat_map(|mapped| mapped.iter()))
  }

  /// Writes [`TEXT_UNITS`] and [`TEXT_BYTES`] into `dir`, units in id order, and returns their entries.
  ///
  /// The `text/` folder is created inside `dir`.
  ///
  /// # Errors
  ///
  /// [`IrError::Store`] if a file cannot be written, and [`IrError::Invalid`] if `dir`, under any spelling, holds the
  /// files this table was [`read`](Self::read) from while this table or one cloned from the same read still maps
  /// them. Once no table maps them, the directory may be written again.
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
    // Writing truncates a file before it fills it, which a live map of that file must never see. Only a table whose
    // files are still mapped, by itself or by a table from the same read, pays for the comparison.
    let live = self
      .mapped
      .clone()
      .or_else(|| self.origin.as_ref().and_then(Weak::upgrade));

    if live.is_some_and(|mapped| mapped.is_in(dir)) {
      return Err(IrError::invalid(
        dir,
        "a text table cannot be written over the files it is read from",
      ));
    }

    let mut units = Vec::with_capacity(self.len());
    // Counted without decoding any text: a mapped table sums its stored lengths, which `open` checked.
    let capacity = self.mapped.as_ref().map_or_else(
      || self.units.values().map(|(_, text)| text.len()).sum(),
      |mapped| mapped.text_bytes(),
    );
    let mut bytes = Vec::with_capacity(capacity);

    for (id, level, text) in self.iter() {
      units.push([id.0, u64::from(level.code()), bytes.len() as u64, text.len() as u64]);
      bytes.extend_from_slice(text.as_bytes());
    }

    Ok(vec![
      NpyWriter::write_rows(dir, TEXT_UNITS, &units)?,
      NpyWriter::write_vec(dir, TEXT_BYTES, &bytes)?,
    ])
  }

  /// Reads the two files [`write`](Self::write) wrote, checking every id against its text.
  ///
  /// The files are mapped, not copied: the table looks units up in them, so they must stay as they are while the
  /// table lives (see [`TextTable`]). Texts are checked on every core once there are enough of them, and the error is
  /// the lowest failing unit's whatever the number of threads. Call it from a thread-pool worker only while holding
  /// no lock.
  ///
  /// # Errors
  ///
  /// [`IrError::Store`] if a file is missing or cannot be mapped, and [`IrError::Invalid`] if a table has the wrong
  /// shape, units are not in strictly increasing id order (a repeated or reordered row), a range leaves the bytes, a
  /// text is not UTF-8, a level is unknown, a text is empty or stored unnormalised, or an id does not match its text.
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
    let (mapped, by_level) = Mapped::open(dir)?;

    Ok(Self {
      units: BTreeMap::new(),
      mapped: Some(Arc::new(mapped)),
      origin: None,
      by_level,
    })
  }
}

#[cfg(test)]
mod tests;
