//! Pins: names that keep an artifact, and everything it was computed from, through garbage collection.

use std::fs;

use super::Store;
use super::staging::unique_suffix;
use crate::durable::sync_dir;
use crate::error::{StoreError, io};
use crate::key::Key;
use crate::manifest;

impl Store {
  /// Accepts a non-empty pin name of ASCII letters, digits, `-`, `_` and `.`.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPinName`] for anything else.
  fn check_pin_name(name: &str) -> Result<(), StoreError> {
    let ok = !name.is_empty()
      && name
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));

    if ok {
      Ok(())
    } else {
      Err(StoreError::InvalidPinName(name.to_owned()))
    }
  }

  // Written beside the store's staging and renamed into place, so a crash leaves the old pin or the new one, never an
  // empty file that garbage collection would have to guess about.
  /// Pins an artifact so garbage collection keeps it and everything it was computed from.
  ///
  /// A name is made of ASCII letters, digits, `-`, `_` and `.`. Pinning an existing name moves it to `key`; pinning
  /// it to the key it already holds rewrites nothing and only flushes the pins folder. The key is not checked against the store: a pin may name an
  /// artifact that is still to be fetched.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPinName`] if `name` is refused, and [`StoreError::Io`] if the pin cannot be written.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Producer, Recipe, Store, StoreError};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let key = Recipe::new("doc.pin", Producer::built_in("doc", "1")).key();
  ///
  /// store.pin("dataset.demo", &key)?;
  /// assert_eq!(store.pins()?, [("dataset.demo".to_owned(), key)]);
  ///
  /// store.unpin("dataset.demo")?;
  /// assert!(matches!(store.unpin("dataset.demo"), Err(StoreError::PinNotFound(_))));
  /// assert!(matches!(store.pin("not a name", &key), Err(StoreError::InvalidPinName(_))));
  /// # Ok(())
  /// # }
  /// ```
  pub fn pin(&self, name: &str, key: &Key) -> Result<(), StoreError> {
    Self::check_pin_name(name)?;

    let pins = self.root.join("pins");

    // A build pins its results on every run, also when it found nothing to do: an unchanged pin costs one small read
    // and one flush, not the two flushes of a rewrite. The flush stays: the pin seen may be another caller's, renamed
    // into place but not yet made durable. A pin that cannot be read, or holds no key, is rewritten.
    if self.pinned(name).ok().flatten() == Some(*key) {
      return sync_dir(&pins);
    }

    let temp = self.root.join("tmp").join(format!("pin-{name}-{}", unique_suffix()));

    let written = fs::File::create(&temp).and_then(|mut file| {
      std::io::Write::write_all(&mut file, key.to_hex().as_bytes())?;
      file.sync_all()
    });

    if let Err(source) = written {
      let _ = fs::remove_file(&temp);
      return Err(StoreError::Io { path: temp, source });
    }

    let path = pins.join(name);

    if let Err(source) = fs::rename(&temp, &path) {
      let _ = fs::remove_file(&temp);
      return Err(StoreError::Io { path, source });
    }

    sync_dir(&pins)
  }

  /// Removes a pin.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPinName`] if `name` is refused, [`StoreError::PinNotFound`] if no such pin exists, and
  /// [`StoreError::Io`] if it cannot be removed.
  pub fn unpin(&self, name: &str) -> Result<(), StoreError> {
    Self::check_pin_name(name)?;

    let path = self.root.join("pins").join(name);

    if !path.is_file() {
      return Err(StoreError::PinNotFound(name.to_owned()));
    }

    fs::remove_file(&path).map_err(io(&path))
  }

  /// The key pin `name` holds, or `None` if there is no such pin; reads that one pin only.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPinName`] if `name` is refused, [`StoreError::Io`] if the pin cannot be read, and
  /// [`StoreError::InvalidKey`] if it holds no key.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Producer, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let key = Recipe::new("doc.pin", Producer::built_in("doc", "1")).key();
  /// assert_eq!(store.pinned("latest")?, None);
  /// store.pin("latest", &key)?;
  /// assert_eq!(store.pinned("latest")?, Some(key));
  /// # Ok(())
  /// # }
  /// ```
  pub fn pinned(&self, name: &str) -> Result<Option<Key>, StoreError> {
    Self::check_pin_name(name)?;

    let path = self.root.join("pins").join(name);

    let text = match fs::read_to_string(&path) {
      Ok(text) => text,
      Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
      Err(source) => return Err(StoreError::Io { path, source }),
    };

    text.trim().parse().map(Some)
  }

  /// All pins, sorted by name; an entry that is not a pin, or a pin that holds no key, is skipped with a warning.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the pins directory cannot be read.
  pub fn pins(&self) -> Result<Vec<(String, Key)>, StoreError> {
    self.read_pins(false)
  }

  // Garbage collection reads pins strictly: a pin it skipped would turn everything only it protects into garbage.
  /// All pins, sorted by name; `strict` makes any entry other than OS metadata that is not a valid pin an error.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if `pins/` or a pin cannot be read, and (when `strict`) [`StoreError::GcRefused`] naming the
  /// first entry that is not a pin.
  pub(super) fn read_pins(&self, strict: bool) -> Result<Vec<(String, Key)>, StoreError> {
    let dir = self.root.join("pins");
    let mut out = Vec::new();

    for entry in fs::read_dir(&dir).map_err(io(&dir))? {
      let entry = entry.map_err(io(&dir))?;
      let path = entry.path();
      let name = entry.file_name().to_string_lossy().into_owned();

      if manifest::is_os_metadata(&name) {
        continue;
      }

      let is_file = entry.file_type().map_err(io(&path))?.is_file();

      if !is_file || Self::check_pin_name(&name).is_err() {
        if strict {
          return Err(StoreError::GcRefused(format!("{} is not a pin", path.display())));
        }

        tracing::warn!(path = %path.display(), "skipping an entry in pins/ that is not a pin");

        continue;
      }

      let text = fs::read_to_string(&path).map_err(io(&path))?;

      match text.trim().parse() {
        Ok(key) => out.push((name, key)),
        Err(error) if strict => {
          return Err(StoreError::GcRefused(format!(
            "pin {} holds no key ({error})",
            path.display()
          )));
        }
        Err(error) => tracing::warn!(path = %path.display(), %error, "skipping a pin that holds no key"),
      }
    }

    out.sort();

    Ok(out)
  }
}
