//! Pins on a directory tier: `pins/<name>` holds a key as hex, as a store's own pin does, written aside and renamed
//! into place so a reader meets the old key or the new one.

use std::collections::BTreeSet;
use std::fs;
use std::io::ErrorKind;

use rayon::prelude::*;

use super::DirTier;
use super::mount::{LIST, MKDIR, READ, REMOVE};
use crate::error::{StoreError, WithCauses, io};
use crate::io::{Lane, pool};
use crate::key::Key;
use crate::store::is_pin_name;

/// The tier's folder of pins.
const PINS: &str = "pins";

impl DirTier {
  /// Accepts a pin name, as a store does.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPinName`] for a name a store refuses.
  fn pin_name_ok(name: &str) -> Result<(), StoreError> {
    if is_pin_name(name) {
      Ok(())
    } else {
      Err(StoreError::InvalidPinName(name.to_owned()))
    }
  }

  // Tried first and made on a miss, as `tmp/` is: `pins/` is made once in a tier's life, and asking for it before
  // every pin would cost a round trip on the mount each time.
  /// [`Tier::pin`](super::Tier::pin) on this tier: one write and one rename on the mount, `pins/` made by the first.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPinName`] for a name a store refuses, and [`StoreError::Io`] if the pin cannot be written.
  pub(super) fn pin_name(&self, name: &str, key: &Key) -> Result<(), StoreError> {
    Self::pin_name_ok(name)?;

    let folder = self.root.join(PINS);
    let path = folder.join(name);
    let hex = key.to_hex();

    match self.replace(&format!("pin-{name}"), &path, hex.as_bytes()) {
      Err(StoreError::Io { path: failed, source }) if failed == path && source.kind() == ErrorKind::NotFound => {
        self
          .mount(MKDIR, || match fs::create_dir(&folder) {
            Err(error) if error.kind() == ErrorKind::AlreadyExists => Ok(()),
            made => made,
          })
          .map_err(io(&folder))?;
        self.replace(&format!("pin-{name}"), &path, hex.as_bytes())
      }
      written => written,
    }
  }

  /// [`Tier::pinned`](super::Tier::pinned) on this tier: one read on the mount.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPinName`] for a name a store refuses, [`StoreError::Io`] if the pin is there and cannot be
  /// read, and [`StoreError::InvalidKey`] if it holds no key.
  pub(super) fn pinned_name(&self, name: &str) -> Result<Option<Key>, StoreError> {
    Self::pin_name_ok(name)?;

    let path = self.root.join(PINS).join(name);

    match self.mount(READ, || fs::read_to_string(&path)) {
      Ok(text) => text.trim().parse().map(Some),
      Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
      Err(source) => Err(StoreError::Io { path, source }),
    }
  }

  /// [`Tier::unpin`](super::Tier::unpin) on this tier: one removal on the mount.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPinName`] for a name a store refuses, and [`StoreError::Io`] if the pin is there and cannot
  /// be removed.
  pub(super) fn unpin_name(&self, name: &str) -> Result<bool, StoreError> {
    Self::pin_name_ok(name)?;

    let path = self.root.join(PINS).join(name);

    match self.mount(REMOVE, || fs::remove_file(&path)) {
      Ok(()) => Ok(true),
      Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
      Err(source) => Err(StoreError::Io { path, source }),
    }
  }

  /// [`Tier::pins`](super::Tier::pins) on this tier: one listing, then the pins not skipped read side by side.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if `pins/` is there and cannot be listed.
  pub(super) fn list_pins(&self, prefix: &str, skip: &BTreeSet<String>) -> Result<Vec<(String, Key)>, StoreError> {
    let folder = self.root.join(PINS);
    let entries = match self.mount(LIST, || fs::read_dir(&folder)?.collect::<Result<Vec<_>, _>>()) {
      Ok(entries) => entries,
      Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
      Err(source) => return Err(StoreError::Io { path: folder, source }),
    };
    let names: Vec<String> = entries
      .into_iter()
      .map(|entry| entry.file_name().to_string_lossy().into_owned())
      .filter(|name| name.starts_with(prefix) && is_pin_name(name) && !skip.contains(name))
      .collect();

    // Side by side on the leaf lane, whose pool bounds them: on a mount each read is a round trip.
    let read: Vec<Option<Key>> = pool(Lane::Leaf).install(|| {
      names
        .par_iter()
        .with_max_len(1)
        .map(|name| match self.pinned_name(name) {
          Ok(key) => key,
          Err(error) => {
            tracing::warn!(pin = %name, error = %WithCauses(&error), "skipping a tier pin that cannot be read");

            None
          }
        })
        .collect()
    });
    let mut pins: Vec<(String, Key)> = names
      .into_iter()
      .zip(read)
      .filter_map(|(name, key)| key.map(|key| (name, key)))
      .collect();

    pins.sort_by(|a, b| a.0.cmp(&b.0));

    Ok(pins)
  }
}

#[cfg(test)]
mod tests;
