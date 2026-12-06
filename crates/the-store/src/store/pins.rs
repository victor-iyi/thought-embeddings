//! Pins: names that keep an artifact, and everything it was computed from, through garbage collection.

use std::collections::BTreeSet;
use std::fs;

use super::Store;
use super::staging::{unique_suffix, write_aside};
use crate::durable::sync_dir;
use crate::error::{StoreError, WithCauses, io};
use crate::key::Key;
use crate::manifest;
use crate::tier::Tier;

// The one rule for a name that becomes a file name in a folder of the store or of a tier. A pin may start with a
// dot; a claim on a tier may not (its folder is a mounted one, where dot files are other tools'), and says so where
// it adds that to this rule.
/// Whether `name` is a pin name: not empty, and made of ASCII letters, digits, `-`, `_` and `.` only.
pub(crate) fn is_pin_name(name: &str) -> bool {
  !name.is_empty()
    && name
      .chars()
      .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

// Only names that mean the same on every machine go to the tier. A dataset is built once and read everywhere; a run's
// pins (its head, its best state, a plan's cells) move with the training on one machine, and a copy of them on a
// tier would go stale, or come back after an unpin. A run on another machine is still found, by its key.
/// The pin families a store keeps on its tier as well as at home: a pin whose name starts with one is shared.
pub const SHARED_PINS: &[&str] = &["dataset."];

/// Whether pin `name` is shared with the tier ([`SHARED_PINS`]).
///
/// # Examples
///
/// ```
/// assert!(the_store::is_shared_pin("dataset.zuco1"));
/// assert!(!the_store::is_shared_pin("run.3f2a9c1e.head"));
/// ```
#[must_use]
pub fn is_shared_pin(name: &str) -> bool {
  SHARED_PINS.iter().any(|prefix| name.starts_with(prefix))
}

/// What [`Store::push_pins`] did: the tier pins it wrote, and the names it left because the tier's pin names another
/// key.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PinsPushed {
  /// Tier pins written: absent there, with their artifact on the tier.
  pub written: usize,
  /// Names whose tier pin holds another key: another machine moved it, and the push does not move it back.
  pub conflicts: Vec<String>,
}

impl Store {
  /// Accepts a pin name ([`is_pin_name`]).
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPinName`] for anything else.
  fn check_pin_name(name: &str) -> Result<(), StoreError> {
    if is_pin_name(name) {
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
  /// it to the key it already holds rewrites nothing and only flushes the pins folder. The key is not checked against
  /// the store: a pin may name an artifact that is still to be fetched. A pin waits while a garbage collection that
  /// removes ([`GcOptions::apply`](super::GcOptions::apply)) runs. With a tier attached the pin is kept there too,
  /// so another machine that shares the tier knows the name.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPinName`] if `name` is refused, [`StoreError::Io`] if the pin cannot be written or the
  /// lock it shares with garbage collection cannot be taken, and the tier's errors.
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

    let changed = {
      // Shared with other pins, exclusive of a collection that removes: this pin either waits for it to end, or is
      // there when it reads the pins. Released before the tier is asked, so a collection never waits on a mount.
      let _collection = self.gc_lock(false)?;
      let pins = self.root.join("pins");

      // A build pins its results on every run, also when it found nothing to do: an unchanged pin costs one small
      // read and one flush, not the two flushes of a rewrite. The flush stays: the pin seen may be another caller's,
      // renamed into place but not yet made durable. A pin that cannot be read, or holds no key, is rewritten.
      let changed = self.pinned_here(name).ok().flatten() != Some(*key);

      if changed {
        self.write_pin_here(name, key)?;
      } else {
        sync_dir(&pins)?;
      }

      changed
    };

    // Only a moved pin is sent: a rebuild that found nothing new never takes a name back from a machine that moved
    // it since. A pin made before the tier was attached goes there with `push_pins`.
    if changed && is_shared_pin(name) {
      self.on_tier("pin", name, |tier| tier.pin(name, key));
    }

    Ok(())
  }

  /// Writes this store's pin `name` aside and renames it into place, then flushes `pins/`.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the pin cannot be written or flushed.
  fn write_pin_here(&self, name: &str, key: &Key) -> Result<(), StoreError> {
    let pins = self.root.join("pins");
    let temp = self.root.join("tmp").join(format!("pin-{name}-{}", unique_suffix()));

    write_aside(&temp, &pins.join(name), key.to_hex().as_bytes(), true)?;
    sync_dir(&pins)
  }

  // A tier is a second home, never a condition of the first: a mount that drops for a moment must not fail a build
  // or a run whose own pin is already written. What it could not do is a warning, and `push_pins` mends a pin later.
  /// Runs `call` on the attached tier, if any: its answer, or `None` (with a warning naming `what` and `name`) when it
  /// fails.
  fn on_tier<T>(&self, what: &str, name: &str, call: impl FnOnce(&dyn Tier) -> Result<T, StoreError>) -> Option<T> {
    let tier = self.remote.as_deref()?;

    match call(tier) {
      Ok(answer) => Some(answer),
      Err(error) => {
        tracing::warn!(
          pin = name,
          error = %WithCauses(&error),
          "the tier could not {what} this pin; the store's own stands"
        );

        None
      }
    }
  }

  /// Removes a pin from this store, and a shared one ([`SHARED_PINS`]) from the attached tier too, so no other
  /// machine adopts it again.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPinName`] if `name` is refused, [`StoreError::PinNotFound`] if neither this store nor its
  /// tier holds such a pin, and [`StoreError::Io`] if it cannot be removed here.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{DirTier, Producer, Recipe, Store, Tier};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let (home, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  /// let store = Store::open(home.path())?.with_remote(DirTier::open(drive.path())?);
  /// let key = Recipe::new("doc.unpin", Producer::built_in("doc", "1")).key();
  ///
  /// store.pin("dataset.demo", &key)?;
  /// store.unpin("dataset.demo")?;
  ///
  /// assert_eq!(DirTier::open(drive.path())?.pinned("dataset.demo")?, None, "gone from the tier as well");
  /// # Ok(())
  /// # }
  /// ```
  pub fn unpin(&self, name: &str) -> Result<(), StoreError> {
    Self::check_pin_name(name)?;

    let path = self.root.join("pins").join(name);
    let here = path.is_file();

    if here {
      fs::remove_file(&path).map_err(io(&path))?;
    }

    let there = is_shared_pin(name) && self.on_tier("unpin", name, |tier| tier.unpin(name)).unwrap_or(false);

    if here || there {
      Ok(())
    } else {
      Err(StoreError::PinNotFound(name.to_owned()))
    }
  }

  /// The key pin `name` holds, or `None` if there is no such pin; reads that one pin only.
  ///
  /// With a tier attached, a shared name ([`SHARED_PINS`]) this store lacks is asked of the tier. Its pin is adopted,
  /// written here as a local pin, when this store or the tier holds the artifact it names, so a fresh machine finds
  /// a dataset built on another one. A tier that cannot answer is a warning, and the name reads as absent.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPinName`] if `name` is refused, [`StoreError::Io`] if the pin cannot be read or an adopted
  /// one written, and [`StoreError::InvalidKey`] if this store's pin holds no key.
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
    if let Some(key) = self.pinned_here(name)? {
      return Ok(Some(key));
    }

    if !is_shared_pin(name) {
      return Ok(None);
    }

    // Adopted only when its artifact can be had: a tier's pin may run ahead of an upload still in flight.
    let Some(key) = self.on_tier("read", name, |tier| tier.pinned(name)).flatten() else {
      return Ok(None);
    };

    // Under the lock a pin takes, and checked again there: a collection that removes either ran before (and the
    // artifact is fetched from the tier) or waits for this pin.
    let _collection = self.gc_lock(false)?;

    if !(self.contains(&key) || self.on_tier("check", name, |tier| tier.has(&key)).unwrap_or(false)) {
      return Ok(None);
    }

    self.write_pin_here(name, &key)?;

    Ok(Some(key))
  }

  /// The key this store's own pin `name` holds; the tier is not asked.
  ///
  /// # Errors
  ///
  /// As [`Store::pinned`], without the tier's.
  fn pinned_here(&self, name: &str) -> Result<Option<Key>, StoreError> {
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
  /// With a tier attached its shared pins ([`SHARED_PINS`]) of names this store lacks are listed too.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the pins directory cannot be read.
  pub fn pins(&self) -> Result<Vec<(String, Key)>, StoreError> {
    self.pins_with_prefix("")
  }

  // Names are filtered before any pin is opened: a store with many runs' pins answers for one family of names by
  // reading only that family.
  /// The pins whose name starts with `prefix`, sorted by name: [`Store::pins`] filtered, reading only those pins.
  /// With a tier attached its shared pins ([`SHARED_PINS`]) of names this store lacks are listed too, read from the
  /// tier only for those names; a tier that cannot answer is a warning. Garbage collection still keeps only what
  /// this store's own pins reach.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the pins directory or one of the matching pins cannot be read.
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
  ///
  /// for name in ["run.b.head", "run.a.head", "dataset.demo"] {
  ///   store.pin(name, &key)?;
  /// }
  ///
  /// let runs: Vec<String> = store.pins_with_prefix("run.")?.into_iter().map(|(name, _)| name).collect();
  /// assert_eq!(runs, ["run.a.head", "run.b.head"]);
  /// # Ok(())
  /// # }
  /// ```
  pub fn pins_with_prefix(&self, prefix: &str) -> Result<Vec<(String, Key)>, StoreError> {
    let mut pins = self.read_pins(false, prefix)?;

    if self.remote.is_none() {
      return Ok(pins);
    }

    // A name both hold reads as this store's own: the tier reads only the shared names this store lacks.
    let held: BTreeSet<String> = pins.iter().map(|(name, _)| name.clone()).collect();

    for family in SHARED_PINS
      .iter()
      .filter(|family| family.starts_with(prefix) || prefix.starts_with(**family))
    {
      let narrow = if prefix.len() > family.len() { prefix } else { family };

      if let Some(found) = self.on_tier("list", narrow, |tier| tier.pins(narrow, &held)) {
        pins.extend(found);
      }
    }

    pins.sort();

    Ok(pins)
  }

  /// Sends every shared pin ([`SHARED_PINS`]) of this store that the attached tier lacks, when the tier holds its
  /// artifact, so a machine that shares the tier finds what was pinned before the tier was attached. A tier pin that
  /// names another key is left as it is and reported: another machine moved it.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if this store's pins cannot be read, and the tier's errors.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Determinism, DirTier, Producer, Recipe, Store, Tier};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let (drive, laptop) = (tempfile::tempdir()?, tempfile::tempdir()?);
  /// let recipe = Recipe::new("doc.push.pins", Producer::built_in("doc", "1"));
  /// let store = Store::open(laptop.path())?;
  /// let write = |dir: &std::path::Path| Ok(std::fs::write(dir.join("x"), "x")?);
  /// let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, write)?;
  /// store.pin("dataset.demo", &artifact.key())?;
  ///
  /// let store = store.with_remote(DirTier::open(drive.path())?);
  /// store.push()?;
  ///
  /// assert_eq!(store.push_pins()?.written, 1);
  /// assert_eq!(DirTier::open(drive.path())?.pinned("dataset.demo")?, Some(artifact.key()));
  /// # Ok(())
  /// # }
  /// ```
  pub fn push_pins(&self) -> Result<PinsPushed, StoreError> {
    let Some(tier) = &self.remote else {
      return Ok(PinsPushed::default());
    };
    let mut pushed = PinsPushed::default();

    for family in SHARED_PINS {
      let mine = self.read_pins(false, family)?;

      // One listing of the tier's family, its pins read side by side: then each pin costs a probe and a write only
      // when the tier lacks it. Shared pins are few (one per dataset), so those go one after another.
      let theirs: std::collections::BTreeMap<String, Key> = tier.pins(family, &BTreeSet::new())?.into_iter().collect();

      for (name, key) in mine {
        match theirs.get(&name) {
          Some(held) if *held == key => {}
          Some(_) => pushed.conflicts.push(name),
          None if tier.has(&key)? => {
            tier.pin(&name, &key)?;
            pushed.written += 1;
          }
          None => {}
        }
      }
    }

    Ok(pushed)
  }

  // Garbage collection reads pins strictly: a pin it skipped would turn everything only it protects into garbage.
  /// The pins whose name starts with `prefix` (all of them for `""`), sorted by name; `strict` makes any entry
  /// other than OS metadata that is not a valid pin an error.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if `pins/` or a pin cannot be read (a pin removed while the folder is read is left out
  /// unless `strict`), and (when `strict`) [`StoreError::GcRefused`] naming the first entry that is not a pin.
  pub(super) fn read_pins(&self, strict: bool, prefix: &str) -> Result<Vec<(String, Key)>, StoreError> {
    let dir = self.root.join("pins");
    let mut out = Vec::new();

    for entry in fs::read_dir(&dir).map_err(io(&dir))? {
      let entry = entry.map_err(io(&dir))?;
      let path = entry.path();
      let name = entry.file_name().to_string_lossy().into_owned();

      if !name.starts_with(prefix) || manifest::is_os_metadata(&name) {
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

      // A pin removed since the folder was listed is no pin any more: a reader leaves it out, as a listing taken a
      // moment later would. The collector still stops, since it cannot tell what that pin protected.
      let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if !strict && error.kind() == std::io::ErrorKind::NotFound => continue,
        Err(error) => return Err(io(&path)(error)),
      };

      match text.trim().parse::<Key>() {
        Ok(key) => out.push((name, key)),
        Err(error) if strict => {
          return Err(StoreError::GcRefused(format!(
            "pin {} holds no key ({error})",
            path.display()
          )));
        }
        Err(error) => {
          tracing::warn!(path = %path.display(), error = %WithCauses(&error), "skipping a pin that holds no key");
        }
      }
    }

    out.sort();

    Ok(out)
  }
}
