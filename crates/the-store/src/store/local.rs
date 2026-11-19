//! Machine-local areas: folders under `local/` for state that belongs beside the store but is not an artifact (a
//! journal, a tuning cache, partial downloads), which listings, pushes and garbage collection never look inside.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use super::Store;
use crate::error::{StoreError, io};

/// The folder under the store's root that holds every local area.
const LOCAL: &str = "local";

impl Store {
  // Areas live beside `objects/`, never inside it: `keys`, `scan` and `push` list `objects/` only, and garbage
  // collection sweeps `objects/`, `tmp/`, `quarantine/` and `sources/`, so none of them ever reaches an area. What an
  // area keeps, and for how long, is its owner's to decide.
  /// A machine-local folder inside the store root for a named area, `<root>/local/<area>`; created on first use.
  ///
  /// An area's files are never listed by [`Store::keys`] or [`Store::scan`], never pushed to a tier, and never
  /// touched by garbage collection; [`Store::status`] reports the bytes each area holds. The path returned is
  /// absolute when the store's root is.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPath`] for an area name that is not one lowercase word (ASCII `a` to `z`), and
  /// [`StoreError::Io`] if the folder cannot be created.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Store, StoreError};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  ///
  /// let live = store.local("live")?;
  /// assert_eq!(live, root.path().join("local").join("live"));
  /// std::fs::write(live.join("journal.jsonl"), "{}\n")?;
  ///
  /// assert!(store.keys()?.is_empty(), "an area holds no artifact");
  /// assert_eq!(store.status()?.local["live"], 3);
  /// assert!(matches!(store.local("../escape"), Err(StoreError::InvalidPath(_))));
  /// # Ok(())
  /// # }
  /// ```
  pub fn local(&self, area: &str) -> Result<PathBuf, StoreError> {
    if area.is_empty() || !area.bytes().all(|byte| byte.is_ascii_lowercase()) {
      return Err(StoreError::InvalidPath(area.to_owned()));
    }

    let path = self.root.join(LOCAL).join(area);
    fs::create_dir_all(&path).map_err(io(&path))?;

    Ok(path)
  }

  /// The bytes of the regular files in each local area, by area name; empty before any area is used.
  ///
  /// What [`Store::status`] reports as `local`, without the manifests the rest of the status reads.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if `local/` or an area cannot be listed.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Store, areas};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// assert!(store.local_sizes()?.is_empty(), "no area is used yet");
  ///
  /// std::fs::write(store.local(areas::DOWNLOADS)?.join("model.part"), [0_u8; 5])?;
  /// assert_eq!(store.local_sizes()?[areas::DOWNLOADS], 5);
  /// # Ok(())
  /// # }
  /// ```
  pub fn local_sizes(&self) -> Result<BTreeMap<String, u64>, StoreError> {
    let dir = self.root.join(LOCAL);

    let listing = match fs::read_dir(&dir) {
      Ok(listing) => listing,
      Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
      Err(source) => return Err(StoreError::Io { path: dir, source }),
    };

    let mut areas = Vec::new();

    for entry in listing {
      let entry = entry.map_err(io(&dir))?;

      if entry.file_type().map_err(io(entry.path()))?.is_dir() {
        areas.push((entry.file_name().to_string_lossy().into_owned(), entry.path()));
      }
    }

    // One walk per area, each on its own core; the map is keyed by name, so the order they finish in is lost.
    let sized: Vec<Result<(String, u64), StoreError>> = areas
      .into_par_iter()
      .map(|(name, path)| tree_bytes(&path).map(|bytes| (name, bytes)))
      .collect();

    sized.into_iter().collect()
  }
}

// Areas hold few, mostly large files (a journal, a tuning cache, a partial download), so one walk per area is enough
// and the walk inside an area stays sequential.
/// The bytes of every regular file under `dir`, at any depth; symbolic links are not followed or counted.
///
/// An entry that vanishes while it is walked (a download renamed into place, say) is not counted.
///
/// # Errors
///
/// [`StoreError::Io`] if a folder cannot be listed or an entry's metadata read.
fn tree_bytes(dir: &Path) -> Result<u64, StoreError> {
  let gone = |error: &std::io::Error| error.kind() == std::io::ErrorKind::NotFound;
  let mut total = 0;
  let mut stack = vec![dir.to_owned()];

  while let Some(folder) = stack.pop() {
    let listing = match fs::read_dir(&folder) {
      Ok(listing) => listing,
      Err(error) if gone(&error) => continue,
      Err(source) => return Err(StoreError::Io { path: folder, source }),
    };

    for entry in listing {
      let entry = entry.map_err(io(&folder))?;
      let path = entry.path();

      let meta = match fs::symlink_metadata(&path) {
        Ok(meta) => meta,
        Err(error) if gone(&error) => continue,
        Err(source) => return Err(StoreError::Io { path, source }),
      };

      if meta.is_dir() {
        stack.push(path);
      } else if meta.is_file() {
        total += meta.len();
      }
    }
  }

  Ok(total)
}
