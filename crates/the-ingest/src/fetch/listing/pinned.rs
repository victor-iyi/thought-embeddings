//! The listing skip: the files of the pinned source index, when every one is in place at its recorded size.
//!
//! # Examples
//!
//! Shown in use by the tests `nothing_is_requested_when_the_pinned_index_covers_every_file` and
//! `a_missing_or_resized_file_lists_again` in `fetch/listing/tests.rs`.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use the_adapter::RemoteFile;
use the_store::Store;
use tracing::{debug, info};

use crate::fetch::TARGET;
use crate::index::pinned_source;

// The fetch's own check finds each such file present, so the empty URL is never read. A file that vanishes between
// this look and that one fails with a fetch error naming no URL; `refresh` lists again.
/// The files of `dataset`'s pinned source index, when it names at least one and every one is a file under `root` at
/// the size it records; else `None`, and the project is listed.
///
/// Each comes back with an empty URL, its size and no checksum. An index that is missing, lost or unreadable, and a
/// file that is missing or of another size, all give `None`.
pub(super) fn covered(store: &Store, dataset: &str, root: &Path) -> Option<Vec<RemoteFile>> {
  debug_assert!(
    !the_store::io::on_runtime(),
    "the pinned index is read off the async runtime"
  );

  let index = match pinned_source(store, dataset) {
    Ok(Some((_, index))) => index,
    Ok(None) => return None,
    Err(error) => {
      debug!(target: TARGET, dataset, %error, "the pinned source index cannot be read; the project is listed");

      return None;
    }
  };

  let mut files: Vec<RemoteFile> = Vec::new();
  let mut seen: HashSet<&str> = HashSet::new();

  // Sequential: one stat per file, a few hundred at most, and the answer is needed before anything else starts.
  for record in index.units.iter().flat_map(|unit| &unit.sources) {
    if !seen.insert(record.path.as_str()) {
      continue;
    }

    let path: PathBuf = root.join(&record.path);
    let present = std::fs::metadata(&path).is_ok_and(|meta| meta.is_file() && meta.len() == record.bytes);

    if !present {
      debug!(target: TARGET, dataset, file = %record.path, "a file of the pinned source index is missing or resized; the project is listed");

      return None;
    }

    files.push(RemoteFile {
      path: record.path.clone(),
      url: String::new(),
      bytes: Some(record.bytes),
      sha256: None,
    });
  }

  if files.is_empty() {
    return None;
  }

  info!(target: TARGET, dataset, files = files.len(), "every file of the pinned source index is in place; the project is not listed");

  Some(files)
}
