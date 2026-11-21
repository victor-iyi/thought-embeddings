//! A log of the read events every thread emits (target [`crate::READS`]), so a test can count how often a call
//! read a file or a store's manifests rather than take it on trust.
//!
//! The log is process-wide (the reads run on rayon's threads, which a scoped subscriber does not reach), so a test
//! asks only for the reads under a folder of its own.
//!
//! # Examples
//!
//! ```
//! # #[cfg(feature = "testing")]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use the_store::testing::reads;
//! use the_store::Store;
//!
//! reads::record()?;
//!
//! let dir = tempfile::tempdir()?;
//! let store = Store::open(dir.path())?;
//! assert!(store.list()?.is_empty());
//!
//! assert_eq!(reads::under(dir.path()).len(), 1);
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "testing"))]
//! # fn main() {}
//! ```

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, PoisonError};

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

/// The most reads the log keeps; later ones are dropped, so a long test run cannot grow it without bound.
const MOST: usize = 1 << 16;

/// The paths (or store roots) of the reads seen so far, in the order they were emitted.
static LOG: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

/// Whether the recording subscriber was installed: the error, when it could not be.
static INSTALLED: OnceLock<Result<(), String>> = OnceLock::new();

/// Starts recording read events, for the rest of the process; a second call does nothing.
///
/// # Errors
///
/// The reason, when another global subscriber was set first and this one cannot be.
pub fn record() -> Result<(), String> {
  INSTALLED
    .get_or_init(|| tracing::subscriber::set_global_default(Recorder).map_err(|error| error.to_string()))
    .clone()
}

/// The reads recorded so far of files under `dir`, or of a store rooted under it, oldest first.
#[must_use]
pub fn under(dir: &Path) -> Vec<PathBuf> {
  LOG
    .lock()
    .unwrap_or_else(PoisonError::into_inner)
    .iter()
    .filter(|path| path.starts_with(dir))
    .cloned()
    .collect()
}

/// Whether the log holds as many reads as it keeps: past this, reads are dropped and counts stop growing.
#[must_use]
pub fn is_full() -> bool {
  LOG.lock().unwrap_or_else(PoisonError::into_inner).len() >= MOST
}

/// The global subscriber: enabled for read events only, it logs the `path` or `root` field of each.
struct Recorder;

/// Picks the `path` or `root` field out of an event.
#[derive(Default)]
struct Named(Option<String>);

impl Visit for Named {
  fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
    if matches!(field.name(), "path" | "root") {
      self.0 = Some(format!("{value:?}"));
    }
  }

  fn record_str(&mut self, field: &Field, value: &str) {
    if matches!(field.name(), "path" | "root") {
      self.0 = Some(value.to_owned());
    }
  }
}

impl Subscriber for Recorder {
  fn enabled(&self, metadata: &Metadata<'_>) -> bool {
    metadata.target() == crate::READS
  }

  fn new_span(&self, _: &Attributes<'_>) -> Id {
    Id::from_u64(1)
  }

  fn record(&self, _: &Id, _: &Record<'_>) {}

  fn record_follows_from(&self, _: &Id, _: &Id) {}

  fn event(&self, event: &Event<'_>) {
    let mut named = Named::default();
    event.record(&mut named);

    if let Some(path) = named.0 {
      let mut log = LOG.lock().unwrap_or_else(PoisonError::into_inner);

      if log.len() < MOST {
        log.push(PathBuf::from(path));
      }
    }
  }

  fn enter(&self, _: &Id) {}

  fn exit(&self, _: &Id) {}
}
