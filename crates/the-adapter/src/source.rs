//! A unit's source files opened for one pass.
//!
//! The adapter reads a [`Source`]; the engine fingerprints it in the same pass, unless the store already knows its
//! fingerprint, so every source byte is read from disk once. [`Source::finish`] hashes whatever the parse skipped
//! and returns the fingerprint.
//!
//! # Examples
//!
//! ```
//! use std::io::Read;
//!
//! use the_adapter::Source;
//! use the_store::Store;
//!
//! let dir = tempfile::tempdir()?;
//! std::fs::write(dir.path().join("a.bin"), b"some bytes")?;
//! let store = Store::open(dir.path().join("store"))?;
//!
//! let mut source = Source::open(&store, dir.path(), "a.bin", false)?;
//! let mut text = String::new();
//! source.read_to_string(&mut text)?;
//! assert_eq!(text, "some bytes");
//! let key = source.finish()?.expect("the fingerprint was not known");
//!
//! // The store now knows it: opened again with `known`, the file is read without hashing.
//! assert_eq!(store.cached_fingerprint(dir.path().join("a.bin"))?, Some(key));
//! let again = Source::open(&store, dir.path(), "a.bin", true)?;
//! assert_eq!(again.finish()?, None);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use the_store::{Key, SourceReader, Store};

use crate::adapter::Unit;
use crate::error::IngestError;

/// How a [`Source`] reads its file.
enum Reader {
  /// The store does not know its fingerprint yet: hashed as it is read.
  Hashing(Box<SourceReader>),
  /// Its fingerprint is cached: read only.
  Plain(File),
}

/// One source file of a unit, readable and seekable, fingerprinted as it is read unless its fingerprint is known.
pub struct Source {
  /// Its path relative to the source folder, as [`crate::Unit::files`] names it.
  relative: String,
  /// Its path: the source folder joined with `relative`.
  path: PathBuf,
  /// Its size in bytes when it was opened.
  bytes: u64,
  /// The file, hashing or plain.
  reader: Reader,
}

impl Source {
  /// Opens `relative` under `root` for one pass.
  ///
  /// # Arguments
  ///
  /// * `store` - The store that caches source fingerprints; [`Source::finish`] records the new one there.
  /// * `relative` - The file's path under `root`.
  /// * `known` - Whether the store already holds the file's fingerprint: then the file is read without hashing and
  ///   [`Source::finish`] returns `None`.
  ///
  /// # Errors
  ///
  /// [`IngestError::Io`] (fingerprint known) or [`IngestError::Store`] (fingerprint unknown) if the file cannot be
  /// opened or its size read.
  pub fn open(store: &Store, root: &Path, relative: &str, known: bool) -> Result<Self, IngestError> {
    let path = root.join(relative);

    let (reader, bytes) = if known {
      let file = File::open(&path).map_err(|source| IngestError::io(&path, source))?;
      let bytes = file.metadata().map_err(|source| IngestError::io(&path, source))?.len();

      (Reader::Plain(file), bytes)
    } else {
      let reader = store.open_source(&path)?;
      let bytes = reader.len();

      (Reader::Hashing(Box::new(reader)), bytes)
    };

    Ok(Self {
      relative: relative.to_owned(),
      path,
      bytes,
      reader,
    })
  }

  /// Opens the file at `path` for reading only: no store, no fingerprint.
  ///
  /// For trying a parser on a file, in a test or an example, the way the engine would hand it over. The engine itself
  /// opens sources with [`Source::open`]. [`Source::relative`] is `path` as given, and [`Source::finish`] returns
  /// `None`.
  ///
  /// # Errors
  ///
  /// [`IngestError::Io`] if the file cannot be opened or its size read.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::Read;
  ///
  /// use the_adapter::Source;
  ///
  /// let dir = tempfile::tempdir()?;
  /// let path = dir.path().join("a.bin");
  /// std::fs::write(&path, b"some bytes")?;
  ///
  /// let mut source = Source::plain(&path)?;
  /// let mut text = String::new();
  /// source.read_to_string(&mut text)?;
  ///
  /// assert_eq!((text.as_str(), source.len()), ("some bytes", 10));
  /// assert!(!source.is_hashing());
  /// assert_eq!(source.finish()?, None);
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn plain(path: impl AsRef<Path>) -> Result<Self, IngestError> {
    let path = path.as_ref();
    let file = File::open(path).map_err(|source| IngestError::io(path, source))?;
    let bytes = file.metadata().map_err(|source| IngestError::io(path, source))?.len();

    Ok(Self {
      relative: path.to_string_lossy().into_owned(),
      path: path.to_path_buf(),
      bytes,
      reader: Reader::Plain(file),
    })
  }

  /// The one source of a unit that is a single file.
  ///
  /// # Arguments
  ///
  /// * `sources` - The unit's sources, as the engine hands them to a parse or a lowering.
  /// * `unit` - The unit, named by the error.
  ///
  /// # Errors
  ///
  /// [`IngestError::Unrecognised`] naming the unit if it has no source or more than one.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::{IngestError, Source, Unit};
  ///
  /// let dir = tempfile::tempdir()?;
  /// std::fs::write(dir.path().join("a.bin"), b"bytes")?;
  /// let unit = Unit::from_files(dir.path(), "a", "S1", vec!["a.bin".to_owned()])?;
  ///
  /// let mut sources = [Source::plain(dir.path().join("a.bin"))?];
  /// assert_eq!(Source::single(&mut sources, &unit)?.len(), 5);
  ///
  /// let error = Source::single(&mut [], &unit).err().expect("a unit of no files has no single source");
  /// assert!(matches!(error, IngestError::Unrecognised { .. }));
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn single<'a>(sources: &'a mut [Self], unit: &Unit) -> Result<&'a mut Self, IngestError> {
    let count = sources.len();

    let [source] = sources else {
      return Err(IngestError::Unrecognised {
        path: PathBuf::from(&unit.name),
        reason: format!("the unit has {count} source files where exactly one is expected"),
      });
    };

    Ok(source)
  }

  /// Its path relative to the source folder.
  #[must_use]
  pub fn relative(&self) -> &str {
    &self.relative
  }

  /// Its path: the source folder joined with [`Source::relative`].
  #[must_use]
  pub fn path(&self) -> &Path {
    &self.path
  }

  /// Its size in bytes when it was opened.
  #[must_use]
  pub fn len(&self) -> u64 {
    self.bytes
  }

  /// Whether it was empty when it was opened.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.bytes == 0
  }

  /// Whether the source is fingerprinted as it is read (its fingerprint was not known when it was opened).
  ///
  /// A reader that reads out of order should then read in order, so [`Source::finish`] has little left to hash.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::Source;
  /// use the_store::Store;
  ///
  /// let dir = tempfile::tempdir()?;
  /// std::fs::write(dir.path().join("a.bin"), b"bytes")?;
  /// let store = Store::open(dir.path().join("store"))?;
  ///
  /// assert!(Source::open(&store, dir.path(), "a.bin", false)?.is_hashing());
  /// assert!(!Source::open(&store, dir.path(), "a.bin", true)?.is_hashing());
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  #[must_use]
  pub fn is_hashing(&self) -> bool {
    matches!(self.reader, Reader::Hashing(_))
  }

  /// Completes the fingerprint, reading only the bytes the parse skipped, and records it in the store.
  ///
  /// # Returns
  ///
  /// The source's BLAKE3 fingerprint, or `None` if it was already known when the source was opened.
  ///
  /// # Errors
  ///
  /// [`IngestError::Store`] if the rest cannot be read, or the file changed while it was open
  /// ([`the_store::StoreError::SourceChanged`]).
  pub fn finish(self) -> Result<Option<Key>, IngestError> {
    match self.reader {
      Reader::Hashing(reader) => Ok(Some(reader.finish()?)),
      Reader::Plain(_) => Ok(None),
    }
  }
}

impl Read for Source {
  fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
    match &mut self.reader {
      Reader::Hashing(reader) => reader.read(buf),
      Reader::Plain(file) => file.read(buf),
    }
  }
}

impl Seek for Source {
  fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
    match &mut self.reader {
      Reader::Hashing(reader) => reader.seek(to),
      Reader::Plain(file) => file.seek(to),
    }
  }
}
