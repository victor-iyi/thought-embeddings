//! The three exports of a run: CSV in long form, a `TensorBoard` event file, and the run as JSON. Each reads the run
//! through the one reader, so an export shows what a page shows; none strips a score's basis.
//!
//! | Format | Holds |
//! | --- | --- |
//! | [`Format::Csv`] | Scalars, counters and episode values, one row each; a score as one row per metric with its chance, interval, floors, gallery key and basis as columns |
//! | [`Format::TfEvents`] | Training scalars and episode values only, as `TensorBoard` reads them; a lost line's values under `lost/<tag>` |
//! | [`Format::Json`] | The card, every event as it was written (scorecards verbatim), the chain |

mod crc;
mod csv;
mod json;
mod tfevents;

use std::fmt;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::str::FromStr;

use the_store::{BlobWriter, Store};

pub use crc::{crc32c, masked};
pub use csv::{COLUMNS, csv};
pub use json::json;
pub use tfevents::tfevents;

use crate::error::{RunsError, io};
use crate::reader::RunReader;

/// The suffix of an output written compressed.
const ZST: &str = ".zst";

/// The suffix of an export's file until it is whole.
const PARTIAL: &str = ".partial";

/// An export's format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
  /// CSV, long form.
  Csv,
  /// A `TensorBoard` event file.
  TfEvents,
  /// The run as JSON.
  Json,
}

impl FromStr for Format {
  type Err = String;

  fn from_str(text: &str) -> Result<Self, Self::Err> {
    match text {
      "csv" => Ok(Self::Csv),
      "tfevents" => Ok(Self::TfEvents),
      "json" => Ok(Self::Json),
      other => Err(format!("`{other}` is not an export format: csv, tfevents or json")),
    }
  }
}

impl fmt::Display for Format {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(match self {
      Self::Csv => "csv",
      Self::TfEvents => "tfevents",
      Self::Json => "json",
    })
  }
}

/// Writes `reader`'s run as `format` to `out`.
///
/// # Errors
///
/// [`RunsError::Export`] when `out` cannot be written, and the errors of [`json`] for that format.
pub fn export(store: &Store, reader: &RunReader, format: Format, out: &mut dyn Write) -> Result<(), RunsError> {
  match format {
    Format::Csv => csv(reader, out),
    Format::TfEvents => tfevents(reader, out),
    Format::Json => json(store, reader, out),
  }
}

/// Writes `reader`'s run as `format` to the file `path`; a name ending in `.zst` is written compressed, through the
/// store's [`BlobWriter`].
///
/// The export goes to `<name>.partial` beside `path` and is renamed onto `path` once whole: a failed export leaves
/// whatever was at `path` before, and no partial file.
///
/// # Errors
///
/// [`RunsError::Io`] or the store's error when the file cannot be made or renamed, and the errors of [`export`].
pub fn to_file(store: &Store, reader: &RunReader, format: Format, path: &Path) -> Result<(), RunsError> {
  let name = path.file_name().and_then(|name| name.to_str()).unwrap_or_default();
  let dir = path.parent().unwrap_or_else(|| Path::new("."));
  let partial_name = format!("{name}{PARTIAL}");
  let partial = dir.join(&partial_name);

  let written = if name.ends_with(ZST) {
    compressed(store, reader, format, dir, &partial_name)
  } else {
    plain(store, reader, format, &partial)
  };

  let renamed = written.and_then(|()| fs::rename(&partial, path).map_err(io(path)));

  if renamed.is_err()
    && let Err(error) = fs::remove_file(&partial)
    && error.kind() != std::io::ErrorKind::NotFound
  {
    tracing::warn!(path = %partial.display(), %error, "a failed export's partial file was not removed");
  }

  renamed
}

/// Writes the export compressed to `dir`'s file `name`.
///
/// # Errors
///
/// The store's error when the file cannot be made or finished, and the errors of [`export`].
fn compressed(store: &Store, reader: &RunReader, format: Format, dir: &Path, name: &str) -> Result<(), RunsError> {
  let mut blob = BlobWriter::create(dir, name)?;

  export(store, reader, format, &mut blob)?;
  blob.finish()?;

  Ok(())
}

/// Writes the export as it is to the file `path`.
///
/// # Errors
///
/// [`RunsError::Io`] when the file cannot be made or flushed, and the errors of [`export`].
fn plain(store: &Store, reader: &RunReader, format: Format, path: &Path) -> Result<(), RunsError> {
  let mut file = BufWriter::new(File::create(path).map_err(io(path))?);

  export(store, reader, format, &mut file)?;
  file.flush().map_err(io(path))
}

/// The error of an output that cannot be written.
pub(crate) fn written(source: std::io::Error) -> RunsError {
  RunsError::Export(source)
}
