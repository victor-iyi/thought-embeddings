//! File writes that never leave a half-written file behind.

use std::path::Path;

use crate::error::{GuardError, io_at};

/// Writes `bytes` to `path` by staging them in a sibling file and renaming it onto `path`.
///
/// A reader, or a run killed mid-write, sees the old file or the whole new one, never a truncated one.
///
/// # Errors
///
/// [`GuardError::Io`] if the staging file cannot be written or renamed.
pub fn write_atomic(path: &Path, bytes: impl AsRef<[u8]>) -> Result<(), GuardError> {
  let name = path.file_name().map_or_default(|name| name.to_string_lossy());

  // The process id keeps two guards writing beside each other from sharing a staging file.
  let staging = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));

  std::fs::write(&staging, bytes).map_err(io_at(staging.display()))?;

  std::fs::rename(&staging, path).map_err(|error| {
    // The staging file is useless now; failing to remove it only costs a little disk.
    drop(std::fs::remove_file(&staging));

    io_at(path.display())(error)
  })
}

#[cfg(test)]
mod tests;
