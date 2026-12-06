//! Digests of a file already on disk, read once in blocks: its SHA-256 alone, or its SHA-256 and the BLAKE3 the
//! store keys it by, fed from the same bytes.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use sha2::{Digest as _, Sha256};
use the_adapter::IngestError;
use the_store::io::HASH;
use the_store::{Cancel, Key};

use super::hashes::{CHUNK, Hashes, hex};

/// Reads the file at `path` once, front to back in blocks, handing each block to `take`; returns the bytes read.
///
/// `cancel` is checked before each block, so a large file stops within one.
///
/// # Errors
///
/// [`IngestError::Io`] if it cannot be opened or read, [`IngestError::Cancelled`] if `cancel` fires.
fn read_blocks(path: &Path, cancel: &Cancel, mut take: impl FnMut(&[u8])) -> Result<u64, IngestError> {
  let io = |source| IngestError::io(path, source);

  tracing::trace!(target: the_store::READS, path = %path.display(), "reading a file for its digest");

  let mut file = File::open(path).map_err(io)?;
  let mut buffer = vec![0_u8; CHUNK];
  let mut total = 0_u64;

  loop {
    cancel.check()?;

    let read = match file.read(&mut buffer) {
      Ok(read) => read,
      Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
      Err(source) => return Err(io(source)),
    };

    if read == 0 {
      return Ok(total);
    }

    take(&buffer[..read]);
    total += read as u64;
  }
}

/// The size and lowercase hexadecimal SHA-256 of the file at `path`, read once in blocks.
///
/// `cancel` is checked before each block, so a large file stops within one; a caller with nothing to cancel passes
/// `&Cancel::new()`.
///
/// # Errors
///
/// [`IngestError::Io`] if it cannot be read, [`IngestError::Cancelled`] if `cancel` fires.
///
/// # Examples
///
/// ```
/// use the_store::Cancel;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("note.txt");
/// std::fs::write(&path, "abc")?;
///
/// let (bytes, sha256) = the_ingest::fetch::sha256_file(&path, &Cancel::new())?;
///
/// assert_eq!(bytes, 3);
/// assert_eq!(sha256, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
/// assert_eq!(sha256, the_ingest::fetch::sha256_hex(b"abc"));
/// # Ok(())
/// # }
/// ```
pub fn sha256_file(path: &Path, cancel: &Cancel) -> Result<(u64, String), IngestError> {
  let mut hasher = Sha256::new();
  let bytes = read_blocks(path, cancel, |block| hasher.update(block))?;

  Ok((bytes, hex(&hasher.finalize())))
}

/// The lowercase hexadecimal SHA-256 of `bytes`.
///
/// # Examples
///
/// ```
/// assert_eq!(
///   the_ingest::fetch::sha256_hex(b""),
///   "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
/// );
/// ```
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
  hex(&Sha256::digest(bytes))
}

/// The size, BLAKE3 and lowercase hexadecimal SHA-256 of the file at `path`, both digests fed from one read.
///
/// # Errors
///
/// As [`sha256_file`].
pub(super) fn both_digests(path: &Path, cancel: &Cancel) -> Result<(u64, Key, String), IngestError> {
  let mut hashes = Hashes::new();

  // A hashing permit around each block's two hashes, never around a read.
  let bytes = read_blocks(path, cancel, |block| {
    let permit = HASH.acquire_blocking();
    hashes.update(block);
    drop(permit);
  })?;

  // Hashes that were not resumed always finish; the error only keeps this total.
  let Some((blake3, sha256)) = hashes.finish() else {
    return Err(IngestError::io(
      path,
      std::io::Error::other("the digests of a fresh read did not finish"),
    ));
  };

  Ok((bytes, blake3, sha256))
}
