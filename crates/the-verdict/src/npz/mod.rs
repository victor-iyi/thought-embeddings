//! `.npz` archives as `np.savez` and `np.savez_compressed` write them, the readings archive `the embed` writes, and
//! a writer whose archives numpy and this reader both read.

mod floats;
mod npy;
mod readings;
mod source;
mod write;
mod zip;

#[cfg(test)]
mod tests;

use std::borrow::Cow;
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};

pub use npy::{NpyArray, NpyData};
pub use readings::{NpzReadings, TextVectors};
pub use write::NpzWriter;

use self::source::Source;
use crate::{NpzError, VerdictError};

/// An `.npz` archive, its members read on demand: from bytes held in memory, or from a file kept open and read by
/// position, so only what is asked for is read.
///
/// Members may be stored or deflated; zip64 archives (which numpy writes only past 4 GiB) are refused.
#[derive(Clone, Debug)]
pub struct Npz {
  /// Where it was read from, for errors.
  path: PathBuf,
  /// Its bytes.
  source: Source,
  /// Its central directory.
  members: Vec<zip::Member>,
}

impl Npz {
  /// Opens the archive at `path` and reads its central directory: the file's last bytes and the directory they
  /// locate, nothing else. The file stays open while the archive (or a clone) lives; each array is read from it when
  /// asked for.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Npz`] when the file cannot be read or is not a readable zip archive.
  pub fn open(path: impl AsRef<Path>) -> Result<Self, VerdictError> {
    let path = path.as_ref();
    let file = File::open(path).map_err(|error| npz_error(path, NpzError::Io(error)))?;
    let len = file
      .metadata()
      .map_err(|error| npz_error(path, NpzError::Io(error)))?
      .len();
    let len = usize::try_from(len).map_err(|_| npz_error(path, NpzError::Zip64))?;

    Self::over(path, Source::open(file, len))
  }

  /// Wraps archive bytes, kept as they are (not copied); `path` names them in errors.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Npz`] when the bytes are not a readable zip archive.
  pub fn from_bytes(path: impl AsRef<Path>, bytes: Vec<u8>) -> Result<Self, VerdictError> {
    Self::over(path.as_ref(), Source::held(bytes))
  }

  /// The archive `source`, its central directory read.
  fn over(path: &Path, source: Source) -> Result<Self, VerdictError> {
    let members = directory(&source).map_err(|error| npz_error(path, error))?;

    Ok(Self {
      path: path.to_owned(),
      source,
      members,
    })
  }

  /// The array names, without their `.npy` suffix, in archive order.
  #[must_use]
  pub fn names(&self) -> Vec<&str> {
    self
      .members
      .iter()
      .map(|member| member.name.strip_suffix(".npy").unwrap_or(&member.name))
      .collect()
  }

  /// Whether the archive has an array `name`.
  #[must_use]
  pub fn contains(&self, name: &str) -> bool {
    self.member(name).is_some()
  }

  /// The member holding array `name`.
  fn member(&self, name: &str) -> Option<&zip::Member> {
    let file = format!("{name}.npy");

    self
      .members
      .iter()
      .find(|member| member.name == file || member.name == name)
  }

  /// Reads array `name`.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Npz`] when there is no such array or it cannot be decoded.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// use the_verdict::Npz;
  ///
  /// let archive = Npz::open("embeddings.npz")?;
  /// let embeddings = archive.array("embeddings")?;
  ///
  /// println!("{:?}", embeddings.shape);
  /// # Ok::<(), the_verdict::VerdictError>(())
  /// ```
  pub fn array(&self, name: &str) -> Result<NpyArray, VerdictError> {
    let member = self
      .member(name)
      .ok_or_else(|| self.error(NpzError::Missing(name.to_owned())))?;
    let bytes = self.extract(member).map_err(|error| self.error(error))?;

    npy::parse(name, &bytes).map_err(|error| self.error(error))
  }

  /// The bytes of member `name` (an array name, or any member's full name in the archive), inflated when deflated and
  /// checked against the archive's CRC-32; a stored member of bytes held in memory is borrowed in place.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Npz`] when there is no such member, or it is cut short, fails its CRC-32 or uses a compression
  /// method other than stored or deflate.
  pub fn member_bytes(&self, name: &str) -> Result<Cow<'_, [u8]>, VerdictError> {
    let member = self
      .member(name)
      .ok_or_else(|| self.error(NpzError::Missing(name.to_owned())))?;

    self.extract(member).map_err(|error| self.error(error))
  }

  /// Reads the numeric array `name` as f64 values and their shape, widened as it is decoded.
  ///
  /// The member is read once, in chunks of a bounded buffer (inflated as it is read when deflated), each decoded
  /// straight into the values; no copy of the member is held. Every byte is checked against the member's CRC-32
  /// before the values are returned.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Npz`] when there is no such array, it cannot be decoded or it is not numeric.
  pub fn floats(&self, name: &str) -> Result<(Vec<usize>, Vec<f64>), VerdictError> {
    let member = self
      .member(name)
      .ok_or_else(|| self.error(NpzError::Missing(name.to_owned())))?;

    self.decode_floats(name, member).map_err(|error| self.error(error))
  }

  /// [`Npz::floats`] of `member`, its errors not yet named by the archive.
  fn decode_floats(&self, name: &str, member: &zip::Member) -> Result<(Vec<usize>, Vec<f64>), NpzError> {
    let start = self.data_start(member)?;
    let compressed = self.source.reader(start, member.compressed);

    let decoded = match member.method {
      zip::STORED => floats::floats(name, member, compressed, false, member.compressed),
      zip::DEFLATE => floats::floats(name, member, zip::inflater(compressed, member), true, member.size),
      method => Err(NpzError::Method {
        member: member.name.clone(),
        method,
      }),
    };

    decoded.map_err(|error| ended(member, error))
  }

  /// Where `member`'s data starts, read from its local header, checked to lie within the archive.
  fn data_start(&self, member: &zip::Member) -> Result<usize, NpzError> {
    let mut header = [0; zip::LOCAL_LEN];
    let available = self.source.len().saturating_sub(member.local).min(zip::LOCAL_LEN);

    read_at(&self.source, member.local, &mut header[..available])?;

    let start = zip::data_start(&header[..available], member)?;

    if start.saturating_add(member.compressed) > self.source.len() {
      return Err(NpzError::Zip(format!("`{}` is cut short", member.name)));
    }

    Ok(start)
  }

  /// A member's bytes: borrowed in place when stored and held in memory, read once when stored in a file, inflated
  /// when deflated; checked against the central directory's CRC-32.
  fn extract(&self, member: &zip::Member) -> Result<Cow<'_, [u8]>, NpzError> {
    let start = self.data_start(member)?;

    let bytes = match member.method {
      zip::STORED => {
        if let Some(bytes) = self.source.held_bytes(start, member.compressed) {
          Cow::Borrowed(bytes)
        } else {
          let mut bytes = vec![0; member.compressed];

          read_at(&self.source, start, &mut bytes)?;

          Cow::Owned(bytes)
        }
      }
      zip::DEFLATE => Cow::Owned(
        zip::inflate(self.source.reader(start, member.compressed), member).map_err(|error| ended(member, error))?,
      ),
      method => {
        return Err(NpzError::Method {
          member: member.name.clone(),
          method,
        });
      }
    };

    let mut crc = flate2::Crc::new();
    crc.update(&bytes);
    zip::check_crc(member, crc.sum())?;

    Ok(bytes)
  }

  /// Bytes read from the archive's source so far, over every clone: the counter the reading tests check.
  #[cfg(test)]
  fn bytes_read(&self) -> usize {
    self.source.bytes_read()
  }

  /// Wraps an archive error with this archive's path.
  fn error(&self, source: NpzError) -> VerdictError {
    npz_error(&self.path, source)
  }
}

/// Wraps an archive error with its path.
fn npz_error(path: &Path, source: NpzError) -> VerdictError {
  VerdictError::Npz {
    path: path.to_owned(),
    source,
  }
}

/// Reads the central directory of `source`: its last bytes, then the directory they locate.
fn directory(source: &Source) -> Result<Vec<zip::Member>, NpzError> {
  let len = source.len();
  let start = len - len.min(zip::TAIL_BYTES);
  let mut tail = vec![0; len - start];

  read_at(source, start, &mut tail)?;

  let directory = zip::directory(&tail, start)?;

  // The end record is untrusted: a directory past the archive is refused before anything is allocated for it.
  if directory.at.saturating_add(directory.size) > len {
    return Err(NpzError::Zip("the central directory is cut short".into()));
  }

  let mut bytes = vec![0; directory.size];

  read_at(source, directory.at, &mut bytes)?;

  zip::members(&bytes, &directory)
}

/// Fills `out` from byte `at` of `source`; an archive that ends first is cut short there.
fn read_at(source: &Source, at: usize, out: &mut [u8]) -> Result<(), NpzError> {
  source.read_at(at, out).map_err(|error| match error.kind() {
    io::ErrorKind::UnexpectedEof => zip::cut_short(at),
    _ => NpzError::Io(error),
  })
}

/// A read of `member` that ran out of bytes (the file shrank, or a deflate stream stops early) is the member cut short.
fn ended(member: &zip::Member, error: NpzError) -> NpzError {
  match error {
    NpzError::Io(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
      NpzError::Zip(format!("`{}` is cut short", member.name))
    }
    other => other,
  }
}
