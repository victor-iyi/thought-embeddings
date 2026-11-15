//! The zip container of an `.npz`: the central directory, and each member's bytes, stored or deflated.

use std::borrow::Cow;
use std::io::Read;

use crate::NpzError;

/// The end-of-central-directory record's signature.
const END_SIGNATURE: u32 = 0x0605_4b50;

/// The zip64 end-of-central-directory locator's signature.
const ZIP64_LOCATOR_SIGNATURE: u32 = 0x0706_4b50;

/// A central directory entry's signature.
const ENTRY_SIGNATURE: u32 = 0x0201_4b50;

/// A local file header's signature.
const LOCAL_SIGNATURE: u32 = 0x0403_4b50;

/// The fixed size of the end-of-central-directory record.
const END_LEN: usize = 22;

/// The fixed size of a central directory entry.
const ENTRY_LEN: usize = 46;

/// The fixed size of a local file header.
const LOCAL_LEN: usize = 30;

/// Compression method: stored.
const STORED: u16 = 0;

/// Compression method: deflate.
const DEFLATE: u16 = 8;

/// One member as the central directory records it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Member {
  /// Its name in the archive.
  pub(super) name: String,
  /// Its compression method.
  method: u16,
  /// Its size in the archive.
  compressed: usize,
  /// Its size once inflated.
  size: usize,
  /// The offset of its local header.
  local: usize,
}

/// A little-endian u16 at `at`.
fn u16_at(bytes: &[u8], at: usize) -> Result<u16, NpzError> {
  bytes
    .get(at..at + 2)
    .and_then(|slice| slice.try_into().ok())
    .map(u16::from_le_bytes)
    .ok_or_else(|| NpzError::Zip(format!("cut short at byte {at}")))
}

/// A little-endian u32 at `at`.
fn u32_at(bytes: &[u8], at: usize) -> Result<u32, NpzError> {
  bytes
    .get(at..at + 4)
    .and_then(|slice| slice.try_into().ok())
    .map(u32::from_le_bytes)
    .ok_or_else(|| NpzError::Zip(format!("cut short at byte {at}")))
}

/// A 32-bit size or offset, refused when it is the zip64 escape value.
fn size32(value: u32) -> Result<usize, NpzError> {
  if value == u32::MAX {
    return Err(NpzError::Zip64);
  }

  Ok(value as usize)
}

/// Finds the end-of-central-directory record, searching back over a trailing comment.
fn find_end(bytes: &[u8]) -> Result<usize, NpzError> {
  let last = bytes
    .len()
    .checked_sub(END_LEN)
    .ok_or_else(|| NpzError::Zip("too short for a zip archive".into()))?;
  let first = last.saturating_sub(usize::from(u16::MAX));

  (first..=last)
    .rev()
    .find(|&at| u32_at(bytes, at).is_ok_and(|signature| signature == END_SIGNATURE))
    .ok_or_else(|| NpzError::Zip("no end-of-central-directory record".into()))
}

/// Reads the central directory.
pub(super) fn members(bytes: &[u8]) -> Result<Vec<Member>, NpzError> {
  let end = find_end(bytes)?;

  if end >= 20 && u32_at(bytes, end - 20)? == ZIP64_LOCATOR_SIGNATURE {
    return Err(NpzError::Zip64);
  }

  let entries = u16_at(bytes, end + 10)?;
  let directory = size32(u32_at(bytes, end + 16)?)?;

  if entries == u16::MAX {
    return Err(NpzError::Zip64);
  }

  let mut members = Vec::with_capacity(usize::from(entries));
  let mut at = directory;

  for _ in 0..entries {
    if u32_at(bytes, at)? != ENTRY_SIGNATURE {
      return Err(NpzError::Zip(format!("no central directory entry at byte {at}")));
    }

    let flags = u16_at(bytes, at + 8)?;

    if flags & 1 != 0 {
      return Err(NpzError::Zip("encrypted members are not read".into()));
    }

    let name_len = usize::from(u16_at(bytes, at + 28)?);
    let extra_len = usize::from(u16_at(bytes, at + 30)?);
    let comment_len = usize::from(u16_at(bytes, at + 32)?);
    let name = bytes
      .get(at + ENTRY_LEN..at + ENTRY_LEN + name_len)
      .ok_or_else(|| NpzError::Zip("a member name is cut short".into()))?;

    members.push(Member {
      name: String::from_utf8_lossy(name).into_owned(),
      method: u16_at(bytes, at + 10)?,
      compressed: size32(u32_at(bytes, at + 20)?)?,
      size: size32(u32_at(bytes, at + 24)?)?,
      local: size32(u32_at(bytes, at + 42)?)?,
    });

    at += ENTRY_LEN + name_len + extra_len + comment_len;
  }

  Ok(members)
}

/// A member's bytes: borrowed from the archive when stored, inflated when deflated. Sizes come from the central directory, since numpy's writer leaves
/// zip64 placeholders in the local headers.
pub(super) fn extract<'a>(bytes: &'a [u8], member: &Member) -> Result<Cow<'a, [u8]>, NpzError> {
  if u32_at(bytes, member.local)? != LOCAL_SIGNATURE {
    return Err(NpzError::Zip(format!("no local header for `{}`", member.name)));
  }

  let name_len = usize::from(u16_at(bytes, member.local + 26)?);
  let extra_len = usize::from(u16_at(bytes, member.local + 28)?);
  let start = member.local + LOCAL_LEN + name_len + extra_len;
  let data = bytes
    .get(start..start + member.compressed)
    .ok_or_else(|| NpzError::Zip(format!("`{}` is cut short", member.name)))?;

  match member.method {
    STORED => Ok(Cow::Borrowed(data)),
    DEFLATE => {
      let mut out = Vec::with_capacity(member.size);
      let limit = member.size as u64 + 1;
      flate2::read::DeflateDecoder::new(data)
        .take(limit)
        .read_to_end(&mut out)?;

      if out.len() != member.size {
        return Err(NpzError::Zip(format!(
          "`{}` inflates to {} bytes, the directory says {}",
          member.name,
          out.len(),
          member.size
        )));
      }

      Ok(Cow::Owned(out))
    }
    method => Err(NpzError::Method {
      member: member.name.clone(),
      method,
    }),
  }
}
