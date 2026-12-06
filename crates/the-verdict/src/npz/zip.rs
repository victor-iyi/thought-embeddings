//! The zip container of an `.npz`: the central directory, and each member's bytes, stored or deflated.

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
pub(super) const LOCAL_LEN: usize = 30;

/// Compression method: stored.
pub(super) const STORED: u16 = 0;

/// Compression method: deflate.
pub(super) const DEFLATE: u16 = 8;

/// The bytes an open reads from the end of an archive to find its directory: the zip64 locator sits 20 bytes before
/// the end record, which is 22 bytes plus a comment of at most 65535.
pub(super) const TAIL_BYTES: usize = 20 + 22 + 65535;

/// One member as the central directory records it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Member {
  /// Its name in the archive.
  pub(super) name: String,
  /// Its compression method.
  pub(super) method: u16,
  /// Its size in the archive.
  pub(super) compressed: usize,
  /// Its size once inflated.
  pub(super) size: usize,
  /// The CRC-32 of its inflated bytes.
  pub(super) crc: u32,
  /// The offset of its local header.
  pub(super) local: usize,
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

/// Where an archive's central directory is, as its end record says.
pub(super) struct Directory {
  /// Its offset in the archive.
  pub(super) at: usize,
  /// Its size.
  pub(super) size: usize,
  /// Its entries.
  entries: u16,
}

/// Finds the central directory from `tail`, the last bytes of the archive (all of them when it is short), which
/// start at byte `start` of the archive.
pub(super) fn directory(tail: &[u8], start: usize) -> Result<Directory, NpzError> {
  let end = find_end(tail)?;

  if end >= 20 && u32_at(tail, end - 20)? == ZIP64_LOCATOR_SIGNATURE {
    return Err(NpzError::Zip64);
  }

  let at = |offset: usize| start + offset;
  let entries = u16_at(tail, end + 10).map_err(|_| cut_short(at(end + 10)))?;
  let size = size32(u32_at(tail, end + 12).map_err(|_| cut_short(at(end + 12)))?)?;
  let offset = size32(u32_at(tail, end + 16).map_err(|_| cut_short(at(end + 16)))?)?;

  if entries == u16::MAX {
    return Err(NpzError::Zip64);
  }

  Ok(Directory {
    at: offset,
    size,
    entries,
  })
}

/// The error of a record cut short at byte `at` of the archive.
pub(super) fn cut_short(at: usize) -> NpzError {
  NpzError::Zip(format!("cut short at byte {at}"))
}

/// Reads the central directory from `bytes`, the directory `directory` locates.
pub(super) fn members(bytes: &[u8], directory: &Directory) -> Result<Vec<Member>, NpzError> {
  let mut members = Vec::with_capacity(usize::from(directory.entries));
  let mut at = 0;

  // Offsets inside the directory are reported as offsets in the archive.
  let place = |offset: usize| directory.at + offset;

  for _ in 0..directory.entries {
    let entry = place(at);
    let short = |error: NpzError| match error {
      NpzError::Zip(_) => cut_short(entry),
      other => other,
    };

    if u32_at(bytes, at).map_err(short)? != ENTRY_SIGNATURE {
      return Err(NpzError::Zip(format!("no central directory entry at byte {entry}")));
    }

    let flags = u16_at(bytes, at + 8).map_err(short)?;

    if flags & 1 != 0 {
      return Err(NpzError::Zip("encrypted members are not read".into()));
    }

    let name_len = usize::from(u16_at(bytes, at + 28).map_err(short)?);
    let extra_len = usize::from(u16_at(bytes, at + 30).map_err(short)?);
    let comment_len = usize::from(u16_at(bytes, at + 32).map_err(short)?);
    let name = bytes
      .get(at + ENTRY_LEN..at + ENTRY_LEN + name_len)
      .ok_or_else(|| NpzError::Zip("a member name is cut short".into()))?;

    members.push(Member {
      name: String::from_utf8_lossy(name).into_owned(),
      method: u16_at(bytes, at + 10).map_err(short)?,
      compressed: size32(u32_at(bytes, at + 20).map_err(short)?)?,
      size: size32(u32_at(bytes, at + 24).map_err(short)?)?,
      crc: u32_at(bytes, at + 16).map_err(short)?,
      local: size32(u32_at(bytes, at + 42).map_err(short)?)?,
    });

    at += ENTRY_LEN + name_len + extra_len + comment_len;
  }

  Ok(members)
}

/// The zip version a member needs and is made by: 2.0, the plain format.
const VERSION: u16 = 20;

/// A 32-bit size or offset for a written record, refused past the plain format's 4 GiB.
fn written32(value: usize, what: &str) -> Result<u32, NpzError> {
  u32::try_from(value).map_err(|_| NpzError::Zip(format!("{what} passes the 4 GiB of a plain zip archive")))
}

/// A stored (uncompressed) zip archive of `members`, each named and checked by its CRC-32, in the given order.
///
/// Every header carries a fixed date and no extra field, so the bytes depend on the members alone.
pub(super) fn stored(members: &[(String, Vec<u8>)]) -> Result<Vec<u8>, NpzError> {
  // Each member is a 30-byte local header, its name and data, and a 46-byte directory entry with its name again; the
  // archive ends with a 22-byte record. Sized once, so the archive is never copied while it grows.
  let entries: usize = members.iter().map(|(name, _)| 46 + name.len()).sum();
  let locals: usize = members.iter().map(|(name, data)| 30 + name.len() + data.len()).sum();
  let mut bytes = Vec::with_capacity(locals + entries + 22);
  let mut directory = Vec::with_capacity(entries);

  for (name, data) in members {
    let offset = written32(bytes.len(), "the archive")?;
    let size = written32(data.len(), &format!("member `{name}`"))?;
    let name_len = u16::try_from(name.len()).map_err(|_| NpzError::Zip(format!("member name `{name}` is too long")))?;
    let mut crc = flate2::Crc::new();
    crc.update(data);

    // The fields both records share: CRC, compressed size, size, name length.
    let mut common = Vec::with_capacity(14);
    common.extend_from_slice(&crc.sum().to_le_bytes());
    common.extend_from_slice(&size.to_le_bytes());
    common.extend_from_slice(&size.to_le_bytes());
    common.extend_from_slice(&name_len.to_le_bytes());

    // Local header: signature, version needed, flags, method, time, date; then the common fields and no extra.
    bytes.extend_from_slice(&LOCAL_SIGNATURE.to_le_bytes());
    bytes.extend_from_slice(&VERSION.to_le_bytes());
    bytes.extend_from_slice(&[0; 2]);
    bytes.extend_from_slice(&STORED.to_le_bytes());
    bytes.extend_from_slice(&[0; 4]);
    bytes.extend_from_slice(&common);
    bytes.extend_from_slice(&0_u16.to_le_bytes());
    bytes.extend_from_slice(name.as_bytes());
    bytes.extend_from_slice(data);

    // Directory entry: signature, made by, needed, flags, method, time, date; the common fields; no extra, comment,
    // disk number or attributes; the local header's offset.
    directory.extend_from_slice(&ENTRY_SIGNATURE.to_le_bytes());
    directory.extend_from_slice(&VERSION.to_le_bytes());
    directory.extend_from_slice(&VERSION.to_le_bytes());
    directory.extend_from_slice(&[0; 2]);
    directory.extend_from_slice(&STORED.to_le_bytes());
    directory.extend_from_slice(&[0; 4]);
    directory.extend_from_slice(&common);
    directory.extend_from_slice(&[0; 12]);
    directory.extend_from_slice(&offset.to_le_bytes());
    directory.extend_from_slice(name.as_bytes());
  }

  let directory_offset = written32(bytes.len(), "the archive")?;
  let directory_len = written32(directory.len(), "the central directory")?;
  let count = u16::try_from(members.len())
    .ok()
    .filter(|&count| count < u16::MAX)
    .ok_or_else(|| NpzError::Zip(format!("{} members need a zip64 archive", members.len())))?;

  bytes.extend_from_slice(&directory);
  bytes.extend_from_slice(&END_SIGNATURE.to_le_bytes());
  bytes.extend_from_slice(&[0; 4]);
  bytes.extend_from_slice(&count.to_le_bytes());
  bytes.extend_from_slice(&count.to_le_bytes());
  bytes.extend_from_slice(&directory_len.to_le_bytes());
  bytes.extend_from_slice(&directory_offset.to_le_bytes());
  bytes.extend_from_slice(&0_u16.to_le_bytes());

  debug_assert_eq!(
    bytes.len(),
    locals + entries + 22,
    "the archive is exactly the size it was given"
  );

  Ok(bytes)
}

/// Where `member`'s data starts, from its local header `header` (the [`LOCAL_LEN`] bytes at its offset, fewer when the
/// archive ends first). Sizes come from the central directory, since numpy's writer leaves zip64 placeholders in the
/// local headers.
pub(super) fn data_start(header: &[u8], member: &Member) -> Result<usize, NpzError> {
  if u32_at(header, 0).map_err(|_| cut_short(member.local))? != LOCAL_SIGNATURE {
    return Err(NpzError::Zip(format!("no local header for `{}`", member.name)));
  }

  let name_len = usize::from(u16_at(header, 26).map_err(|_| cut_short(member.local + 26))?);
  let extra_len = usize::from(u16_at(header, 28).map_err(|_| cut_short(member.local + 28))?);

  Ok(member.local + LOCAL_LEN + name_len + extra_len)
}

/// `member`'s deflated bytes from `compressed`, inflated whole and checked against the directory's size.
pub(super) fn inflate(compressed: impl Read, member: &Member) -> Result<Vec<u8>, NpzError> {
  // Deflate expands at most 1032 to 1, so a directory that claims more is not believed before inflating.
  let mut out = Vec::with_capacity(member.size.min(member.compressed.saturating_mul(1032)));

  inflater(compressed, member).read_to_end(&mut out)?;
  check_size(member, out.len())?;

  Ok(out)
}

/// A reader of `member`'s inflated bytes from `compressed`, stopping one byte past the directory's size so a member
/// that inflates to more is seen.
pub(super) fn inflater(compressed: impl Read, member: &Member) -> impl Read {
  flate2::read::DeflateDecoder::new(compressed).take(member.size as u64 + 1)
}

/// Refuses a deflated member that inflated to `inflated` bytes, not the directory's size.
pub(super) fn check_size(member: &Member, inflated: usize) -> Result<(), NpzError> {
  if inflated != member.size {
    return Err(NpzError::Zip(format!(
      "`{}` inflates to {inflated} bytes, the directory says {}",
      member.name, member.size
    )));
  }

  Ok(())
}

/// Refuses a member whose bytes' CRC-32 is not the directory's.
pub(super) fn check_crc(member: &Member, crc: u32) -> Result<(), NpzError> {
  // A changed byte in a stored member would otherwise decode into a changed value that then scores.
  if crc != member.crc {
    return Err(NpzError::Zip(format!("`{}` fails its CRC-32", member.name)));
  }

  Ok(())
}
