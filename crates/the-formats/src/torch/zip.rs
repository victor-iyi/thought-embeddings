//! A stored (uncompressed) zip archive: the writer `torch.save`'s layout needs, and a reader of its directory.

use std::io::{Read, Seek, Write};

use super::{FORMAT, MAX_BYTES};
use crate::FormatsError;
use crate::inspect::{Entry, Source};

/// The alignment of every entry's data, as torch writes it.
const ALIGNMENT: u64 = 64;

/// A local file header's fixed part.
const LOCAL_BYTES: u64 = 30;

/// A central directory record's fixed part.
const CENTRAL_BYTES: u64 = 46;

/// The end-of-central-directory record without its comment.
const END_BYTES: u64 = 22;

/// The id of the extra field that pads an entry's data to the alignment (`"FB"`, as torch's writer uses).
const PAD_FIELD: u16 = 0x4246;

/// The bytes of the version, flags, method, time and date fields: version 2.0, stored, 1980-01-01 00:00.
const FIELDS: [u8; 10] = [20, 0, 0, 0, 0, 0, 0, 0, 0x21, 0];

/// The extra field's length before `offset`'s entry data: 4 bytes of id and length, then padding to the alignment.
fn extra_len(offset: u64, name: &str) -> u64 {
  let unpadded = offset + LOCAL_BYTES + name.len() as u64 + 4;

  4 + (ALIGNMENT - unpadded % ALIGNMENT) % ALIGNMENT
}

/// The archive's size for these entries, computed before any byte is written.
pub(super) fn archive_len(entries: &[(String, &[u8])]) -> u64 {
  let mut offset = 0;
  let mut central = 0;
  for (name, data) in entries {
    offset += LOCAL_BYTES + name.len() as u64 + extra_len(offset, name) + data.len() as u64;
    central += CENTRAL_BYTES + name.len() as u64;
  }

  offset + central + END_BYTES
}

/// Writes `entries` as a stored zip archive into `out` and returns the bytes written.
///
/// Entries are checksummed and written in turn on the caller's thread: a local header carries its entry's CRC, so
/// each entry is read once to checksum and once to write. Checksumming ahead on a pool is left out because this
/// crate depends on no thread pool of its own.
pub(super) fn write<W: Write>(out: &mut W, entries: &[(String, &[u8])]) -> Result<u64, FormatsError> {
  let total = archive_len(entries);
  if total > MAX_BYTES {
    return Err(FormatsError::TooLarge {
      format: FORMAT,
      what: "the archive",
      size: total,
      limit: MAX_BYTES,
      why: "zip64 is not written",
    });
  }

  let count = u16::try_from(entries.len()).map_err(|_| {
    FormatsError::malformed(
      FORMAT,
      format!(
        "{} zip entries, above the {} a zip without zip64 holds",
        entries.len(),
        u16::MAX
      ),
    )
  })?;

  // Every size and offset below is at most `total`, which fits a `u32`; the fallbacks are never taken.
  let narrow = |value: u64| u32::try_from(value).unwrap_or(u32::MAX);
  let short = |value: u64| u16::try_from(value).unwrap_or(u16::MAX);
  let to_io = FormatsError::write(FORMAT);

  let mut offset = 0_u64;
  let mut central = Vec::new();
  for (name, data) in entries {
    let crc = crc32fast::hash(data);
    let size = narrow(data.len() as u64);
    let name_len = short(name.len() as u64);
    let extra = extra_len(offset, name);

    let mut local = Vec::with_capacity(64 + name.len() + 64);
    local.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
    local.extend_from_slice(&FIELDS);
    local.extend_from_slice(&crc.to_le_bytes());
    local.extend_from_slice(&size.to_le_bytes());
    local.extend_from_slice(&size.to_le_bytes());
    local.extend_from_slice(&name_len.to_le_bytes());
    local.extend_from_slice(&short(extra).to_le_bytes());
    local.extend_from_slice(name.as_bytes());
    local.extend_from_slice(&PAD_FIELD.to_le_bytes());
    local.extend_from_slice(&short(extra - 4).to_le_bytes());
    local.resize(local.len() + usize::from(short(extra - 4)), 0);
    out.write_all(&local).map_err(&to_io)?;
    out.write_all(data).map_err(&to_io)?;

    central.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
    central.extend_from_slice(&[20, 0]);
    central.extend_from_slice(&FIELDS);
    central.extend_from_slice(&crc.to_le_bytes());
    central.extend_from_slice(&size.to_le_bytes());
    central.extend_from_slice(&size.to_le_bytes());
    central.extend_from_slice(&name_len.to_le_bytes());
    // Extra field, comment, disk number, internal and external attributes: all zero.
    central.extend_from_slice(&[0; 12]);
    central.extend_from_slice(&narrow(offset).to_le_bytes());
    central.extend_from_slice(name.as_bytes());

    offset += local.len() as u64 + data.len() as u64;
  }

  let mut end = Vec::with_capacity(22);
  end.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
  end.extend_from_slice(&[0, 0, 0, 0]);
  end.extend_from_slice(&count.to_le_bytes());
  end.extend_from_slice(&count.to_le_bytes());
  end.extend_from_slice(&narrow(central.len() as u64).to_le_bytes());
  end.extend_from_slice(&narrow(offset).to_le_bytes());
  end.extend_from_slice(&[0, 0]);
  out.write_all(&central).map_err(&to_io)?;
  out.write_all(&end).map_err(&to_io)?;
  out.flush().map_err(&to_io)?;

  Ok(offset + central.len() as u64 + END_BYTES)
}

/// A little-endian `u16` at `at` in `bytes`, or 0 past the end (callers check lengths first).
fn u16_at(bytes: &[u8], at: usize) -> u16 {
  bytes
    .get(at..at + 2)
    .and_then(|b| b.try_into().ok())
    .map_or(0, u16::from_le_bytes)
}

/// A little-endian `u32` at `at` in `bytes`, or 0 past the end (callers check lengths first).
fn u32_at(bytes: &[u8], at: usize) -> u32 {
  bytes
    .get(at..at + 4)
    .and_then(|b| b.try_into().ok())
    .map_or(0, u32::from_le_bytes)
}

/// The entries of the zip archive in `source`, in directory order, each with where its data starts.
///
/// Only what the directory and the local headers say is read; no entry's data is.
pub(crate) fn directory<R: Read + Seek>(source: &mut Source<R>) -> Result<Vec<Entry>, FormatsError> {
  let bad = |reason: String| FormatsError::malformed(FORMAT, reason);

  // The end record sits in the last 22 bytes plus a comment of at most 65535.
  let tail_len = source.len().min(END_BYTES + u64::from(u16::MAX));
  let tail_start = source.len() - tail_len;
  let tail = source.read_at(tail_start, tail_len)?;
  let end_at = (0..tail.len().saturating_sub(21))
    .rev()
    .find(|&at| u32_at(&tail, at) == 0x0605_4b50)
    .ok_or_else(|| bad("no end-of-central-directory record".into()))?;
  let end = &tail[end_at..];

  let count = u16_at(end, 10);
  let central_len = u64::from(u32_at(end, 12));
  let central_start = u64::from(u32_at(end, 16));
  if count == u16::MAX || central_start == u64::from(u32::MAX) {
    return Err(bad(
      "a zip64 archive (above 4 GiB or 65535 entries); only plain zip is read".into(),
    ));
  }

  let end_offset = tail_start + end_at as u64;
  if central_start
    .checked_add(central_len)
    .is_none_or(|stop| stop > end_offset)
  {
    return Err(bad(format!(
      "the central directory ({central_len} bytes at {central_start}) runs past its end record"
    )));
  }

  let central = source.read_at(central_start, central_len)?;
  let mut entries = Vec::new();
  let mut at = 0_usize;
  while entries.len() < usize::from(count) {
    if central.len() < at + 46 || u32_at(&central, at) != 0x0201_4b50 {
      return Err(bad(format!(
        "central directory record {} is cut short or has no signature",
        entries.len()
      )));
    }

    let method = u16_at(&central, at + 10);
    let len = u64::from(u32_at(&central, at + 20));
    let name_len = usize::from(u16_at(&central, at + 28));
    let skip = usize::from(u16_at(&central, at + 30)) + usize::from(u16_at(&central, at + 32));
    let local = u64::from(u32_at(&central, at + 42));
    let name = central
      .get(at + 46..at + 46 + name_len)
      .ok_or_else(|| bad("a central directory name runs past the directory".into()))?;
    let name = std::str::from_utf8(name)
      .map_err(|_| bad("an entry name is not UTF-8".into()))?
      .to_owned();
    at += 46 + name_len + skip;

    let header = source.read_at(local, LOCAL_BYTES)?;
    if u32_at(&header, 0) != 0x0403_4b50 {
      return Err(bad(format!("entry `{name}` has no local header at {local}")));
    }

    let offset = local + LOCAL_BYTES + u64::from(u16_at(&header, 26)) + u64::from(u16_at(&header, 28));
    if offset.checked_add(len).is_none_or(|stop| stop > central_start) {
      return Err(bad(format!(
        "entry `{name}` ({len} bytes at {offset}) runs into the central directory"
      )));
    }

    entries.push(Entry {
      name,
      offset,
      len,
      compressed: method != 0,
    });
  }

  Ok(entries)
}
