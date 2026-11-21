//! [`Npz::floats`](super::Npz::floats)'s decode: a member's values read in bounded chunks straight into f64, every
//! member byte through its CRC-32 before a value is handed out.

use std::io::{self, Read};

use super::npy::{self, PREFIX, WIDE_PREFIX};
use super::zip::{self, Member};
use crate::NpzError;

/// The bytes decoded at a time: 1 MiB, a multiple of every value width, so a chunk always holds whole values.
const DECODE_CHUNK: usize = 1 << 20;

/// A reader that feeds every byte it passes to a CRC-32 and counts them.
struct Checked<R> {
  /// The bytes.
  inner: R,
  /// Their CRC-32 so far.
  crc: flate2::Crc,
  /// How many have passed.
  amount: usize,
}

impl<R: Read> Read for Checked<R> {
  fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
    let count = self.inner.read(out)?;

    self.crc.update(&out[..count]);
    self.amount += count;

    Ok(count)
  }
}

/// The values of `member` (array `name`) as f64 and its shape, from `bytes`: its stored bytes, or its inflated bytes
/// when `inflated`, of which `limit` are expected.
///
/// The values are decoded as they are read, a chunk at a time; then the rest of the member is read through the CRC,
/// and a member whose size or CRC-32 disagrees with the directory is refused before any value is returned. A member
/// that fails its CRC reports that, whatever the decode found.
pub(super) fn floats(
  name: &str,
  member: &Member,
  bytes: impl Read,
  inflated: bool,
  limit: usize,
) -> Result<(Vec<usize>, Vec<f64>), NpzError> {
  let mut reader = Checked {
    inner: bytes,
    crc: flate2::Crc::new(),
    amount: 0,
  };

  let decoded = decode(name, &mut reader, limit);

  // A read that failed leaves no bytes to check: its error is the answer.
  if let Err(NpzError::Io(_)) = decoded {
    return decoded;
  }

  io::copy(&mut reader, &mut io::sink())?;

  if inflated {
    zip::check_size(member, reader.amount)?;
  }

  zip::check_crc(member, reader.crc.sum())?;

  decoded
}

/// Reads into `out` until it is full or the bytes end, and says how many were read.
fn fill(reader: &mut impl Read, out: &mut [u8]) -> io::Result<usize> {
  let mut done = 0;

  while done < out.len() {
    match reader.read(&mut out[done..]) {
      Ok(0) => break,
      Ok(read) => done += read,
      Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
      Err(error) => return Err(error),
    }
  }

  Ok(done)
}

/// Decodes the `.npy` member `name` from `reader`, which holds `limit` bytes: its header, then its values in chunks
/// of [`DECODE_CHUNK`], each widened straight into the values array.
fn decode(name: &str, reader: &mut impl Read, limit: usize) -> Result<(Vec<usize>, Vec<f64>), NpzError> {
  let fail = |reason: &str| NpzError::Npy {
    member: name.to_owned(),
    reason: reason.to_owned(),
  };

  let mut prefix = [0; WIDE_PREFIX];
  let mut got = fill(reader, &mut prefix[..PREFIX])?;

  // Versions 2 and 3 give the header's length in 4 bytes, not 2.
  if got == PREFIX && matches!(prefix[6], 2 | 3) {
    got += fill(reader, &mut prefix[PREFIX..])?;
  }

  let (header_len, header_start) = npy::header_span(name, &prefix[..got])?;

  // The header is untrusted: a length past the member is refused before anything is allocated for it.
  if header_start.saturating_add(header_len) > limit {
    return Err(fail("header cut short"));
  }

  let mut text = vec![0; header_len];

  if fill(reader, &mut text)? < header_len {
    return Err(fail("header cut short"));
  }

  let header = npy::header(name, &text)?;

  if (header_start + header_len).saturating_add(header.length) > limit {
    return Err(fail("data cut short"));
  }

  let widen = npy::widen(&header.descr);
  let mut values = Vec::with_capacity(if widen.is_some() { header.count } else { 0 });
  let mut chunk = vec![0; header.length.min(DECODE_CHUNK)];
  let mut left = header.length;

  while left > 0 {
    let take = left.min(DECODE_CHUNK);

    if fill(reader, &mut chunk[..take])? < take {
      return Err(fail("data cut short"));
    }

    if let Some(widen) = widen {
      widen(&chunk[..take], &mut values);
    }

    left -= take;
  }

  if widen.is_none() {
    return Err(fail("is not numeric"));
  }

  Ok((header.shape, values))
}
