//! The source format of the suite's dataset: one binary file of trials per subject.
//!
//! A file is a short header and then its trials, one after the other. Every number is little-endian:
//!
//! ```text
//! file  = magic (8 bytes)  channels (u32)  trials (u32)  trial ...
//! trial = text bytes (u32)  rows (u32)  text (UTF-8)  samples (rows x channels of f32, one row after the other)
//! ```
//!
//! The format is made up for this suite, so the engine is measured on a dataset that no adapter of the system reads.
//! It is binary on purpose: like a real source format, it needs a parse of its own before anything else can read it.
//! [`encode`] makes a file. [`Reader`] reads one front to back, a trial at a time, into buffers the caller keeps.

use std::io::{self, Read};

/// How every file starts.
const MAGIC: [u8; 8] = *b"TRIALS\x00\x01";

/// Bytes of the file header: the magic and the two counts.
const HEADER: usize = MAGIC.len() + 8;

/// Bytes of a trial's own header: its two counts.
const TRIAL_HEADER: usize = 8;

/// Bytes of one sample.
const SAMPLE: usize = size_of::<f32>();

/// One trial: a sentence, and the samples recorded while it was read.
#[derive(Clone, Copy, Debug)]
pub(super) struct Trial<'a> {
  /// The sentence.
  pub(super) text: &'a str,
  /// The samples, one row of channels after the other.
  pub(super) samples: &'a [f32],
}

/// The bytes of a file holding `trials`, whose samples come in rows of `channels`.
///
/// # Errors
///
/// [`io::ErrorKind::InvalidInput`] for no channels, samples that do not make whole rows, or a count that does not
/// fit the format's 32 bits.
pub(super) fn encode(channels: usize, trials: &[Trial<'_>]) -> io::Result<Vec<u8>> {
  if channels == 0 || trials.iter().any(|trial| !trial.samples.len().is_multiple_of(channels)) {
    return Err(refused(
      "a trial's samples must make whole rows of at least one channel",
    ));
  }

  let body: usize = trials
    .iter()
    .map(|trial| TRIAL_HEADER + trial.text.len() + size_of_val(trial.samples))
    .sum();

  let mut bytes = Vec::with_capacity(HEADER + body);

  bytes.extend(MAGIC);
  bytes.extend(count(channels)?);
  bytes.extend(count(trials.len())?);

  for trial in trials {
    bytes.extend(count(trial.text.len())?);
    bytes.extend(count(trial.samples.len() / channels)?);
    bytes.extend(trial.text.as_bytes());
    bytes.extend(trial.samples.iter().flat_map(|sample| sample.to_le_bytes()));
  }

  Ok(bytes)
}

/// `count` as the format stores a count.
fn count(count: usize) -> io::Result<[u8; 4]> {
  u32::try_from(count)
    .map(u32::to_le_bytes)
    .map_err(|_| refused("a count does not fit in 32 bits"))
}

/// An error for input [`encode`] cannot write.
fn refused(why: &str) -> io::Error {
  io::Error::new(io::ErrorKind::InvalidInput, why)
}

/// An error for a file that is not what the format says.
fn malformed(why: &str) -> io::Error {
  io::Error::new(io::ErrorKind::InvalidData, why)
}

/// The next count of the file.
fn read_count(source: &mut impl Read) -> io::Result<u32> {
  let mut bytes = [0; 4];
  source.read_exact(&mut bytes)?;

  Ok(u32::from_le_bytes(bytes))
}

/// A file being read front to back, one trial at a time.
#[derive(Debug)]
pub(super) struct Reader<R> {
  /// The file, positioned at the next trial.
  source: R,
  /// The file's size, in bytes: no trial may claim more than is left of it.
  len: u64,
  /// Samples in one row.
  channels: usize,
  /// Trials not read yet.
  left: u32,
  /// Bytes read so far.
  consumed: u64,
}

impl<R: Read> Reader<R> {
  /// Reads the header of the file in `source`, which is `len` bytes long.
  ///
  /// # Errors
  ///
  /// [`io::ErrorKind::InvalidData`] if the file does not start as the format does or has no channels, and the
  /// source's own error if it cannot be read.
  pub(super) fn open(mut source: R, len: u64) -> io::Result<Self> {
    let mut magic = [0; MAGIC.len()];
    source.read_exact(&mut magic)?;

    if magic != MAGIC {
      return Err(malformed("the file does not start as a file of trials does"));
    }

    let channels = read_count(&mut source)? as usize;
    let left = read_count(&mut source)?;

    if channels == 0 {
      return Err(malformed("a file of trials has at least one channel"));
    }

    Ok(Self {
      source,
      len,
      channels,
      left,
      consumed: HEADER as u64,
    })
  }

  /// Samples in one row.
  pub(super) fn channels(&self) -> usize {
    self.channels
  }

  /// Trials not read yet.
  pub(super) fn left(&self) -> usize {
    self.left as usize
  }

  /// Bytes of the file read so far.
  pub(super) fn consumed(&self) -> u64 {
    self.consumed
  }

  // The caller keeps both buffers from one trial to the next, so reading a file allocates for its longest trial
  // once, whatever its size.
  /// Reads the next trial: its sentence into `text`, and its samples into `samples` as the little-endian bytes the
  /// file holds. Both buffers are replaced. Returns the trial's rows, or `None` after the last trial.
  ///
  /// # Errors
  ///
  /// [`io::ErrorKind::InvalidData`] if the trial claims more bytes than the file has left or its text is not UTF-8,
  /// [`io::ErrorKind::UnexpectedEof`] if the file ends inside it, and the source's own error if it cannot be read.
  pub(super) fn next_trial(&mut self, text: &mut String, samples: &mut Vec<u8>) -> io::Result<Option<u64>> {
    if self.left == 0 {
      return Ok(None);
    }

    let text_bytes = u64::from(read_count(&mut self.source)?);
    let rows = u64::from(read_count(&mut self.source)?);

    // Saturating: counts read from a damaged file may multiply past 64 bits, and must then fail the check below.
    let sample_bytes = rows.saturating_mul(self.channels as u64).saturating_mul(SAMPLE as u64);
    let trial_bytes = (TRIAL_HEADER as u64 + text_bytes).saturating_add(sample_bytes);

    if trial_bytes > self.len.saturating_sub(self.consumed) {
      return Err(malformed("a trial runs past the end of its file"));
    }

    text.clear();

    if (&mut self.source).take(text_bytes).read_to_string(text)? as u64 != text_bytes {
      return Err(io::ErrorKind::UnexpectedEof.into());
    }

    // No larger than the file, which the check above has made sure of.
    samples.resize(usize::try_from(sample_bytes).unwrap_or(usize::MAX), 0);
    self.source.read_exact(samples)?;

    self.left -= 1;
    self.consumed += trial_bytes;

    Ok(Some(rows))
  }
}

#[cfg(test)]
mod tests {
  use std::io::Cursor;

  use super::*;
  use crate::testing::TestResult;

  /// A file of two channels and two trials, the second without samples.
  fn file() -> io::Result<Vec<u8>> {
    let trials = [
      Trial {
        text: "A caf\u{e9} opens.",
        samples: &[1.0, -2.0, 3.5, 4.0],
      },
      Trial { text: "", samples: &[] },
    ];

    encode(2, &trials)
  }

  /// A reader over `bytes`, told their true length.
  fn reader(bytes: &[u8]) -> io::Result<Reader<Cursor<&[u8]>>> {
    Reader::open(Cursor::new(bytes), bytes.len() as u64)
  }

  #[test]
  fn a_file_reads_back_the_trials_it_was_made_from() -> TestResult {
    let bytes = file()?;
    let mut reader = reader(&bytes)?;
    let (mut text, mut samples) = (String::from("stale"), vec![9_u8; 3]);

    assert_eq!((reader.channels(), reader.left()), (2, 2));

    assert_eq!(reader.next_trial(&mut text, &mut samples)?, Some(2));
    assert_eq!(text, "A caf\u{e9} opens.");

    let values: Vec<f32> = samples
      .as_chunks::<4>()
      .0
      .iter()
      .map(|&bytes| f32::from_le_bytes(bytes))
      .collect();

    assert_eq!(values, [1.0, -2.0, 3.5, 4.0]);

    assert_eq!(reader.next_trial(&mut text, &mut samples)?, Some(0));
    assert!(text.is_empty() && samples.is_empty(), "both buffers are replaced");

    assert_eq!(reader.next_trial(&mut text, &mut samples)?, None);
    assert_eq!((reader.left(), reader.consumed()), (0, bytes.len() as u64));

    Ok(())
  }

  #[test]
  fn a_file_that_is_not_one_of_trials_is_refused() -> TestResult {
    let mut bytes = file()?;
    bytes[0] ^= 1;

    let error = reader(&bytes).map(drop).err().ok_or("another magic was read")?;

    assert_eq!(error.kind(), io::ErrorKind::InvalidData);

    Ok(())
  }

  #[test]
  fn a_trial_that_runs_past_the_end_of_its_file_is_refused_before_anything_is_allocated() -> TestResult {
    let bytes = file()?;
    let cut = &bytes[..bytes.len() - 12];
    let (mut text, mut samples) = (String::new(), Vec::new());

    let error = reader(cut)?
      .next_trial(&mut text, &mut samples)
      .err()
      .ok_or("a trial longer than its file was read")?;

    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert_eq!(samples.capacity(), 0);

    Ok(())
  }

  #[test]
  fn samples_that_do_not_make_whole_rows_are_not_encoded() {
    let ragged = [Trial {
      text: "x",
      samples: &[1.0, 2.0, 3.0],
    }];

    assert!(encode(2, &ragged).is_err());
    assert!(encode(0, &[]).is_err(), "no channels");
    assert!(encode(3, &ragged).is_ok());
  }
}
