//! What a reader has read of a run's live folder: how far into each stretch file, and how many samples each gave, so
//! a refresh reads only the whole lines appended since.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use super::{Pending, Source};
use crate::AttemptId;
use crate::error::{RunsError, io};
use crate::journal::{list, ordinal_of, parse_lines_skipping, whole_lines};
use crate::probe::SystemSample;

/// How far a reader got into one system file.
#[derive(Clone, Copy, Debug, Default)]
struct Samples {
  /// The bytes of whole lines read.
  offset: u64,
  /// The samples they gave.
  count: usize,
}

/// System samples newly read from the live folder, by the ordinal of the stretch file that holds them.
pub(super) type Fresh = Vec<(u64, Vec<SystemSample>)>;

/// What a reader has read of the live folder.
#[derive(Debug)]
pub(super) struct Journal {
  /// The live attempt's number, from `open.json`; 0 when there is none.
  pub(super) current: u32,
  /// The live attempt's id; `None` when the live folder holds no `open`.
  pub(super) id: Option<AttemptId>,
  /// Whether the live attempt lost a race: its stretch then reads lost.
  pub(super) lost: bool,
  /// The ordinal and last `seq` of the newest link the live stretch follows: what is at or below it is sealed.
  pub(super) head: Option<(u64, u64)>,
  /// How many samples, the first ones of the reader's, come from published artifacts.
  sealed: usize,
  /// Whether the system files are read at all.
  samples: bool,
  /// The bytes of whole lines read from each events file, by ordinal.
  events: BTreeMap<u64, u64>,
  /// What was read from each system file, by ordinal.
  system: BTreeMap<u64, Samples>,
}

impl Journal {
  /// Nothing read yet of the live folder of attempt `current` (`id`), whose stretch follows `head`, after `sealed`
  /// samples read from published artifacts; its system files are read only when `samples` holds.
  pub(super) fn new(
    current: u32,
    id: Option<AttemptId>,
    lost: bool,
    head: Option<(u64, u64)>,
    sealed: usize,
    samples: bool,
  ) -> Self {
    Self {
      current,
      id,
      lost,
      head,
      sealed,
      samples,
      events: BTreeMap::new(),
      system: BTreeMap::new(),
    }
  }

  /// How many samples were read from the live folder and are not yet in a published artifact.
  pub(super) fn live_samples(&self) -> usize {
    self.system.values().map(|samples| samples.count).sum()
  }

  /// Reads the whole lines appended to the live folder `dir` since the last read: event lines past the head into
  /// `pending`, and when `opening` the kept tails too, as lost lines. Returns the samples read, by stretch.
  ///
  /// A stretch file at or below the head was sealed already, and was not yet removed: its samples are left out, and
  /// so are its events, by their `seq`. A whole line that is not an event or a sample is skipped, with a warning.
  ///
  /// After the first read, events are read from the stretch after the head on, and only while the stretches follow
  /// one another: a missing one was sealed after the chain was walked, and what follows it waits for the next read,
  /// which finds its segment first. So lines come in `seq` order from one read to the next.
  ///
  /// # Errors
  ///
  /// [`RunsError::Io`] for a file that cannot be read.
  pub(super) fn read(&mut self, dir: &Path, opening: bool, pending: &mut Vec<Pending>) -> Result<Fresh, RunsError> {
    let files = list(dir)?;
    let head_seq = self.head.map(|(_, seq)| seq);
    let head_ordinal = self.head.map(|(ordinal, _)| ordinal);
    let sealed = |ordinal: u64| head_ordinal.is_some_and(|head| ordinal <= head);

    if opening {
      for (number, path) in &files.lost {
        let (bytes, _) = read_past(path, 0)?;

        for line in parse_lines_skipping(&bytes, path) {
          pending.push(Pending {
            line,
            source: Source::Journal,
            attempt: *number,
            lost: true,
          });
        }
      }
    }

    let mut expected = head_ordinal.map_or(0, |head| head + 1);

    for path in &files.events {
      let Some(ordinal) = ordinal_of(path) else { continue };

      if !opening {
        // Read already when it was open; its lines are in its segment now.
        if sealed(ordinal) {
          continue;
        }

        if ordinal != expected {
          break;
        }

        expected += 1;
      }

      let offset = self.events.get(&ordinal).copied().unwrap_or_default();
      let (bytes, end) = read_past(path, offset)?;
      self.events.insert(ordinal, end);

      for line in parse_lines_skipping(&bytes, path) {
        // Sealed already: a stretch whose segment was published and whose file was not yet removed.
        if head_seq.is_some_and(|head| line.seq <= head) {
          continue;
        }

        pending.push(Pending {
          line,
          source: Source::Journal,
          attempt: self.current,
          lost: self.lost,
        });
      }
    }

    let mut fresh = Vec::new();
    let system: &[_] = if self.samples { &files.system } else { &[] };

    for path in system {
      let Some(ordinal) = ordinal_of(path).filter(|ordinal| !sealed(*ordinal)) else {
        continue;
      };

      #[cfg(test)]
      super::tests::opened::system(path);

      let offset = self.system.get(&ordinal).map_or(0, |samples| samples.offset);
      let (bytes, end) = read_past(path, offset)?;
      self.system.entry(ordinal).or_default().offset = end;
      fresh.push((ordinal, samples_skipping(&bytes, path)));
    }

    Ok(fresh)
  }

  /// Puts `fresh` samples into `system` after the samples of their stretch and of every stretch before it.
  pub(super) fn place(&mut self, system: &mut Vec<SystemSample>, fresh: Fresh) {
    for (ordinal, samples) in fresh {
      if samples.is_empty() {
        continue;
      }

      let at = self.sealed + self.system.range(..=ordinal).map(|(_, read)| read.count).sum::<usize>();
      let count = samples.len();

      system.splice(at..at, samples);
      self.system.entry(ordinal).or_default().count += count;
    }
  }

  /// The segment of `ordinal`, whose last line is `seq`, is now read: its `samples` take the place of those read from
  /// the live folder for its stretch and those before it, and those stretch files are no longer followed.
  pub(super) fn sealed(&mut self, ordinal: u64, seq: u64, samples: Vec<SystemSample>, system: &mut Vec<SystemSample>) {
    let gone: usize = self.system.range(..=ordinal).map(|(_, read)| read.count).sum();
    let count = samples.len();

    system.splice(self.sealed..self.sealed + gone, samples);

    self.sealed += count;
    self.head = Some((ordinal, seq));
    self.system.retain(|kept, _| *kept > ordinal);
    self.events.retain(|kept, _| *kept > ordinal);
  }
}

/// The whole lines of `path` past `offset`, and the offset after the last of them; none when it does not exist.
///
/// # Errors
///
/// [`RunsError::Io`] if it exists and cannot be read.
fn read_past(path: &Path, offset: u64) -> Result<(Vec<u8>, u64), RunsError> {
  let mut file = match File::open(path) {
    Ok(file) => file,
    Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok((Vec::new(), offset)),
    Err(source) => {
      return Err(RunsError::Io {
        path: path.to_path_buf(),
        source,
      });
    }
  };

  let mut bytes = Vec::new();
  file.seek(SeekFrom::Start(offset)).map_err(io(path))?;
  file.read_to_end(&mut bytes).map_err(io(path))?;

  // A torn last line stays for the next read, which starts where this one's whole lines end.
  let whole = bytes.iter().rposition(|byte| *byte == b'\n').map_or(0, |last| last + 1);
  bytes.truncate(whole);

  Ok((bytes, offset.saturating_add(u64::try_from(whole).unwrap_or(u64::MAX))))
}

/// The whole lines of a live system file as samples, skipping (with a warning) a line that is not one.
fn samples_skipping(bytes: &[u8], path: &Path) -> Vec<SystemSample> {
  whole_lines(bytes)
    .filter_map(|line| match serde_json::from_slice(line) {
      Ok(sample) => Some(sample),
      Err(error) => {
        tracing::warn!(path = %path.display(), %error, "skipped a system line that is not a sample");

        None
      }
    })
    .collect()
}
