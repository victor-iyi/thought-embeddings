//! Inflating deflated chunks straight into their rows of the dataset.
//!
//! A large batch is inflated on the current rayon pool (or, when that pool has one thread, on the one pool the
//! process keeps for it); a small one on the calling thread.

use std::cell::RefCell;
use std::sync::OnceLock;

use flate2::{Decompress, FlushDecompress, Status};
use rayon::ThreadPool;

use crate::hdf5::error::{Hdf5Error, Result};
use crate::hdf5::io::to_usize;
use crate::hdf5::scratch::{Chunks, Pending};

// Handing a chunk to another thread of the pool costs little, but a thread that has gone to sleep between two
// batches takes a while to wake: a batch is shared from the size at which that wait is short beside the inflating.
/// The fewest inflated bytes a batch of chunks needs before it is shared with the other threads of the pool.
const PARALLEL_FROM: usize = 1 << 18;

// A chunk of tens of kilobytes is a task of its own, so a batch spreads over as many threads as it has chunks;
// smaller chunks are grouped, so a task still outlasts its hand-over.
/// The fewest inflated bytes one task of a shared batch inflates.
const TASK_BYTES: usize = 1 << 15;

/// The room the dropped end of a chunk is inflated into, piece by piece.
const WASTE: usize = 8 << 10;

// A file read on a pool of one thread (most units of a many-unit build get one) would inflate every batch alone, and
// the last units of a build would leave cores idle beside them. Such a file inflates its large batches on a second
// pool instead. That pool is one for the whole process, not one per file: a build that reads many files at once,
// each on a pool of one thread, then adds this many inflating threads in all, where a pool per file would add this
// many for every open file.
/// The most threads in the pool the process keeps for files that are read on a pool of one thread.
const OWN_THREADS: usize = 8;

/// The pool of [`shared_pool`]: built when a file first needs it, `None` where there is nothing to build.
static SHARED: OnceLock<Option<ThreadPool>> = OnceLock::new();

/// The process's pool for inflating: [`OWN_THREADS`] threads or the cores, whichever is fewer.
///
/// `None` on a machine with one core, or where the system refuses the threads. The answer is then kept too, so a
/// refusal is not asked for again with every batch.
fn shared_pool() -> Option<&'static ThreadPool> {
  SHARED
    .get_or_init(|| {
      let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(OWN_THREADS);

      if threads < 2 {
        return None;
      }

      rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("the-adapter inflate {i}"))
        .build()
        .ok()
    })
    .as_ref()
}

thread_local! {
  // Kept for the thread's life: a pool thread inflates for many batches and many files, and the thread that reads a
  // file inflates every small chunk of it.
  /// This thread's inflater, reset for each chunk.
  static INFLATER: RefCell<Decompress> = RefCell::new(Decompress::new(true));
}

/// Inflates every pending chunk of `chunks` into its rows of `out`, then empties the batch.
///
/// Each chunk inflates to `chunk_bytes` bytes, of which its first [`Pending::rows`] are written. A batch that inflates
/// to at least [`PARALLEL_FROM`] bytes is shared out, as [`on_threads`] says; a smaller one stays on the calling
/// thread. The bytes written are the same either way.
///
/// # Errors
///
/// The error of the failing chunk nearest the dataset's start, as [`inflate`] reports it, whichever thread met it.
pub(super) fn inflate_batch(chunks: &mut Chunks, chunk_bytes: usize, out: &mut [u8]) -> Result<()> {
  let Chunks { raw, pending, .. } = chunks;

  pending.sort_unstable_by_key(|p| p.dst);

  let per_task = per_task(pending.len(), chunk_bytes);
  let mut span = || inflate_span(pending, raw, out, 0, chunk_bytes, per_task, &inflate);

  let failed = if per_task < pending.len() {
    on_threads(span)
  } else {
    span()
  };

  raw.clear();
  pending.clear();

  failed.map_or(Ok(()), Err)
}

/// Runs `work`, which shares itself out with `rayon::join`, where there are threads to share it with.
///
/// That is the current rayon pool, unless it has one thread: then [`shared_pool`], which every such caller in the
/// process shares. Where there is no such pool, `work` runs on the calling thread, with the same result.
pub(super) fn on_threads<T: Send>(work: impl FnOnce() -> T + Send) -> T {
  if rayon::current_num_threads() > 1 {
    return work();
  }

  match shared_pool() {
    Some(pool) => pool.install(work),
    None => work(),
  }
}

/// How many chunks one task inflates, in a batch of `chunks` chunks that each inflate to `chunk_bytes` bytes.
///
/// It is the whole batch when it is too small to share, else as many as inflate to at least [`TASK_BYTES`].
pub(super) fn per_task(chunks: usize, chunk_bytes: usize) -> usize {
  if chunks.saturating_mul(chunk_bytes) < PARALLEL_FROM {
    return chunks;
  }

  TASK_BYTES.div_ceil(chunk_bytes.max(1))
}

/// Inflates `pending`, sorted by destination, into `out`, which starts at byte `base` of the dataset.
///
/// Returns the first failing chunk's error.
///
/// A run of more than `per_task` chunks is halved, and the halves run as two tasks of the current rayon pool: the
/// chunks of a dataset never overlap, so each half owns its own part of `out`.
///
/// `one` inflates one chunk from (stored bytes, destination, bytes to drop after it, file offset): [`inflate`], or
/// in a test a closure that also notes which thread ran it.
fn inflate_span<F>(
  pending: &[Pending],
  raw: &[u8],
  out: &mut [u8],
  base: usize,
  chunk_bytes: usize,
  per_task: usize,
  one: &F,
) -> Option<Hdf5Error>
where
  F: Fn(&[u8], &mut [u8], usize, u64) -> Result<()> + Sync,
{
  if pending.len() <= per_task.max(1) {
    return pending.iter().find_map(|p| {
      let rows = p
        .dst
        .checked_sub(base)
        .and_then(|start| out.get_mut(start..start.checked_add(p.rows)?));

      match rows {
        Some(rows) => one(
          &raw[p.raw..p.raw + p.len],
          rows,
          chunk_bytes.saturating_sub(p.rows),
          p.at,
        )
        .err(),
        None => Some(overlapping(p.at)),
      }
    });
  }

  let mid = pending.len() / 2;

  // Everything before the middle chunk's rows belongs to the chunks before it.
  let Some(cut) = pending[mid].dst.checked_sub(base).filter(|&cut| cut <= out.len()) else {
    return Some(overlapping(pending[mid].at));
  };

  let (head, tail) = out.split_at_mut(cut);

  let (first, second) = rayon::join(
    || inflate_span(&pending[..mid], raw, head, base, chunk_bytes, per_task, one),
    || inflate_span(&pending[mid..], raw, tail, base + cut, chunk_bytes, per_task, one),
  );

  // The first half's error wins, so the error reported never depends on which thread finished first.
  first.or(second)
}

/// The error for a chunk read at `at` whose rows are not where the chunks around it leave room.
fn overlapping(at: u64) -> Hdf5Error {
  Hdf5Error::malformed(at, "overlapping chunks")
}

/// Inflates the zlib stream `stored` (a chunk read at `at`) with this thread's inflater.
///
/// The stream must fill `out` exactly, then hold exactly `spill` bytes more, then end. The `spill` bytes (the rows
/// of a chunk that lie past the dataset's end) are inflated too, so the stream's checksum is still verified, and
/// dropped.
///
/// # Errors
///
/// [`Hdf5Error::Malformed`] if `stored` is not a zlib stream, is cut short, or inflates to more or fewer bytes than
/// `out.len() + spill`.
pub(super) fn inflate(stored: &[u8], out: &mut [u8], spill: usize, at: u64) -> Result<()> {
  INFLATER.with_borrow_mut(|inflater| {
    inflater.reset(true);

    let want = out.len().saturating_add(spill);

    // A stream that ends with `out` is inflated in one step, which spares zlib keeping a window of what it wrote.
    let flush = if spill == 0 {
      FlushDecompress::Finish
    } else {
      FlushDecompress::None
    };

    let mut ended = pour(inflater, stored, out, flush, at)?;

    if !ended && spill > 0 {
      let mut waste = [0_u8; WASTE];

      loop {
        let left = want.saturating_sub(to_usize(inflater.total_out()));

        if left == 0 {
          break;
        }

        let flush = if left <= WASTE {
          FlushDecompress::Finish
        } else {
          FlushDecompress::None
        };

        ended = pour(inflater, stored, &mut waste[..left.min(WASTE)], flush, at)?;

        if ended {
          break;
        }
      }
    }

    let written = to_usize(inflater.total_out());

    if !ended {
      return Err(Hdf5Error::malformed(
        at,
        format!("chunk inflates to more than {want} bytes"),
      ));
    }

    if written != want {
      return Err(Hdf5Error::malformed(
        at,
        format!("chunk holds {written} bytes, expected {want}"),
      ));
    }

    Ok(())
  })
}

/// Inflates more of `stored` into `room` until the stream ends or `room` is full; returns whether the stream ended.
fn pour(inflater: &mut Decompress, stored: &[u8], room: &mut [u8], flush: FlushDecompress, at: u64) -> Result<bool> {
  let before = to_usize(inflater.total_out());

  loop {
    let (read, written) = (to_usize(inflater.total_in()), to_usize(inflater.total_out()));
    let (input, output) = (read.min(stored.len()), (written - before).min(room.len()));

    let status = inflater
      .decompress(&stored[input..], &mut room[output..], flush)
      .map_err(|e| Hdf5Error::malformed(at, format!("chunk does not inflate: {e}")))?;

    let (now_read, now_written) = (to_usize(inflater.total_in()), to_usize(inflater.total_out()));

    match status {
      Status::StreamEnd => return Ok(true),
      // Progress: go on, even with `room` now full, so a stream that ends exactly there gets to end.
      _ if now_read > read || now_written > written => {}
      // Stuck with `room` full: the stream holds more.
      _ if now_written - before >= room.len() => return Ok(false),
      // Stuck with room left: the stream is out of input.
      _ => {
        return Err(Hdf5Error::malformed(
          at,
          "chunk does not inflate: the stream is cut short",
        ));
      }
    }
  }
}

#[cfg(test)]
mod tests;
