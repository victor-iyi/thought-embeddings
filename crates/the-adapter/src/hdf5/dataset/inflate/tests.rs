//! Tests of inflating.
//!
//! One chunk into a buffer it must fill exactly, a chunk cut at the dataset's end, and a batch of chunks on pools of
//! several sizes.

use std::io::Write as _;

use super::*;
use crate::crew::{Crew, on_pool};

/// `data` deflated.
fn deflated(data: &[u8]) -> Vec<u8> {
  let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
  encoder.write_all(data).unwrap_or_default();

  encoder.finish().unwrap_or_default()
}

/// `len` bytes that barely compress (xorshift), different for each `seed`.
fn noise(len: usize, seed: u64) -> Vec<u8> {
  let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ (seed << 32 | seed);

  (0..len.div_ceil(8))
    .flat_map(|_| {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;

      state.to_le_bytes()
    })
    .take(len)
    .collect()
}

/// Where `a` and `b` first differ, if they do: megabytes are compared without printing them.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
  if a == b {
    return None;
  }

  Some(
    a.iter()
      .zip(b)
      .position(|(x, y)| x != y)
      .unwrap_or(a.len().min(b.len())),
  )
}

/// A batch of `count` chunks of `chunk_bytes` bytes each, back to back in one dataset.
///
/// The last chunk has only `last` bytes inside the dataset. Returns the batch, the dataset's size and the bytes it
/// must inflate to.
///
/// Chunk `i` was read at offset `1000 + i`, and the chunks are queued last first, as no file lists them.
fn batch(count: usize, chunk_bytes: usize, last: usize) -> (Chunks, usize, Vec<u8>) {
  let mut chunks = Chunks::default();
  let mut expected = Vec::new();

  for i in (0..count).rev() {
    let data = noise(chunk_bytes, i as u64);
    let stored = deflated(&data);

    chunks.pending.push(Pending {
      dst: i * chunk_bytes,
      rows: if i + 1 == count { last } else { chunk_bytes },
      raw: chunks.raw.len(),
      len: stored.len(),
      at: 1000 + i as u64,
    });

    chunks.raw.extend_from_slice(&stored);
    expected.push(data);
  }

  expected.reverse();

  let mut expected = expected.concat();
  expected.truncate((count - 1) * chunk_bytes + last);

  (chunks, expected.len(), expected)
}

#[test]
fn inflating_into_a_buffer_takes_a_stream_that_fills_it_exactly_and_ends() {
  let data: Vec<u8> = (0..5000_u32).flat_map(u32::to_le_bytes).collect();
  let packed = deflated(&data);

  let mut out = vec![0; data.len()];
  assert!(inflate(&packed, &mut out, 0, 0).is_ok());
  assert_eq!(out, data);

  // The thread's inflater, reset, serves the next chunk.
  out.fill(0);
  assert!(inflate(&packed, &mut out, 0, 0).is_ok());
  assert_eq!(out, data);

  let mut short = vec![0; data.len() - 1];
  assert!(inflate(&packed, &mut short, 0, 0).is_err(), "inflates to more");

  let mut long = vec![0; data.len() + 1];
  assert!(inflate(&packed, &mut long, 0, 0).is_err(), "inflates to less");

  assert!(
    inflate(&packed[..packed.len() / 2], &mut out, 0, 0).is_err(),
    "cut short"
  );

  assert!(inflate(&data[..64], &mut out, 0, 0).is_err(), "not zlib");
}

#[test]
fn a_chunk_cut_at_the_datasets_end_keeps_its_first_bytes_and_still_checks_the_rest() {
  let data = noise(5 * WASTE + 123, 7);
  let packed = deflated(&data);

  // Kept lengths on both sides of every boundary of the room the dropped bytes are inflated into.
  for keep in [
    1,
    100,
    WASTE - 1,
    WASTE,
    WASTE + 1,
    3 * WASTE,
    data.len() - WASTE,
    data.len() - 1,
  ] {
    let spill = data.len() - keep;
    let mut out = vec![0; keep];

    assert!(inflate(&packed, &mut out, spill, 0).is_ok(), "{keep} kept");
    assert_eq!(out, data[..keep], "{keep} kept");

    // The stream must hold exactly the dropped bytes after the kept ones: no more, no fewer.
    let fewer = inflate(&packed, &mut out, spill - 1, 0);
    let more = inflate(&packed, &mut out, spill + 1, 0);

    assert!(
      matches!(&fewer, Err(Hdf5Error::Malformed { what, .. }) if what.contains("more than")),
      "{keep} kept: {fewer:?}"
    );

    assert!(
      matches!(&more, Err(Hdf5Error::Malformed { what, .. }) if what.contains("expected")),
      "{keep} kept: {more:?}"
    );

    assert!(
      inflate(&packed[..packed.len() - 9], &mut out, spill, 0).is_err(),
      "{keep} kept: cut short inside the dropped bytes"
    );

    // The checksum closes the stream, after the dropped bytes: a chunk whose kept bytes inflate is still refused
    // when it is wrong.
    let mut wrong = packed.clone();
    let end = wrong.len() - 1;
    wrong[end] ^= 0x55;

    assert!(
      inflate(&wrong, &mut out, spill, 0).is_err(),
      "{keep} kept: a wrong checksum"
    );
  }
}

#[test]
fn a_batch_inflates_every_chunk_into_its_rows_on_any_number_of_threads() {
  // 40 chunks of 40,000 bytes: large enough to be shared. The last has 12,345 bytes inside the dataset.
  let (count, chunk_bytes, last) = (40, 40_000, 12_345);

  assert!(count * chunk_bytes >= PARALLEL_FROM);

  for threads in [1, 2, 7] {
    let (mut chunks, len, expected) = batch(count, chunk_bytes, last);
    let mut out = vec![0; len];

    let result = on_pool(threads, || inflate_batch(&mut chunks, chunk_bytes, &mut out));

    assert!(result.is_ok(), "{threads} threads: {result:?}");
    assert_eq!(first_difference(&out, &expected), None, "{threads} threads");
    assert!(
      chunks.pending.is_empty() && chunks.raw.is_empty(),
      "the batch is emptied"
    );
  }

  // A small batch, never shared, gives the same bytes.
  let (mut chunks, len, expected) = batch(3, 5000, 77);
  let mut out = vec![0; len];

  assert!(inflate_batch(&mut chunks, 5000, &mut out).is_ok());
  assert_eq!(first_difference(&out, &expected), None);
}

#[test]
fn a_large_batch_is_inflated_by_the_callers_pool_and_a_small_one_by_its_caller() {
  let (count, chunk_bytes) = (64, 40_000);
  let (mut large, len, expected) = batch(count, chunk_bytes, chunk_bytes);
  let (mut small, small_len, _) = batch(4, 5000, 5000);

  large.pending.sort_unstable_by_key(|p| p.dst);
  small.pending.sort_unstable_by_key(|p| p.dst);

  let (pool, shared, alone, caller, out) = on_pool(4, || {
    let (shared, alone) = (Crew::default(), Crew::default());
    let mut out = vec![0; len];
    let mut small_out = vec![0; small_len];

    let failed = inflate_span(
      &large.pending,
      &large.raw,
      &mut out,
      0,
      chunk_bytes,
      per_task(count, chunk_bytes),
      &|stored: &[u8], rows: &mut [u8], spill, at| {
        shared.meet();

        inflate(stored, rows, spill, at)
      },
    );

    assert!(failed.is_none(), "{failed:?}");

    let failed = inflate_span(
      &small.pending,
      &small.raw,
      &mut small_out,
      0,
      5000,
      per_task(4, 5000),
      &|stored: &[u8], rows: &mut [u8], spill, at| {
        alone.note();

        inflate(stored, rows, spill, at)
      },
    );

    assert!(failed.is_none(), "{failed:?}");

    (
      rayon::broadcast(|_| std::thread::current().id()),
      shared.threads(),
      alone.threads(),
      std::thread::current().id(),
      out,
    )
  });

  assert_eq!(first_difference(&out, &expected), None);
  assert!(shared.len() >= 2, "a large batch stayed on {} thread", shared.len());

  assert!(
    shared.iter().all(|thread| pool.contains(thread)),
    "a chunk was inflated by a thread outside the caller's pool"
  );

  assert_eq!(alone, [caller], "a small batch left its caller");
}

#[test]
fn large_batches_read_on_pools_of_one_thread_share_one_pool_however_many_files_are_read_at_once() {
  let cores = std::thread::available_parallelism().map_or(1, usize::from);
  let (count, chunk_bytes) = (64, 40_000);
  let shared = Crew::default();

  // Four readers at once, each on a pool of one thread, as four units of a build are.
  let callers: Vec<std::thread::ThreadId> = std::thread::scope(|scope| {
    let readers: Vec<_> = (0..4)
      .map(|_| {
        scope.spawn(|| {
          let (mut large, len, expected) = batch(count, chunk_bytes, chunk_bytes);
          large.pending.sort_unstable_by_key(|p| p.dst);

          on_pool(1, || {
            let mut out = vec![0; len];

            let failed = on_threads(|| {
              inflate_span(
                &large.pending,
                &large.raw,
                &mut out,
                0,
                chunk_bytes,
                per_task(count, chunk_bytes),
                &|stored: &[u8], rows: &mut [u8], spill, at| {
                  shared.meet();

                  inflate(stored, rows, spill, at)
                },
              )
            });

            assert!(failed.is_none(), "{failed:?}");
            assert_eq!(first_difference(&out, &expected), None);

            std::thread::current().id()
          })
        })
      })
      .collect();

    readers
      .into_iter()
      .map(|reader| reader.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
      .collect()
  });

  // With one core there is nobody to share with, and no pool is built.
  if cores < 2 {
    assert!(shared_pool().is_none());
    return;
  }

  let threads = shared.threads();

  assert!(
    threads.len() >= 2,
    "the large batches stayed on {} thread",
    threads.len()
  );

  assert!(
    callers.iter().all(|caller| !threads.contains(caller)),
    "a one-thread pool inflated a chunk itself"
  );

  // One pool for the four readers: its threads are all that inflated, where a pool per reader would be four times
  // as many.
  let pool = shared_pool().map(ThreadPool::current_num_threads);

  assert_eq!(pool, Some(cores.min(OWN_THREADS)));
  assert!(
    threads.len() <= cores.min(OWN_THREADS),
    "{} threads inflated",
    threads.len()
  );

  // A pool of two threads or more inflates on its own threads, not on the shared pool.
  let apart = Crew::default();

  on_pool(2, || on_threads(|| rayon::join(|| apart.meet(), || apart.meet())));

  assert!(apart.threads().iter().all(|thread| !threads.contains(thread)));
}

#[test]
fn the_tasks_of_a_batch_are_sized_by_the_bytes_they_inflate() {
  // Below the threshold: one task holds the whole batch.
  assert_eq!(per_task(7, PARALLEL_FROM / 8), 7);
  assert_eq!(per_task(1, PARALLEL_FROM - 1), 1);

  // From the threshold on: tasks of as many chunks as inflate to at least `TASK_BYTES`.
  assert_eq!(per_task(8, PARALLEL_FROM / 8), TASK_BYTES.div_ceil(PARALLEL_FROM / 8));
  assert_eq!(per_task(100, TASK_BYTES), 1);
  assert_eq!(per_task(100, TASK_BYTES + 1), 1);
  assert_eq!(per_task(1000, TASK_BYTES / 4), 4);
  assert_eq!(per_task(1000, TASK_BYTES / 4 - 1), 5);

  // A chunk of no bytes never divides by zero.
  assert_eq!(per_task(usize::MAX, 0), usize::MAX);
}

#[test]
fn the_failing_chunk_nearest_the_datasets_start_is_reported_on_any_number_of_threads() {
  let (count, chunk_bytes) = (48, 40_000);

  for threads in [1, 2, 7] {
    let (mut chunks, len, _) = batch(count, chunk_bytes, chunk_bytes);
    let mut out = vec![0; len];

    // Chunks 9 and 30 are damaged in the middle of their stored bytes.
    for p in &chunks.pending {
      if p.at == 1009 || p.at == 1030 {
        chunks.raw[p.raw + p.len / 2] ^= 0xff;
        chunks.raw[p.raw + p.len / 2 + 1] ^= 0xff;
      }
    }

    let result = on_pool(threads, || inflate_batch(&mut chunks, chunk_bytes, &mut out));

    assert!(
      matches!(result, Err(Hdf5Error::Malformed { offset: 1009, .. })),
      "{threads} threads: {result:?}"
    );

    assert!(
      chunks.pending.is_empty() && chunks.raw.is_empty(),
      "a failed batch is emptied too"
    );
  }
}

#[test]
fn rows_that_do_not_fit_the_dataset_are_an_error_not_a_panic() {
  let (mut chunks, len, _) = batch(40, 40_000, 40_000);
  let mut out = vec![0; len - 1];

  assert!(matches!(
    inflate_batch(&mut chunks, 40_000, &mut out),
    Err(Hdf5Error::Malformed { .. })
  ));

  // Two chunks that claim the same rows, in a batch large enough to be halved between them.
  let (mut chunks, len, _) = batch(40, 40_000, 40_000);
  let mut out = vec![0; len];

  chunks.pending.sort_unstable_by_key(|p| p.dst);
  chunks.pending[19].dst = chunks.pending[20].dst;

  let result = on_pool(2, || inflate_batch(&mut chunks, 40_000, &mut out));

  assert!(
    matches!(&result, Err(Hdf5Error::Malformed { what, .. }) if what.contains("overlapping")),
    "{result:?}"
  );
}
