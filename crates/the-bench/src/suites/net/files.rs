//! The download rows: many files, one large file, a resumed file, a cancelled fetch and a fetch with nothing to do.

use the::ingest::fetch::MAX_DOWNLOADS;
use the::ingest::testing::{Demo, Reply, Server};
use the::ingest::{FetchOptions, Options, RemoteFile, fetch, fetch_files};
use the::store::Cancel;

use super::rig::{Last, piece, remote_files};
use super::{
  BIG_BYTES, CANCEL_AFTER, FILE_BYTES, FILES, PRESENT_FILES, QUICK_BIG_BYTES, QUICK_FILE_BYTES, QUICK_FILES,
  QUICK_RESUME_BYTES, QUICK_SILENT_HOLD, RESUME_BYTES, SILENT_HOLD,
};
use crate::error::{BenchError, check};
use crate::suite::Suite;

/// The name of the one file of the single-file rows.
const ONE: &str = "one.bin";

/// The size of the block the large file repeats: the host holds this much, not the whole file.
const BLOCK: usize = 1 << 20;

/// Options that download as many files at once as the fetch allows.
fn most_at_once() -> FetchOptions {
  FetchOptions {
    header: None,
    jobs: MAX_DOWNLOADS,
  }
}

/// The download benchmarks.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a download fails or a count is not the one a row must measure.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  many(suite)?;
  large(suite)?;
  resume(suite)?;
  cancel(suite)?;
  nothing(suite)
}

/// `fetch/64x1MiB`: many files, the most downloads at once.
fn many(suite: &mut Suite) -> Result<(), BenchError> {
  let (count, bytes) = suite.sized((FILES, FILE_BYTES), (QUICK_FILES, QUICK_FILE_BYTES));
  let buffer = suite.bytes(count * bytes);
  let mut note = None;

  suite.bench("fetch/64x1MiB", |b| {
    let server =
      Server::files((0..count).map(|index| (format!("file-{index:03}.bin"), piece(&buffer, index, count, bytes))))
        .map_err(BenchError::other)?;
    server.set_log(false);
    let files = remote_files(&server, count, bytes);
    let last = Last::default();
    let scratch = b.scratch();

    b.throughput_bytes((count * bytes) as u64);
    b.ops("connections", last.reader(server.clone(), |counts| counts.connections));

    let measured = b.try_iter_with_setup(
      || scratch.dir(),
      |dest| {
        let got = fetch_files(&files, dest.path(), &most_at_once(), &Cancel::new())?;

        check(got.len() == count, "every file arrives")?;
        check(
          got.iter().all(|file| file.bytes == bytes as u64),
          "each file arrives whole",
        )?;

        Ok(dest)
      },
    );

    note = Some(last.line("fetch/64x1MiB"));

    measured
  })?;

  if let Some(line) = note {
    suite.note(line);
  }

  Ok(())
}

/// `fetch/1x256MiB`: one large file.
fn large(suite: &mut Suite) -> Result<(), BenchError> {
  let bytes = suite.sized(BIG_BYTES, QUICK_BIG_BYTES);
  let mut note = None;

  suite.bench("fetch/1x256MiB", |b| {
    // The host keeps one block and builds the whole body for each request, so the large file is not held for good.
    let block = crate::random_bytes(BLOCK.min(bytes));
    let repeats = bytes.div_ceil(block.len());

    let server = Server::start(move |request, _| Reply::file(&block.repeat(repeats)[..bytes], request.range))
      .map_err(BenchError::other)?;
    server.set_log(false);
    let files = [RemoteFile {
      path: ONE.to_owned(),
      url: format!("{}/{ONE}", server.address()),
      bytes: Some(bytes as u64),
      sha256: None,
    }];

    let last = Last::default();
    let scratch = b.scratch();

    b.throughput_bytes(bytes as u64);
    b.ops("connections", last.reader(server.clone(), |counts| counts.connections));

    let measured = b.try_iter_with_setup(
      || scratch.dir(),
      |dest| {
        let got = fetch_files(&files, dest.path(), &most_at_once(), &Cancel::new())?;

        check(got.len() == 1 && got[0].bytes == bytes as u64, "the file arrives whole")?;

        Ok(dest)
      },
    );

    note = Some(last.line("fetch/1x256MiB"));

    measured
  })?;

  if let Some(line) = note {
    suite.note(line);
  }

  Ok(())
}

/// `fetch/resume/half`: a fetch that completes a file whose first half is on disk.
fn resume(suite: &mut Suite) -> Result<(), BenchError> {
  let bytes = suite.sized(RESUME_BYTES, QUICK_RESUME_BYTES);
  let body = suite.bytes(bytes);
  let bytes = body.len();
  let mut note = None;

  suite.bench("fetch/resume/half", |b| {
    let server = Server::files([(ONE, body.clone())]).map_err(BenchError::other)?;
    server.set_log(false);

    let files = [RemoteFile {
      path: ONE.to_owned(),
      url: format!("{}/{ONE}", server.address()),
      bytes: Some(bytes as u64),
      sha256: None,
    }];

    let last = Last::default();
    let scratch = b.scratch();

    b.throughput_bytes(bytes as u64);
    b.ops("bytes sent", last.reader(server.clone(), |counts| counts.bytes_sent));

    let measured = b.try_iter_with_setup(
      || {
        // What an interrupted download leaves: the first half of the file, under the name of a partial file.
        let dest = scratch.dir()?;
        let partial = dest.path().join(format!("{ONE}{}", the::ingest::fetch::PARTIAL));

        std::fs::write(&partial, &body[..bytes / 2]).map_err(crate::error::io(&partial))?;

        Ok(dest)
      },
      |dest| {
        let got = fetch_files(&files, dest.path(), &most_at_once(), &Cancel::new())?;

        check(
          got.len() == 1 && got[0].resumed,
          "the partial file is completed, not started again",
        )?;
        check(got[0].bytes == bytes as u64, "the file arrives whole")?;

        Ok(dest)
      },
    );

    note = Some(last.line("fetch/resume/half"));

    measured
  })?;

  if let Some(line) = note {
    suite.note(line);
  }

  Ok(())
}

/// `fetch/cancel/silent-host`: a host that holds the connection and says nothing, and a cancel a moment in.
fn cancel(suite: &mut Suite) -> Result<(), BenchError> {
  let hold = suite.sized(SILENT_HOLD, QUICK_SILENT_HOLD);

  suite.bench("fetch/cancel/silent-host", |b| {
    let server = Server::files([(ONE, vec![0_u8; 1024])]).map_err(BenchError::other)?;
    server.set_log(false);

    // Without the hold a silent host keeps the connection until the client leaves, and the fetch waits out its stall
    // timeout before it can see the cancel.
    server.set_silent(true);
    server.set_hold(Some(hold));

    let files = [RemoteFile {
      path: ONE.to_owned(),
      url: format!("{}/{ONE}", server.address()),
      bytes: Some(1024),
      sha256: None,
    }];

    let reader = server.clone();
    let scratch = b.scratch();

    b.samples(5);
    b.ops("requests", move || reader.counts().requests);

    b.try_iter_with_setup(
      || scratch.dir(),
      |dest| {
        let cancel = Cancel::new();
        let trigger = cancel.clone();

        let timer = std::thread::spawn(move || {
          std::thread::sleep(CANCEL_AFTER);
          trigger.cancel();
        });

        let outcome = fetch_files(&files, dest.path(), &most_at_once(), &cancel);

        // Joined before the routine returns, so no thread outlives the row.
        timer
          .join()
          .map_err(|_| BenchError::Check("the timer thread finished".to_owned()))?;

        check(
          matches!(&outcome, Err(error) if error.is_cancelled()),
          "the fetch ends as cancelled",
        )?;

        Ok(dest)
      },
    )
  })
}

/// `fetch/nothing-to-do`: a fetch whose files are all in place; the host is asked nothing.
fn nothing(suite: &mut Suite) -> Result<(), BenchError> {
  suite.bench("fetch/nothing-to-do", |b| {
    let server = Server::files(Vec::<(String, Vec<u8>)>::new()).map_err(BenchError::other)?;
    server.set_log(false);
    let root = b.scratch_dir()?;
    let store = b.scratch_store()?;
    let bytes = 64;

    let files = remote_files(&server, PRESENT_FILES, bytes);

    for file in &files {
      std::fs::write(root.path().join(&file.path), vec![7_u8; bytes]).map_err(crate::error::io(root.path()))?;
    }

    let demo = Demo { remote: Some(files) };

    let (reader, counter) = (server.clone(), server.clone());

    b.throughput_items(PRESENT_FILES as u64);
    b.ops("requests", move || reader.counts().requests);

    b.try_iter(|| {
      let before = counter.counts().requests;
      let options = Options::new(Cancel::new()).with_refresh(false);
      let summary = fetch(&store, &demo, root.path(), &options)?;

      check(summary.files.len() == PRESENT_FILES, "every file is reported")?;
      check(summary.downloaded == 0, "nothing is downloaded")?;
      check(counter.counts().requests == before, "the host is asked nothing")?;

      Ok(summary)
    })
  })
}
