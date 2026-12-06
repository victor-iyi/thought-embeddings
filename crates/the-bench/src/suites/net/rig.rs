//! What the rows of the suite share: a window of a buffer, a count read around a routine, and the files of a host.

use std::cell::Cell;
use std::rc::Rc;

use the::ingest::RemoteFile;
use the::ingest::testing::{Counts, Server};

/// A body of `len` bytes cut from `buffer`: file `index` of `count`, spread evenly so no two files are alike.
pub(super) fn piece(buffer: &[u8], index: usize, count: usize, len: usize) -> Vec<u8> {
  let len = len.min(buffer.len());
  let room = buffer.len() - len;
  let start = (index * (room / count.max(1)) + index * 4099) % (room + 1);

  buffer[start..start + len].to_vec()
}

/// What a server counted during the last counted run of a routine, for the note beside the table.
///
/// The harness's `ops` column holds one count and reads it just before and after each counted run, outside the heap
/// counter. [`Last::reader`] reads the other counts on those same two calls, so they cost the routine nothing.
#[derive(Clone, Debug, Default)]
pub(super) struct Last {
  /// Connections accepted during the last run.
  pub(super) connections: Rc<Cell<u64>>,
  /// Requests answered during the last run.
  pub(super) requests: Rc<Cell<u64>>,
  /// Body bytes sent during the last run.
  pub(super) bytes: Rc<Cell<u64>>,
}

impl Last {
  /// The reader for `Bencher::ops`: it returns `primary` of the server's counts, and keeps every count's growth
  /// between the two reads of a run.
  pub(super) fn reader(&self, server: Server, primary: fn(&Counts) -> u64) -> impl Fn() -> u64 + 'static {
    let last = self.clone();
    let calls = Cell::new(0_usize);
    let before = Cell::new((0_u64, 0_u64, 0_u64));

    move || {
      let counts = server.counts();
      let now = (counts.connections, counts.requests, counts.bytes_sent);

      if calls.get().is_multiple_of(2) {
        before.set(now);
      } else {
        let (connections, requests, bytes) = before.get();

        last.connections.set(now.0.saturating_sub(connections));
        last.requests.set(now.1.saturating_sub(requests));
        last.bytes.set(now.2.saturating_sub(bytes));
      }

      calls.set(calls.get() + 1);

      primary(&counts)
    }
  }

  /// The line for the note: what one run counted.
  pub(super) fn line(&self, row: &str) -> String {
    format!(
      "net: {row} made {} connections and {} requests and sent {} body bytes in one run",
      self.connections.get(),
      self.requests.get(),
      self.bytes.get()
    )
  }
}

/// The published files of `server`: `count` files called `name-<n>.bin` of `bytes` bytes each, with their size.
pub(super) fn remote_files(server: &Server, count: usize, bytes: usize) -> Vec<RemoteFile> {
  (0..count)
    .map(|index| RemoteFile {
      path: format!("file-{index:03}.bin"),
      url: format!("{}/file-{index:03}.bin", server.address()),
      bytes: Some(bytes as u64),
      sha256: None,
    })
    .collect()
}
