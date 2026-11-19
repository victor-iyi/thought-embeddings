//! Reading a safetensors header from the start of a download that is stopped as soon as the header is in.

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use the_formats::safetensors::{self, Header, MAX_HEADER_BYTES};
use the_ingest::fetch::PARTIAL;
use the_ingest::{FetchOptions, IngestError, RemoteFile, fetch_files};
use the_store::Cancel;

use crate::HubError;

/// How often the download's size is looked at.
const POLL: Duration = Duration::from_millis(2);

/// The header of the safetensors file at `url`, saved as `dir/path` while it is read.
///
/// The download stops once the header's bytes are on disk, so a large file is not fetched whole: the engine has no
/// range request of its own, and a stopped download keeps what it had in `<path>.part`. A file small enough to
/// arrive before the stop is read in place.
pub(super) fn read_header(
  url: &str,
  path: &str,
  dir: &Path,
  options: &FetchOptions,
  cancel: &Cancel,
) -> Result<Header, HubError> {
  let file = RemoteFile {
    path: path.to_owned(),
    url: url.to_owned(),
    bytes: None,
    sha256: None,
  };

  let whole = dir.join(path);
  let partial = {
    let mut name = whole.clone().into_os_string();
    name.push(PARTIAL);

    std::path::PathBuf::from(name)
  };

  let enough = Cancel::new();
  let finished = AtomicBool::new(false);

  let outcome = std::thread::scope(|scope| {
    scope.spawn(|| {
      while !finished.load(Ordering::Acquire) {
        if cancel.is_cancelled() || has_header(&partial) {
          enough.cancel();

          return;
        }

        std::thread::sleep(POLL);
      }
    });

    let outcome = fetch_files(&[file], dir, options, &enough);
    finished.store(true, Ordering::Release);

    outcome
  });

  match outcome {
    Ok(_) => {}
    Err(IngestError::Cancelled) if !cancel.is_cancelled() => {}
    Err(error) => return Err(error.into()),
  }

  cancel.check()?;

  let source = if whole.exists() { &whole } else { &partial };

  parse(source, path)
}

/// Whether the partial file already holds the whole header it announces.
fn has_header(partial: &Path) -> bool {
  let Ok(mut file) = File::open(partial) else {
    return false;
  };

  let mut prefix = [0_u8; 8];

  if file.read_exact(&mut prefix).is_err() {
    return false;
  }

  let needed = u64::from_le_bytes(prefix).saturating_add(8);

  // A header above the limit is reported by the parser; stop early so it can say so.
  file
    .metadata()
    .is_ok_and(|meta| meta.len() >= needed || needed > MAX_HEADER_BYTES + 8)
}

/// Parses the header at the start of `source`, reading only as far as it announces.
fn parse(source: &Path, path: &str) -> Result<Header, HubError> {
  let io = |error| HubError::io(source, error);

  let mut file = File::open(source).map_err(io)?;
  let mut prefix = [0_u8; 8];

  file.read_exact(&mut prefix).map_err(|_| HubError::Answer {
    what: path.to_owned(),
    reason: "the file ends before its 8-byte header length".to_owned(),
  })?;

  let announced = u64::from_le_bytes(prefix);
  let wanted = announced.saturating_add(8).min(MAX_HEADER_BYTES + 8);

  let mut bytes = prefix.to_vec();
  file.take(wanted - 8).read_to_end(&mut bytes).map_err(io)?;

  Ok(safetensors::header(&bytes)?)
}
