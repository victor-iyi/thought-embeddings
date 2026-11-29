//! One claim file: creating it exclusively, reading it (also while its creator has not written it yet), putting one
//! back that was moved by mistake, and the test of exclusive create a tier runs when it is opened.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, UNIX_EPOCH};

use crate::error::StoreError;
use crate::store::unique_suffix;
use crate::tier::Claim;

/// How often, and how long apart, a claim file that does not parse is read again: it may be one another claimer has
/// created and not yet written, and a moment later the answer can name its owner.
const UNWRITTEN_READS: (usize, Duration) = (50, Duration::from_millis(2));

// A mounted folder can show a new file's name before its content, so a file that does not parse is first of all a
// claim being made. Only one that stays that way is what a claimer that died between creating and writing left.
/// How long after it was last written a claim file that does not parse still counts as a live claim: long against
/// the delay with which a mount shows the content of a file whose name it already shows, and of the order of the
/// lifetime a claimer asks for.
const UNWRITTEN_LIFETIME: Duration = Duration::from_mins(2);

/// How often, and how long apart, a claimer that found a name empty mid-claim (a takeover's rename lost, or a file
/// gone between two looks) looks for another claimer's claim to appear before it takes the name as released.
const TAKEOVER_READS: (usize, Duration) = (100, Duration::from_millis(2));

// The probe is an empty file that is never written or flushed: the question is what a second create answers, and
// every tier is opened by every command that names one. Only `dir` itself is made, never its parents: a tier whose
// root has gone (a folder removed under a live handle) keeps no claims rather than coming back as a bare folder.
/// Whether exclusive create works in `dir` (created if missing, inside a root that exists): a first create of a new
/// name, `.probe-<suffix>`, succeeds and a second fails because the file exists. Any other answer, or a folder that
/// cannot be made, means it does not. The probe is removed again.
///
/// # Examples
///
/// Shown in use by the test `a_tier_whose_root_was_removed_keeps_no_claims_and_makes_no_folder`, through
/// [`Tier::claim`](crate::tier::Tier::claim) on a [`DirTier`](crate::tier::DirTier).
pub(in crate::tier) fn exclusive_create_works(dir: &Path) -> bool {
  let probe = dir.join(format!(".probe-{}", unique_suffix()));
  let create = || fs::OpenOptions::new().write(true).create_new(true).open(&probe);
  let made = match fs::create_dir(dir) {
    Ok(()) => true,
    Err(error) => error.kind() == std::io::ErrorKind::AlreadyExists,
  };

  let works =
    made && create().is_ok() && create().is_err_and(|error| error.kind() == std::io::ErrorKind::AlreadyExists);

  let _ = fs::remove_file(&probe);

  works
}

/// Puts a claim moved aside by mistake back at `path`, unless a claim was made there since, and removes `aside`.
///
/// # Errors
///
/// [`StoreError::Io`] if the claim cannot be written back.
pub(super) fn put_back(path: &Path, aside: &Path, moved: &[u8]) -> Result<(), StoreError> {
  let restored = create_new(path, moved);
  let _ = fs::remove_file(aside);

  match restored {
    Ok(()) => Ok(()),
    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
    Err(source) => Err(StoreError::Io {
      path: path.to_owned(),
      source,
    }),
  }
}

/// Where a request for the holder of the claim at `claim` is left: `claims/<name>.request`.
pub(super) fn request_path(claim: &Path) -> PathBuf {
  claim.with_extension("request")
}

/// Creates `path` only if it does not exist, writes `bytes` and syncs it.
///
/// # Errors
///
/// The operating system's: [`std::io::ErrorKind::AlreadyExists`] when the file is there.
pub(super) fn create_new(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
  let mut file = fs::OpenOptions::new().write(true).create_new(true).open(path)?;
  file.write_all(bytes)?;

  file.sync_all()
}

/// The claim at `path` once one appears there, looked for a moment; `None` if none does.
///
/// # Errors
///
/// As [`read_claim`].
pub(super) fn wait_for_claim(path: &Path) -> Result<Option<Claim>, StoreError> {
  let (reads, pause) = TAKEOVER_READS;

  for _ in 0..reads {
    std::thread::sleep(pause);

    if let Some(held) = read_claim(path)? {
      return Ok(Some(held));
    }
  }

  Ok(None)
}

// A claim moved aside while its creator is still writing it holds a part of its bytes, and the creator goes on writing
// into the file it moved. Copying that part back would leave a claim that never parses.
/// The bytes of the claim file at `path`, read again for a moment while they do not parse; the last read when none
/// does.
///
/// # Errors
///
/// [`StoreError::Io`] if the file cannot be read.
pub(super) fn read_settled(path: &Path) -> Result<Vec<u8>, StoreError> {
  let (reads, pause) = UNWRITTEN_READS;
  let mut bytes = Vec::new();

  for read in 0..reads {
    bytes = fs::read(path).map_err(|source| StoreError::Io {
      path: path.to_owned(),
      source,
    })?;

    if parse_claim(&bytes).is_some() {
      break;
    }

    if read + 1 < reads {
      std::thread::sleep(pause);
    }
  }

  Ok(bytes)
}

/// The claim `bytes` hold, if they parse as one.
pub(super) fn parse_claim(bytes: &[u8]) -> Option<Claim> {
  serde_json::from_slice(bytes).ok()
}

/// What `bytes`, read from the claim file at `path`, stand for: the claim they hold, or [`unwritten`] of that file.
pub(super) fn claim_in(path: &Path, bytes: &[u8]) -> Claim {
  parse_claim(bytes).unwrap_or_else(|| unwritten(path))
}

// A claim is created empty and then written, so a reader can meet it in between; it is read again for a moment, and
// then judged by its age ([`unwritten`]), never taken for free at once.
/// The claim at `path`; `None` when there is none.
///
/// # Errors
///
/// [`StoreError::Io`] if the file cannot be read for a reason other than being gone.
pub(super) fn read_claim(path: &Path) -> Result<Option<Claim>, StoreError> {
  let (reads, pause) = UNWRITTEN_READS;

  for read in 0..reads {
    let bytes = match fs::read(path) {
      Ok(bytes) => bytes,
      Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
      Err(source) => {
        return Err(StoreError::Io {
          path: path.to_owned(),
          source,
        });
      }
    };

    if let Some(claim) = parse_claim(&bytes) {
      return Ok(Some(claim));
    }

    if read + 1 < reads {
      std::thread::sleep(pause);
    }
  }

  tracing::debug!(path = %path.display(), "a claim file that does not parse; it is judged by its age");

  Ok(Some(unwritten(path)))
}

// The owner is empty because no one can say whose it is, and no claimer may call itself that, so it is never taken
// for a claimer's own. While the file is young the claim is live, so a claimer answers `Theirs` and leaves it; once
// it is old it has lapsed like any other and the next claimer takes it over, so a name is never blocked for good. A
// file whose age cannot be read (gone since, say) counts as lapsed.
/// What a claim file at `path` that does not parse stands for: a claim of an owner not yet known, which lapses
/// [`UNWRITTEN_LIFETIME`] after the file was last written.
fn unwritten(path: &Path) -> Claim {
  let written = fs::metadata(path).and_then(|meta| meta.modified()).ok();
  let lapses = written.and_then(|at| at.checked_add(UNWRITTEN_LIFETIME)?.duration_since(UNIX_EPOCH).ok());

  Claim {
    owner: String::new(),
    host: String::new(),
    pid: 0,
    expires_unix_ms: lapses.map_or(0, |since| u64::try_from(since.as_millis()).unwrap_or(u64::MAX)),
    note: Vec::new(),
  }
}
