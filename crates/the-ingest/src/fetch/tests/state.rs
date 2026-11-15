//! The hashes saved beside a partial download: found again by the next fetch, used only when they fit their file,
//! and removed with it.

use std::fs::{self, File};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, UNIX_EPOCH};

use super::{TestResult, direct, stream};
use crate::fetch::hashes::{BLOCK, Hashes};
use crate::fetch::state::{discard, forget, hash_partial, is_remains, save, state_path};

/// A block of a download, as a length.
const MIB: usize = 1 << 20;

/// A partial file holding `data` in a fresh folder, with the hashes of its first `first` bytes saved beside it for
/// the file as it is.
fn partial(data: &[u8], first: usize) -> Result<(tempfile::TempDir, PathBuf), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let path = dir.path().join("file.bin.part");
  fs::write(&path, data)?;

  let mut hashes = Hashes::new();
  hashes.update(&data[..first]);
  save(&path, &hashes, &fs::metadata(&path)?)?;

  Ok((dir, path))
}

// A clock coarser than two writes in a row could leave a rewritten file with the times it had; a modification time
// set far in the past cannot be the one the state was saved with.
/// Rewrites `path` with `data` and dates it to the first second of the Unix epoch.
fn rewrite(path: &Path, data: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
  fs::write(path, data)?;
  File::options()
    .write(true)
    .open(path)?
    .set_modified(UNIX_EPOCH + Duration::from_secs(1))?;

  Ok(())
}

#[test]
fn nothing_is_saved_before_a_byte_follows_the_first_block() -> TestResult {
  let data = stream(MIB + 1);

  for (hashed, saved) in [(100, false), (MIB, false), (MIB + 1, true)] {
    let (_dir, path) = partial(&data[..hashed], hashed)?;

    assert_eq!(state_path(&path).exists(), saved, "after {hashed} bytes");
  }

  assert_eq!(BLOCK, MIB as u64, "a saved state covers whole mebibytes");

  Ok(())
}

#[test]
fn a_resume_reads_only_the_bytes_that_follow_the_saved_hashes() -> TestResult {
  let data = stream(2 * MIB + MIB / 2);

  // The hashes cover the first two blocks; the half block after them is read.
  let (_dir, path) = partial(&data, data.len())?;

  let resumed = hash_partial(&path, None)?;

  assert_eq!(resumed.bytes, data.len() as u64);
  assert_eq!(resumed.finish(), Some(direct(&data)));
  assert!(
    state_path(&path).exists(),
    "a state that was used stays until the file is added to"
  );

  // A state saved for this very file with the hashes of other bytes: a result that follows the state proves the
  // bytes it covers were not read.
  let other: Vec<u8> = data.iter().map(|byte| byte.wrapping_add(1)).collect();
  let mut claimed = Hashes::new();
  claimed.update(&other);
  save(&path, &claimed, &fs::metadata(&path)?)?;

  let mut expected = other[..2 * MIB].to_vec();
  expected.extend_from_slice(&data[2 * MIB..]);

  assert_eq!(hash_partial(&path, None)?.finish(), Some(direct(&expected)));

  Ok(())
}

#[test]
fn a_partial_file_changed_since_its_hashes_were_saved_is_read_in_full() -> TestResult {
  let data = stream(2 * MIB + MIB / 2);

  // Bytes the state covers, changed on disk between two fetches: the state no longer speaks for them.
  let (_dir, path) = partial(&data, data.len())?;
  let mut changed = data.clone();
  changed[..MIB].fill(0);
  rewrite(&path, &changed)?;

  assert_eq!(hash_partial(&path, None)?.finish(), Some(direct(&changed)));
  assert!(!state_path(&path).exists(), "a state that was not used is removed");

  // A file that grew after the save, as a process killed in the middle of a stream leaves it.
  let (_dir, path) = partial(&data[..2 * MIB + 10], 2 * MIB + 10)?;
  File::options()
    .append(true)
    .open(&path)?
    .write_all(&data[2 * MIB + 10..])?;

  assert_eq!(hash_partial(&path, None)?.finish(), Some(direct(&data)));
  assert!(!state_path(&path).exists());

  // The same bytes in a new file put in its place: its inode and times are not the ones saved.
  let (dir, path) = partial(&data, data.len())?;
  let aside = dir.path().join("aside");
  fs::write(&aside, &changed)?;
  fs::rename(&aside, &path)?;

  assert_eq!(hash_partial(&path, None)?.finish(), Some(direct(&changed)));

  Ok(())
}

#[test]
fn saved_hashes_that_do_not_fit_their_file_cost_a_full_read_never_a_wrong_hash() -> TestResult {
  let data = stream(3 * MIB);
  let other: Vec<u8> = data.iter().map(|byte| byte.wrapping_add(1)).collect();

  // The state covers two blocks of `data`. A file that ends where the state does, or before, was not the one it was
  // saved for (a state is saved once a byte followed it), so the file is read from its first byte.
  for length in [2 * MIB, MIB + 5, 0] {
    let (_dir, path) = partial(&data, 2 * MIB + 1)?;
    fs::write(&path, &other[..length])?;

    let hashes = hash_partial(&path, None)?;

    assert_eq!(hashes.bytes, length as u64);

    assert_eq!(
      hashes.finish(),
      Some(direct(&other[..length])),
      "a file of {length} bytes"
    );

    // The state is gone with that read. Left there, it would be used once the file had grown past it again, although
    // it holds the hashes of other bytes.
    assert!(!state_path(&path).exists(), "a file of {length} bytes");

    let mut grown = other[..length].to_vec();
    grown.extend_from_slice(&data[length..]);
    fs::write(&path, &grown)?;

    assert_eq!(hash_partial(&path, None)?.finish(), Some(direct(&grown)));
  }

  // A state that does not read, or is of another format, is no state.
  let (_dir, path) = partial(&data, 2 * MIB + 1)?;
  let state = state_path(&path);
  let good = fs::read(&state)?;
  fs::write(&path, &other)?;

  let mut newer: serde_json::Value = serde_json::from_slice(&good)?;
  newer["version"] = serde_json::json!(99);

  for torn in [&good[..good.len() / 2], b"", &serde_json::to_vec(&newer)?] {
    fs::write(&state, torn)?;

    assert_eq!(hash_partial(&path, None)?.finish(), Some(direct(&other)));
    assert!(!state.exists(), "a state that was not used is removed");
  }

  Ok(())
}

#[test]
fn the_remains_of_a_download_are_known_by_their_names() {
  for name in [
    "S1.mat.part",
    "S1.mat.part.state",
    "S1.mat.part.state.tmp",
    "sub/x.part",
  ] {
    assert!(is_remains(name), "{name}");
  }

  for name in [
    "S1.mat",
    "notes.partial",
    "S1.mat.state",
    "S1.mat.part.tmp",
    "S1.mat.part.state.old",
    "part",
  ] {
    assert!(!is_remains(name), "{name}");
  }
}

#[test]
fn a_partial_longer_than_the_published_file_is_removed_with_its_saved_hashes() -> TestResult {
  let data = stream(MIB + 10);
  let (_dir, path) = partial(&data, data.len())?;
  let state = state_path(&path);

  assert!(path.exists() && state.exists());

  let hashes = hash_partial(&path, Some(MIB as u64))?;

  assert_eq!(hashes.bytes, 0);
  assert!(!path.exists() && !state.exists());

  // No partial file: nothing was downloaded yet.
  assert_eq!(hash_partial(&path, Some(MIB as u64))?.bytes, 0);

  Ok(())
}

#[test]
fn discarding_removes_the_partial_and_its_saved_hashes_and_forgives_their_absence() -> TestResult {
  let data = stream(MIB + 10);
  let (_dir, path) = partial(&data, data.len())?;
  let state = state_path(&path);

  assert_eq!(
    state.file_name().and_then(|name| name.to_str()),
    Some("file.bin.part.state")
  );

  forget(&path)?;
  assert!(path.exists() && !state.exists());

  forget(&path)?;
  discard(&path)?;

  assert!(!path.exists());

  discard(&path)?;

  Ok(())
}
