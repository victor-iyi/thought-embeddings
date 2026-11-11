//! Runs the `the` binary as a user would, isolated from the developer's environment.

// Each test binary compiles this module on its own and uses only some of it.
#![allow(dead_code, reason = "each test binary uses a subset of these helpers")]

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use the::dotenv::NO_DOTENV_ENV;
use the::store::WORKSPACE_MARKER;

/// Every environment variable `the` reads a default from; removed so a developer's shell cannot change a test.
const ISOLATED_ENV: [&str; 6] = [
  "THE_STORE",
  "THE_STORE_REMOTE",
  "THE_DATA",
  "THE_PARITY",
  "THE_LOG",
  "NO_COLOR",
];

/// Runs `the --store <store> --color never -q <args>` with `env` set on top of a cleaned environment.
///
/// # Errors
///
/// An I/O error if the binary cannot be started.
pub fn the_with(store: &Path, args: &[&str], env: &[(&str, &OsStr)]) -> std::io::Result<Output> {
  let mut command = binary();

  command
    .arg("--store")
    .arg(store)
    .args(["--color", "never", "-q"])
    .args(args);

  for var in ISOLATED_ENV {
    command.env_remove(var);
  }

  for (var, value) in env {
    command.env(var, value);
  }

  command.output()
}

/// Runs `the --store <store> --color never -q <args>` in a cleaned environment.
///
/// # Errors
///
/// An I/O error if the binary cannot be started.
pub fn the(store: &Path, args: &[&str]) -> std::io::Result<Output> {
  the_with(store, args, &[])
}

/// The `the` binary, with the workspace's `.env` turned off.
///
/// The binary is built inside this workspace, so without the switch it would read the developer's `.env`.
pub fn binary() -> Command {
  let mut command = Command::new(env!("CARGO_BIN_EXE_the"));
  command.env(NO_DOTENV_ENV, "1");

  command
}

// Assumes the system temporary directory is not inside a thought-embeddings workspace.
/// A scratch thought-embeddings workspace (just its marker file), and its canonical root.
///
/// # Errors
///
/// An I/O error if the folder or the marker cannot be written.
pub fn scratch_workspace() -> std::io::Result<(tempfile::TempDir, PathBuf)> {
  let dir = tempfile::tempdir()?;
  let root = dir.path().canonicalize()?;
  let marker = root.join(WORKSPACE_MARKER);
  std::fs::create_dir_all(marker.parent().unwrap_or(&root))?;
  std::fs::write(&marker, "")?;

  Ok((dir, root))
}

/// A stream's bytes as text, invalid UTF-8 replaced.
pub fn text(bytes: &[u8]) -> String {
  String::from_utf8_lossy(bytes).into_owned()
}

/// One MAT data element: its tag, then the payload padded to 8 bytes.
fn element(dtype: u32, payload: &[u8]) -> Vec<u8> {
  let len = u32::try_from(payload.len()).unwrap_or(u32::MAX);
  let mut out = [dtype.to_le_bytes(), len.to_le_bytes()].concat();
  out.extend_from_slice(payload);
  out.resize(out.len().next_multiple_of(8), 0);

  out
}

/// A small MAT data element (a payload of at most 4 bytes packed into the tag), as MATLAB writes them.
fn small(dtype: u32, payload: &[u8]) -> Vec<u8> {
  let len = u32::try_from(payload.len()).unwrap_or(4);
  let mut out = ((len << 16) | dtype).to_le_bytes().to_vec();
  out.extend_from_slice(payload);
  out.resize(8, 0);

  out
}

/// A MAT v5 file holding `sentenceData`, a `1 x 1` struct whose one field `content` is the char `text` (ASCII).
pub fn results_file(text: &str) -> Vec<u8> {
  const MI_INT8: u32 = 1;
  const MI_INT32: u32 = 5;
  const MI_UINT32: u32 = 6;
  const MI_MATRIX: u32 = 14;
  const MI_UTF8: u32 = 16;

  let flags = |class: u8| element(MI_UINT32, &[class, 0, 0, 0, 0, 0, 0, 0]);
  let n = u8::try_from(text.len()).unwrap_or(0);

  let content = [
    flags(4),
    element(MI_INT32, &[1, 0, 0, 0, n, 0, 0, 0]),
    element(MI_INT8, b""),
    element(MI_UTF8, text.as_bytes()),
  ]
  .concat();

  let sentence = [
    flags(2),
    element(MI_INT32, &[1, 0, 0, 0, 1, 0, 0, 0]),
    element(MI_INT8, b"sentenceData"),
    small(MI_INT32, &8_u32.to_le_bytes()),
    element(MI_INT8, b"content\0"),
    element(MI_MATRIX, &content),
  ]
  .concat();

  let mut file = format!(
    "{:<116}",
    "MATLAB 5.0 MAT-file, written by the thought-embeddings CLI tests"
  )
  .into_bytes();

  file.extend_from_slice(&[0; 8]);
  file.extend_from_slice(&0x0100_u16.to_le_bytes());
  file.extend_from_slice(b"IM");
  file.extend(element(MI_MATRIX, &sentence));

  file
}
