//! `pin`: resolve a revision to a commit and write down each file's size and checksum.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::de::DeserializeOwned;
use the_formats::safetensors::Header;
use the_ingest::{FetchOptions, RemoteFile, fetch_files};
use the_store::{Cancel, Store};
use tracing::{info, warn};

use super::answers::{Revision, TreeEntry};
use super::header::read_header;
use super::{resolve_url, revision_url, tree_url};
use crate::HubError;
use crate::fetch::HubOptions;
use crate::licence::classify;
use crate::registry::{is_commit, render};
use crate::scratch::Scratch;
use crate::source::{ModelEntry, SourceFile};

/// The tensors a model's weights must hold, checked on the header alone before any weights are downloaded.
pub trait ShapeCheck {
  /// Checks the header of `path` (a `.safetensors` file of `entry`).
  ///
  /// # Errors
  ///
  /// A sentence that says which tensor is missing or has the wrong shape.
  fn check(&self, entry: &ModelEntry, path: &str, header: &Header) -> Result<(), String>;
}

/// Asks the Hub for `url` and reads the JSON it answers.
fn get_json<T: DeserializeOwned>(
  url: &str,
  what: &str,
  dir: &Path,
  options: &FetchOptions,
  cancel: &Cancel,
) -> Result<T, HubError> {
  let file = RemoteFile {
    path: format!("{what}.json"),
    url: url.to_owned(),
    bytes: None,
    sha256: None,
  };

  let got = fetch_files(&[file], dir, options, cancel)?;
  let path = &got[0].path;

  let bytes = fs::read(path).map_err(|source| HubError::io(path, source))?;

  serde_json::from_slice(&bytes).map_err(|error| HubError::Answer {
    what: what.to_owned(),
    reason: error.to_string(),
  })
}

/// Resolves `revision` of `entry` to a commit and returns the entry as TOML with sizes and hashes filled in.
///
/// Four things are asked: the revision (the commit, the licence, whether the repository is gated), the tree at that
/// commit (each file's size and, for a file the Hub keeps outside git, its SHA-256), the bytes of each small file
/// that has no recorded SHA-256 (hashed here, and marked `pinned_by = "first-use"`), and, if `shapes` is given, the
/// header of each `.safetensors` file. Without `shapes` the header check is skipped and the output says so.
///
/// Nothing is written to the registry or the store: what is downloaded to be read waits in a scratch folder of
/// `store`'s downloads area, removed before this returns.
///
/// # Errors
///
/// [`HubError::Answer`] if the Hub's answer lacks what is needed (no such file at the commit, a size that differs
/// from the tree's), [`HubError::Shapes`] if `shapes` refuses a header, [`HubError::Ingest`] if a request fails, and
/// [`HubError::Cancelled`] if `cancel` fires.
///
/// # Examples
///
/// ```
/// use the_store::{Cancel, Store};
///
/// let registry = the_hub::testing::registry();
/// let entry = registry.get("tiny-encoder")?;
///
/// let server = the_hub::testing::hub(the_hub::testing::files());
/// let options = the_hub::testing::options(&server);
///
/// let root = tempfile::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
/// let block = the_hub::api::pin(&store, entry, "main", &options, None, &Cancel::new())?;
///
/// assert!(block.contains(the_hub::testing::COMMIT));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn pin(
  store: &Store,
  entry: &ModelEntry,
  revision: &str,
  options: &HubOptions,
  shapes: Option<&dyn ShapeCheck>,
  cancel: &Cancel,
) -> Result<String, HubError> {
  cancel.check()?;

  let source = &entry.source;
  let base = options.base(&source.endpoint);
  let transport = options.transport();
  let scratch = Scratch::new(store)?;
  let dir = scratch.path();

  let answer: Revision = get_json(
    &revision_url(base, &source.repo, revision),
    "revision",
    dir,
    &transport,
    cancel,
  )?;

  if !is_commit(&answer.sha) {
    return Err(HubError::Answer {
      what: "revision".to_owned(),
      reason: format!("the sha {:?} is not a 40-digit commit", answer.sha),
    });
  }

  let commit = answer.sha.clone();
  info!(model = %entry.name, %commit, "resolved the revision");

  let tree: Vec<TreeEntry> = get_json(&tree_url(base, &source.repo, &commit), "tree", dir, &transport, cancel)?;

  let (mut files, downloads) = listed(entry, &tree, &commit, base)?;

  // A file the Hub records no checksum for is small by construction; its hash is of the bytes read now.
  let first_use: BTreeSet<String> = downloads.iter().map(|remote| remote.path.clone()).collect();

  if !downloads.is_empty() {
    let got = fetch_files(&downloads, &dir.join("files"), &transport, cancel)?;

    for (remote, obtained) in downloads.iter().zip(got) {
      if let Some(file) = files.iter_mut().find(|file| file.path == remote.path) {
        file.sha256 = obtained.sha256;
      }
    }
  }

  let mut notes = Vec::new();

  if let Some(check) = shapes {
    check_headers(entry, &files, &commit, base, check, dir, &transport, cancel)?;
  } else {
    warn!(model = %entry.name, "no shape check was given: the safetensors headers were not read");
    notes.push("# The safetensors headers were not checked: no shape check was given.".to_owned());
  }

  let mut pinned = entry.clone();
  pinned.source.revision = commit;
  pinned.source.files = files;
  apply_card(&mut pinned, &answer, &mut notes);

  let block = render(&pinned, &first_use)?;

  Ok(
    notes
      .into_iter()
      .map(|note| note + "\n")
      .chain(std::iter::once(block))
      .collect(),
  )
}

/// The registry's files with the size and checksum the tree records, and the downloads of those it records none for.
fn listed(
  entry: &ModelEntry,
  tree: &[TreeEntry],
  commit: &str,
  base: &str,
) -> Result<(Vec<SourceFile>, Vec<RemoteFile>), HubError> {
  let source = &entry.source;

  let held: BTreeMap<&str, &TreeEntry> = tree
    .iter()
    .filter(|item| item.kind == "file")
    .map(|item| (item.path.as_str(), item))
    .collect();

  let mut files = Vec::with_capacity(source.files.len());
  let mut downloads = Vec::new();

  for file in &source.files {
    let Some(item) = held.get(file.path.as_str()) else {
      return Err(HubError::Answer {
        what: "tree".to_owned(),
        reason: format!("{} has no file {:?} at commit {commit}", source.repo, file.path),
      });
    };

    let bytes = item
      .lfs
      .as_ref()
      .and_then(|lfs| lfs.size)
      .or(item.size)
      .ok_or_else(|| HubError::Answer {
        what: "tree".to_owned(),
        reason: format!("{:?} has no size", file.path),
      })?;

    let sha256 = item.lfs.as_ref().map(|lfs| lfs.oid.to_ascii_lowercase());

    if sha256.is_none() {
      downloads.push(RemoteFile {
        path: file.path.clone(),
        url: resolve_url(base, &source.repo, commit, &file.path),
        bytes: Some(bytes),
        sha256: None,
      });
    }

    files.push(SourceFile {
      path: file.path.clone(),
      bytes,
      sha256: sha256.unwrap_or_default(),
    });
  }

  Ok((files, downloads))
}

/// Reads the header of each `.safetensors` file and hands it to `check`.
#[expect(
  clippy::too_many_arguments,
  reason = "each argument is a distinct part of one pin's context"
)]
fn check_headers(
  entry: &ModelEntry,
  files: &[SourceFile],
  commit: &str,
  base: &str,
  check: &dyn ShapeCheck,
  dir: &Path,
  transport: &FetchOptions,
  cancel: &Cancel,
) -> Result<(), HubError> {
  for file in files.iter().filter(|file| file.path.ends_with(".safetensors")) {
    let url = resolve_url(base, &entry.source.repo, commit, &file.path);
    let header = read_header(&url, &file.path, &dir.join("headers"), transport, cancel)?;

    check
      .check(entry, &file.path, &header)
      .map_err(|reason| HubError::Shapes {
        path: file.path.clone(),
        reason,
      })?;
  }

  Ok(())
}

/// Takes the gate, the languages and the licence the Hub states, and says so when the licence changed.
fn apply_card(pinned: &mut ModelEntry, answer: &Revision, notes: &mut Vec<String>) {
  pinned.card.gated = answer.is_gated();

  let languages = answer.languages();

  if !languages.is_empty() {
    pinned.card.languages = languages;
  }

  if let Some(license) = answer.license()
    && license != pinned.card.license.to_ascii_lowercase()
  {
    notes.push(format!(
      "# The Hub states licence {license:?}; the registry said {:?}. The licence class was worked out again.",
      pinned.card.license
    ));

    pinned.card.license_class = classify(&license);
    pinned.card.license = license;
  }
}
