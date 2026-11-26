//! `pin`: resolve a revision to a commit and write down each file's size and checksum.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;

use serde::de::DeserializeOwned;
use the_ingest::{Client, Obtained, RemoteFile, fetch_files_async};
use the_io::MAX_DOWNLOADS;
use the_store::{Cancel, CommitSha, Sha256, Store};
use tracing::{info, warn};

use super::answers::{EntryKind, Revision, TreeEntry};
use super::header::{parse, read_header};
use super::{ShapeCheck, resolve_url, revision_url, tree_url};
use crate::HubError;
use crate::fetch::HubOptions;
use crate::licence::classify;
use crate::registry::render;
use crate::scratch::Scratch;
use crate::source::{ModelEntry, SourceFile};

// Far above any revision or tree the Hub sends for a model, and still a bound on what a host can make us hold.
/// The most bytes a JSON answer of the Hub may hold.
pub(super) const ANSWER_CAP: u64 = 64 << 20;

/// What a refused `pin` names: it has no async form, since it borrows the caller's shape check.
const PIN_ELSEWHERE: &str = "`the_hub::pin` on a thread of its own";

/// Asks the Hub for `url` and reads the JSON it answers, in memory.
async fn answer<T: DeserializeOwned>(client: &Client, url: &str, what: &str, cancel: &Cancel) -> Result<T, HubError> {
  let bytes = client.get_bytes(url, ANSWER_CAP, cancel).await?;

  serde_json::from_slice(&bytes).map_err(|error| HubError::Answer {
    what: what.to_owned(),
    reason: error.to_string(),
  })
}

/// Runs `work` on the runtime while this thread waits.
fn round<T: Send + 'static>(
  work: impl Future<Output = Result<T, HubError>> + Send + 'static,
  cancel: &Cancel,
) -> Result<T, HubError> {
  the_io::block_on(work, cancel).map_err(|error| HubError::from(error.instead(PIN_ELSEWHERE)))?
}

/// Resolves `revision` of `entry` to a commit and returns the entry as TOML with sizes and hashes filled in.
///
/// Four things are asked: the revision (the commit, the licence, whether the repository is gated), the tree at that
/// commit (each file's size and, for a file the Hub keeps outside git, its SHA-256), the bytes of each small file
/// that has no recorded SHA-256 (hashed here, and marked `pinned_by = "first-use"`), and, if `shapes` is given, the
/// header of each `.safetensors` file, by a range request for its first bytes. The small files and the headers are
/// asked for side by side; `shapes` checks the headers in the registry's order on this thread. Without `shapes` the
/// header check is skipped and the output says so. The token of `options` goes with every request.
///
/// Nothing is written to the registry or the store: the small files wait in a scratch folder of `store`'s downloads
/// area, removed before this returns. It waits for the async runtime, so a thread of that runtime or of a rayon pool
/// is refused; it has no async form, since it borrows `shapes`.
///
/// # Errors
///
/// [`HubError::Answer`] if the Hub's answer lacks what is needed (no such file at the commit, a size that differs
/// from the tree's), [`HubError::Shapes`] if `shapes` refuses a header, [`HubError::Ingest`] if a request fails or the
/// thread must not wait ([`the_ingest::IngestError::WrongThread`]), and [`HubError::Cancelled`] if `cancel` fires.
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
  let base = options.base(&source.endpoint).to_owned();
  let transport = options.transport();
  let client = Client::shared().with_header(transport.header.clone());

  // Round 1: the revision, then the tree at its commit, both read into memory.
  let ((answer, commit), tree): ((Revision, CommitSha), Vec<TreeEntry>) = {
    let (client, revision_url, base, repo, stop) = (
      client.clone(),
      revision_url(&base, &source.repo, revision),
      base.clone(),
      source.repo.clone(),
      cancel.clone(),
    );

    round(
      async move {
        let answer: Revision = answer(&client, &revision_url, "revision", &stop).await?;

        let commit = commit_of(&answer)?;

        let tree = answer_tree(&client, &tree_url(&base, &repo, &answer.sha), &stop).await?;

        Ok(((answer, commit), tree))
      },
      cancel,
    )?
  };

  info!(model = %entry.name, %commit, "resolved the revision");

  let (mut files, downloads) = listed(entry, &tree, &answer.sha, &base)?;

  // A file the Hub records no checksum for is small by construction; its hash is of the bytes read now.
  let first_use: BTreeSet<String> = downloads.iter().map(|remote| remote.path.clone()).collect();

  let headers: Vec<(String, String)> = match shapes {
    Some(_) => files
      .iter()
      .filter(|file| file.path.ends_with(".safetensors"))
      .map(|file| {
        (
          file.path.clone(),
          resolve_url(&base, &source.repo, &answer.sha, &file.path),
        )
      })
      .collect(),
    None => Vec::new(),
  };

  // Round 2: the first-use files and every header, side by side.
  let scratch = if downloads.is_empty() {
    None
  } else {
    Some(Scratch::new(store)?)
  };
  let dest = scratch.as_ref().map(|scratch| scratch.path().join("files"));
  let urls: Vec<String> = headers.iter().map(|(_, url)| url.clone()).collect();

  let (got, read) = {
    let (downloads, stop) = (downloads.clone(), cancel.clone());

    round(
      async move {
        let batch = async {
          match dest {
            Some(dest) => fetch_files_async(downloads, dest, transport, stop.clone(), |_, _| {}).await,
            None => Ok(Vec::new()),
          }
        };

        Ok(tokio::join!(batch, headers_of(client, urls, stop.clone())))
      },
      cancel,
    )?
  };

  // Today's order of errors: the first-use files first, then the headers in the registry's order.
  let got: Vec<Obtained> = got?;

  for (remote, obtained) in downloads.iter().zip(got) {
    if let Some(file) = files.iter_mut().find(|file| file.path == remote.path) {
      file.sha256 = Some(obtained.sha256.parse().map_err(|_| HubError::Answer {
        what: "download".to_owned(),
        reason: format!("{:?} hashed to {:?}, not a SHA-256", remote.path, obtained.sha256),
      })?);
    }
  }

  drop(scratch);

  let mut notes = Vec::new();

  if let Some(check) = shapes {
    for ((path, _), bytes) in headers.iter().zip(read?) {
      let header = parse(&bytes?, path)?;

      check.check(entry, path, &header).map_err(|reason| HubError::Shapes {
        path: path.clone(),
        reason,
      })?;
    }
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

/// The tree at `url`.
async fn answer_tree(client: &Client, url: &str, cancel: &Cancel) -> Result<Vec<TreeEntry>, HubError> {
  answer(client, url, "tree", cancel).await
}

/// The header bytes of each of `urls`, in their order, at most [`MAX_DOWNLOADS`] at once; each read keeps its own
/// result, so a failure at one index is reported only after the headers below it are checked.
///
/// # Errors
///
/// [`HubError::Cancelled`] once `cancel` fires.
async fn headers_of(
  client: Client,
  urls: Vec<String>,
  cancel: Cancel,
) -> Result<Vec<Result<Vec<u8>, HubError>>, HubError> {
  let limit = NonZeroUsize::new(MAX_DOWNLOADS).unwrap_or(NonZeroUsize::MIN);
  let (client, urls) = (&client, &urls);

  the_io::ordered(urls.len(), limit, cancel, |index, child| async move {
    Ok::<_, HubError>(read_header(client, &urls[index], &child).await)
  })
  .await
}

/// The commit a revision's answer names.
///
/// # Errors
///
/// [`HubError::Answer`] when its sha is not a 40-digit lowercase commit.
fn commit_of(answer: &Revision) -> Result<CommitSha, HubError> {
  answer.sha.parse().map_err(|_| HubError::Answer {
    what: "revision".to_owned(),
    reason: format!("the sha {:?} is not a 40-digit commit", answer.sha),
  })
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
    .filter(|item| item.kind == EntryKind::File)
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

    let sha256 = item
      .lfs
      .as_ref()
      .map(|lfs| {
        lfs
          .oid
          .to_ascii_lowercase()
          .parse::<Sha256>()
          .map_err(|_| HubError::Answer {
            what: "tree".to_owned(),
            reason: format!("{:?} has the oid {:?}, not a SHA-256", file.path, lfs.oid),
          })
      })
      .transpose()?;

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
      sha256,
    });
  }

  Ok((files, downloads))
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

#[cfg(test)]
mod tests;
