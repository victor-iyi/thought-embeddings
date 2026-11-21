//! Hub URLs and the shape of the Hub's answers.
//!
//! The Hub is asked three things, and only these: which commit a revision is (`revision_url`), which files that
//! commit holds (`tree_url`), and a file's bytes (`resolve_url`). Every call that moves bytes names a commit.

#[cfg(feature = "net")]
mod answers;
#[cfg(feature = "net")]
mod header;
#[cfg(feature = "net")]
mod pin;

#[cfg(feature = "net")]
pub use pin::pin;

use the_formats::safetensors::Header;

use crate::source::ModelEntry;

/// The tensors a model's weights must hold, checked on the header alone before any weights are downloaded.
pub trait ShapeCheck {
  /// Checks the header of `path` (a `.safetensors` file of `entry`).
  ///
  /// # Errors
  ///
  /// A sentence that says which tensor is missing or has the wrong shape.
  fn check(&self, entry: &ModelEntry, path: &str, header: &Header) -> Result<(), String>;
}

/// Percent-encodes `text`, keeping `/` when `keep_slash` says so.
fn encode(text: &str, keep_slash: bool) -> String {
  use std::fmt::Write as _;

  text.bytes().fold(String::with_capacity(text.len()), |mut out, byte| {
    if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') || (keep_slash && byte == b'/') {
      out.push(char::from(byte));
    } else {
      let _ = write!(out, "%{byte:02X}");
    }

    out
  })
}

/// The URL that tells which commit `revision` (a branch, a tag or a commit) is, with the repository's card data.
///
/// # Examples
///
/// ```
/// let url = the_hub::api::revision_url("https://huggingface.co", "owner/name", "main");
///
/// assert_eq!(url, "https://huggingface.co/api/models/owner/name/revision/main");
/// ```
#[must_use]
pub fn revision_url(base: &str, repo: &str, revision: &str) -> String {
  format!(
    "{base}/api/models/{}/revision/{}",
    encode(repo, true),
    encode(revision, false)
  )
}

/// The URL that lists every file of `commit`, folders included.
///
/// # Examples
///
/// ```
/// let url = the_hub::api::tree_url("https://huggingface.co", "owner/name", "abc");
///
/// assert_eq!(url, "https://huggingface.co/api/models/owner/name/tree/abc?recursive=true");
/// ```
#[must_use]
pub fn tree_url(base: &str, repo: &str, commit: &str) -> String {
  format!(
    "{base}/api/models/{}/tree/{}?recursive=true",
    encode(repo, true),
    encode(commit, false)
  )
}

/// The URL of one file's bytes at `commit`.
///
/// # Examples
///
/// ```
/// let url = the_hub::api::resolve_url("https://huggingface.co", "owner/name", "abc", "1_Pooling/config.json");
///
/// assert_eq!(url, "https://huggingface.co/owner/name/resolve/abc/1_Pooling/config.json");
/// ```
#[must_use]
pub fn resolve_url(base: &str, repo: &str, commit: &str, path: &str) -> String {
  format!(
    "{base}/{}/resolve/{}/{}",
    encode(repo, true),
    encode(commit, false),
    encode(path, true)
  )
}
