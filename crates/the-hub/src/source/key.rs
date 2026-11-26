//! The key of one pinned Hub file, computable from the registry alone.

use serde::Serialize;
use the_store::{Producer, Recipe, StoreError};

use super::{ModelSource, SourceFile};

/// The version of the `hub.file` producer; bumped if a file's artifact ever changes shape.
pub const HUB_FILE_VERSION: u32 = 1;

/// What a `hub.file` key is made of, besides its producer.
#[derive(Serialize)]
struct FileParams<'a> {
  /// The host of the endpoint, so a mirror under another name is another source.
  endpoint_host: &'a str,
  /// The repository.
  repo: &'a str,
  /// The commit, lowercase.
  revision: String,
  /// The file's path in the repository.
  path: &'a str,
  /// Its size.
  bytes: u64,
  /// Its SHA-256, lowercase.
  sha256: String,
}

/// The host (and port) of an endpoint URL, without its scheme or path.
///
/// # Examples
///
/// ```
/// assert_eq!(the_hub::source::endpoint_host("https://huggingface.co/"), "huggingface.co");
/// assert_eq!(the_hub::source::endpoint_host("http://127.0.0.1:8080"), "127.0.0.1:8080");
/// ```
#[must_use]
pub fn endpoint_host(endpoint: &str) -> &str {
  let rest = endpoint.split_once("://").map_or(endpoint, |(_, rest)| rest);

  rest.split('/').next().unwrap_or_default()
}

/// The key of one pinned file: the endpoint's host, the repository, the commit, the path, the size and the SHA-256,
/// under the fixed producer closure `sha256-verified`.
///
/// The key needs no network, so [`Store::contains`](the_store::Store::contains) says whether a file is here. A file
/// fetched from the Hub and one added from a folder get the same key.
///
/// # Errors
///
/// [`StoreError::InvalidKey`] if the file has no SHA-256 yet, and [`StoreError::Params`] if the parameters cannot be
/// written.
///
/// # Examples
///
/// ```
/// use the_hub::source::{ModelSource, SourceFile, file_recipe};
///
/// let file = SourceFile { path: "config.json".to_owned(), bytes: 2, sha256: Some("ab".repeat(32).parse()?) };
/// let source = ModelSource {
///   endpoint: "https://huggingface.co".to_owned(),
///   repo: "owner/name".to_owned(),
///   revision: "0".repeat(40).parse()?,
///   files: vec![file.clone()],
/// };
///
/// assert_eq!(file_recipe(&source, &file)?.key(), file_recipe(&source, &file)?.key());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn file_recipe(source: &ModelSource, file: &SourceFile) -> Result<Recipe, StoreError> {
  let Some(sha256) = file.sha256 else {
    return Err(StoreError::InvalidKey(format!(
      "{} of {} has no SHA-256 yet",
      file.path, source.repo
    )));
  };

  // Both hashes are written as the lowercase hex text they were always keyed by.
  let params = FileParams {
    endpoint_host: endpoint_host(&source.endpoint),
    repo: &source.repo,
    revision: source.revision.to_string(),
    path: &file.path,
    bytes: file.bytes,
    sha256: sha256.to_string(),
  };

  Recipe::new(
    "hub.file",
    Producer::with_closure("the-hub/file", HUB_FILE_VERSION.to_string(), "sha256-verified"),
  )
  .params(&params)
}
