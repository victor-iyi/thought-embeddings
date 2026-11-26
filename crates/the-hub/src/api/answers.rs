//! The parts of the Hub's JSON answers that `pin` reads.

use serde::Deserialize;
use serde_json::Value;

/// `GET /api/models/<repo>/revision/<revision>`.
#[derive(Deserialize)]
pub(super) struct Revision {
  /// The commit the revision is.
  pub sha: String,
  /// `false`, or `"auto"` or `"manual"` for a gated repository.
  #[serde(default)]
  pub gated: Value,
  /// The repository's card data.
  #[serde(default, rename = "cardData")]
  pub card: Option<CardData>,
}

/// The card data of a repository.
#[derive(Deserialize)]
pub(super) struct CardData {
  /// An SPDX identifier, or a list of them.
  #[serde(default)]
  pub license: Value,
  /// A language code, or a list of them.
  #[serde(default)]
  pub language: Value,
}

/// One entry of `GET /api/models/<repo>/tree/<commit>`.
#[derive(Deserialize)]
pub(super) struct TreeEntry {
  /// A file, a directory, or anything else.
  #[serde(rename = "type")]
  pub kind: EntryKind,
  /// The path from the repository's root.
  pub path: String,
  /// The size in bytes.
  #[serde(default)]
  pub size: Option<u64>,
  /// The large-file record, present for a file the Hub keeps outside git.
  #[serde(default)]
  pub lfs: Option<Lfs>,
}

/// What a tree entry is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum EntryKind {
  /// A file.
  File,
  /// A directory.
  Directory,
  /// Anything else the Hub names, now or later.
  #[serde(other)]
  Other,
}

/// The large-file record of a tree entry.
#[derive(Deserialize)]
pub(super) struct Lfs {
  /// The SHA-256 of the file.
  pub oid: String,
  /// The size in bytes.
  #[serde(default)]
  pub size: Option<u64>,
}

impl Revision {
  /// Whether the repository is gated.
  pub(super) fn is_gated(&self) -> bool {
    match &self.gated {
      Value::Bool(gated) => *gated,
      Value::String(mode) => !mode.is_empty() && mode != "false",
      _ => false,
    }
  }

  /// The licence the card states, lowercase, if it states one.
  pub(super) fn license(&self) -> Option<String> {
    let value = &self.card.as_ref()?.license;

    let text = match value {
      Value::String(text) => text.as_str(),
      Value::Array(list) => list.first()?.as_str()?,
      _ => return None,
    };

    Some(text.trim().to_ascii_lowercase()).filter(|text| !text.is_empty())
  }

  /// The languages the card lists; empty when it lists none.
  pub(super) fn languages(&self) -> Vec<String> {
    let Some(card) = &self.card else {
      return Vec::new();
    };

    match &card.language {
      Value::String(code) => vec![code.clone()],
      Value::Array(list) => list
        .iter()
        .filter_map(|code| code.as_str().map(str::to_owned))
        .collect(),
      _ => Vec::new(),
    }
  }
}
