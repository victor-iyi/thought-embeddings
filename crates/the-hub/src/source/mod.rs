//! Where a model's files come from: sources, repositories and revisions.
//!
//! These are the types of one registry entry. Nothing here names a repository; the registry does.

mod key;
mod measure;

use serde::{Deserialize, Serialize};
use the_store::{Closed, CommitSha, Sha256};

pub use key::{HUB_FILE_VERSION, endpoint_host, file_recipe};
pub(crate) use measure::regular_file;
#[cfg(feature = "net")]
pub(crate) use measure::sha256_hex;

/// How far a registry entry has been checked.
///
/// `ALL` runs from the least checked to the most; a status's name is how the registry spells it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum Status {
  /// Named and pinned to a commit, but not yet pinned file by file or run against its parity check.
  Candidate,
  /// Pinned to a commit, with the size and checksum of each file.
  Pinned,
  /// Pinned, and its outputs agree with the reference implementation.
  Verified,
}

/// What a model is used for.
///
/// A role's name is how the registry spells it: `text-encoder`, `static-embedding`, `tokenizer`, `language-model`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Closed)]
#[serde(rename_all = "kebab-case")]
pub enum Role {
  /// A transformer that turns text into one vector per text.
  TextEncoder,
  /// A table of vectors per word piece, averaged.
  StaticEmbedding,
  /// Only a tokeniser.
  Tokenizer,
  /// A decoder language model.
  LanguageModel,
}

/// The architecture a text encoder is built as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Family {
  /// BERT.
  Bert,
  /// XLM-RoBERTa.
  XlmRoberta,
  /// A static table of word-piece vectors.
  Static,
}

/// How the token vectors of one text become one vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolingKind {
  /// The mean over the tokens the attention mask keeps.
  MaskedMean,
  /// The first token's vector.
  Cls,
  /// The largest value per dimension over the kept tokens.
  Max,
}

/// A pooling and whether its result is scaled to unit length.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pooling {
  /// How the tokens are combined.
  pub kind: PoolingKind,
  /// Whether the vector is divided by its length.
  pub normalize: bool,
}

/// The text a model expects in front of its input, by use.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Prefixes {
  /// Before a query (`query: `).
  #[serde(default)]
  pub query: String,
  /// Before a passage (`passage: `).
  #[serde(default)]
  pub passage: String,
}

impl Prefixes {
  /// The prefix of `use_`.
  #[must_use]
  pub fn get(&self, use_: PrefixUse) -> &str {
    match use_ {
      PrefixUse::Query => &self.query,
      PrefixUse::Passage => &self.passage,
    }
  }
}

/// Which of a model's [`Prefixes`] a run puts before its input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum PrefixUse {
  /// The query prefix.
  Query,
  /// The passage prefix.
  Passage,
}

/// How a licence limits what may be done with a model's outputs, from least to most restrictive.
///
/// The order is the order of strictness, so the strictest of several classes is their maximum.
///
/// A class's name is the one the registry writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum LicenseClass {
  /// Use and redistribution with at most an attribution.
  Permissive,
  /// Derived work must carry the same licence.
  ShareAlike,
  /// Commercial use is excluded.
  NonCommercial,
  /// Not known, which is treated as the strictest case.
  Unknown,
}

/// What a model's card states: its licence, whether the Hub gates it, the languages it covers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Card {
  /// The SPDX identifier of the licence; never empty.
  pub license: String,
  /// How restrictive the licence is.
  pub license_class: LicenseClass,
  /// Whether the Hub asks for an accepted agreement before it serves the files.
  pub gated: bool,
  /// The languages the model covers, as the registry lists them; empty when nothing records them.
  pub languages: Vec<String>,
}

/// One file of a model, as a registry line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SourceFile {
  /// Where it is in the repository, and where it is in the artifact.
  pub path: String,
  /// Its size in bytes.
  pub bytes: u64,
  /// Its SHA-256; `None` until the file is pinned, which a listing writes as an empty string.
  #[serde(serialize_with = "sha256_or_empty")]
  pub sha256: Option<Sha256>,
}

impl SourceFile {
  /// Whether the file is pinned to the SHA-256 `hex` spells, in either case.
  #[must_use]
  pub fn has_sha256(&self, hex: &str) -> bool {
    self
      .sha256
      .is_some_and(|sha256| sha256.to_string().eq_ignore_ascii_case(hex))
  }

  /// The SHA-256 as lowercase hex, empty for a file not pinned yet.
  #[must_use]
  pub fn sha256_text(&self) -> String {
    self.sha256.map_or_default(|sha256| sha256.to_string())
  }
}

/// Writes a file's SHA-256 as lowercase hex, and an unpinned file's as the empty string the registry holds.
#[expect(
  clippy::ref_option,
  reason = "serde's `serialize_with` passes the field by reference"
)]
fn sha256_or_empty<S: serde::Serializer>(sha256: &Option<Sha256>, serializer: S) -> Result<S::Ok, S::Error> {
  match sha256 {
    Some(sha256) => serializer.collect_str(sha256),
    None => serializer.serialize_str(""),
  }
}

/// Where a model's files are: an endpoint, a repository, a commit, and the files that are read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelSource {
  /// The Hub, `https://huggingface.co`.
  pub endpoint: String,
  /// `owner/name`.
  pub repo: String,
  /// The commit, never a branch; it writes as 40 lowercase hexadecimal digits.
  pub revision: CommitSha,
  /// The files a loader reads.
  pub files: Vec<SourceFile>,
}

impl ModelSource {
  /// The file listed at `path`, if any.
  #[must_use]
  pub fn file(&self, path: &str) -> Option<&SourceFile> {
    self.files.iter().find(|file| file.path == path)
  }

  /// The size of every listed file together.
  #[must_use]
  pub fn total_bytes(&self) -> u64 {
    self.files.iter().map(|file| file.bytes).sum()
  }
}

/// What a loader builds from the files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub enum ModelSpec {
  /// A transformer text encoder.
  ///
  /// `dim` and `max_length` are 0 for a candidate that has not been pinned: nothing records them yet.
  TextEncoder {
    /// The architecture.
    family: Family,
    /// How tokens become one vector.
    pooling: Pooling,
    /// What to put before the input.
    prefixes: Prefixes,
    /// Which prefix a run uses, if any.
    use_prefix: Option<PrefixUse>,
    /// The longest input in tokens.
    max_length: u32,
    /// The width of the output vector.
    dim: u32,
  },
  /// A table of vectors per word piece.
  StaticEmbedding {
    /// Whether the averaged vector is scaled to unit length.
    normalize: bool,
    /// The width of the vectors.
    dim: u32,
  },
  /// A tokeniser alone.
  Tokenizer,
  /// A decoder language model.
  LanguageModel,
}

/// One entry of the registry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelEntry {
  /// What a recipe writes.
  pub name: String,
  /// How far the entry has been checked.
  pub status: Status,
  /// What it is used for.
  pub role: Role,
  /// Where its files are.
  pub source: ModelSource,
  /// What a loader builds from them.
  pub spec: ModelSpec,
  /// Its licence and gate.
  pub card: Card,
}
