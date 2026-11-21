//! Where a model's files come from: sources, repositories and revisions.
//!
//! These are the types of one registry entry. Nothing here names a repository; the registry does.

mod key;
mod measure;

use std::fmt;

use serde::{Deserialize, Serialize};

pub use key::{HUB_FILE_VERSION, endpoint_host, file_recipe};
pub(crate) use measure::regular_file;
#[cfg(feature = "net")]
pub(crate) use measure::sha256_hex;

/// How far a registry entry has been checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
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

impl Status {
  /// Every status, from the least checked to the most.
  pub const ALL: [Self; 3] = [Self::Candidate, Self::Pinned, Self::Verified];

  /// The status as the registry spells it: `candidate`, `pinned` or `verified`.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Candidate => "candidate",
      Self::Pinned => "pinned",
      Self::Verified => "verified",
    }
  }
}

impl Role {
  /// Every role, in declaration order.
  pub const ALL: [Self; 4] = [
    Self::TextEncoder,
    Self::StaticEmbedding,
    Self::Tokenizer,
    Self::LanguageModel,
  ];

  /// The role as the registry spells it: `text-encoder`, `static-embedding`, `tokenizer` or `language-model`.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::TextEncoder => "text-encoder",
      Self::StaticEmbedding => "static-embedding",
      Self::Tokenizer => "tokenizer",
      Self::LanguageModel => "language-model",
    }
  }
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

/// How a licence limits what may be done with a model's outputs, from least to most restrictive.
///
/// The order is the order of strictness, so the strictest of several classes is their maximum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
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

impl LicenseClass {
  /// The name the registry writes.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Permissive => "permissive",
      Self::ShareAlike => "share_alike",
      Self::NonCommercial => "non_commercial",
      Self::Unknown => "unknown",
    }
  }
}

impl fmt::Display for LicenseClass {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(self.name())
  }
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
  /// Its SHA-256 in lowercase hexadecimal; empty until the file is pinned.
  pub sha256: String,
}

/// Where a model's files are: an endpoint, a repository, a commit, and the files that are read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelSource {
  /// The Hub, `https://huggingface.co`.
  pub endpoint: String,
  /// `owner/name`.
  pub repo: String,
  /// The commit, 40 lowercase hexadecimal digits, never a branch.
  pub revision: String,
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
    /// Which prefix a run uses (`query` or `passage`), if any.
    use_prefix: Option<String>,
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
