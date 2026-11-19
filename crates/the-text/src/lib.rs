//! # the-text
//!
//! Text targets for training and evaluation: native BERT-family and static encoders, tokenisers, the loader that
//! reads a registry entry's files from the store, and the `text.*` artifacts a run reads, served to the trainer
//! through a provider.
//!
//! - [`bert`]: [`BertFamily`], one module built from a `config.json` for BERT, `RoBERTa` and `XLM-R`, and the remapper
//!   from Hugging Face names.
//! - [`statics`]: [`Static`] tables (model2vec, and `GloVe` converted once into a `text.static` artifact).
//! - [`tokenize`]: tokenisers with the truncation and padding the registry entry sets.
//! - [`load`]: the loader and its three checks, and [`Shapes`], the header check `the models pin` uses.
//! - [`encoder`]: [`TextEncoder`], an entry built from its files and run in batches bucketed by token count.
//! - [`tokens`], [`mod@targets`], [`mod@pieces`], [`mod@parity`]: the `text.tokens`, `text.targets`, `text.pieces` and
//!   `text.parity` artifacts.
//! - [`provider`]: [`Provider`], which implements Verdict's `TextProvider` for the hosts.
//!
//! Targets, static tables and parity records are not bit-reproducible across machines, so they are keyed by the
//! numerics epoch; token ids and piece counts are exact and keyed by this crate's closure.
//!
//! **Status:** written; phase 3's gate, which flips [`STATUS`], has not passed yet. `the::CRATES` lists its
//! [`STATUS`] and `the bench` prints it.
//!
//! # Examples
//!
//! ```
//! let status = the_text::STATUS;
//!
//! assert_eq!(status.name, env!("CARGO_PKG_NAME"), "the status names its own crate");
//! assert!(!status.summary.is_empty());
//! ```

use the_store::CrateStatus;

pub mod bert;
pub mod encoder;
pub mod error;
pub mod load;
pub mod parity;
pub mod pieces;
pub mod provider;
pub mod statics;
pub mod targets;
#[cfg(feature = "testing")]
pub mod testing;
pub mod tokenize;
pub mod tokens;

pub use bert::{BertFamily, BertFamilyConfig, Defect};
pub use encoder::TextEncoder;
pub use error::TextError;
pub use load::{LoadReport, ModelFiles, Shapes};
pub use parity::{ParityReport, StoredParity, parity};
pub use pieces::{StoredPieces, pieces};
pub use provider::Provider;
pub use statics::{Static, StoredStatic, glove};
pub use targets::{StoredTargets, TARGETS_VERSION, TEXT_LEVELS, level_name, targets};
pub use tokenize::TextTokenizer;
pub use tokens::{StoredTokens, Texts};

/// This crate's status: its name, the phase that builds it, whether that phase's gate has passed, and its purpose.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-text",
  phase: 3,
  built: false,
  summary: "Text targets: native BERT-family and static encoders, tokenisers and the text artifacts a run reads",
};
