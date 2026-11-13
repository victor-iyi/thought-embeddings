//! What the view examples (`epochs`, `masks`, `splits`, `sentence_eeg`) share: the flags that pick a dataset and a
//! log level, and the store each one runs on.
//!
//! - Without `--dataset`, an example builds a small synthetic dataset (`the::view::testing`) into a scratch store
//!   under the workspace's `res/tmp`. The store is removed when the example ends. So the example runs anywhere, in a
//!   moment, and needs no data.
//! - With `--dataset ID`, it opens the workspace's own store, as the `the` binary does, and reads the dataset pinned
//!   there (`the ingest build --dataset ID` made it).

use std::error::Error;

use clap::builder::PossibleValuesParser;
use clap::{ArgAction, Args};
use the::ir::IrError;
use the::store::{Key, Store};
use the::telemetry::{self, Guard, Options, Verbosity};

// The default filters show the workspace's own targets at info and dependencies at warn. An example's module path is
// its file name, so its events name a workspace target to be shown like a library crate's.
/// The `tracing` target of every event the examples log.
pub const TARGET: &str = "the::example";

/// The flags every view example takes: which dataset to read, and how much to log.
#[derive(Debug, Args)]
pub struct Common {
  /// A dataset built and pinned in the workspace's store (`the ingest build --dataset <id>`) [default: a small
  /// synthetic dataset, built into a scratch store that is removed on exit].
  #[arg(long, value_parser = PossibleValuesParser::new(the::data::IMPLEMENTED))]
  dataset: Option<String>,
  /// More detail (`-v` debug, `-vv` trace); `THE_LOG` overrides it.
  #[arg(short, long, action = ArgAction::Count, conflicts_with = "quiet")]
  verbose: u8,
  /// Warnings and errors only; `THE_LOG` overrides it.
  #[arg(short, long)]
  quiet: bool,
}

/// The store an example runs on and the dataset it reads there.
pub struct Opened {
  /// The store: the workspace's own, or a scratch one holding the synthetic dataset.
  pub store: Store,
  /// The id the dataset is pinned under in `store`.
  pub dataset: String,
  /// The scratch store's folder, removed when this is dropped; `None` for the workspace's store.
  _scratch: Option<tempfile::TempDir>,
}

impl Common {
  /// Installs telemetry as the `the` binary does: the workspace's `.env` first, so a `THE_LOG` it sets counts.
  ///
  /// Hold the guard until `main` returns: dropping it flushes the logs.
  ///
  /// # Errors
  ///
  /// A malformed `.env`, an invalid `THE_LOG`, or a subscriber already installed.
  pub fn telemetry(&self) -> Result<Guard, Box<dyn Error>> {
    the::dotenv::load()?;

    Ok(telemetry::init(Options {
      verbosity: Verbosity::from_flags(self.quiet, self.verbose),
      ..Options::default()
    })?)
  }

  /// Opens the dataset to read: the one `--dataset` names in the workspace's store, else `synthetic` built now and
  /// pinned as `id` in a scratch store.
  ///
  /// `synthetic` is one of `the::view::testing`'s builders, such as `testing::reading`.
  ///
  /// # Errors
  ///
  /// The workspace's store cannot be opened, or the scratch store or the synthetic dataset cannot be made.
  pub fn open(&self, id: &str, synthetic: fn(&Store, &str) -> Result<Key, IrError>) -> Result<Opened, Box<dyn Error>> {
    if let Some(dataset) = &self.dataset {
      // The store the `the` binary opens: `THE_STORE` from the shell or the `.env`, else `res/store`.
      let store = the::open_store()?;
      tracing::info!(target: TARGET, %dataset, store = %store.root().display(), "the workspace's store");

      return Ok(Opened {
        store,
        dataset: dataset.clone(),
        _scratch: None,
      });
    }

    // A fresh folder under the workspace's `res/tmp`, removed when dropped.
    let scratch = the::view::testing::tempdir()?;
    let store = Store::open(scratch.path().join("store"))?;
    synthetic(&store, id)?;

    tracing::info!(
      target: TARGET,
      dataset = id,
      "a synthetic dataset in a scratch store (pass --dataset for a real one)"
    );

    Ok(Opened {
      store,
      dataset: id.to_owned(),
      _scratch: Some(scratch),
    })
  }
}
