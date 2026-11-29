//! `the models ...`: the text models of the workspace's registry, listed, pinned, fetched, added, verified, checked
//! against a reference and used to build text targets and piece counts.
//!
//! A model name is looked up in the registry of the workspace that encloses the working directory; no flag names a
//! workspace. Two actions use the network and are the owner's to run: `pin` makes a few small requests, and `fetch`
//! is the only command that downloads weights. Nothing else asks the Hub, and a run that needs a model whose files
//! are missing stops with the `fetch` line instead of downloading.
//!
//! ```sh
//! the models ls --status pinned
//! the models show tiny-bert
//! the models pin all-minilm --revision main --write      # network: small requests
//! the models fetch all-minilm                            # network: the download
//! the models add all-minilm --from ./minilm              # the same files, from a folder
//! the models verify all-minilm
//! the models targets --dataset zuco1 --model all-minilm
//! ```

mod files;
mod list;
pub(crate) mod net;
mod text;

use std::process::ExitCode;

use clap::Subcommand;
use color_eyre::eyre::Result;
use the::hub::Registry;
use the::store::Cancel;

use crate::Cli;
use crate::host::open_local_store;

/// The arguments of `the models`.
#[derive(Debug, clap::Args)]
pub struct Args {
  /// What to do with the models.
  #[command(subcommand)]
  action: Action,
}

/// The `the models` actions.
#[derive(Debug, Subcommand)]
enum Action {
  /// List the registry's models: status, licence, size, and whether their files are in the store.
  #[command(after_long_help = examples!("the models ls", "the models ls --status verified"))]
  Ls(list::LsArgs),
  /// Show one model: its source, files, licence and what the store holds of it.
  #[command(after_long_help = examples!("the models show tiny-bert", "the --json models show tiny-bert"))]
  Show(list::ShowArgs),
  /// Resolve a revision to a commit and record each file's size and checksum (network: small requests).
  #[command(after_long_help = examples!(
    "the models pin tiny-bert",
    "the models pin tiny-bert --revision v1.0 --write",
  ))]
  Pin(net::PinArgs),
  /// Download the files of the named models (network: the only command that downloads).
  #[command(after_long_help = examples!(
    "the models fetch tiny-bert",
    "the models fetch tiny-bert multilingual-e5-large",
  ))]
  Fetch(net::FetchArgs),
  /// Import a model's files from a folder, or convert a `GloVe` file into a static table.
  #[command(after_long_help = examples!(
    "the models add tiny-bert --from /mnt/models/tiny-bert",
    "the models add glove-6b-300 --glove glove.6B.300d.txt --license PDDL-1.0",
  ))]
  Add(files::AddArgs),
  /// Hash a model's stored files again and compare them with the registry.
  #[command(after_long_help = examples!("the models verify tiny-bert"))]
  Verify(files::VerifyArgs),
  /// Run the parity gate of a text encoder against a reference file and publish the record.
  #[command(after_long_help = examples!("the models parity tiny-bert --reference res/parity/tiny-bert.npz"))]
  Parity(text::ParityArgs),
  /// Build, or find, the text targets of a dataset under a model.
  #[command(after_long_help = examples!(
    "the models targets --dataset zuco1 --model tiny-bert",
    "the models targets --dataset zuco1 --model tiny-bert --tasks task1-SR",
  ))]
  Targets(text::TargetsArgs),
  /// Build, or find, the sub-word piece counts of a dataset's texts under a tokeniser.
  #[command(after_long_help = examples!(
    "the models pieces --dataset zuco1 --tokenizer tiny-bert",
    "the models pieces --dataset zuco1 --tokenizer tiny-bert --level label",
  ))]
  Pieces(text::PiecesArgs),
}

/// Runs one `the models` action and returns its exit status.
///
/// # Errors
///
/// The registry or store cannot be opened, a model is not in the registry, or the library call fails.
pub fn run(cli: &Cli, args: &Args, cancel: &Cancel) -> Result<ExitCode> {
  let json = cli.json;

  match &args.action {
    Action::Ls(args) => list::ls(&open_local_store(cli)?, args, json),
    Action::Show(args) => list::show(&open_local_store(cli)?, args, json),
    Action::Pin(args) => net::pin(&open_local_store(cli)?, args, json, cancel),
    Action::Fetch(args) => net::fetch(&open_local_store(cli)?, args, json, cancel),
    Action::Add(args) => files::add(&open_local_store(cli)?, args, json, cancel),
    Action::Verify(args) => files::verify(&open_local_store(cli)?, args, json, cancel),
    Action::Parity(args) => text::parity(&open_local_store(cli)?, args, json, cancel),
    Action::Targets(args) => text::targets(&open_local_store(cli)?, args, json, cancel),
    Action::Pieces(args) => text::pieces(&open_local_store(cli)?, args, json, cancel),
  }
}

/// The registry of the workspace enclosing the working directory.
///
/// # Errors
///
/// No workspace encloses the working directory, or its registry does not read.
fn registry() -> Result<Registry> {
  Ok(Registry::find()?)
}

/// What `outcome` says in one lowercase word: `hit`, `fetched`, `created` or `raced`.
fn outcome(outcome: the::store::Outcome) -> String {
  format!("{outcome:?}").to_lowercase()
}

/// The size of what the store lacks of `state`, for a line that says what a download would cost.
fn missing_line(state: &the::hub::ModelState) -> String {
  format!(
    "{} of {} file(s) missing ({})",
    state.missing(),
    state.files.len(),
    crate::output::human_bytes(state.missing_bytes())
  )
}
