//! `zte-rs`: the command-line entry point. One binary, nine subcommands, each a thin layer over the library crates.

mod bench;
mod store_cmd;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use zte::CrateStatus;
use zte::store::{DirTier, Store};

/// zte-rs: thought embeddings from EEG, built natively in Rust.
#[derive(Debug, Parser)]
#[command(name = "zte-rs", version, about, arg_required_else_help = true)]
struct Cli {
  /// Root of the local content-addressed store [default: `$ZTE_STORE`, else `res/store` in the enclosing zte-rs
  /// checkout, else `zte-rs/store` in the user's data directory].
  #[arg(long, global = true)]
  store: Option<PathBuf>,

  /// A directory used as the persistent remote tier (for example a mounted Google Drive folder).
  #[arg(long, global = true, env = "ZTE_STORE_REMOTE")]
  remote: Option<PathBuf>,

  /// Print machine-readable JSON instead of text.
  #[arg(long, global = true)]
  json: bool,

  #[command(subcommand)]
  command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
  /// Fetch and parse the ZuCo corpus into the canonical store (phase 1).
  Ingest,
  /// Inspect and maintain the content-addressed store.
  Store {
    #[command(subcommand)]
    action: store_cmd::Action,
  },
  /// Train the thought encoder or Scribe; one run or a fold x seed x arm matrix (phase 4).
  Train,
  /// Compute thought embeddings for a checkpoint and a view (phase 4).
  Embed,
  /// Score embeddings: metrics with their basis, brain-free floors, LOSO summaries (phase 2).
  Verdict,
  /// The per-task transfer matrix (phase 5).
  Transfer,
  /// Scribe: rescoring, menu capacity and generation against eight controls (phase 6).
  Decode,
  /// Saliency, attention and latency read-outs for one reading (phase 7).
  Lens,
  /// Measure this machine and the store, and show where every crate stands.
  Bench(bench::Args),
}

fn open_store(cli: &Cli) -> anyhow::Result<Store> {
  let root = match &cli.store {
    Some(root) => root.clone(),
    None => zte::store::default_root()?,
  };
  let store = Store::open(root)?;
  Ok(match &cli.remote {
    Some(remote) => store.with_remote(DirTier::open(remote)?),
    None => store,
  })
}

fn not_built(status: &CrateStatus, command: &str) -> ExitCode {
  eprintln!(
    "`zte-rs {command}` is not built yet: it arrives in phase {} with {} ({}).",
    status.phase, status.name, status.summary
  );
  ExitCode::from(2)
}

fn run(cli: &Cli) -> anyhow::Result<ExitCode> {
  Ok(match &cli.command {
    Command::Ingest => not_built(&zte::ingest::STATUS, "ingest"),
    Command::Store { action } => {
      store_cmd::run(&open_store(cli)?, action, cli.json)?;
      ExitCode::SUCCESS
    }
    Command::Train => not_built(&zte::train::STATUS, "train"),
    Command::Embed => not_built(&zte::train::STATUS, "embed"),
    Command::Verdict => not_built(&zte::verdict::STATUS, "verdict"),
    Command::Transfer => not_built(&zte::train::STATUS, "transfer"),
    Command::Decode => not_built(&zte::scribe::STATUS, "decode"),
    Command::Lens => not_built(&zte::lens::STATUS, "lens"),
    Command::Bench(args) => {
      bench::run(&open_store(cli)?, args, cli.json)?;
      ExitCode::SUCCESS
    }
  })
}

fn main() -> ExitCode {
  tracing_subscriber::fmt()
    .with_env_filter(
      tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
    )
    .with_writer(std::io::stderr)
    .init();
  let cli = Cli::parse();
  match run(&cli) {
    Ok(code) => code,
    Err(error) => {
      eprintln!("error: {error:#}");
      ExitCode::FAILURE
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn cli_definition_is_valid() {
    use clap::CommandFactory;
    Cli::command().debug_assert();
  }
}
