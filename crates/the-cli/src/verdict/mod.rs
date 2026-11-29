//! `the verdict ...`: scores embeddings and prints the brain-free floors they must beat.
//!
//! Every number is printed with its basis: the gallery and its key, the queries scored and the ones left out, the
//! candidates each query faced, its chance level and its interval. Nothing here knows a dataset: `floors` reads a
//! built dataset through its view, and `score` reads a `.npz` the owner exported.
//!
//! - `score` scores an archive of embeddings (`.npz`: `embeddings` and the reading columns `the embed` writes) on a
//!   gallery, for one held-out subject, every subject in turn, or all queries pooled, with each floor beside every
//!   metric.
//! - `floors` ranks a built dataset's readings with the floors alone, fold by fold, through the store: a floor of a
//!   gallery is ranked once, and a rerun finds it.
//!
//! A run stopped by an interrupt keeps every finished floor and reading in the store and exits with
//! [`INTERRUPTED`]; a rerun does only the rest.
//!
//! ```sh
//! the verdict floors --dataset zuco1 --gallery cross-reader-band:1 --loso
//! the verdict score --embeddings run.npz --gallery text-band:1 --holdout ZAB --floors length:0,signature:total
//! ```

mod floors;
mod galleries;
mod print;
mod score;
mod spec;

use std::process::ExitCode;

use clap::{Args, Subcommand};
use color_eyre::eyre::{Report, Result};
use the::store::{Cancel, Store};
use the::verdict::{Bootstrap, VerdictError};

use crate::host::INTERRUPTED;

/// The `the verdict` actions and their options.
#[derive(Debug, Subcommand)]
pub enum Action {
  /// Score an archive of embeddings: every metric with its basis, chance level and floors.
  #[command(after_long_help = examples!(
    "the verdict score --embeddings run.npz --loso",
    "the verdict score --embeddings run.npz --gallery text-band:1 --holdout ZAB --trained-on-all-but-holdout --floors length:0,signature:total",
  ))]
  Score(score::Args),
  /// Rank a built dataset's readings with the brain-free floors alone, fold by fold, through the store.
  #[command(after_long_help = examples!(
    "the verdict floors --dataset zuco1",
    "the verdict floors --dataset zuco1 --gallery cross-reader-band:1 --fold 0 --resamples 500",
  ))]
  Floors(floors::Args),
}

/// How intervals are resampled, shared by the commands that print them.
#[derive(Debug, Clone, Copy, Args)]
pub struct Sampling {
  /// The seed of the bootstrap; resample `b` reads stream `b` under it, so the intervals do not depend on threads.
  #[arg(long, default_value_t = 0)]
  seed: u64,
  /// The number of bootstrap resamples behind every interval.
  #[arg(long, value_name = "N", default_value_t = Bootstrap::default().resamples)]
  resamples: u32,
}

impl Sampling {
  /// The bootstrap these options name, at the default confidence level.
  fn bootstrap(self) -> Bootstrap {
    Bootstrap {
      resamples: self.resamples,
      seed: self.seed,
      ..Bootstrap::default()
    }
  }
}

/// Runs one `the verdict` action and returns its exit status.
///
/// `store` opens the store. Work stops at its next checkpoint once `cancel` is set, and a cancelled run is reported on
/// stderr as [`INTERRUPTED`], not as an error.
///
/// # Errors
///
/// An error if the store cannot be opened, an archive or a dataset cannot be read, a floor or gallery cannot run on
/// the readings, or JSON cannot be written.
pub fn run(store: impl FnOnce() -> Result<Store>, action: &Action, json: bool, cancel: &Cancel) -> Result<ExitCode> {
  let result = match action {
    Action::Score(args) => score::run(&store()?, args, json, cancel),
    Action::Floors(args) => floors::run(&store()?, args, json, cancel),
  };

  match result {
    Err(error) if is_cancellation(&error) => {
      anstream::eprintln!("interrupted: finished floors and readings are in the store; rerun to do only the rest");

      Ok(ExitCode::from(INTERRUPTED))
    }
    other => other,
  }
}

/// Whether `error` is a run stopped by its cancellation token, raised by the verdict, the view or the store.
fn is_cancellation(error: &Report) -> bool {
  error
    .downcast_ref::<VerdictError>()
    .is_some_and(VerdictError::is_cancelled)
    || error
      .downcast_ref::<the::view::ViewError>()
      .is_some_and(the::view::ViewError::is_cancelled)
    || matches!(
      error.downcast_ref::<the::store::StoreError>(),
      Some(the::store::StoreError::Cancelled)
    )
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_cancellation_is_recognised_whichever_layer_raised_it() {
    assert!(is_cancellation(&Report::new(VerdictError::Cancelled)));
    assert!(is_cancellation(&Report::new(the::view::ViewError::Cancelled)));
    assert!(is_cancellation(&Report::new(the::store::StoreError::Cancelled)));
    assert!(!is_cancellation(&Report::msg("cancelled")));
  }

  #[test]
  fn the_sampling_defaults_are_the_librarys() {
    let sampling = Sampling {
      seed: 0,
      resamples: Bootstrap::default().resamples,
    };

    assert_eq!(sampling.bootstrap(), Bootstrap::default());
  }
}
