//! Cancellation: a fired token stops every build with a typed error, leaves what finished in the store for the
//! rerun, and changes no byte of what the rerun builds.

pub mod common;

use common::{TestResult, on_threads, scratch, view_outputs};
use the_ir::EventKind;
use the_store::{Cancel, Outcome};
use the_view::{Bands, Epoch, Fit, Protocol, Signal, Split, View, ViewError, testing};

/// A view of `dataset` whose token has already fired, and the token.
fn fired(store: &the_store::Store, dataset: &str) -> Result<View, ViewError> {
  let cancel = Cancel::new();
  cancel.cancel();

  Ok(View::open(store, dataset)?.with_cancel(cancel))
}

#[test]
fn every_build_of_a_cancelled_view_stops_with_the_typed_error_and_publishes_nothing() -> TestResult {
  let (_root, store) = scratch(&[("cohort", testing::trial_cohort)])?;
  let view = fired(&store, "cohort")?;
  let spec = Epoch::new(EventKind::Trial, "eeg");

  let is_cancelled = |result: Result<(), ViewError>| matches!(result, Err(ref error) if error.is_cancelled());

  assert!(is_cancelled(view.epochs(&spec).map(drop)));
  assert!(is_cancelled(view.nan("eeg").map(drop)));
  assert!(is_cancelled(
    view.splits(&Split::new(Protocol::Loso, EventKind::Trial)).map(drop)
  ));

  // A resampled frame builds an artifact per recording: stopped before the first.
  let live = View::open(&store, "cohort")?;
  let epochs = live.epochs(&spec)?;
  let before = view_outputs(&store)?;

  assert!(is_cancelled(view.masks(&epochs, EventKind::Trial).map(drop)));

  let frame = view.frame(&epochs, &Signal::default().rate(250.0));
  assert!(is_cancelled(frame.map(drop)));

  // Only the epochs the live view built are there: the cancelled calls made nothing.
  assert_eq!(view_outputs(&store)?, before);

  Ok(())
}

#[test]
fn a_rerun_after_a_cancellation_builds_what_was_left_and_finds_what_finished() -> TestResult {
  let (_root, store) = scratch(&[("cohort", testing::trial_cohort)])?;
  let spec = Epoch::new(EventKind::Trial, "eeg");

  let cancel = Cancel::new();
  let view = View::open(&store, "cohort")?.with_cancel(cancel.clone());

  // The epochs finish; then the token fires and the masks stop.
  let epochs = view.epochs(&spec)?;
  assert_eq!(epochs.outcome(), Outcome::Created);

  cancel.cancel();
  assert!(matches!(
    view.masks(&epochs, EventKind::Trial),
    Err(ViewError::Cancelled)
  ));

  // A fresh view resumes: the epochs are found, the masks built.
  let again = View::open(&store, "cohort")?;
  let found = again.epochs(&spec)?;
  assert_eq!((found.outcome(), found.key()), (Outcome::Hit, epochs.key()));
  assert_eq!(again.masks(&found, EventKind::Trial)?.outcome(), Outcome::Created);

  Ok(())
}

#[test]
fn a_frame_stops_its_fits_and_band_power_when_its_token_fires_and_the_rerun_is_unchanged() -> TestResult {
  let (_root, store) = scratch(&[("cohort", testing::trial_cohort)])?;
  let view = View::open(&store, "cohort")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  let frame = view.frame(&epochs, &Signal::default())?;

  let cancel = Cancel::new();
  let stoppable = frame.clone().with_cancel(cancel.clone());

  cancel.cancel();

  assert!(matches!(stoppable.fit(&Fit::zscore()), Err(ViewError::Cancelled)));
  assert!(matches!(
    stoppable.band_power(&Bands::classic()),
    Err(ViewError::Cancelled)
  ));

  // Nothing was published, so the same frame without the fired token builds both, and builds them now.
  let fit = frame.fit(&Fit::zscore())?;
  let power = frame.band_power(&Bands::classic())?;

  assert_eq!((fit.outcome(), power.outcome()), (Outcome::Created, Outcome::Created));

  Ok(())
}

#[test]
fn a_token_that_never_fires_changes_no_byte_and_no_thread_count_does() -> TestResult {
  let build = |threads: usize, polled: bool| -> Result<_, Box<dyn std::error::Error>> {
    let (_root, store) = scratch(&[("cohort", testing::trial_cohort)])?;

    let outputs = on_threads(threads, || -> Result<_, String> {
      let view = if polled {
        View::open(&store, "cohort")
          .map_err(|e| e.to_string())?
          .with_cancel(Cancel::new())
      } else {
        View::open(&store, "cohort").map_err(|e| e.to_string())?
      };

      let epochs = view
        .epochs(&Epoch::new(EventKind::Trial, "eeg"))
        .map_err(|e| e.to_string())?;
      let masks = view.masks(&epochs, EventKind::Trial).map_err(|e| e.to_string())?;
      let splits = view
        .splits(&Split::new(Protocol::Loso, EventKind::Trial))
        .map_err(|e| e.to_string())?;

      let frame = view
        .frame(&epochs, &Signal::default().rate(250.0))
        .and_then(|frame| frame.fold(&masks, &splits, 0))
        .map_err(|e| e.to_string())?;

      frame.fit(&Fit::zscore()).map_err(|e| e.to_string())?;
      frame.band_power(&Bands::classic()).map_err(|e| e.to_string())?;

      view_outputs(&store).map_err(|e| e.to_string())
    })?;

    Ok(outputs?)
  };

  let plain = build(1, false)?;

  assert_eq!(plain, build(8, true)?);

  Ok(())
}
