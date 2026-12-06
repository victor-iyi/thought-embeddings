//! Band power over the synthetic datasets: its shape, gaps that leave an epoch NaN, one artifact for every fold,
//! refused bands, gathering for a batch, the same bytes on one thread as on many, and a span longer than a block.

pub mod common;

use common::{TestResult, on_threads, scratch, shared, view_outputs};
use the_ir::EventKind;
use the_store::Outcome;
use the_view::{Band, Bands, Epoch, Measure, Policy, Protocol, Signal, Split, View, ViewError, testing};

/// The datasets the read-only tests share.
const SHARED: &[(&str, common::Fixture)] = &[("trials", testing::trials), ("dropouts", testing::dropouts)];

#[test]
fn every_epoch_has_a_value_per_channel_and_band_and_a_rerun_finds_them() -> TestResult {
  let (_root, store) = scratch(&[("trials", testing::trials)])?;
  let view = View::open(&store, "trials")?;
  let frame = view.frame(&view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?, &Signal::default())?;

  let power = frame.band_power(&Bands::classic())?;

  assert_eq!(power.outcome(), Outcome::Created);
  assert_eq!(power.rows(), frame.all());
  assert_eq!(power.values().len(), frame.all().len() * 64 * 5);
  assert_eq!(power.report().missing, 0);
  assert!(power.values().iter().all(|v| v.is_finite() && *v >= 0.0));

  let again = frame.band_power(&Bands::classic())?;
  assert_eq!((again.outcome(), again.key()), (Outcome::Hit, power.key()));

  let power_measure = frame.band_power(&Bands::classic().measure(Measure::Power))?;
  assert_ne!(power_measure.key(), power.key(), "another measure is another artifact");

  Ok(())
}

#[test]
fn an_epoch_with_a_gap_is_nan_and_the_others_are_not() -> TestResult {
  let fixtures = shared(SHARED)?;
  let view = View::open(&fixtures.1, "dropouts")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  let frame = view.frame(&epochs, &Signal::default())?;
  let power = frame.band_power(&Bands::classic())?;

  // D02: a gap in its second trial. D03: in its first (one channel) and third (all of it). D01: none.
  let nan: Vec<bool> = frame
    .all()
    .iter()
    .map(|&row| power.of(row).is_some_and(|values| values.iter().all(|v| v.is_nan())))
    .collect();

  assert_eq!(nan, [false, false, false, false, true, false, true, false, true]);
  assert_eq!(power.report().missing, 3);

  Ok(())
}

#[test]
fn one_artifact_serves_every_fold_of_a_frame() -> TestResult {
  let (_root, store) = scratch(&[("cohort", testing::trial_cohort)])?;
  let view = View::open(&store, "cohort")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  let masks = view.masks(&epochs, EventKind::Trial)?;
  let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Trial))?;
  let frame = view.frame(&epochs, &Signal::default())?;

  let unfolded = frame.band_power(&Bands::classic())?;
  let first = frame.clone().fold(&masks, &splits, 0)?.band_power(&Bands::classic())?;
  let second = frame.fold(&masks, &splits, 1)?.band_power(&Bands::classic())?;

  assert_eq!((first.key(), second.key()), (unfolded.key(), unfolded.key()));
  assert_eq!((first.outcome(), second.outcome()), (Outcome::Hit, Outcome::Hit));

  Ok(())
}

#[test]
fn a_band_past_the_nyquist_frequency_is_refused_before_any_work() -> TestResult {
  let fixtures = shared(SHARED)?;
  let view = View::open(&fixtures.1, "dropouts")?;
  let frame = view.frame(&view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?, &Signal::default())?;

  // The fixture is at 100 Hz: 50 Hz is the highest frequency it holds.
  let refused = frame.band_power(&Bands::new(vec![Band::new("high", 40.0, 60.0)]));
  assert!(
    matches!(&refused, Err(ViewError::Request(why)) if why.contains("Nyquist")),
    "{refused:?}"
  );

  let empty = frame.band_power(&Bands::new(vec![]));
  assert!(
    matches!(&empty, Err(ViewError::Request(why)) if why.contains("no band")),
    "{empty:?}"
  );

  Ok(())
}

#[test]
fn values_are_gathered_in_the_order_a_batch_asks_for() -> TestResult {
  let fixtures = shared(SHARED)?;
  let view = View::open(&fixtures.1, "trials")?;
  let frame = view.frame(&view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?, &Signal::default())?;
  let power = frame.band_power(&Bands::classic())?;

  let rows = [frame.all()[3], frame.all()[0]];
  let mut gathered = vec![1.0];
  power.gather(&rows, &mut gathered)?;

  let width = power.width();
  assert_eq!(&gathered[..width], power.of(rows[0]).ok_or("held")?);
  assert_eq!(&gathered[width..], power.of(rows[1]).ok_or("held")?);

  assert!(power.gather(&[u32::MAX], &mut gathered).is_err() && gathered.is_empty());

  Ok(())
}

#[test]
fn band_power_is_the_same_bytes_on_one_thread_as_on_every_core() -> TestResult {
  let build = |threads: usize| -> Result<_, Box<dyn std::error::Error>> {
    // Spans of sentences, epochs of fixations, and resampling: a small dataset, so a debug build runs it quickly.
    let (_root, store) = scratch(&[("reading", testing::reading)])?;

    on_threads(threads, || -> Result<(), ViewError> {
      let view = View::open(&store, "reading")?;
      let epochs = view.epochs(&Epoch::new(EventKind::Fixation, "eeg"))?;
      view.frame(&epochs, &Signal::default())?.band_power(&Bands::classic())?;
      view
        .frame(&epochs, &Signal::default().rate(250.0))?
        .band_power(&Bands::classic())?;

      Ok(())
    })??;

    view_outputs(&store)
  };

  let alone = build(1)?;

  assert_eq!(alone.iter().filter(|(kind, _, _)| kind == "view.band_power").count(), 2);
  assert_eq!(alone, build(8)?);

  Ok(())
}

#[test]
#[expect(clippy::cast_precision_loss, reason = "row counts, far below 2^53")]
fn an_epoch_of_several_segments_is_the_row_weighted_mean_of_its_pieces_and_epochs_keep_their_order() -> TestResult {
  let (_root, store) = scratch(&[("reading", testing::reading)])?;
  let view = View::open(&store, "reading")?;

  // A fixated word's fixations are one epoch: its segments lie in more than one place of a span.
  let concat = view.epochs(&Epoch::new(EventKind::Fixation, "eeg").policy(Policy::Concat))?;
  let single = view.epochs(&Epoch::new(EventKind::Fixation, "eeg"))?;

  let signal = Signal::default();
  let (concat_frame, single_frame) = (view.frame(&concat, &signal)?, view.frame(&single, &signal)?);
  let (together, apart) = (
    concat_frame.band_power(&Bands::classic())?,
    single_frame.band_power(&Bands::classic())?,
  );

  assert_eq!(together.rows(), concat_frame.all());
  assert_eq!(together.values().len(), concat_frame.all().len() * together.width());
  assert_eq!(together.report().missing, 0);
  assert!(together.values().iter().all(|v| v.is_finite() && *v >= 0.0));

  // Each fixation alone: its values and its rows, found by the anchor's event.
  let mut pieces = std::collections::HashMap::new();

  for recording in single.recordings() {
    for epoch in 0..recording.len() {
      let segment = recording.segments_of(epoch)[0];
      let values = apart
        .of(u32::try_from(recording.row(epoch))?)
        .ok_or("a fixation's values")?;

      pieces.insert(
        (recording.position(), segment[the_view::segment::EVENT]),
        (values, segment[the_view::segment::ROWS]),
      );
    }
  }

  let mut several = 0;
  let mut previous = None;

  for recording in concat.recordings() {
    for epoch in 0..recording.len() {
      let row = u32::try_from(recording.row(epoch))?;
      let got = together.of(row).ok_or("an epoch's values")?;

      // Epochs are written in the frame's order: row after row.
      assert!(previous.is_none_or(|before| before < row), "epoch rows rise");
      previous = Some(row);

      let segments = recording.segments_of(epoch);
      several += usize::from(segments.len() > 1);

      let total: i64 = segments.iter().map(|segment| segment[the_view::segment::ROWS]).sum();

      for (at, &value) in got.iter().enumerate() {
        // Summed one fixation at a time, each weighted by its rows, then divided by the epoch's rows.
        let weighted: f64 = segments
          .iter()
          .map(|segment| {
            let (values, rows) = pieces[&(recording.position(), segment[the_view::segment::EVENT])];

            f64::from(values[at]) * rows as f64
          })
          .sum();

        let expected = weighted / total as f64;

        assert!(
          (f64::from(value) - expected).abs() <= 1e-4 * expected.abs().max(1e-12),
          "epoch row {row}, value {at}: {value} against {expected}"
        );
      }
    }
  }

  assert!(several > 0, "the fixture has an epoch of several segments");

  Ok(())
}

#[test]
#[expect(clippy::cast_precision_loss, reason = "channel numbers, far below 2^53")]
fn a_run_longer_than_a_block_keeps_every_trials_amplitude_across_the_blocks_edge_on_any_thread_count() -> TestResult {
  let build = |threads: usize| -> Result<_, Box<dyn std::error::Error>> {
    let (_root, store) = scratch(&[("long", testing::long_trials)])?;

    let power = on_threads(threads, || -> Result<_, ViewError> {
      let view = View::open(&store, "long")?;
      let frame = view.frame(&view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?, &Signal::default())?;
      let power = frame.band_power(&Bands::classic())?;

      Ok((frame.all().to_vec(), power.values().to_vec(), power.report().missing))
    })??;

    Ok(power)
  };

  let (rows, values, missing) = build(8)?;

  assert_eq!(missing, 1, "the trial across the gap");
  // Compared as bits: the trial across the gap is NaN, which equals nothing.
  let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
  let (alone_rows, alone, alone_missing) = build(1)?;

  assert_eq!(
    (&rows, bits(&values), missing),
    (&alone_rows, bits(&alone), alone_missing),
    "the same bytes on one thread"
  );

  // Four channels of five bands; alpha is the third. The filter's tail is 4,000 rows at 1 kHz with a 1 Hz edge: a
  // trial that near a run's own edge is damped by it, so only those farther in are held to the sine's amplitude.
  let (width, alpha, tail) = (4 * 5, 2, 4_000);
  let mut checked = 0;

  for (trial, values) in values.chunks_exact(width).enumerate() {
    let (start, end) = (trial * 1000 + 700, trial * 1000 + 1200);

    if start < testing::LONG_GAP + 10 && end > testing::LONG_GAP {
      assert!(
        values.iter().all(|value| value.is_nan()),
        "trial {trial} crosses the gap"
      );

      continue;
    }

    let near_gap = end + tail > testing::LONG_GAP && start < testing::LONG_GAP + 10 + tail;

    if start < tail || near_gap || end + tail > testing::LONG_ROWS {
      continue;
    }

    for channel in 0..4 {
      let (got, amplitude) = (f64::from(values[channel * 5 + alpha]), (channel + 1) as f64);

      assert!(
        (got - amplitude).abs() <= 1e-3 * amplitude,
        "trial {trial}, channel {channel}: {got} against {amplitude}"
      );
    }

    checked += 1;
  }

  assert!(checked > 70 && rows.len() == 99, "{checked} of {} trials", rows.len());

  Ok(())
}
