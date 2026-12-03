//! Frames, fits and packing over the synthetic datasets: packed samples against THE-IR bit for bit, references and
//! z-scores against f64 references, alignment's whitening, gaps, folds that type their fits, resampling, conditioning
//! (low-pass, demeaning, channels by kind), reuse, and the same bytes on one thread as on many.

pub mod common;

use common::{TestResult, on_threads, scratch, shared, view_outputs};
use the_ir::{Capability, EventKind};
use the_store::Outcome;
use the_view::{
  Basis, Batch, Channels, Epoch, Epochs, Fit, Frame, Per, Protocol, Reference, Role, Signal, Split, Transform, View,
  ViewError, segment, testing,
};

/// The datasets the read-only tests share.
const SHARED: &[(&str, common::Fixture)] = &[
  ("trials", testing::trials),
  ("cohort", testing::trial_cohort),
  ("dropouts", testing::dropouts),
  ("reading", testing::reading),
];

/// Trial epochs of `dataset`, its masks and LOSO split over trials, and the frame `signal` reads, in fold `fold`.
fn folded(view: &View, signal: &Signal, fold: usize) -> Result<(Epochs, Frame), ViewError> {
  let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  let masks = view.masks(&epochs, EventKind::Trial)?;
  let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Trial))?;
  let frame = view.frame(&epochs, signal)?.fold(&masks, &splits, fold)?;

  Ok((epochs, frame))
}

/// Epoch `row`'s raw samples, segment after segment, read straight from THE-IR.
fn raw(epochs: &Epochs, row: u32) -> Result<(Vec<f32>, usize), Box<dyn std::error::Error>> {
  let (recording, epoch) = epochs.at_row(row as usize).ok_or("a selected epoch")?;
  let mut values = Vec::new();

  for segment in recording.segments_of(epoch) {
    values.extend_from_slice(recording.samples(segment)?);
  }

  Ok((values, recording.channels()))
}

#[test]
fn a_native_frame_packs_every_epoch_bit_for_bit_as_the_ir_holds_it() -> TestResult {
  let fixtures = shared(SHARED)?;
  let view = View::open(&fixtures.1, "trials")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  let frame = view.frame(&epochs, &Signal::default())?;

  assert_eq!(
    (frame.channels().len(), frame.rate_hz(), frame.all().len()),
    (64, 1000.0, epochs.len())
  );
  assert!(
    frame.role(Role::Train).is_empty() && frame.fold_index().is_none(),
    "outside a fold"
  );

  let mut batch = Batch::default();
  frame.pack(frame.all(), None, &mut batch)?;

  assert_eq!(batch.len(), epochs.len());
  assert!(batch.valid().iter().all(|&v| v == 1));
  assert_eq!(batch.basis(), None);

  for (i, &row) in frame.all().iter().enumerate() {
    let (values, _) = raw(&epochs, row)?;

    assert_eq!(batch.epoch(i), values.as_slice(), "epoch row {row}");
    assert_eq!(frame.length(row), Some(values.len() / 64));
  }

  // Each trial is labelled: its text is its label's content id.
  let label = frame.text(frame.all()[0]).ok_or("a label")?;
  assert_eq!(
    view
      .dataset()
      .texts()
      .get(the_ir::ContentId(label))
      .map(|(_, text)| text),
    Some(testing::LABELS[0])
  );

  Ok(())
}

#[test]
fn references_subtract_what_an_f64_recomputation_subtracts() -> TestResult {
  let fixtures = shared(SHARED)?;
  let view = View::open(&fixtures.1, "trials")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;

  for reference in [Reference::Average, Reference::Channel("E8".into())] {
    let frame = view.frame(&epochs, &Signal::default().reference(reference.clone()))?;
    let rows = &frame.all()[..3];
    let mut batch = Batch::default();
    frame.pack(rows, None, &mut batch)?;

    for (i, &row) in rows.iter().enumerate() {
      let (values, width) = raw(&epochs, row)?;

      let expected: Vec<f32> = values
        .chunks_exact(width)
        .flat_map(|sample| {
          let shift = match &reference {
            Reference::Channel(_) => f64::from(sample[7]),
            _ => sample.iter().map(|&v| f64::from(v)).sum::<f64>() / 64.0,
          };

          #[expect(clippy::cast_possible_truncation, reason = "the kernel narrows the same way")]
          sample
            .iter()
            .map(move |&v| (f64::from(v) - shift) as f32)
            .collect::<Vec<_>>()
        })
        .collect();

      assert_eq!(batch.epoch(i), expected.as_slice(), "{reference:?}, epoch row {row}");
    }
  }

  let missing = view.frame(&epochs, &Signal::default().reference(Reference::Channel("Cz".into())));
  assert!(
    matches!(&missing, Err(ViewError::Request(why)) if why.contains("not among the kept")),
    "{missing:?}"
  );

  Ok(())
}

#[test]
#[expect(clippy::cast_precision_loss, reason = "counts of samples, far below 2^53")]
fn a_zscore_fits_the_training_epochs_as_an_f64_two_pass_does_and_standardises_them() -> TestResult {
  let fixtures = shared(SHARED)?;
  let view = View::open(&fixtures.1, "cohort")?;
  let (epochs, frame) = folded(&view, &Signal::default(), 0)?;
  let fitted = frame.fit(&Fit::zscore())?;

  assert_eq!((fitted.basis(), fitted.groups().len()), (Basis::TrainSplit, 1));

  // The reference: every training row, two passes in f64.
  let train = frame.role(Role::Train);
  let mut rows: Vec<Vec<f32>> = Vec::new();

  for &row in train {
    let (values, width) = raw(&epochs, row)?;
    rows.extend(values.chunks_exact(width).map(<[f32]>::to_vec));
  }

  let n = rows.len() as f64;

  for c in 0..64 {
    let mean = rows.iter().map(|r| f64::from(r[c])).sum::<f64>() / n;
    let variance = rows.iter().map(|r| (f64::from(r[c]) - mean).powi(2)).sum::<f64>() / n;

    let (shift, scale) = (f64::from(fitted.shift(0)[c]), f64::from(fitted.matrix(0)[c]));
    assert!(
      (shift - mean).abs() <= 1e-6 * mean.abs(),
      "channel {c}: mean {shift} against {mean}"
    );
    assert!(
      (scale - 1.0 / variance.sqrt()).abs() <= 1e-6 / variance.sqrt(),
      "channel {c}: scale"
    );
  }

  // Packed through the fit, the training rows have mean 0 and variance 1 per channel.
  let mut batch = Batch::default();
  frame.pack(train, Some(&fitted), &mut batch)?;

  assert_eq!(batch.basis(), Some(Basis::TrainSplit));

  for c in 0..64 {
    let values: Vec<f64> = batch
      .samples()
      .iter()
      .skip(c)
      .step_by(64)
      .map(|&v| f64::from(v))
      .collect();
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;

    assert!(
      mean.abs() < 1e-3 && (variance - 1.0).abs() < 1e-3,
      "channel {c}: {mean}, {variance}"
    );
  }

  Ok(())
}

#[test]
#[expect(clippy::cast_precision_loss, reason = "counts of rows and epochs, far below 2^53")]
fn alignment_per_subject_whitens_each_subjects_mean_covariance() -> TestResult {
  let fixtures = shared(SHARED)?;
  let view = View::open(&fixtures.1, "cohort")?;

  // The synthetic samples are a large per-row offset plus the channel number. The common average removes the offset,
  // leaving one direction per subject: well conditioned, so whitening must leave a projector of trace 1. (Without
  // the reference the second direction falls below the eigenvalue floor for the later subjects, by design.)
  let (_, frame) = folded(&view, &Signal::default().reference(Reference::Average), 0)?;
  let fitted = frame.fit(&Fit::euclidean(0.0))?;

  assert_eq!(
    (fitted.basis(), fitted.groups().len()),
    (Basis::Enrollment, 5),
    "every subject, held-out included"
  );

  for subject in 0..5_u32 {
    let rows: Vec<u32> = frame
      .all()
      .iter()
      .copied()
      .filter(|&row| frame.subject(row) == Some(subject))
      .collect();
    let mut batch = Batch::default();
    frame.pack(&rows, Some(&fitted), &mut batch)?;

    // The mean over epochs of each epoch's covariance, after alignment.
    let mut mean = vec![0.0_f64; 64 * 64];

    for i in 0..batch.len() {
      let epoch = batch.epoch(i);
      let length = (epoch.len() / 64) as f64;

      for sample in epoch.as_chunks::<64>().0 {
        for a in 0..64 {
          for b in 0..64 {
            mean[a * 64 + b] += f64::from(sample[a]) * f64::from(sample[b]) / length;
          }
        }
      }
    }

    for value in &mut mean {
      *value /= batch.len() as f64;
    }

    let trace: f64 = (0..64).map(|a| mean[a * 64 + a]).sum();
    assert!((trace - 1.0).abs() < 1e-4, "subject {subject}: trace {trace}");

    for a in 0..64 {
      for b in 0..64 {
        let squared: f64 = (0..64).map(|k| mean[a * 64 + k] * mean[k * 64 + b]).sum();
        assert!(
          (squared - mean[a * 64 + b]).abs() < 1e-4,
          "subject {subject}: ({a}, {b})"
        );
      }
    }
  }

  Ok(())
}

#[test]
fn rows_with_a_gap_read_zero_are_marked_and_are_skipped_by_fits() -> TestResult {
  let fixtures = shared(SHARED)?;
  let view = View::open(&fixtures.1, "dropouts")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  let frame = view.frame(&epochs, &Signal::default())?;

  let mut batch = Batch::default();
  frame.pack(frame.all(), None, &mut batch)?;

  // D02: row 25 (trial 1, row 5). D03: row 5 on one channel (trial 0), rows 40..60 (all of trial 2).
  let invalid: Vec<usize> = batch
    .valid()
    .iter()
    .enumerate()
    .filter(|&(_, &v)| v == 0)
    .map(|(at, _)| at)
    .collect();
  let mut expected = vec![60 + 25, 120 + 5];
  expected.extend(120 + 40..120 + 60);

  assert_eq!(invalid, expected);

  for &at in &invalid {
    assert!(
      batch.samples()[at * 2..at * 2 + 2].iter().all(|&v| v == 0.0),
      "row {at} reads zero"
    );
  }

  let fitted = frame.fit(&Fit::zscore())?;
  let report = &fitted.report().groups[0];

  assert_eq!(
    (fitted.basis(), report.skipped, report.rows),
    (Basis::Unsplit, 22, 180 - 22)
  );
  assert_eq!(report.epochs, 8, "trial 2 of D03 has no valid row");

  Ok(())
}

#[test]
fn a_fit_is_refused_in_any_frame_but_its_own_and_a_subject_not_fitted_is_refused() -> TestResult {
  let fixtures = shared(SHARED)?;
  let view = View::open(&fixtures.1, "cohort")?;
  let (_, first) = folded(&view, &Signal::default(), 0)?;
  let (_, second) = folded(&view, &Signal::default(), 1)?;
  let fitted = first.fit(&Fit::zscore())?;

  let mut batch = Batch::default();
  let refused = second.pack(second.role(Role::Train), Some(&fitted), &mut batch);

  assert!(matches!(refused, Err(ViewError::Frame { fitted: f, frame }) if f == first.id() && frame == second.id()));
  assert!(batch.is_empty(), "nothing packed");

  // Per subject on the training role only: the held-out subject has no parameters.
  let training = first.fit(&Fit::zscore().per_of(Per::Subject))?;
  let test = first.pack(first.role(Role::Test), Some(&training), &mut batch);

  assert!(
    matches!(&test, Err(ViewError::Request(why)) if why.contains("was not fitted")),
    "{test:?}"
  );

  let unknown = first.pack(&[u32::MAX], None, &mut batch);
  assert!(
    matches!(&unknown, Err(ViewError::Request(why)) if why.contains("not in the frame")),
    "{unknown:?}"
  );

  Ok(())
}

#[test]
fn a_fold_gives_each_epoch_the_role_and_stimulus_of_its_unit() -> TestResult {
  let fixtures = shared(SHARED)?;
  let view = View::open(&fixtures.1, "cohort")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  let masks = view.masks(&epochs, EventKind::Trial)?;
  let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Trial))?;
  let frame = view.frame(&epochs, &Signal::default())?.fold(&masks, &splits, 0)?;

  let members = splits.members(0);

  for role in Role::ALL {
    let mut expected: Vec<u32> = members
      .role(role)
      .iter()
      .flat_map(|&unit| {
        masks
          .epochs_of(unit as usize)
          .iter()
          .map(|&row| u32::try_from(row).unwrap_or(u32::MAX))
      })
      .collect();

    expected.sort_unstable();
    assert_eq!(frame.role(role), expected.as_slice(), "{role:?}");
  }

  let test = frame.role(Role::Test);
  let mut batch = Batch::default();
  frame.pack(test, None, &mut batch)?;

  let held_out = splits.folds()[0].held_out.clone();
  assert!(
    batch
      .subjects()
      .iter()
      .all(|&s| frame.subjects()[s as usize] == held_out)
  );
  assert!(batch.roles().iter().all(|&r| r == Role::Test as u8));
  assert!(batch.stimuli().iter().all(|&s| s != the_view::UNSET));

  // Masks over other epochs are refused.
  let other = view.epochs(&Epoch::new(EventKind::Trial, "eeg").onset(0, 100_000_000))?;
  let refused = view.frame(&other, &Signal::default())?.fold(&masks, &splits, 0);
  assert!(
    matches!(&refused, Err(ViewError::Request(why)) if why.contains("masks are over epochs")),
    "{refused:?}"
  );

  Ok(())
}

#[test]
fn resampling_maps_each_epoch_to_the_output_rows_its_instants_cover_and_is_built_once() -> TestResult {
  let (_root, store) = scratch(&[("trials", testing::trials)])?;
  let view = View::open(&store, "trials")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  let frame = view.frame(&epochs, &Signal::default().rate(250.0))?;

  assert_eq!(frame.rate_hz(), 250.0);

  for &row in frame.all() {
    let (recording, epoch) = epochs.at_row(row as usize).ok_or("selected")?;
    let segment = recording.segments_of(epoch)[0];
    let (start, rows) = (segment[segment::START], segment[segment::ROWS]);

    // The span starts at row 0; output row k is input instant 4 k.
    let expected = (start + rows).div_euclid(4) + i64::from((start + rows) % 4 != 0)
      - (start.div_euclid(4) + i64::from(start % 4 != 0));
    assert_eq!(frame.length(row), usize::try_from(expected).ok(), "epoch row {row}");
  }

  let mut batch = Batch::default();
  frame.pack(frame.all(), None, &mut batch)?;
  assert!(batch.valid().iter().all(|&v| v == 1));
  assert_eq!(batch.rate_hz(), 250.0);

  let resampled = |outputs: &[common::Output]| outputs.iter().filter(|(kind, _, _)| kind == "view.resampled").count();
  let before = view_outputs(&store)?;
  assert_eq!(resampled(&before), 3, "one per recording");

  let again = View::open(&store, "trials")?.frame(&epochs, &Signal::default().rate(250.0))?;
  assert_eq!(
    (again.id(), view_outputs(&store)?),
    (frame.id(), before),
    "built once, found after"
  );

  let unreachable = view.frame(&epochs, &Signal::default().rate(1.0e-4));
  assert!(
    matches!(&unreachable, Err(ViewError::Request(why)) if why.contains("millihertz")),
    "{unreachable:?}"
  );

  Ok(())
}

#[test]
fn every_onset_epoch_of_a_resampled_frame_has_one_length() -> TestResult {
  let fixtures = shared(SHARED)?;

  // Windows of 101 input rows whose starts fall at different phases of the ratio: trials at 1 kHz to 312.5 Hz (5 in
  // 16), fixations at 500 Hz to 250 Hz (1 in 2).
  for (id, anchor, (start_ns, end_ns), rate) in [
    ("trials", EventKind::Trial, (-1_000_000, 100_000_000), 312.5),
    ("reading", EventKind::Fixation, (-100_000_000, 102_000_000), 250.0),
  ] {
    let view = View::open(&fixtures.1, id)?;
    let epochs = view.epochs(&Epoch::new(anchor, "eeg").onset(start_ns, end_ns))?;

    let native = view.frame(&epochs, &Signal::default())?;
    let frame = view.frame(&epochs, &Signal::default().rate(rate))?;

    let lengths = |frame: &Frame| -> std::collections::BTreeSet<Option<usize>> {
      frame.all().iter().map(|&row| frame.length(row)).collect()
    };

    assert_eq!(
      lengths(&native),
      [Some(101)].into(),
      "{id}: one length at the native rate"
    );
    assert_eq!(
      lengths(&frame).len(),
      1,
      "{id}: one length at {rate} Hz: {:?}",
      lengths(&frame)
    );
    assert!(frame.all().len() > 2, "{id}: several epochs");

    let mut batch = Batch::default();
    frame.pack(frame.all(), None, &mut batch)?;

    assert!(
      batch.valid().iter().all(|&v| v == 1),
      "{id}: every epoch reads its rows"
    );
  }

  Ok(())
}

#[test]
fn a_gaze_frame_keeps_every_channel_of_its_stream() -> TestResult {
  let fixtures = shared(SHARED)?;
  let view = View::open(&fixtures.1, "reading")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Fixation, "gaze"))?;
  let frame = view.frame(&epochs, &Signal::default())?;

  let (recording, _) = epochs.epoch(0).ok_or("an epoch")?;
  let montage = &recording.recording().streams()[recording.recording().stream_index("gaze").ok_or("gaze")?]
    .meta
    .montage;
  let names: Vec<&str> = montage.channels.iter().map(|channel| channel.name.as_str()).collect();

  assert_eq!(frame.channels(), names.as_slice());

  Ok(())
}

#[test]
fn a_fit_is_built_once_and_a_reused_batch_packs_what_a_fresh_one_does() -> TestResult {
  let (_root, store) = scratch(&[("cohort", testing::trial_cohort)])?;
  let view = View::open(&store, "cohort")?;
  let (_, frame) = folded(&view, &Signal::default(), 0)?;

  let fit = Fit::new(
    Transform::Euclidean { shrinkage: 0.2 },
    &[Role::Train, Role::Validation],
    Per::Pool,
  );
  let first = frame.fit(&fit)?;
  let second = frame.fit(&fit)?;

  assert_eq!(
    (first.outcome(), second.outcome(), first.key()),
    (Outcome::Created, Outcome::Hit, second.key())
  );
  assert_eq!(first.basis(), Basis::TrainSplit);

  let (large, small) = (&frame.role(Role::Train)[..12], &frame.role(Role::Validation)[..3]);
  let mut reused = Batch::default();
  frame.pack(large, Some(&first), &mut reused)?;
  frame.pack(small, Some(&first), &mut reused)?;

  let mut fresh = Batch::default();
  frame.pack(small, Some(&first), &mut fresh)?;

  assert_eq!(reused.samples(), fresh.samples());
  assert_eq!((reused.offsets(), reused.epochs()), (fresh.offsets(), fresh.epochs()));

  let oversized = frame.fit(&Fit::new(
    Transform::Euclidean { shrinkage: 1.5 },
    &[Role::Train],
    Per::Pool,
  ));
  assert!(
    matches!(&oversized, Err(ViewError::Request(why)) if why.contains("shrinkage")),
    "{oversized:?}"
  );

  Ok(())
}

#[test]
fn fits_resampling_and_batches_are_the_same_bytes_on_one_thread_as_on_every_core() -> TestResult {
  // Every view artifact's content hash, and one packed batch, built in a fresh store on a pool of `threads`.
  let build = |threads: usize| -> Result<_, Box<dyn std::error::Error>> {
    let (_root, store) = scratch(&[("cohort", testing::trial_cohort)])?;

    let samples = on_threads(threads, || -> Result<Vec<f32>, ViewError> {
      let view = View::open(&store, "cohort")?;
      let signal = Signal::default().reference(Reference::Average).rate(400.0);
      let (_, frame) = folded(&view, &signal, 0)?;

      let zscore = frame.fit(&Fit::zscore())?;
      frame.fit(&Fit::euclidean(0.1))?;

      let mut batch = Batch::default();
      frame.pack(frame.role(Role::Train), Some(&zscore), &mut batch)?;

      Ok(batch.samples().to_vec())
    })??;

    Ok((view_outputs(&store)?, samples))
  };

  let (alone, packed) = build(1)?;

  assert!(
    alone.iter().any(|(kind, _, _)| kind == "view.fit") && alone.iter().any(|(kind, _, _)| kind == "view.resampled")
  );
  assert_eq!((alone, packed), build(8)?);

  Ok(())
}

#[test]
fn a_per_subject_alignment_is_one_artifact_for_every_fold_that_sees_the_same_epochs() -> TestResult {
  let (_root, store) = scratch(&[("cohort", testing::trial_cohort)])?;
  let view = View::open(&store, "cohort")?;
  let (_, first) = folded(&view, &Signal::default(), 0)?;
  let (_, second) = folded(&view, &Signal::default(), 1)?;

  // Leave one subject out gives every subject's epochs a role in every fold, so each subject's group is the same.
  let in_first = first.fit(&Fit::euclidean(0.0))?;
  let in_second = second.fit(&Fit::euclidean(0.0))?;

  assert_eq!(
    (in_first.outcome(), in_second.outcome()),
    (Outcome::Created, Outcome::Hit)
  );
  assert_eq!(in_first.key(), in_second.key());
  assert_eq!(
    (in_first.frame(), in_second.frame()),
    (first.id(), second.id()),
    "each still typed by its own frame"
  );

  // A pooled z-score sees each fold's own training epochs: two artifacts.
  assert_ne!(first.fit(&Fit::zscore())?.key(), second.fit(&Fit::zscore())?.key());

  Ok(())
}

#[test]
fn only_a_neural_stream_of_one_kind_and_unit_is_re_referenced() -> TestResult {
  let fixtures = shared(SHARED)?;
  let view = View::open(&fixtures.1, "reading")?;
  let gaze = view.epochs(&Epoch::new(EventKind::Fixation, "gaze"))?;
  let refused = view.frame(&gaze, &Signal::default().reference(Reference::Average));

  assert!(
    matches!(&refused, Err(ViewError::Request(why)) if why.contains("only a neural one")),
    "{refused:?}"
  );
  assert!(
    view.frame(&gaze, &Signal::default()).is_ok(),
    "read as it is, a gaze stream is fine"
  );

  Ok(())
}

/// A frame's channel count, and each epoch's samples.
type Read = (usize, Vec<Vec<f32>>);

/// Every epoch of the `tones` fixture read as `signal`: the frame's channel count, and each epoch's samples.
fn tones(store: &the_store::Store, signal: &Signal) -> Result<Read, Box<dyn std::error::Error>> {
  let view = View::open(store, "tones")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  let frame = view.frame(&epochs, signal)?;

  let mut batch = Batch::default();
  frame.pack(frame.all(), None, &mut batch)?;
  assert!(batch.valid().iter().all(|&v| v == 1));

  Ok((
    frame.channels().len(),
    (0..batch.len()).map(|i| batch.epoch(i).to_vec()).collect(),
  ))
}

/// The root mean square of channel `channel` of `epoch`, about its own mean.
fn rms(epoch: &[f32], width: usize, channel: usize) -> f64 {
  let values: Vec<f64> = epoch
    .iter()
    .skip(channel)
    .step_by(width)
    .map(|&v| f64::from(v))
    .collect();
  #[expect(clippy::cast_precision_loss, reason = "a few hundred rows")]
  let rows = values.len() as f64;
  let mean = values.iter().sum::<f64>() / rows;

  (values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / rows).sqrt()
}

#[test]
fn a_40_hz_low_pass_removes_a_60_hz_sine_and_keeps_a_10_hz_one_before_and_after_resampling() -> TestResult {
  let (_root, store) = scratch(&[("tones", testing::tones)])?;
  let sine = std::f64::consts::FRAC_1_SQRT_2;

  for rate in [None, Some(250.0)] {
    let plain = rate.map_or_else(Signal::default, |hz| Signal::default().rate(hz));

    let (width, unfiltered) = tones(&store, &plain)?;
    let (_, filtered) = tones(&store, &plain.clone().lowpass(40.0))?;
    assert_eq!(width, 3, "the EEG channels; the EOG one is not neural");

    for (raw, low) in unfiltered.iter().zip(&filtered) {
      assert!(
        rms(raw, width, 1) > 0.9 * sine,
        "{rate:?}: 60 Hz reads through without the low-pass"
      );
      assert!(
        rms(low, width, 1) < 0.01 * sine,
        "{rate:?}: 60 Hz is removed: {}",
        rms(low, width, 1)
      );
      assert!(
        (rms(low, width, 0) / sine - 1.0).abs() < 0.01,
        "{rate:?}: 10 Hz is kept: {}",
        rms(low, width, 0)
      );
      assert!(
        (rms(low, width, 2) / sine - 1.0).abs() < 0.01,
        "{rate:?}: the sum keeps its 10 Hz part alone"
      );
    }
  }

  // A low-pass the rate change already implies changes nothing and builds nothing new.
  let at_100 = Signal::default().rate(100.0);
  assert_eq!(tones(&store, &at_100)?, tones(&store, &at_100.clone().lowpass(60.0))?);

  let refused = View::open(&store, "tones")?.frame(
    &View::open(&store, "tones")?.epochs(&Epoch::new(EventKind::Trial, "eeg"))?,
    &Signal::default().lowpass(-1.0),
  );
  assert!(
    matches!(&refused, Err(ViewError::Request(why)) if why.contains("low-pass")),
    "{refused:?}"
  );

  Ok(())
}

#[test]
fn demeaned_epochs_have_zero_mean_on_every_channel() -> TestResult {
  let (_root, store) = scratch(&[("tones", testing::tones)])?;
  let mean = |epoch: &[f32], width: usize, channel: usize| -> f64 {
    let values: Vec<f64> = epoch
      .iter()
      .skip(channel)
      .step_by(width)
      .map(|&v| f64::from(v))
      .collect();
    #[expect(clippy::cast_precision_loss, reason = "a few hundred rows")]
    let rows = values.len() as f64;

    values.iter().sum::<f64>() / rows
  };

  let (width, raw) = tones(&store, &Signal::default())?;
  let (_, centred) = tones(&store, &Signal::default().demean(true))?;

  for (raw, centred) in raw.iter().zip(&centred) {
    for channel in 0..width {
      assert!((mean(raw, width, channel) - f64::from(testing::TONES_OFFSET)).abs() < 1e-3);
      assert!(
        mean(centred, width, channel).abs() < 1e-5,
        "{}",
        mean(centred, width, channel)
      );
      assert!(
        (rms(raw, width, channel) - rms(centred, width, channel)).abs() < 1e-5,
        "only the mean moves"
      );
    }
  }

  Ok(())
}

#[test]
fn an_eog_frame_keeps_only_the_eog_channels_and_the_index_says_the_dataset_has_them() -> TestResult {
  let (_root, store) = scratch(&[("tones", testing::tones), ("trials", testing::trials)])?;
  let view = View::open(&store, "tones")?;

  assert!(view.dataset().index().has(Capability::ChannelsEog));
  assert!(
    !View::open(&store, "trials")?
      .dataset()
      .index()
      .has(Capability::ChannelsEog)
  );

  let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  let frame = view.frame(&epochs, &Signal::default().channels(Channels::Eog))?;
  assert_eq!(frame.channels(), ["O1"]);

  let (width, eog) = tones(&store, &Signal::default().channels(Channels::Eog))?;
  assert_eq!(width, 1);
  assert!(rms(&eog[0], 1, 0) > 0.5, "the 1 Hz EOG sine, not a flat channel");

  Ok(())
}
