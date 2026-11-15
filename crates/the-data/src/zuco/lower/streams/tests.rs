//! Unit tests of the stream writers' parts: the batches doubles are converted in, the runs appended from them, and
//! the scan of the eye-tracking time column.

use the_adapter::samples::to_f32_le;

use super::*;
use crate::support::{TestResult, fired, pool};

#[test]
fn batches_take_whole_runs_up_to_the_limit_and_a_longer_run_alone() {
  assert_eq!(batches(&[], 10), [] as [Range<usize>; 0]);
  assert_eq!(batches(&[3, 3, 3], 10), vec![0..3], "nine values fit one batch");

  assert_eq!(
    batches(&[4, 4, 4], 10),
    [0..2, 2..3],
    "the third run would pass the limit"
  );

  assert_eq!(
    batches(&[25, 1, 1, 30, 2], 10),
    [0..1, 1..3, 3..4, 4..5],
    "a long run is a batch alone"
  );

  assert_eq!(
    batches(&[5, 5, 5, 5], 10),
    [0..2, 2..4],
    "a batch may hold exactly the limit"
  );

  assert_eq!(
    batches(&[0, 0, 7], 0),
    [0..2, 2..3],
    "empty runs share a batch even at a limit of zero"
  );

  // Every run is in exactly one batch, in order, whatever the limit.
  let lengths = [9, 1, 12, 3, 3, 3, 40, 2];

  for limit in 0..50 {
    let planned = batches(&lengths, limit);
    let runs: Vec<usize> = planned.iter().flat_map(Clone::clone).collect();

    assert_eq!(runs, (0..lengths.len()).collect::<Vec<_>>(), "limit {limit}");

    for batch in planned {
      let held: usize = lengths[batch.clone()].iter().sum();

      assert!(
        held <= limit || batch.len() == 1,
        "limit {limit}: {batch:?} holds {held}"
      );
    }
  }
}

/// A recording writer in `dir` with one stream of one channel.
fn one_channel(dir: &std::path::Path) -> Result<(RecordingWriter, StreamId), the_ir::IrError> {
  let id = the_ir::RecordingId {
    dataset: "demo".to_owned(),
    subject: "S1".to_owned(),
    session: None,
    task: "T".to_owned(),
    run: None,
    aggregate: false,
  };

  let provenance = the_ir::Provenance {
    adapter: "test".to_owned(),
    adapter_version: 1,
    source: "memory".to_owned(),
    omissions: vec![],
    notes: vec![],
  };

  let montage = the_ir::Montage {
    name: "one".to_owned(),
    frame: None,
    provenance: None,
    positions_source: "none".to_owned(),
    reference: None,
    channels: vec![the_ir::Channel {
      name: "Cz".to_owned(),
      kind: the_ir::ChannelKind::Eeg,
      unit: the_ir::Unit::Microvolt,
      position: None,
      orientation: None,
      status: the_ir::ChannelStatus::Good,
    }],
  };

  let mut writer = RecordingWriter::create(dir, id, the_ir::SignalForm::Continuous, provenance, vec![])?;
  let stream = writer.add_stream("eeg", StreamKind::Neural, 500.0, "test", montage)?;

  Ok((writer, stream))
}

#[test]
fn runs_converted_in_small_batches_on_any_pool_are_the_spans_the_shared_conversion_gives() -> TestResult {
  // Runs of doubles that are no f32 (so rounding shows), one of them longer than a task and than every batch.
  let lengths = [3, 1, 4, TASK_VALUES * 2 + 17, 2, 5, 5, 1];
  let mut next = 0.1_f64;

  let runs: Vec<Vec<u8>> = lengths
    .iter()
    .map(|&length| {
      (0..length)
        .flat_map(|_| {
          next = next * 1.000_000_3 + 0.7;
          next.to_le_bytes()
        })
        .collect()
    })
    .collect();

  let borrowed: Vec<&[u8]> = runs.iter().map(Vec::as_slice).collect();

  for threads in [1, 4] {
    for limit in [0, 5, 9, usize::MAX] {
      let work = tempfile::tempdir()?;
      let (mut writer, stream) = one_channel(work.path())?;
      let mut scratch = Vec::new();

      let spans = pool(threads)?.install(|| {
        append_runs(
          &mut writer,
          stream,
          &borrowed,
          Precision::Double,
          (&mut scratch, limit),
          &Cancel::new(),
        )
      })?;

      // The buffer holds one batch: at most `limit` values, or the longest run when that is longer.
      let longest = lengths.iter().copied().max().unwrap_or(0);

      assert!(
        scratch.len() <= limit.max(longest),
        "{threads} threads, limit {limit}: {} values held",
        scratch.len()
      );

      writer.finish()?;

      let recording = the_ir::Recording::open(work.path())?;
      let mut expected = Vec::new();

      assert_eq!(spans.len(), runs.len());

      for (span, run) in spans.iter().zip(&runs) {
        to_f32_le(run, Precision::Double, &mut expected);

        let written = recording.span_samples(0, span.0)?;

        assert!(
          written.len() == expected.len() && written.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits()),
          "{threads} threads, limit {limit}, span {}",
          span.0
        );
      }
    }
  }

  Ok(())
}

#[test]
fn single_precision_runs_are_appended_from_where_they_lie_bit_for_bit() -> TestResult {
  // Singles as a mapped column holds them: aligned for `f32`. A NaN's payload and a signed zero must survive.
  let runs: [Vec<f32>; 3] = [
    vec![0.5, -0.0, f32::from_bits(0x7fc0_1234)],
    vec![1.25; TASK_VALUES + 3],
    vec![f32::MIN_POSITIVE],
  ];

  let borrowed: Vec<&[u8]> = runs.iter().map(|run| bytemuck::cast_slice(run.as_slice())).collect();

  let work = tempfile::tempdir()?;
  let (mut writer, stream) = one_channel(work.path())?;
  let mut scratch = Vec::new();

  let spans = append_runs(
    &mut writer,
    stream,
    &borrowed,
    Precision::Single,
    (&mut scratch, 4),
    &Cancel::new(),
  )?;

  assert!(
    scratch.is_empty(),
    "no aligned run was copied: {} values held",
    scratch.len()
  );

  writer.finish()?;

  let recording = the_ir::Recording::open(work.path())?;

  assert_eq!(spans.len(), runs.len());

  for (span, run) in spans.iter().zip(&runs) {
    let written = recording.span_samples(0, span.0)?;

    assert!(
      written.len() == run.len() && written.iter().zip(run).all(|(a, b)| a.to_bits() == b.to_bits()),
      "span {}",
      span.0
    );
  }

  // A run that does not start on an `f32` boundary is copied through the scratch buffer, to the same bits.
  let mut shifted = vec![0_u8];
  shifted.extend_from_slice(bytemuck::cast_slice(&[2.5_f32, -7.0]));

  let work = tempfile::tempdir()?;
  let (mut writer, stream) = one_channel(work.path())?;

  let spans = append_runs(
    &mut writer,
    stream,
    &[&shifted[1..]],
    Precision::Single,
    (&mut scratch, 4),
    &Cancel::new(),
  )?;

  writer.finish()?;

  assert_eq!(scratch, [2.5, -7.0]);
  assert_eq!(
    the_ir::Recording::open(work.path())?.span_samples(0, spans[0].0)?,
    [2.5, -7.0]
  );

  Ok(())
}

#[test]
fn a_fired_cancel_stops_single_precision_runs_before_the_first_is_appended() -> TestResult {
  let work = tempfile::tempdir()?;
  let (mut writer, stream) = one_channel(work.path())?;
  let run = 1.5_f32.to_le_bytes();

  let stopped = append_runs(
    &mut writer,
    stream,
    &[&run],
    Precision::Single,
    (&mut Vec::new(), BATCH_VALUES),
    &fired(),
  );

  assert!(stopped.is_err_and(|error| error.is_cancelled()));

  Ok(())
}

#[test]
fn a_fired_cancel_stops_the_conversion_before_its_first_batch() -> TestResult {
  let work = tempfile::tempdir()?;
  let (mut writer, stream) = one_channel(work.path())?;
  let run = 1.5_f64.to_le_bytes();

  let stopped = append_runs(
    &mut writer,
    stream,
    &[&run],
    Precision::Double,
    (&mut Vec::new(), BATCH_VALUES),
    &fired(),
  );

  assert!(stopped.is_err_and(|error| error.is_cancelled()));

  Ok(())
}

#[test]
fn the_steps_of_a_segment_are_measured_at_full_precision_and_the_loss_counts_times_that_round() {
  // Three samples of (time, x, y, pupil) as doubles: 0.1 is no f32, 2.0 and 4.5 are.
  let rows = [[0.1_f64, 1.0, 2.0, 3.0], [2.0, 1.0, 2.0, 3.0], [4.5, 1.0, 2.0, 3.0]];
  let bytes: Vec<u8> = rows.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
  let mut steps = [0.0; 2];

  let loss = time_steps(&bytes, Precision::Double, &mut steps);

  assert_eq!(steps, [2.0 - 0.1, 2.5]);
  assert_eq!(loss.changed, 1, "only 0.1 changes when rounded");
  assert!(loss.max_abs > 0.0);

  let singles: Vec<u8> = [[1.0_f32, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]]
    .iter()
    .flatten()
    .flat_map(|v| v.to_le_bytes())
    .collect();

  let mut step = [0.0; 1];

  assert_eq!(
    time_steps(&singles, Precision::Single, &mut step),
    RoundingLoss::default()
  );

  assert_eq!(step, [2.0]);
}

#[test]
fn a_segments_loss_is_the_loss_of_its_times_taken_one_by_one_whatever_its_length() {
  use the_adapter::samples::rounding_loss;

  // Lengths on both sides of every block the column scan works in, with times that round and times that do not.
  for samples in [0_u32, 1, 2, 7, 8, 9, 31, 64, 257] {
    let rows: Vec<[f64; ET_CHANNELS]> = (0..samples)
      .map(|n| {
        [
          f64::from(n) * 2.000_000_1 + 0.1 * f64::from(n % 3),
          0.1,
          1e300,
          f64::NAN,
        ]
      })
      .collect();

    let bytes: Vec<u8> = rows.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    let mut steps = vec![0.0; rows.len().saturating_sub(1)];
    let loss = time_steps(&bytes, Precision::Double, &mut steps);

    let mut one_by_one = RoundingLoss::default();

    for row in &rows {
      let rounded = rounding_loss(&row[0].to_le_bytes());
      one_by_one.changed += rounded.changed;
      one_by_one.max_abs = one_by_one.max_abs.max(rounded.max_abs);
    }

    assert_eq!(loss, one_by_one, "{samples} samples: only the time column is scanned");

    let expected: Vec<f64> = rows.windows(2).map(|pair| pair[1][0] - pair[0][0]).collect();

    assert_eq!(steps, expected, "{samples} samples");
  }
}

#[test]
fn a_batch_is_sized_by_the_pool_that_converts_it_and_never_above_its_cap() -> TestResult {
  let on = |threads: usize| -> Result<usize, rayon::ThreadPoolBuildError> {
    Ok(
      rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?
        .install(batch_values),
    )
  };

  // One thread: a few tasks, an eighth of the cap, so a unit lowered on its own thread holds 1 MiB and not 8.
  assert_eq!(on(1)?, TASKS_PER_THREAD * TASK_VALUES);
  assert_eq!(on(1)? * 8, BATCH_VALUES);
  assert_eq!(on(2)?, 2 * TASKS_PER_THREAD * TASK_VALUES);

  // Enough threads to reach the cap, and more: the batch stops growing.
  assert_eq!(on(8)?, BATCH_VALUES);
  assert_eq!(on(32)?, BATCH_VALUES);

  Ok(())
}
