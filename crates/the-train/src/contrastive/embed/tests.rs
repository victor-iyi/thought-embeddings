//! Overlapped evaluation reads give the serial rows, bit for bit, and wait for a group only once the next is queued;
//! a batch packed ahead is the batch of its units.

use burn::module::Module;
use the_store::Cancel;
use the_view::Role;

use super::{Layout, embed_units, queue_units, serially};
use crate::contrastive::ContrastiveFit;
use crate::contrastive::state::tests::{RUNS, Result, built};

/// Units of the fold's training and validation readings: what a batch may hold.
fn readable(program: &ContrastiveFit) -> Vec<u32> {
  let readings = &program.scorer.readings;
  let mut rows = readings.with_role(Role::Train);
  rows.extend(readings.with_role(Role::Validation));
  rows.sort_unstable();

  rows.iter().map(|&row| readings.units[row]).collect()
}

/// The rows of `units`, `rows` readings a batch, overlapped or serial.
fn embedded(program: &mut ContrastiveFit, units: &[u32], rows: usize, serial: bool) -> Result<Vec<f32>> {
  let cancel = Cancel::new();
  let model = program.modules()?.0.valid();
  program.feed(&cancel)?;

  let feed = program.feed.as_mut().ok_or("the feed started")?;
  let mut layout = Layout {
    windowed: program.windowed.as_mut(),
    ladder: &program.options.ladder,
    seed: program.seed,
    compute: &program.compute,
  };
  let mut embed = || embed_units(&model, feed, &program.fit, &mut layout, units, rows, &cancel);

  Ok(if serial { serially(embed)? } else { embed()? })
}

#[test]
fn overlapped_evaluation_rows_equal_the_serial_rows() -> Result<()> {
  for run in RUNS {
    let mut built = built(run, Ok)?;
    let units = readable(&built.program);

    assert!(units.len() >= 33, "{}: {} readable units", run.0, units.len());

    for threads in [1, 0] {
      let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;

      // One job a pool, so one feed: a feed uploads on the thread that started it, here the worker the job runs on.
      let pairs = pool.install(|| -> Result<Vec<_>> {
        built.program.feed = None;

        [1, 16, 17, 33]
          .into_iter()
          .map(|count| {
            let units = &units[..count];

            Ok((
              count,
              embedded(&mut built.program, units, 1, false)?,
              embedded(&mut built.program, units, 1, true)?,
            ))
          })
          .collect()
      })?;
      let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();

      for (count, overlapped, serial) in pairs {
        assert!(!overlapped.is_empty(), "{}: {count} units embedded", run.0);
        assert_eq!(
          bits(&overlapped),
          bits(&serial),
          "{}: {count} units at {threads} threads",
          run.0
        );
      }
    }
  }

  Ok(())
}

#[test]
fn evaluation_resolves_each_group_after_the_next_is_queued() -> Result<()> {
  let mut built = built(RUNS[0], Ok)?;
  let units = readable(&built.program);
  let program = &mut built.program;
  let cancel = Cancel::new();
  let model = program.modules()?.0.valid();
  program.feed(&cancel)?;

  let feed = program.feed.as_mut().ok_or("the feed started")?;
  let mut layout = Layout {
    windowed: program.windowed.as_mut(),
    ladder: &program.options.ladder,
    seed: program.seed,
    compute: &program.compute,
  };

  // One batch a unit: 16 units are one group, 32 two, 33 three.
  for (count, groups) in [(16, 1), (32, 2), (33, 3)] {
    let before = ContrastiveFit::device_reads();
    let queued = queue_units(&model, feed, &program.fit, &mut layout, &units[..count], 1, &cancel)?;
    let while_queued = ContrastiveFit::device_reads() - before;
    queued.resolve()?;
    let resolved = ContrastiveFit::device_reads() - before;

    println!("{count} units: {while_queued} reads while queued, {resolved} once resolved");
    assert_eq!(
      while_queued,
      groups - 1,
      "{count} units: each group but the last read once the next is queued"
    );
    assert_eq!(resolved, groups, "{count} units: one read per group");
  }

  Ok(())
}

#[test]
fn a_queued_embedding_resolves_to_the_rows_embed_returns() -> Result<()> {
  let mut built = built(RUNS[1], Ok)?;
  let units = readable(&built.program);
  let rows = built.program.sampler.batch_size() as usize;
  let embedded = embedded(&mut built.program, &units, rows, false)?;

  let program = &mut built.program;
  let cancel = Cancel::new();
  let model = program.modules()?.0.valid();
  let feed = program.feed.as_mut().ok_or("the feed started")?;
  let mut layout = Layout {
    windowed: program.windowed.as_mut(),
    ladder: &program.options.ladder,
    seed: program.seed,
    compute: &program.compute,
  };
  let queued = queue_units(&model, feed, &program.fit, &mut layout, &units, rows, &cancel)?.resolve()?;

  assert_eq!(queued.len(), embedded.len());
  assert!(
    queued.iter().zip(&embedded).all(|(a, b)| a.to_bits() == b.to_bits()),
    "the same rows, bit for bit"
  );

  Ok(())
}

#[test]
fn a_batch_packed_ahead_is_the_batch_of_its_units() -> Result<()> {
  let mut built = built(RUNS[0], Ok)?;
  let units = readable(&built.program);
  let rows = built.program.sampler.batch_size() as usize;
  let program = &mut built.program;
  let cancel = Cancel::new();
  let model = program.modules()?.0.valid();
  program.feed(&cancel)?;

  let feed = program.feed.as_mut().ok_or("the feed started")?;
  let chunk = &units[..rows.min(units.len())];

  assert!(feed.take_ahead().is_err(), "nothing was packed ahead");

  feed.pack_ahead(chunk)?;
  let (ahead, ahead_plan) = feed.take_ahead()?;
  let (direct, direct_plan) = feed.batch_of(chunk)?;

  assert_eq!(*ahead_plan, *direct_plan, "the same plan");

  let mut layout = Layout {
    windowed: program.windowed.as_mut(),
    ladder: &program.options.ladder,
    seed: program.seed,
    compute: &program.compute,
  };
  let feed = program.feed.as_ref().ok_or("the feed started")?;
  let bits = |z: burn::tensor::Tensor<2>| -> Result<Vec<u32>> {
    let values = z
      .into_data()
      .convert::<f32>()
      .try_into_vec::<f32>()
      .map_err(|error| format!("{error:?}"))?;

    Ok(values.iter().map(|value| value.to_bits()).collect())
  };
  let mut encoded = |batch| {
    super::encode(
      &model,
      feed,
      (Some(batch), &direct_plan),
      &program.fit,
      &mut layout,
      the_nn::model::Mode::Evaluate,
    )
  };
  let ahead_rows = bits(encoded(&ahead)?)?;
  let direct_rows = bits(encoded(&direct)?)?;

  assert_eq!(ahead_rows, direct_rows, "the same rows, bit for bit");

  // A batch packed and never taken is taken back unused, and the feed goes on as before.
  let feed = program.feed.as_mut().ok_or("the feed started")?;
  feed.pack_ahead(chunk)?;
  feed.forget_ahead()?;

  assert!(feed.take_ahead().is_err(), "a forgotten batch is gone");

  Ok(())
}
