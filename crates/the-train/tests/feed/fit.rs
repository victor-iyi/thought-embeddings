//! Both feeds equal `pack` with the fit after `FitOp`, a clamped fit included, and a bad channel reads zero through
//! the fit tables.

use std::sync::Arc;

use burn::tensor::Tensor;
use the_nn::batch::{FitOp, Tile};
use the_store::Store;
use the_train::feed::{Feed, FeedMode, FeedSource, LEAD, Ladder, MaskSource, fit_classes};
use the_train::testing::flex_compute;
use the_view::{Batch, Epoch, Fit, Policy, Signal, View, testing};

use super::support::{Fixture, Result, bands, count, epoch, fit_error, floats, folded, ir, options};

#[test]
fn both_feeds_equal_pack_with_the_fit_after_fit_op() -> Result<()> {
  let cases = [
    (Fixture::Readers, Fit::zscore()),
    (Fixture::Readers, Fit::euclidean(0.1)),
    (Fixture::Reading, Fit::zscore()),
    (Fixture::Trials, Fit::zscore()),
  ];

  for (fixture, fit) in cases {
    let folded = folded(fixture, Some(fit.clone()))?;
    let fitted = folded.fitted.clone().ok_or("a fit")?;
    let sampler = bands(&folded.train)?;

    for mode in [FeedMode::Resident, FeedMode::Stream] {
      let source = FeedSource::new(Arc::clone(&folded.train), Some(&fitted))?;
      let op = FitOp::new(source.fit_tables(), flex_compute()?)?;
      let mut feed = Feed::start(
        source,
        Arc::clone(&sampler),
        (0, 0),
        &options(mode, MaskSource::Device),
        flex_compute()?,
      )?;
      let mut worst = 0.0_f64;

      for (batch, plan) in epoch(&mut feed)? {
        for (tile, device) in plan.tiles.iter().zip(&batch.tiles) {
          worst = worst.max(fit_error(&folded.frame, &fitted, &op, device, &tile.epochs)?);
        }
      }

      eprintln!(
        "{fixture:?} {:?} {mode:?}: largest relative error {worst:e}",
        fit.transform()
      );

      // Measured on Flex: 0 for the z-score (the same f32 operations in the same order) and 3.6e-7 for the
      // alignment, whose matrix product sums in another order than the view's.
      assert!(worst <= 1e-6, "{fixture:?} {mode:?}: {worst:e}");
    }
  }

  Ok(())
}

#[test]
fn a_clamped_fit_holds_the_same_values_on_the_device_as_in_pack() -> Result<()> {
  let folded = folded(Fixture::Readers, Some(Fit::zscore()))?;
  // Tight enough that many samples of the fixture sit outside it, so the clamp is exercised, not skipped.
  let limit = 0.5_f32;
  let fitted = folded.fitted.clone().ok_or("a fit")?.with_clamp(limit)?;
  let sampler = bands(&folded.train)?;

  for mode in [FeedMode::Resident, FeedMode::Stream] {
    let source = FeedSource::new(Arc::clone(&folded.train), Some(&fitted))?;

    assert_eq!(source.fit_tables().clamp, Some(limit), "the tables carry the clamp");

    let op = FitOp::new(source.fit_tables(), flex_compute()?)?;
    let mut feed = Feed::start(
      source,
      Arc::clone(&sampler),
      (0, 0),
      &options(mode, MaskSource::Device),
      flex_compute()?,
    )?;
    let (mut worst, mut held) = (0.0_f64, 0_usize);

    for (batch, plan) in epoch(&mut feed)? {
      for (tile, device) in plan.tiles.iter().zip(&batch.tiles) {
        worst = worst.max(fit_error(&folded.frame, &fitted, &op, device, &tile.epochs)?);

        let values = floats(op.forward(device))?;

        assert!(
          values.iter().all(|value| value.abs() <= limit),
          "{mode:?}: a value escapes the clamp"
        );
        held += values
          .iter()
          .filter(|value| value.abs().to_bits() == limit.to_bits())
          .count();
      }
    }

    assert!(held > 0, "{mode:?}: the clamp never bit");
    assert!(worst <= 1e-6, "{mode:?}: {worst:e}");
  }

  Ok(())
}

#[test]
fn a_bad_channel_reads_zero_through_the_fit_tables() -> Result<()> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  testing::bad_channel(&store, "data")?;

  let view = View::open(&store, "data")?;
  let stream = view.stream(ir("neural")?)?.to_owned();
  let epochs = view.epochs(&Epoch::new(ir("fixation")?, stream).policy(Policy::Largest))?;
  let frame = view.frame(&epochs, &Signal::default())?;
  let fitted = frame.fit(&Fit::zscore())?;
  let rows: Vec<u32> = frame
    .all()
    .iter()
    .copied()
    .filter(|&row| frame.lengths()[row as usize] > 0)
    .collect();
  let classes = fit_classes(&frame, &rows, Some(&fitted))?;
  let channels = frame.channels().len();

  // Two recordings; the second has one bad channel, and only there does the good table hold a zero.
  assert_eq!(classes.tables.recordings(), 2);
  assert!(classes.tables.good[..channels].iter().all(|&flag| flag == 1));
  assert_eq!(
    classes.tables.good[channels..]
      .iter()
      .map(|&flag| usize::from(flag == 0))
      .sum::<usize>(),
    1
  );

  // One window per epoch, laid out as the feed lays a tile, through `FitOp`, against `pack` with the fit.
  let mut batch = Batch::default();
  frame.pack(&rows, None, &mut batch)?;

  let longest = rows
    .iter()
    .map(|&row| frame.lengths()[row as usize] as usize)
    .max()
    .unwrap_or(0);
  let tokens = Ladder::tokens_of(count(longest)?) as usize;
  let length = Tile::samples_for(tokens);
  let mut samples = vec![0.0_f32; rows.len() * length * channels];
  let mut valid = vec![false; rows.len() * length];

  for at in 0..rows.len() {
    let epoch = batch.epoch(at);
    let first = usize::try_from(batch.offsets()[at])?;
    let len = epoch.len() / channels;

    samples[(at * length + LEAD) * channels..(at * length + LEAD + len) * channels].copy_from_slice(epoch);

    for (flag, &recorded) in valid[at * length + LEAD..at * length + LEAD + len]
      .iter_mut()
      .zip(&batch.valid()[first..])
    {
      *flag = recorded == 1;
    }
  }

  let device = flex_compute()?.device();
  let tile = Tile {
    samples: Tensor::from_data(
      burn::tensor::TensorData::new(samples, [rows.len(), length, channels]),
      device,
    ),
    valid: Tensor::from_data(burn::tensor::TensorData::new(valid, [rows.len(), length]), device),
    class: Tensor::from_data(
      burn::tensor::TensorData::new(
        rows
          .iter()
          .map(|&row| i32::from(classes.class_of[row as usize]))
          .collect::<Vec<i32>>(),
        [rows.len()],
      ),
      device,
    ),
    keys: the_nn::dropout::upload_keys(&rows, device),
    tokens,
    windows: rows.len(),
  };
  let op = FitOp::new(&classes.tables, flex_compute()?)?;
  let worst = fit_error(&frame, &fitted, &op, &tile, &rows)?;

  eprintln!("bad_channel z-score: largest relative error {worst:e}");
  assert!(worst <= 1e-6, "{worst:e}");

  Ok(())
}
