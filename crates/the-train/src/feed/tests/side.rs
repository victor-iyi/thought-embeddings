//! The packed side table: every tensor cut from it equals the one its own upload made, and a step makes one upload.

use std::sync::Arc;

use burn::tensor::{Tensor, TensorData};
use the_nn::batch::DeviceBatch;
use the_nn::dropout::{Group, MaskSource as DeviceMasks};
use the_store::Cancel;

use super::reference::upload;
use super::support::{FIXTURES, Fixture, Folded, Result, SEED, epoch, folded, options, same};
use crate::feed::assemble::Samples;
use crate::feed::host::HostStep;
use crate::feed::{Feed, FeedMode, FeedOptions, MaskSource, StepPlan};
use crate::objective::StepMasks;
use crate::sampler::{EpochPlan, Sampler};
use crate::testing::test_compute;

/// The text width of the table [`StepMasks::texts`] reads in these tests.
const TEXT_DIM: usize = 4;

/// The options of a feed that builds its loss masks.
fn with_masks(mode: FeedMode, masks: MaskSource) -> FeedOptions {
  FeedOptions {
    step_masks: true,
    ..options(mode, masks)
  }
}

/// The batch `plan` uploads as the feed did before its side table, packed and masked on this thread.
fn reference(feed: &Feed, plan: &StepPlan, masks: MaskSource) -> Result<(DeviceBatch, Vec<(Group, u32)>)> {
  let compute = test_compute()?;
  let frame = feed.source().frame();
  let mut step = HostStep::new(0);

  if feed.arena().is_none() {
    step.pack(frame, plan, &Cancel::new())?;
  }

  let host = masks == MaskSource::Host;

  if host {
    step.masks(super::support::sites().as_ref(), plan, SEED);
  }

  let sites: Vec<(Group, u32)> = step
    .masks
    .masks_mut()
    .iter()
    .map(|mask| (mask.group, mask.site))
    .collect();
  let HostStep { tiles, masks, .. } = &mut step;
  let samples = match feed.arena() {
    Some(arena) => Samples::Resident(arena),
    None => Samples::Stream(tiles),
  };
  let batch = upload(
    plan,
    samples,
    host.then_some(masks),
    (SEED, frame.channels().len()),
    &compute,
  )?;

  Ok((batch, sites))
}

/// Asserts that `found` holds every tensor and size `wanted` does, its host masks at `sites` included.
pub(super) fn same_batch(what: &str, found: DeviceBatch, wanted: DeviceBatch, sites: &[(Group, u32)]) {
  assert_eq!(found.tiles.len(), wanted.tiles.len(), "{what}: tiles");
  assert_eq!(
    (found.rows, found.words, found.update, found.seed),
    (wanted.rows, wanted.words, wanted.update, wanted.seed),
    "{what}: sizes, update and seed"
  );

  match (&found.masks, &wanted.masks) {
    (DeviceMasks::Host(found), DeviceMasks::Host(wanted)) => {
      assert_eq!(found.len(), wanted.len(), "{what}: host masks");

      for &(group, site) in sites {
        match (found.get(group, site), wanted.get(group, site)) {
          (Some(a), Some(b)) => same(&format!("{what}: mask {group:?} {site}"), a.clone(), b.clone()),
          _ => panic!("{what}: mask {group:?} {site} is missing"),
        }
      }
    }
    (DeviceMasks::Device, DeviceMasks::Device) => {}
    _ => panic!("{what}: one batch has host masks and the other none"),
  }

  for (index, (a, b)) in found.tiles.into_iter().zip(wanted.tiles).enumerate() {
    assert_eq!(
      (a.tokens, a.windows),
      (b.tokens, b.windows),
      "{what}: tile {index}'s shape"
    );
    same(&format!("{what}: tile {index}'s samples"), a.samples, b.samples);
    same(&format!("{what}: tile {index}'s validity"), a.valid, b.valid);
    same(&format!("{what}: tile {index}'s classes"), a.class, b.class);
    same(&format!("{what}: tile {index}'s keys"), a.keys, b.keys);
  }

  same(&format!("{what}: places"), found.place, wanted.place);
  same(&format!("{what}: word mask"), found.word_mask, wanted.word_mask);
  same(&format!("{what}: keys"), found.keys, wanted.keys);
}

/// Asserts that `found` holds every tensor and count `wanted` does, the texts it selects from a table included.
fn same_masks(what: &str, found: &StepMasks, wanted: &StepMasks) -> Result<()> {
  assert_eq!(
    (
      found.rows,
      found.texts,
      found.anchors,
      found.short_band,
      &found.text_rows
    ),
    (
      wanted.rows,
      wanted.texts,
      wanted.anchors,
      wanted.short_band,
      &wanted.text_rows
    ),
    "{what}: counts"
  );

  same(&format!("{what}: keep"), found.keep.clone(), wanted.keep.clone());
  same(&format!("{what}: offset"), found.offset.clone(), wanted.offset.clone());
  same(&format!("{what}: own"), found.own.clone(), wanted.own.clone());
  same(&format!("{what}: rival"), found.rival.clone(), wanted.rival.clone());
  same(&format!("{what}: real"), found.real.clone(), wanted.real.clone());
  same(&format!("{what}: weight"), found.weight.clone(), wanted.weight.clone());
  same(
    &format!("{what}: readers"),
    found.readers.clone(),
    wanted.readers.clone(),
  );

  let rows = found.text_rows.iter().max().map_or(1, |&row| row as usize + 1);
  #[expect(clippy::cast_precision_loss, reason = "a small index")]
  let values: Vec<f32> = (0..rows * TEXT_DIM).map(|index| index as f32 * 0.5).collect();
  let table = Tensor::<2>::from_data(TensorData::new(values, [rows, TEXT_DIM]), test_compute()?.device());

  same(&format!("{what}: texts"), found.texts(&table), wanted.texts(&table));

  Ok(())
}

#[test]
fn the_packed_side_table_equals_the_separate_uploads() -> Result<()> {
  let compute = test_compute()?;

  for fixture in FIXTURES {
    for mode in [FeedMode::Stream, FeedMode::Resident] {
      for masks in [MaskSource::Host, MaskSource::Device] {
        let Folded { source, sampler, .. } = folded(fixture)?;
        let mut feed = Feed::start(source, sampler, (0, 0), &with_masks(mode, masks), &compute)?;
        let steps = epoch(&mut feed)?;

        assert!(!steps.is_empty(), "{fixture:?} {mode:?} {masks:?}: the epoch has steps");

        for (index, step) in steps.into_iter().enumerate() {
          let what = format!("{fixture:?} {mode:?} {masks:?} step {index}");
          let (wanted, sites) = reference(&feed, &step.plan, masks)?;
          let found = step.batch.ok_or("a whole step has its batch")?;
          let step_masks = step.masks.ok_or("a feed that builds masks hands them out")?;

          assert!(step.chunks.is_empty(), "{what}: a whole step has no chunks");
          same_batch(&what, found, wanted, &sites);
          same_masks(&what, &step_masks, &StepMasks::new(&step.plan, compute.device())?)?;
        }
      }
    }
  }

  Ok(())
}

#[test]
fn a_feed_that_only_plans_hands_out_the_windowed_models_masks() -> Result<()> {
  let compute = test_compute()?;

  for fixture in FIXTURES {
    let Folded { source, sampler, .. } = folded(fixture)?;
    let options = FeedOptions {
      plan_only: true,
      ..with_masks(FeedMode::Stream, MaskSource::Device)
    };
    let mut feed = Feed::start(source, sampler, (0, 0), &options, &compute)?;

    for (index, step) in epoch(&mut feed)?.into_iter().enumerate() {
      let what = format!("{fixture:?} planned step {index}");
      let masks = step.masks.ok_or("a feed that builds masks hands them out")?;

      assert!(
        step.batch.is_none() && step.chunks.is_empty(),
        "{what}: nothing is packed"
      );
      same_masks(&what, &masks, &StepMasks::new(&step.plan, compute.device())?)?;
    }
  }

  Ok(())
}

#[test]
fn a_step_makes_one_side_upload() -> Result<()> {
  let compute = test_compute()?;

  for fixture in FIXTURES {
    for mode in [FeedMode::Stream, FeedMode::Resident] {
      let Folded { source, sampler, .. } = folded(fixture)?;
      let mut feed = Feed::start(source, sampler, (0, 0), &with_masks(mode, MaskSource::Device), &compute)?;
      let mut steps = 0;
      let mut tiles = 0;

      while let Some(step) = feed.next_fed()? {
        steps += 1;
        tiles += step.plan.tiles.len() as u64;

        let uploads = feed.uploads();

        assert_eq!(uploads.side, steps, "{fixture:?} {mode:?}: one side upload a step");
        assert_eq!(uploads.constants, 1, "{fixture:?} {mode:?}: one log table a feed");
      }

      let uploads = feed.uploads();
      let samples = if mode == FeedMode::Stream { 2 * tiles } else { 0 };

      println!("{fixture:?} {mode:?}: {steps} steps, {tiles} tiles, {uploads:?}");
      assert_eq!(
        uploads.samples, samples,
        "{fixture:?} {mode:?}: samples and validity a tile, streamed"
      );
      assert_eq!(
        uploads.masks, 0,
        "{fixture:?} {mode:?}: no host mask under device masks"
      );
    }
  }

  Ok(())
}

/// A sampler whose first batch of every epoch holds no reading.
struct EmptyFirst(Arc<dyn Sampler>);

impl Sampler for EmptyFirst {
  fn plan(&self, epoch: u64) -> Arc<EpochPlan> {
    self.0.plan(epoch)
  }

  fn batch_size(&self) -> u32 {
    self.0.batch_size()
  }

  fn batch(&self, epoch: u64, index: u64, units: &mut Vec<u32>) {
    self.0.batch(epoch, index, units);

    if index == 0 {
      units.clear();
    }
  }
}

#[test]
fn a_plan_with_no_real_reading_fails_as_before() -> Result<()> {
  let compute = test_compute()?;
  let Folded { source, sampler, .. } = folded(Fixture::Readers)?;
  let empty: Arc<dyn Sampler> = Arc::new(EmptyFirst(sampler));

  let mut whole = Feed::start(
    source.clone(),
    Arc::clone(&empty),
    (0, 0),
    &options(FeedMode::Stream, MaskSource::Device),
    &compute,
  )?;
  let (_, plan) = whole.next()?.ok_or("the epoch has a first step")?;
  let before = StepMasks::new(&plan, compute.device())
    .err()
    .ok_or("a step with no real reading has no masks")?;

  let mut fed = Feed::start(
    source,
    empty,
    (0, 0),
    &with_masks(FeedMode::Stream, MaskSource::Device),
    &compute,
  )?;
  let now = fed.next_fed().err().ok_or("the worker refuses the step")?;

  println!("before: {before}; now: {now}");
  assert_eq!(now.to_string(), crate::error::TrainError::from(before).to_string());

  Ok(())
}
