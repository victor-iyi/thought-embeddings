//! Kept buffers stop growing, `auto` masks are the host on Flex and host masks equal device masks, and `auto` follows
//! the memory rule.

use std::sync::Arc;

use burn::tensor::{Int, Tensor};
use the_nn::dropout::{Group, MaskSource as Masks, device_mask};
use the_train::feed::{Feed, FeedMode, FeedOptions, FeedSource, MaskSource, choose_mode};
use the_train::sampler::Sampler;
use the_train::testing::flex_compute;

use super::support::{FIXTURES, Fixture, Replayed, Result, SEED, bands, epoch, flags, folded, options, sites};

#[test]
fn kept_buffers_stop_growing_once_every_batch_was_seen() -> Result<()> {
  for fixture in FIXTURES {
    let folded = folded(fixture, None)?;
    let source = FeedSource::new(Arc::clone(&folded.train), None)?;
    let options = options(FeedMode::Stream, MaskSource::Host);
    // The ring has `prefetch + 2` slots, taken in turn.
    let ring = u64::from(options.prefetch) + 2;
    let sampler: Arc<dyn Sampler> = Arc::new(Replayed {
      inner: bands(&folded.train)?,
      repeat: ring,
    });
    let mut feed = Feed::start(source, Arc::clone(&sampler), (0, 0), &options, flex_compute()?)?;
    let plan = sampler.plan(0);

    // One-off batches: the slot, the scratch and the plan given back. Two passes warm them: the spare tile list is
    // longest only once the plan after the step with the most tiles has given its tiles back.
    for batch in plan.batches().chain(plan.batches().rev()) {
      let (_, step) = feed.batch_of(batch)?;
      feed.recycle(step);
    }

    let seen = feed.eval_bytes();

    for batch in plan.batches() {
      let (_, step) = feed.batch_of(batch)?;
      feed.recycle(step);

      assert_eq!(
        feed.eval_bytes(),
        seen,
        "{fixture:?}: no one-off buffer grows once the largest batch was packed"
      );
    }

    // The ring: once every slot has carried every batch, no slot's lists and no scratch grow. The step's sample,
    // validity and mask bytes move into the device batch, so they are made afresh each step and never kept here.
    for (_, step) in epoch(&mut feed)? {
      feed.recycle(step);
    }

    let warm = feed.ring_bytes();

    assert!(warm > 0, "{fixture:?}: the ring's buffers are counted");

    for _ in 0..2 {
      for (_, step) in epoch(&mut feed)? {
        feed.recycle(step);

        assert_eq!(
          feed.ring_bytes(),
          warm,
          "{fixture:?}: a ring slot's lists or the plan scratch grew after every slot held every batch"
        );
      }
    }
  }

  Ok(())
}

#[test]
fn auto_masks_are_the_host_on_flex_and_host_masks_equal_the_devices() -> Result<()> {
  let flex = flex_compute()?;

  assert_eq!(
    FeedOptions::default().masks,
    MaskSource::Auto,
    "a bare feed follows the recipe's rule"
  );
  assert_eq!(the_train::recipe::Exec::default().masks, MaskSource::Auto);
  assert!(FeedOptions::default().host_masks(flex), "auto is the host on Flex");

  let sites = sites();
  let folded = folded(Fixture::Reading, None)?;
  let sampler = bands(&folded.train)?;

  for mode in [MaskSource::Auto, MaskSource::Host, MaskSource::Device] {
    let source = FeedSource::new(Arc::clone(&folded.train), None)?;
    let mut feed = Feed::start(
      source,
      Arc::clone(&sampler),
      (2, 1),
      &options(FeedMode::Stream, mode),
      flex,
    )?;

    for (batch, plan) in epoch(&mut feed)?.into_iter().take(3) {
      if mode == MaskSource::Device {
        assert!(matches!(batch.masks, Masks::Device), "the device builds the masks");
        continue;
      }

      let Masks::Host(host) = &batch.masks else {
        return Err("the host builds the masks".into());
      };
      let readings = sites.words.len() + sites.head.len();

      assert_eq!(host.len(), plan.tiles.len() * sites.temporal.len() + readings);

      let check = |group: Group, site: u32, keys: &Tensor<1, Int>, shape: [usize; 2]| -> Result<()> {
        let made = host.get(group, site).ok_or("a host mask for every site")?;
        let rows = keys.dims()[0];
        let drawn = device_mask(SEED, site, plan.update, keys, shape, sites.rate).reshape([rows, shape[0] * shape[1]]);

        assert_eq!(
          flags(made.clone())?,
          flags(drawn)?,
          "{group:?} site {site}: the same bits"
        );

        Ok(())
      };

      for (index, tile) in batch.tiles.iter().enumerate() {
        for &site in &sites.temporal {
          check(
            Group::Tile(index),
            site,
            &tile.keys,
            [tile.tokens, sites.temporal_width],
          )?;
        }
      }

      for &site in &sites.words {
        check(Group::Readings, site, &batch.keys, [batch.words, sites.word_width])?;
      }

      for &(site, width) in &sites.head {
        check(Group::Readings, site, &batch.keys, [1, width])?;
      }
    }
  }

  Ok(())
}

#[test]
fn auto_follows_the_memory_rule_on_a_doctored_device_size() -> Result<()> {
  let folded = folded(Fixture::Readers, None)?;
  let source = FeedSource::new(Arc::clone(&folded.train), None)?;
  let bytes = source.arena_bytes();
  let channels = folded.train.channels().len() as u64;
  let rows: u64 = folded
    .train
    .epochs()
    .iter()
    .map(|&row| u64::from(folded.train.length(row)))
    .sum();

  assert_eq!(
    bytes,
    (rows + 1) * (channels * 4 + 4),
    "f32 samples and a valid flag a row, and the zero row"
  );
  assert_eq!(choose_mode(FeedMode::Auto, bytes, Some(4 * bytes)), FeedMode::Resident);
  assert_eq!(
    choose_mode(FeedMode::Auto, bytes, Some(4 * bytes - 1)),
    FeedMode::Stream
  );
  assert_eq!(choose_mode(FeedMode::Auto, bytes, None), FeedMode::Stream);
  assert_eq!(choose_mode(FeedMode::Stream, bytes, Some(u64::MAX)), FeedMode::Stream);

  let sampler = bands(&folded.train)?;
  let feed = Feed::start(
    source,
    sampler,
    (0, 0),
    &options(FeedMode::Auto, MaskSource::Host),
    flex_compute()?,
  )?;

  assert_eq!(
    feed.mode(),
    choose_mode(FeedMode::Auto, bytes, flex_compute()?.identity().memory_bytes)
  );

  Ok(())
}
