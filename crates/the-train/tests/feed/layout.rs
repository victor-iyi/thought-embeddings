//! Tiles hold every window once with padding masked, resident equals stream bit for bit, the ladder knows an epoch's shapes before it runs, and the fixed-window layout holds one window per word slot.

use std::sync::Arc;

use the_train::feed::windowed::WindowedHost;
use the_train::feed::{Feed, FeedMode, FeedSource, Ladder, MaskSource};
use the_train::testing::flex_compute;
use the_view::{Batch, Fit, UNSET};

use super::support::{
  FIXTURES, Fixture, Result, SEED, bands, bits, check_places, check_tiles, count, epoch, flags, folded, ints, options,
};

#[test]
fn tiles_hold_every_window_once_and_padding_is_masked() -> Result<()> {
  for fixture in FIXTURES {
    let folded = folded(fixture, None)?;
    let source = FeedSource::new(Arc::clone(&folded.train), None)?;
    let sampler = bands(&folded.train)?;
    let options = options(FeedMode::Stream, MaskSource::Host);
    let channels = folded.train.channels().len();
    let mut feed = Feed::start(source, Arc::clone(&sampler), (0, 0), &options, flex_compute()?)?;
    let steps = epoch(&mut feed)?;

    assert_eq!(
      steps.len() as u64,
      sampler.epoch_len(0),
      "{fixture:?}: one step a batch"
    );

    for (index, (batch, plan)) in steps.into_iter().enumerate() {
      let real = plan.units.iter().filter(|&&unit| unit != UNSET).count();

      assert_eq!((plan.epoch, plan.index, plan.update), (0, count(index)?, index as u64));
      assert_eq!(plan.rows(), 8, "{fixture:?}: a short batch is padded, never dropped");
      assert_eq!(plan.packed_by_role, [count(real)?, 0, 0, 0], "{fixture:?}");

      check_places(fixture, &folded.train, &plan, &options.ladder)?;
      check_tiles(fixture, &plan, &batch, &options.ladder, channels)?;
      feed.recycle(plan);
    }

    assert!(
      feed.next()?.is_some_and(|(_, plan)| plan.epoch == 1),
      "the next call starts the next epoch"
    );
  }

  Ok(())
}

#[test]
fn resident_equals_stream_bit_for_bit_on_flex() -> Result<()> {
  for fixture in FIXTURES {
    let folded = folded(fixture, Some(Fit::zscore()))?;
    let sampler = bands(&folded.train)?;
    let mut feeds = Vec::new();

    for mode in [FeedMode::Resident, FeedMode::Stream] {
      let source = FeedSource::new(Arc::clone(&folded.train), folded.fitted.as_ref())?;
      let feed = Feed::start(
        source,
        Arc::clone(&sampler),
        (1, 0),
        &options(mode, MaskSource::Host),
        flex_compute()?,
      )?;

      assert_eq!(feed.mode(), mode);
      feeds.push(feed);
    }

    let resident = epoch(&mut feeds[0])?;
    let stream = epoch(&mut feeds[1])?;

    assert_eq!(resident.len(), stream.len());
    assert!(!resident.is_empty());
    assert!(feeds[0].arena().is_some_and(|arena| arena.rows() > 0));

    for ((a, plan_a), (b, plan_b)) in resident.into_iter().zip(stream) {
      assert_eq!(plan_a, plan_b, "{fixture:?}: one plan in both modes");
      assert_eq!(a.tiles.len(), b.tiles.len());

      for (x, y) in a.tiles.into_iter().zip(b.tiles) {
        assert_eq!(bits(x.samples)?, bits(y.samples)?, "{fixture:?}: samples, bit for bit");
        assert_eq!(flags(x.valid)?, flags(y.valid)?);
        assert_eq!(ints(x.class)?, ints(y.class)?);
        assert_eq!(ints(x.keys)?, ints(y.keys)?);
      }

      assert_eq!(ints(a.place)?, ints(b.place)?);
      assert_eq!(flags(a.word_mask)?, flags(b.word_mask)?);
      assert_eq!(ints(a.keys)?, ints(b.keys)?);
    }
  }

  Ok(())
}

#[test]
fn the_ladder_knows_an_epochs_tile_shapes_before_it_runs() -> Result<()> {
  for fixture in FIXTURES {
    let folded = folded(fixture, None)?;
    let source = FeedSource::new(Arc::clone(&folded.train), None)?;
    let sampler = bands(&folded.train)?;
    let options = options(FeedMode::Stream, MaskSource::Device);
    let mut feed = Feed::start(source, Arc::clone(&sampler), (0, 0), &options, flex_compute()?)?;

    let mut emitted: Vec<_> = epoch(&mut feed)?
      .iter()
      .flat_map(|(_, plan)| plan.tiles.iter().map(|tile| tile.shape).collect::<Vec<_>>())
      .collect();
    emitted.sort_unstable();
    emitted.dedup();

    assert!(!emitted.is_empty(), "{fixture:?}");
    assert_eq!(
      options.ladder.shapes(&folded.train, &sampler.plan(0)),
      emitted,
      "{fixture:?}: the shapes known before the run are the ones the feed emits"
    );
  }

  Ok(())
}

#[test]
fn the_fixed_window_layout_holds_one_window_per_word_slot() -> Result<()> {
  let fixture = folded(Fixture::Reading, None)?;
  let source = FeedSource::new(Arc::clone(&fixture.train), None)?;
  let sampler = bands(&fixture.train)?;
  let mut feed = Feed::start(
    source.clone(),
    Arc::clone(&sampler),
    (0, 0),
    &options(FeedMode::Stream, MaskSource::Device),
    flex_compute()?,
  )?;
  let ladder = Ladder::default();
  let channels = fixture.train.channels().len();
  let mut batch = Batch::default();

  for window in [350, 4] {
    for units in sampler.plan(0).batches() {
      let (_, plan) = feed.batch_of(units)?;
      let mut host = WindowedHost::default();
      host.build(&source, &plan, window, &ladder)?;

      let words = host.words;

      assert_eq!((host.rows, host.window), (units.len(), window));
      assert_eq!(host.samples.len(), units.len() * words * window * channels);

      for (reading, &unit) in units.iter().enumerate() {
        let info = fixture.train.unit(unit).ok_or("a training unit")?;
        let members = fixture.train.members(unit);

        for slot in 0..words {
          let at = reading * words + slot;
          let found = &host.samples[at * window * channels..(at + 1) * window * channels];
          let member = members
            .iter()
            .copied()
            .find(|&row| fixture.frame.word_index(row) == u32::try_from(slot).ok());

          assert_eq!(
            host.slots[at] == 1,
            slot < info.words as usize,
            "slot {slot} of a sentence of {}",
            info.words
          );
          assert_eq!(host.fixated[at] == 1, member.is_some());

          if let Some(row) = member {
            fixture.frame.pack(&[row], None, &mut batch)?;

            let kept = batch.rows().min(window);

            assert_eq!(&found[..kept * channels], &batch.samples()[..kept * channels]);
            assert!(
              found[kept * channels..].iter().all(|&value| value == 0.0),
              "zero padded"
            );
            assert_eq!(host.window_keys[at], row);
          } else {
            assert!(
              found.iter().all(|&value| value == 0.0),
              "an unfixated word is a zero window"
            );
            assert_eq!(host.window_keys[at], UNSET);
          }
        }
      }

      let windowed = host.upload(&plan, SEED, flex_compute()?);

      assert_eq!(windowed.samples.dims(), [units.len() * words, window, channels]);
      assert_eq!(windowed.slots.dims(), [units.len(), words]);
    }
  }

  let trials = folded(Fixture::Trials, None)?;
  let source = FeedSource::new(Arc::clone(&trials.train), None)?;
  let sampler = bands(&trials.train)?;
  let mut feed = Feed::start(
    source.clone(),
    Arc::clone(&sampler),
    (0, 0),
    &options(FeedMode::Stream, MaskSource::Device),
    flex_compute()?,
  )?;
  let (_, plan) = feed.batch_of(sampler.plan(0).batch(0))?;
  let Err(refused) = WindowedHost::default().build(&source, &plan, 350, &ladder) else {
    return Err("trials are refused by the windowed layout".into());
  };
  let refused = refused.to_string();

  assert!(refused.contains("tied to words"), "{refused}");

  Ok(())
}
