//! Tiles laid out for a stem other than the default one line up with that stem's own lead and token count.

use std::sync::Arc;

use the_nn::encoder::Stem;
use the_train::feed::{Feed, FeedMode, FeedOptions, FeedSource, Ladder, MaskSource, StemGeometry};
use the_train::parts::ModelPart;
use the_train::recipe::Recipe;
use the_train::testing::{DEMO_RECIPE, flex_compute};
use the_view::UNSET;

use super::support::{Fixture, Result, SEED, bands, epoch, flags, folded, options};

#[test]
fn tiles_for_another_stem_line_up_with_that_stems_own_lead_and_tokens() -> Result<()> {
  let folded = folded(Fixture::Readers, None)?;
  let sampler = bands(&folded.train)?;
  let channels = folded.train.channels().len();

  // Kernel 21 leads by 8 rows where the default stem leads by 10; kernel 31 needs 6 more rows per window.
  for (kernel, stride) in [(21, 4), (31, 4), (17, 3)] {
    let stem = Stem::new(channels, 8, kernel, stride, flex_compute()?.device());
    let geometry = StemGeometry {
      kernel: u32::try_from(kernel)?,
      stride: u32::try_from(stride)?,
    };

    for mode in [FeedMode::Stream, FeedMode::Resident] {
      let source = FeedSource::new(Arc::clone(&folded.train), None)?;
      let options = FeedOptions {
        ladder: Ladder::default().with_stem(geometry),
        ..options(mode, MaskSource::Host)
      };
      let mut feed = Feed::start(source, Arc::clone(&sampler), (0, 0), &options, flex_compute()?)?;
      let steps = epoch(&mut feed)?;

      assert!(!steps.is_empty(), "k = {kernel}, s = {stride}: the epoch has steps");

      for (batch, plan) in steps {
        for (tile, device) in plan.tiles.iter().zip(&batch.tiles) {
          let tokens = tile.shape.tokens as usize;
          let length = stem.rows_for(tokens);
          let lead = stem.lead();
          let valid = flags(device.valid.clone())?;

          assert_eq!(
            device.samples.dims(),
            [tile.windows(), length, channels],
            "k = {kernel}: the stem's rows"
          );
          assert_eq!(
            stem.tokens_for(length),
            tokens,
            "k = {kernel}: the stem makes the tile's tokens"
          );

          for (at, &row) in tile.epochs.iter().enumerate().filter(|(_, row)| **row != UNSET) {
            let len = tile.len[at] as usize;
            let window = &valid[at * length..(at + 1) * length];

            assert!(
              len <= stride * tokens,
              "k = {kernel}: epoch {row}'s rows fit its tokens"
            );
            assert!(
              window[..lead]
                .iter()
                .chain(&window[lead + len..])
                .all(|&flag| flag == 0),
              "k = {kernel}, {mode:?}: nothing valid outside epoch {row}'s rows"
            );
            assert!(
              window[lead..lead + len].iter().all(|&flag| flag == 1),
              "k = {kernel}, {mode:?}: epoch {row}'s rows start at the stem's lead"
            );
          }
        }

        feed.recycle(plan);
      }
    }
  }

  Ok(())
}

#[test]
fn a_recipes_feed_lays_its_tiles_out_for_its_models_stem() -> Result<()> {
  let mut recipe = Recipe::parse(DEMO_RECIPE)?;

  assert!(FeedOptions::from_recipe(&recipe, SEED).ladder.stem.is_default());

  let ModelPart::Encoder(config) = &mut recipe.model else {
    return Err("the demo recipe trains the encoder".into());
  };
  config.temporal.kernel = Some(21);
  config.temporal.stride = Some(3);

  assert_eq!(
    FeedOptions::from_recipe(&recipe, SEED).ladder.stem,
    StemGeometry { kernel: 21, stride: 3 }
  );

  Ok(())
}
