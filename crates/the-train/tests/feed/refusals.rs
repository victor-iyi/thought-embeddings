//! What a step refuses and counts: a window longer than the most tokens, a held-out unit, near-duplicate negatives and short bands.

use std::sync::Arc;

use the_train::feed::{Feed, FeedMode, FeedSource, Ladder, MaskSource};
use the_train::testing::flex_compute;
use the_view::{Role, UNSET};

use super::support::{FIXTURES, Fixture, Result, bands, count, epoch, folded, options};

#[test]
fn a_window_longer_than_the_most_tokens_is_refused_and_counted() -> Result<()> {
  for fixture in [Fixture::Readers, Fixture::Reading] {
    let folded = folded(fixture, None)?;
    let sampler = bands(&folded.train)?;
    let mut tokens: Vec<u32> = folded
      .train
      .epochs()
      .iter()
      .map(|&row| Ladder::tokens_of(folded.train.length(row)))
      .collect();
    tokens.sort_unstable();

    // Below the longest window, so some are refused.
    let most = tokens[tokens.len() / 2].min(tokens[tokens.len() - 1] - 1);
    let mut options = options(FeedMode::Stream, MaskSource::Device);
    options.ladder.max_tokens = most;

    let source = FeedSource::new(Arc::clone(&folded.train), None)?;
    let mut feed = Feed::start(source, Arc::clone(&sampler), (0, 0), &options, flex_compute()?)?;
    let mut refused = 0_u64;
    let mut expected = 0_u64;

    for (_, plan) in epoch(&mut feed)? {
      refused += u64::from(plan.refused);

      for &unit in plan.units.iter().filter(|&&unit| unit != UNSET) {
        expected += folded
          .train
          .members(unit)
          .iter()
          .filter(|&&row| Ladder::tokens_of(folded.train.length(row)) > most)
          .count() as u64;
      }

      for tile in &plan.tiles {
        assert!(
          tile.shape.tokens <= options.ladder.token_class(most),
          "{fixture:?}: no longer window is packed"
        );
      }
    }

    assert!(expected > 0, "{fixture:?}: the bound refuses something");
    assert_eq!((refused, feed.refused()), (expected, expected), "{fixture:?}");
  }

  Ok(())
}

#[test]
fn a_held_out_unit_is_refused_and_roles_are_counted() -> Result<()> {
  for fixture in FIXTURES {
    let folded = folded(fixture, None)?;
    let source = FeedSource::new(Arc::clone(&folded.train), None)?;
    let sampler = bands(&folded.train)?;
    let mut feed = Feed::start(
      source,
      sampler,
      (0, 0),
      &options(FeedMode::Stream, MaskSource::Device),
      flex_compute()?,
    )?;
    let members = folded.splits.members(0);

    for role in [Role::Test, Role::Calibration] {
      if let Some(&unit) = members.role(role).first() {
        let Err(error) = feed.batch_of(&[unit]) else {
          return Err(format!("{fixture:?}: a {role:?} unit is refused").into());
        };
        let error = error.to_string();

        assert!(
          error.contains("not a training or validation unit"),
          "{fixture:?}: {error}"
        );
      }
    }

    let validation: Vec<u32> = folded.train.validation().iter().copied().take(5).collect();
    let (_, plan) = feed.batch_of(&validation)?;

    assert_eq!(plan.packed_by_role, [0, count(validation.len())?, 0, 0], "{fixture:?}");
  }

  Ok(())
}

#[test]
fn near_duplicates_are_never_negatives_and_short_bands_are_counted() -> Result<()> {
  let folded = folded(Fixture::Readers, None)?;
  let train = &folded.train;
  let source = FeedSource::new(Arc::clone(train), None)?;
  let sampler = bands(train)?;
  let mut feed = Feed::start(
    source,
    sampler,
    (0, 0),
    &options(FeedMode::Stream, MaskSource::Device),
    flex_compute()?,
  )?;

  // Two training readings of one task whose sentences are near-duplicates, and a third of another sentence.
  let infos: Vec<_> = train
    .train()
    .iter()
    .filter_map(|&unit| Some((unit, train.unit(unit)?)))
    .collect();
  let (a, b) = infos
    .iter()
    .flat_map(|x| infos.iter().map(move |y| (x, y)))
    .find(|(x, y)| x.1.task == y.1.task && train.near(x.1.stimulus, y.1.stimulus))
    .ok_or("the fixture has near-duplicate training readings")?;
  let c = infos
    .iter()
    .find(|z| z.1.task == a.1.task && z.1.stimulus != a.1.stimulus && z.1.stimulus != b.1.stimulus)
    .ok_or("a third sentence")?;

  let (_, plan) = feed.batch_of(&[a.0, b.0, c.0])?;
  let texts = plan.texts();
  let mask = |anchor: usize, other: usize| plan.candidate[anchor * texts + plan.column[other] as usize];

  assert_eq!(texts, 3);
  assert_eq!(
    (mask(0, 1), mask(1, 0)),
    (0, 0),
    "near-duplicates are not each other's candidates"
  );
  assert_eq!(
    (mask(0, 0), mask(1, 1), mask(2, 2)),
    (1, 1, 1),
    "an anchor's own text is a candidate"
  );

  // With the default fewest candidates of 8, every anchor of three readings is short, and counted.
  let short = (0..3)
    .filter(|&anchor| {
      (0..texts)
        .map(|text| u32::from(plan.count[anchor * texts + text]))
        .sum::<u32>()
        < 8
    })
    .count();

  assert_eq!(plan.short_band, count(short)?);
  assert_eq!(short, 3);

  Ok(())
}
