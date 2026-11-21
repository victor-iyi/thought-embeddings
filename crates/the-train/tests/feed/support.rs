//! The folds, feeds, samplers and checks every module of this binary shares.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

use std::error::Error;
use std::sync::Arc;

use burn::tensor::{Bool, Int, Tensor};
use serde::de::DeserializeOwned;
use the_nn::batch::{DeviceBatch, FitOp, Tile};
use the_nn::config::{EncoderConfig, HeadConfig, ModelConfig, StackConfig};
use the_store::Store;
use the_train::feed::{Feed, FeedMode, FeedOptions, FeedSource, LEAD, Ladder, MaskSites, MaskSource, StepPlan};
use the_train::guard::TrainFrame;
use the_train::parts::{LengthBands, SamplerPart};
use the_train::sampler::{EpochPlan, Sampler, sampler};
use the_view::{Batch, Epoch, Fit, Fitted, Frame, Policy, Protocol, Signal, Split, Splits, UNSET, View, testing};

pub(crate) type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// The synthetic datasets the feed is held to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fixture {
  /// Six subjects, two tasks, shared and near-duplicate sentences: one epoch per sentence.
  Readers,
  /// Four subjects reading fixated words: one epoch per word, several words a reading.
  Reading,
  /// Five subjects' cued trials with class labels at 1 kHz, read at 250 Hz: no words.
  Trials,
}

pub(crate) const FIXTURES: [Fixture; 3] = [Fixture::Readers, Fixture::Reading, Fixture::Trials];

/// The run's seed in every feed here.
pub(crate) const SEED: u64 = 42;

/// A fold of a fixture, its frame, its splits and its fit, with the store it lives in.
pub(crate) struct Folded {
  /// Keeps the store's folder alive.
  pub(crate) _root: tempfile::TempDir,
  /// The folded frame, for packing with the fit.
  pub(crate) frame: Frame,
  /// The fold's splits.
  pub(crate) splits: Splits,
  /// What training may see.
  pub(crate) train: Arc<TrainFrame>,
  /// The fit, when one was asked for.
  pub(crate) fitted: Option<Fitted>,
}

/// The IR's value named `name` (an event or stream kind): this crate reaches the IR through the view.
pub(crate) fn ir<K: DeserializeOwned>(name: &str) -> std::result::Result<K, serde_json::Error> {
  serde_json::from_value(serde_json::Value::String(name.to_owned()))
}

/// Fold 0 of `fixture` under leave-one-subject-out, `fit` fitted in it.
pub(crate) fn folded(fixture: Fixture, fit: Option<Fit>) -> Result<Folded> {
  folded_in(fixture, fit, 0)
}

/// Fold `fold` of `fixture` under leave-one-subject-out, `fit` fitted in it.
pub(crate) fn folded_in(fixture: Fixture, fit: Option<Fit>, fold: usize) -> Result<Folded> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;

  let (anchor, unit, signal) = match fixture {
    Fixture::Readers => {
      testing::readers(&store, "data")?;
      ("sentence", "sentence", Signal::default())
    }
    Fixture::Reading => {
      testing::reading_cohort(&store, "data")?;
      ("fixation", "sentence", Signal::default())
    }
    Fixture::Trials => {
      testing::trial_cohort(&store, "data")?;
      ("trial", "trial", Signal::default().rate(250.0))
    }
  };

  let view = View::open(&store, "data")?;
  let stream = view.stream(ir("neural")?)?.to_owned();
  let epochs = view.epochs(&Epoch::new(ir(anchor)?, stream).policy(Policy::Largest))?;
  let masks = view.masks(&epochs, ir(unit)?)?;
  let splits = view.splits(&Split::new(Protocol::Loso, ir(unit)?))?;
  let frame = view.frame(&epochs, &signal)?.fold(&masks, &splits, fold)?;
  let fitted = fit.map(|fit| frame.fit(&fit)).transpose()?;
  let train = Arc::new(TrainFrame::new(frame.clone(), &splits)?);

  Ok(Folded {
    _root: root,
    frame,
    splits,
    train,
    fitted,
  })
}

/// The dropout sites of a small encoder: one temporal block of width 8, one word block of width 16, a head of 16.
pub(crate) fn sites() -> MaskSites {
  let config = EncoderConfig {
    temporal: StackConfig {
      width: 8,
      heads: 2,
      layers: 1,
      kernel: Some(25),
      stride: Some(4),
    },
    words: StackConfig {
      width: 16,
      heads: 2,
      layers: 1,
      kernel: None,
      stride: None,
    },
    head: HeadConfig::Plain { hidden: 16 },
    ..EncoderConfig::default()
  };

  MaskSites::of(&ModelConfig::Encoder(config)).expect("an encoder has host masks")
}

/// Feed options in `mode` with masks from `masks`.
pub(crate) fn options(mode: FeedMode, masks: MaskSource) -> FeedOptions {
  FeedOptions {
    mode,
    threads: 2,
    prefetch: 1,
    masks,
    sites: Some(sites()),
    seed: SEED,
    ..FeedOptions::default()
  }
}

/// Length bands of 8 readings, 2 readers a stimulus.
pub(crate) fn bands(train: &TrainFrame) -> Result<Arc<dyn Sampler>> {
  let part = SamplerPart::LengthBands(LengthBands {
    batch: 8,
    readers: 2,
    jitter: 1.0,
  });

  Ok(sampler(train, &part, SEED)?)
}

/// Every step of the feed's current epoch.
pub(crate) fn epoch(feed: &mut Feed) -> Result<Vec<(DeviceBatch, Arc<StepPlan>)>> {
  let mut steps = Vec::new();

  while let Some(step) = feed.next()? {
    steps.push(step);
  }

  Ok(steps)
}

/// A float tensor's values as bits.
pub(crate) fn bits<const D: usize>(tensor: Tensor<D>) -> Result<Vec<u32>> {
  let values: Vec<f32> = tensor
    .into_data()
    .convert::<f32>()
    .try_to_vec()
    .map_err(|error| format!("{error:?}"))?;

  Ok(values.into_iter().map(f32::to_bits).collect())
}

/// A float tensor's values.
pub(crate) fn floats<const D: usize>(tensor: Tensor<D>) -> Result<Vec<f32>> {
  Ok(
    tensor
      .into_data()
      .convert::<f32>()
      .try_to_vec()
      .map_err(|error| format!("{error:?}"))?,
  )
}

/// An integer tensor's values.
pub(crate) fn ints<const D: usize>(tensor: Tensor<D, Int>) -> Result<Vec<i64>> {
  Ok(
    tensor
      .into_data()
      .convert::<i64>()
      .try_to_vec()
      .map_err(|error| format!("{error:?}"))?,
  )
}

/// A boolean tensor's values, 1 for true.
pub(crate) fn flags<const D: usize>(tensor: Tensor<D, Bool>) -> Result<Vec<i64>> {
  ints(tensor.int())
}

/// The members of `unit` a ladder keeps: those of at most its most tokens.
pub(crate) fn kept(train: &TrainFrame, unit: u32, ladder: &Ladder) -> Vec<u32> {
  train
    .members(unit)
    .iter()
    .copied()
    .filter(|&row| Ladder::tokens_of(train.length(row)) <= ladder.max_tokens)
    .collect()
}

/// `n` as a `u32`.
pub(crate) fn count(n: usize) -> Result<u32> {
  Ok(u32::try_from(n)?)
}

/// Checks that every kept member of every reading of `plan` is one window, and that its word slot points at it.
pub(crate) fn check_places(fixture: Fixture, train: &TrainFrame, plan: &StepPlan, ladder: &Ladder) -> Result<()> {
  let slots = plan.slots as usize;
  let table: Vec<u32> = plan.tiles.iter().flat_map(|tile| tile.epochs.iter().copied()).collect();
  let zero = count(table.len())?;
  let mut expected: Vec<u32> = Vec::new();

  for (reading, &unit) in plan.units.iter().enumerate() {
    let members = if unit == UNSET {
      Vec::new()
    } else {
      kept(train, unit, ladder)
    };

    assert_eq!(usize::from(plan.words[reading]), members.len());

    for slot in 0..slots {
      let place = plan.place[reading * slots + slot];

      match members.get(slot) {
        Some(&row) => assert_eq!(
          table[place as usize], row,
          "{fixture:?}: slot {slot} of reading {reading}"
        ),
        None => assert_eq!(place, zero, "{fixture:?}: an empty slot points at the zero row"),
      }
    }

    expected.extend(members);
  }

  let mut windows: Vec<u32> = table.iter().copied().filter(|&row| row != UNSET).collect();
  windows.sort_unstable();
  expected.sort_unstable();

  assert_eq!(windows, expected, "{fixture:?}: each window once");
  assert!(
    !windows.is_empty() && plan.refused == 0,
    "{fixture:?}: the default ladder takes every window"
  );

  Ok(())
}

/// Checks that the tiles of `batch` have rung shapes, that padding windows hold nothing valid, and that real ones
/// are valid on their own rows only.
pub(crate) fn check_tiles(
  fixture: Fixture,
  plan: &StepPlan,
  batch: &DeviceBatch,
  ladder: &Ladder,
  channels: usize,
) -> Result<()> {
  for (tile, device) in plan.tiles.iter().zip(&batch.tiles) {
    let length = tile.shape.samples();
    let valid = flags(device.valid.clone())?;

    assert_eq!(tile.shape.tokens % ladder.token_step, 0);
    assert!(tile.shape.windows.is_power_of_two() && tile.shape.windows >= 8);
    assert_eq!(device.samples.dims(), [tile.windows(), length, channels]);

    for (at, &row) in tile.epochs.iter().enumerate() {
      let window = &valid[at * length..(at + 1) * length];

      if row == UNSET {
        assert_eq!((tile.len[at], tile.keys[at]), (0, UNSET));
        assert!(
          window.iter().all(|&flag| flag == 0),
          "{fixture:?}: a padding window is masked"
        );
      } else {
        let len = tile.len[at] as usize;

        assert_eq!(tile.keys[at], row, "a window's dropout key is its epoch row");
        assert!(
          window[..LEAD]
            .iter()
            .chain(&window[LEAD + len..])
            .all(|&flag| flag == 0)
        );
        assert!(
          window[LEAD..LEAD + len].iter().all(|&flag| flag == 1),
          "{fixture:?}: no gap in the fixture"
        );
      }
    }
  }

  let slots = plan.slots as usize;

  for (at, &flag) in flags(batch.word_mask.clone())?.iter().enumerate() {
    assert_eq!(
      flag == 1,
      at % slots < usize::from(plan.words[at / slots]),
      "{fixture:?}: slot {at}"
    );
  }

  assert_eq!(
    ints(batch.place.clone())?,
    plan.place.iter().map(|&place| i64::from(place)).collect::<Vec<_>>()
  );

  Ok(())
}

/// The largest error of `FitOp` over `tile` against `pack` with the fit, relative to `max(|expected|, 1)`, over the
/// tile's real windows; every sample outside a window's rows must be exactly zero.
pub(crate) fn fit_error(frame: &Frame, fitted: &Fitted, op: &FitOp, tile: &Tile, epochs: &[u32]) -> Result<f64> {
  let [windows, length, channels] = tile.samples.dims();
  let values = floats(op.forward(tile))?;
  let mut batch = Batch::default();
  let mut worst = 0.0_f64;

  for (at, &row) in epochs.iter().enumerate().take(windows) {
    let window = &values[at * length * channels..(at + 1) * length * channels];

    if row == UNSET {
      assert!(
        window.iter().all(|&value| value == 0.0),
        "a padding window fits to zeros"
      );
      continue;
    }

    frame.pack(&[row], Some(fitted), &mut batch)?;

    let expected = batch.samples();
    let rows = expected.len() / channels;

    assert!(window[..LEAD * channels].iter().all(|&value| value == 0.0));
    assert!(window[(LEAD + rows) * channels..].iter().all(|&value| value == 0.0));

    for (&found, &wanted) in window[LEAD * channels..(LEAD + rows) * channels].iter().zip(expected) {
      let error = f64::from((found - wanted).abs()) / f64::from(wanted.abs()).max(1.0);
      worst = worst.max(error);
    }
  }

  Ok(worst)
}

/// Epoch 0 of `inner` in every epoch: in epoch 0 each batch is repeated `repeat` times in a row, so that each slot
/// of a ring of `repeat` slots carries every batch; later epochs hold the same batches once each, in reverse.
pub(crate) struct Replayed {
  /// The sampler whose epoch 0 is replayed.
  pub(crate) inner: Arc<dyn Sampler>,
  /// How often epoch 0 repeats each batch.
  pub(crate) repeat: u64,
}

impl Sampler for Replayed {
  fn plan(&self, _epoch: u64) -> Arc<EpochPlan> {
    self.inner.plan(0)
  }

  fn batch_size(&self) -> u32 {
    self.inner.batch_size()
  }

  fn epoch_len(&self, epoch: u64) -> u64 {
    let len = self.inner.epoch_len(0);

    if epoch == 0 { len * self.repeat } else { len }
  }

  fn batch(&self, epoch: u64, index: u64, units: &mut Vec<u32>) {
    let index = if epoch == 0 {
      index / self.repeat
    } else {
      self.inner.epoch_len(0) - 1 - index
    };

    self.inner.batch(0, index, units);
  }
}

/// A source over fold `fold` of the readers, with no fit.
pub(crate) fn readers_source(fold: usize) -> Result<(Folded, FeedSource)> {
  let folded = folded_in(Fixture::Readers, None, fold)?;
  let source = FeedSource::new(Arc::clone(&folded.train), None)?;

  Ok((folded, source))
}
