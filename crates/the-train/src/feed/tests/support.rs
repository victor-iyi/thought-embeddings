//! Folds of the synthetic datasets, feed options and tensor reads the feed's tests share.

use std::sync::Arc;

use burn::tensor::Tensor;
use serde::de::DeserializeOwned;
use the_nn::config::{EncoderConfig, HeadConfig, ModelConfig, StackConfig};
use the_store::Store;
use the_view::{Epoch, Fit, Policy, Protocol, Signal, Split, View, testing};

use crate::feed::{FeedMode, FeedOptions, FeedSource, MaskSites, MaskSource};
use crate::guard::TrainFrame;
use crate::parts::{LengthBands, SamplerPart, Uniform};
use crate::sampler::{Sampler, sampler};

pub(super) type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// The run's seed in every feed here.
pub(super) const SEED: u64 = 42;

/// The synthetic datasets the feed is held to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fixture {
  /// Six subjects reading sentences on a cap, one epoch per sentence: ZuCo-shaped.
  Readers,
  /// Five subjects' cued trials on a cap with class labels at 1 kHz, read at 250 Hz, no words: KaraOne-shaped.
  Trials,
}

/// Both fixtures.
pub(super) const FIXTURES: [Fixture; 2] = [Fixture::Readers, Fixture::Trials];

/// A fold of a fixture: the source and the sampler, with the store's folder kept alive.
pub(super) struct Folded {
  /// Keeps the store's folder alive.
  pub(super) _root: tempfile::TempDir,
  /// What the feed reads.
  pub(super) source: FeedSource,
  /// The fold's sampler.
  pub(super) sampler: Arc<dyn Sampler>,
}

/// The IR's value named `name`.
fn ir<K: DeserializeOwned>(name: &str) -> std::result::Result<K, serde_json::Error> {
  serde_json::from_value(serde_json::Value::String(name.to_owned()))
}

/// Fold 0 of `fixture` under leave-one-subject-out, a z-score fitted in it, with a sampler of 8 readings.
pub(super) fn folded(fixture: Fixture) -> Result<Folded> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;

  let (anchor, unit, signal) = match fixture {
    Fixture::Readers => {
      testing::cap_readers(&store, "data")?;
      ("sentence", "sentence", Signal::default())
    }
    Fixture::Trials => {
      testing::cap_trial_cohort(&store, "data")?;
      ("trial", "trial", Signal::default().rate(250.0))
    }
  };

  let view = View::open(&store, "data")?;
  let stream = view.stream(ir("neural")?)?.to_owned();
  let epochs = view.epochs(&Epoch::new(ir(anchor)?, stream).policy(Policy::Largest))?;
  let masks = view.masks(&epochs, ir(unit)?)?;
  let splits = view.splits(&Split::new(Protocol::Loso, ir(unit)?))?;
  let frame = view.frame(&epochs, &signal)?.fold(&masks, &splits, 0)?;
  let fitted = frame.fit(&Fit::zscore())?;
  let train = Arc::new(TrainFrame::new(frame, &splits)?);
  let part = match fixture {
    Fixture::Readers => SamplerPart::LengthBands(LengthBands {
      batch: 8,
      readers: 2,
      jitter: 1.0,
    }),
    Fixture::Trials => SamplerPart::Uniform(Uniform { batch: 8 }),
  };
  let sampler = sampler(&train, &part, SEED)?;
  let source = FeedSource::new(train, Some(&fitted))?;

  Ok(Folded {
    _root: root,
    source,
    sampler,
  })
}

/// The dropout sites of [`encoder`].
pub(super) fn sites() -> Option<MaskSites> {
  MaskSites::of(&encoder())
}

/// A small encoder: one temporal block of width 8, one word block of width 16, a head of 16.
pub(super) fn encoder() -> ModelConfig {
  ModelConfig::Encoder(EncoderConfig {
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
  })
}

/// Feed options in `mode` with masks from `masks`.
pub(super) fn options(mode: FeedMode, masks: MaskSource) -> FeedOptions {
  FeedOptions {
    mode,
    threads: 2,
    prefetch: 1,
    masks,
    sites: sites(),
    seed: SEED,
    ..FeedOptions::default()
  }
}

/// Every step of the feed's current epoch, as its worker made it.
pub(super) fn epoch(feed: &mut crate::feed::Feed) -> Result<Vec<crate::feed::FedStep>> {
  let mut steps = Vec::new();

  while let Some(step) = feed.next_fed()? {
    steps.push(step);
  }

  Ok(steps)
}

/// Asserts that two tensors hold the same data: dtype, shape and bytes.
pub(super) fn same<const D: usize, K: burn::tensor::kind::Basic>(what: &str, a: Tensor<D, K>, b: Tensor<D, K>) {
  assert_eq!(a.into_data(), b.into_data(), "{what}");
}
