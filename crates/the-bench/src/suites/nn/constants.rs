//! The encoder's constant tables and the fresh and held-out builds: uploads per forward, held and built per use, and
//! a model named or loaded without the burnpack round trip or the init draw.
//!
//! | Benchmarks | What one iteration does | The count |
//! |---|---|---|
//! | `forward/uploads-per-batch` | one encoder forward over the step, its shapes seen before | tables uploaded |
//! | `forward/uploads-per-batch/unheld` | the same forward with every table built at its use | tables uploaded |
//! | `build/fresh` | `Model::build`, then `named` | |
//! | `build/fresh/round-trip` | `Model::build`, then `to_bpk` and `from_bpk` | |
//! | `load/held-out` | `init::skeleton`, then `from_bpk` of the step's model | |
//! | `load/held-out/filled` | `Model::build`, then `from_bpk` of the step's model | |

use the::compute::Compute;
use the::nn::dropout::Mode;
use the::nn::encoder::Constants;
use the::nn::init;
use the::nn::model::Model;
use the::nn::weights::{from_bpk, named, to_bpk};

use super::stages::{Context, Make};
use super::step::SEED;
use crate::error::BenchError;
use crate::suite::Suite;
use crate::suites::compute::device::sync;
use crate::suites::lazily;

/// The six benchmarks of the constant tables and the two builds.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a forward, a build or a load fails.
pub(super) fn benchmarks(
  suite: &mut Suite,
  context: &mut Option<Context>,
  make: &Make<'_>,
  compute: &Compute,
) -> Result<(), BenchError> {
  for (name, held) in [
    ("forward/uploads-per-batch", true),
    ("forward/uploads-per-batch/unheld", false),
  ] {
    suite.bench(name, |b| {
      let context = lazily(context, make)?;
      let step = &context.step;
      let constants = if held { Constants::new() } else { Constants::unheld() };
      let Model::Encoder(encoder) = &step.model else {
        return Err(BenchError::other("the step's model is the thought encoder"));
      };
      let model = Model::Encoder(encoder.clone().with_constants(constants.clone()));

      // The shapes seen before: one forward outside the measured runs fills the holder.
      let _ = model.encode(&step.batch, &step.fit, Mode::Train);
      sync(compute)?;

      b.throughput_items(step.layout.rows as u64);
      b.ops("uploads", move || constants.uploads());

      b.try_iter_with_setup(
        || Ok(()),
        |()| {
          let sentences = model.encode(&step.batch, &step.fit, Mode::Train);

          sync(compute)?;

          Ok(sentences)
        },
      )
    })?;
  }

  suite.bench("build/fresh", |b| {
    let context = lazily(context, make)?;
    let sizes = &context.step.sizes;
    let config = the::nn::config::ModelConfig::Encoder(sizes.config.clone());
    let montage = sizes.montage()?;

    b.throughput_items(1);

    b.try_iter_with_setup(
      || Ok(()),
      |()| {
        let built =
          Model::build(&config, &montage, sizes.rate_hz, sizes.text_dim, SEED, compute).map_err(BenchError::other)?;

        Ok(named(built, compute))
      },
    )
  })?;

  suite.bench("build/fresh/round-trip", |b| {
    let context = lazily(context, make)?;
    let sizes = &context.step.sizes;
    let config = the::nn::config::ModelConfig::Encoder(sizes.config.clone());
    let montage = sizes.montage()?;

    b.throughput_items(1);

    b.try_iter_with_setup(
      || Ok(()),
      |()| {
        let built =
          Model::build(&config, &montage, sizes.rate_hz, sizes.text_dim, SEED, compute).map_err(BenchError::other)?;
        let bytes = to_bpk(&built).map_err(BenchError::other)?;

        Ok(from_bpk(built, &bytes, compute).map_err(BenchError::other)?.0)
      },
    )
  })?;

  for (name, filled) in [("load/held-out", false), ("load/held-out/filled", true)] {
    suite.bench(name, |b| {
      let context = lazily(context, make)?;
      let sizes = &context.step.sizes;
      let config = the::nn::config::ModelConfig::Encoder(sizes.config.clone());
      let montage = sizes.montage()?;
      let bytes = to_bpk(&named(context.step.model.clone(), compute)).map_err(BenchError::other)?;

      b.throughput_items(1);

      b.try_iter_with_setup(
        || Ok(()),
        |()| {
          let model = if filled {
            Model::build(&config, &montage, sizes.rate_hz, sizes.text_dim, SEED, compute).map_err(BenchError::other)?
          } else {
            init::skeleton(&config, &montage, sizes.rate_hz, sizes.text_dim, compute).map_err(BenchError::other)?
          };

          Ok(from_bpk(model, &bytes, compute).map_err(BenchError::other)?.0)
        },
      )
    })?;
  }

  Ok(())
}
