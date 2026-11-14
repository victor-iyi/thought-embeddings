//! Frames, fits, packing and resampling: what a model asks the views for, each measured on its own.
//!
//! A frame is derived from the fixation epochs, the masks of their sentences and the first fold of a
//! leave-one-subject-out split; nothing it reads is built while the clock runs. A fit reads every training epoch's
//! samples once and is published; packing reads each sample once and writes it once into a reused batch.

use the::ir::EventKind;
use the::store::Outcome;
use the::view::{Bands, Basis, Batch, Fit, Frame, Protocol, Role, Signal, Split, View};

use super::dataset::{Readers, Shape};
use super::epochs::fixations;
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::lazily;

// A training step packs a few hundred epochs; this many fixations is a step of the size an encoder trains on.
/// The epochs one `pack/step` iteration packs.
const STEP: usize = 256;

/// The rate `resample/build` resamples the dataset's 500 Hz to.
const RESAMPLED_HZ: f64 = 250.0;

/// The fold-0 frame over every fixation, its masks over sentences and its split built (or found) first.
fn frame(view: &View) -> Result<Frame, BenchError> {
  let epochs = view.epochs(&fixations())?;
  let masks = view.masks(&epochs, EventKind::Sentence)?;
  let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;

  Ok(view.frame(&epochs, &Signal::default())?.fold(&masks, &splits, 0)?)
}

/// The bytes of samples the epochs `rows` of `frame` hold.
fn bytes(frame: &Frame, rows: &[u32]) -> u64 {
  let lengths = frame.lengths();
  let rows: u64 = rows.iter().map(|&row| u64::from(lengths[row as usize])).sum();

  rows * frame.channels().len() as u64 * 4
}

/// The frame, fit, pack and resample benchmarks: `frame/*`, `fit/*`, `pack/*` and `resample/*`.
pub(super) fn benchmarks(suite: &mut Suite, shape: Shape, readers: &mut Option<Readers>) -> Result<(), BenchError> {
  folding(suite, shape, readers)?;
  fits(suite, shape, readers)?;
  packing(suite, shape, readers)?;
  resampling(suite, shape, readers)?;
  band_power(suite, shape, readers)
}

/// `frame/fold`: a frame derived and put in a fold, with everything it reads already built.
fn folding(suite: &mut Suite, shape: Shape, readers: &mut Option<Readers>) -> Result<(), BenchError> {
  suite.bench("frame/fold", |b| {
    let scratch = b.scratch();
    let readers = lazily(readers, || Readers::write(scratch, shape))?;

    let view = readers.opened()?;
    let epochs = view.epochs(&fixations())?;
    let masks = view.masks(&epochs, EventKind::Sentence)?;
    let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;

    b.throughput_items(epochs.len() as u64);

    b.try_iter(|| {
      let frame = view.frame(&epochs, &Signal::default())?.fold(&masks, &splits, 0)?;

      check(
        frame.all().len() == shape.fixations() && !frame.role(Role::Train).is_empty(),
        "every fixation is in the frame, and the fold trains on some",
      )?;

      Ok(frame)
    })
  })
}

/// `fit/*`: both transforms fitted from scratch, and a fit found again.
fn fits(suite: &mut Suite, shape: Shape, readers: &mut Option<Readers>) -> Result<(), BenchError> {
  for (name, fit, basis) in [
    ("zscore", Fit::zscore(), Basis::TrainSplit),
    ("euclidean", Fit::euclidean(0.0), Basis::Enrollment),
  ] {
    suite.bench(&format!("fit/{name}/build"), |b| {
      let scratch = b.scratch();
      let readers = lazily(readers, || Readers::write(scratch, shape))?;

      let sized = frame(&readers.opened()?)?;
      // The epochs the fit sees: its roles' in the fold, which leave out the epochs no role holds.
      let seen: Vec<u32> = fit
        .roles()
        .iter()
        .flat_map(|&role| sized.role(role).iter().copied())
        .collect();

      b.throughput_bytes(bytes(&sized, &seen));

      b.try_iter_with_setup(
        || {
          // Fits are views too: removed with the rest, then everything a fit reads is built before the clock.
          let view = readers.fresh()?;
          let frame = frame(&view)?;

          Ok((view, frame))
        },
        |(view, frame)| {
          let fitted = frame.fit(&fit)?;

          check(
            fitted.outcome() == Outcome::Created && fitted.basis() == basis,
            "the fit is computed, on what its basis says",
          )?;

          Ok((fitted, frame, view))
        },
      )
    })?;
  }

  suite.bench("fit/hit", |b| {
    let scratch = b.scratch();
    let readers = lazily(readers, || Readers::write(scratch, shape))?;

    let view = readers.opened()?;
    let frame = frame(&view)?;
    let first = frame.fit(&Fit::zscore())?;

    b.throughput_items(frame.channels().len() as u64);

    b.try_iter(|| {
      let again = frame.fit(&Fit::zscore())?;

      check(
        again.outcome() == Outcome::Hit && again.key() == first.key(),
        "the fit is found, not computed again",
      )?;

      Ok(again)
    })
  })
}

/// `pack/*`: the whole training role, and one training step, packed into a reused batch.
fn packing(suite: &mut Suite, shape: Shape, readers: &mut Option<Readers>) -> Result<(), BenchError> {
  suite.bench("pack/train", |b| {
    let scratch = b.scratch();
    let readers = lazily(readers, || Readers::write(scratch, shape))?;

    let view = readers.opened()?;
    let frame = frame(&view)?;
    let fitted = frame.fit(&Fit::zscore())?;
    let train = frame.role(Role::Train).to_vec();
    let mut batch = Batch::default();

    b.throughput_bytes(bytes(&frame, &train));

    b.try_iter(|| {
      frame.pack(&train, Some(&fitted), &mut batch)?;

      check(batch.len() == train.len(), "every training epoch is packed")
    })
  })?;

  for (name, fit) in [
    ("pack/step", Fit::zscore()),
    ("pack/step/euclidean", Fit::euclidean(0.0)),
  ] {
    suite.bench(name, |b| {
      let scratch = b.scratch();
      let readers = lazily(readers, || Readers::write(scratch, shape))?;

      let view = readers.opened()?;
      let frame = frame(&view)?;
      let fitted = frame.fit(&fit)?;
      let step: Vec<u32> = frame.role(Role::Train).iter().copied().take(STEP).collect();
      let mut batch = Batch::default();

      // The first pack sizes the buffers; every step after reuses them.
      frame.pack(&step, Some(&fitted), &mut batch)?;

      b.throughput_items(step.len() as u64);

      b.try_iter(|| {
        frame.pack(&step, Some(&fitted), &mut batch)?;

        check(batch.len() == step.len(), "the step is packed")
      })
    })?;
  }

  Ok(())
}

/// `resample/build`: every recording resampled, for a frame over every fixation.
fn resampling(suite: &mut Suite, shape: Shape, readers: &mut Option<Readers>) -> Result<(), BenchError> {
  suite.bench("resample/build", |b| {
    let scratch = b.scratch();
    let readers = lazily(readers, || Readers::write(scratch, shape))?;

    b.throughput_bytes(shape.sample_bytes());

    b.try_iter_with_setup(
      || {
        let view = readers.fresh()?;
        let epochs = view.epochs(&fixations())?;

        Ok((view, epochs))
      },
      |(view, epochs)| {
        let frame = view.frame(&epochs, &Signal::default().rate(RESAMPLED_HZ))?;

        check(
          frame.rate_hz() == RESAMPLED_HZ && frame.all().len() == shape.fixations(),
          "every recording is resampled, and every fixation is in the frame",
        )?;

        Ok((frame, epochs, view))
      },
    )
  })
}

/// `band/*`: the classic bands of every fixation, computed from scratch, and found again.
fn band_power(suite: &mut Suite, shape: Shape, readers: &mut Option<Readers>) -> Result<(), BenchError> {
  suite.bench("band/build", |b| {
    let scratch = b.scratch();
    let readers = lazily(readers, || Readers::write(scratch, shape))?;

    b.throughput_bytes(shape.sample_bytes());

    b.try_iter_with_setup(
      || {
        let view = readers.fresh()?;
        let frame = view.frame(&view.epochs(&fixations())?, &Signal::default())?;

        Ok((view, frame))
      },
      |(view, frame)| {
        let power = frame.band_power(&Bands::classic())?;

        check(
          power.outcome() == Outcome::Created && power.rows().len() == shape.fixations(),
          "every fixation's band power is computed",
        )?;

        Ok((power, frame, view))
      },
    )
  })?;

  suite.bench("band/hit", |b| {
    let scratch = b.scratch();
    let readers = lazily(readers, || Readers::write(scratch, shape))?;

    let view = readers.opened()?;
    let frame = view.frame(&view.epochs(&fixations())?, &Signal::default())?;
    let first = frame.band_power(&Bands::classic())?;

    b.throughput_items(shape.fixations() as u64);

    b.try_iter(|| {
      let again = frame.band_power(&Bands::classic())?;

      check(
        again.outcome() == Outcome::Hit && again.key() == first.key(),
        "the band power is found, not computed again",
      )?;

      Ok(again)
    })
  })
}
