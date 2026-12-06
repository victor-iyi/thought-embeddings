//! `GradCache` chunks packed on the worker equal the chunks the step thread packs, and train to the same weights.

use burn::tensor::{Tensor, TensorData};
use the_nn::batch::FitOp;
use the_nn::model::{Input, Model};
use the_nn::weights::to_bpk;

use super::side::same_batch;
use super::support::{FIXTURES, Folded, Result, SEED, encoder, epoch, folded, options};
use crate::contrastive::montage;
use crate::feed::{Feed, FeedMode, FeedOptions, MaskSource};
use crate::objective::{Objective, StepMasks};
use crate::optim::Stepper;
use crate::parts::{InfoNce, LossPart, OptimPart, SchedulePart};
use crate::testing::test_compute;

/// Readings per chunk: a batch of 8 cut into 3, 3 and 2.
const CHUNK: u32 = 3;

/// The text width of the model and its text table.
const TEXT_DIM: usize = 8;

/// The options of a feed that cuts its steps into chunks of [`CHUNK`] readings.
fn chunked(mode: FeedMode) -> FeedOptions {
  FeedOptions {
    chunk: CHUNK,
    step_masks: true,
    ..options(mode, MaskSource::Device)
  }
}

#[test]
fn chunks_from_the_worker_equal_chunks_packed_on_the_step_thread() -> Result<()> {
  let compute = test_compute()?;

  for fixture in FIXTURES {
    for mode in [FeedMode::Stream, FeedMode::Resident] {
      let Folded { source, sampler, .. } = folded(fixture)?;
      let mut worker = Feed::start(source.clone(), sampler.clone(), (0, 0), &chunked(mode), &compute)?;
      let planned = FeedOptions {
        plan_only: true,
        ..options(mode, MaskSource::Device)
      };
      let mut today = Feed::start(source, sampler, (0, 0), &planned, &compute)?;
      let steps = epoch(&mut worker)?;

      assert!(!steps.is_empty(), "{fixture:?} {mode:?}: the epoch has steps");

      for (index, step) in steps.into_iter().enumerate() {
        let what = format!("{fixture:?} {mode:?} step {index}");
        let plan = today.next_plan()?.ok_or("both feeds plan the same epoch")?;

        assert_eq!(*plan, *step.plan, "{what}: the same plan");
        assert!(step.batch.is_none(), "{what}: a cut step has no whole batch");

        let wanted = today.chunks_of(&plan, CHUNK as usize)?;

        assert_eq!(step.chunks.len(), wanted.len(), "{what}: chunks");

        for (at, (found, wanted)) in step.chunks.into_iter().zip(wanted).enumerate() {
          same_batch(&format!("{what} chunk {at}"), found, wanted, &[]);
        }
      }
    }
  }

  Ok(())
}

#[test]
fn a_step_of_chunks_from_the_worker_trains_to_the_weights_of_todays_chunk_loop() -> Result<()> {
  let compute = test_compute()?;
  let config = encoder();

  for fixture in FIXTURES {
    let Folded { source, sampler, .. } = folded(fixture)?;
    let frame = source.frame();
    let basis = montage(frame.frame(), &config)?;
    let fit = FitOp::new(source.fit_tables(), &compute)?;
    let mut worker = Feed::start(
      source.clone(),
      sampler.clone(),
      (0, 0),
      &chunked(FeedMode::Stream),
      &compute,
    )?;
    let planned = FeedOptions {
      plan_only: true,
      ..options(FeedMode::Stream, MaskSource::Device)
    };
    let mut today = Feed::start(source.clone(), sampler, (0, 0), &planned, &compute)?;

    let step = worker.next_fed()?.ok_or("the epoch has a step")?;
    let plan = today.next_plan()?.ok_or("the epoch has a step")?;
    let wanted = today.chunks_of(&plan, CHUNK as usize)?;
    let masks = step.masks.ok_or("the worker built the masks")?;

    let rows = masks.text_rows.iter().max().map_or(1, |&row| row as usize + 1);
    #[expect(clippy::cast_precision_loss, reason = "a small index")]
    let values: Vec<f32> = (0..rows * TEXT_DIM)
      .map(|index| ((index as f32) * 0.37).sin())
      .collect();
    let table = Tensor::<2>::from_data(TensorData::new(values, [rows, TEXT_DIM]), compute.device());

    let mut weights = Vec::new();

    for (chunks, masks) in [(step.chunks, masks), (wanted, StepMasks::new(&plan, compute.device())?)] {
      let model = Model::build(&config, &basis, frame.rate_hz(), TEXT_DIM, SEED, &compute)?;
      let objective = Objective::new(&LossPart::InfoNce(InfoNce::default()), &compute)?;
      let mut stepper = Stepper::new(
        &OptimPart::Adamw(crate::parts::Adamw::default()),
        &SchedulePart::default(),
        &compute,
        10,
      )?;
      let inputs: Vec<Input<'_>> = chunks.iter().map(Input::from).collect();
      let texts = masks.texts(&table);
      let (model, objective) = stepper.grad_cache(model, objective, &inputs, &fit, &texts, &masks, (0, 10));

      weights.push((to_bpk(&model)?, to_bpk(&objective)?));
    }

    assert!(weights[0] == weights[1], "{fixture:?}: the same weights after one step");
  }

  Ok(())
}
