//! One batch's loss falls below a set bound in a set number of updates on Flex: the model, the loss, the gradient
//! and `AdamW` are wired so that training moves the loss down; and the windowed model learns one batch of fixated
//! words in its own layout the same way.

use std::error::Error;
use std::sync::Arc;

use burn::tensor::{Tensor, TensorData};
use the_nn::batch::FitOp;
use the_nn::harmonics::MontageBasis;
use the_nn::model::{Mode, Model};
use the_store::Store;
use the_train::feed::windowed::WindowedHost;
use the_train::feed::{Feed, FeedMode, FeedOptions, FeedSource};
use the_train::guard::TrainFrame;
use the_train::objective::{Objective, StepMasks};
use the_train::optim::Stepper;
use the_train::parts::{Constant, SchedulePart};
use the_train::recipe::Recipe;
use the_train::sampler::sampler;
use the_train::testing::{DEMO_RECIPE, HASHED_DIM, HashedText, WINDOWED_WINDOW, test_compute, windowed_recipe};
use the_view::{Protocol, Split, View, testing};

type TestResult = Result<(), Box<dyn Error>>;

/// Updates on the one batch.
const UPDATES: usize = 200;

// Measured on Flex with this build: 2.198 at the first update, 1.373 at the 200th, 1.370 at the 400th. The
// contrastive terms reach ln 2 (two candidates an anchor that the synthetic readings barely tell apart) and the
// variance term most of the rest. The bound sits between the start and the plateau.
/// The total loss the batch must fall below by the last update.
const BOUND: f64 = 1.6;

#[test]
fn one_batch_is_learned_below_the_bound_in_a_set_number_of_updates() -> TestResult {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_readers(&store, "demo")?;

  let compute = test_compute()?;
  // No dropout and a constant rate, at ten times the demo's: one batch, fitted as hard as it can be.
  let recipe = Recipe::parse(DEMO_RECIPE)?
    .with("model.dropout", serde_json::json!(0.0))?
    .with("optim.lr", serde_json::json!(1e-2))?;

  let view = View::open(&store, "demo")?;
  let epochs = view.epochs(&recipe.epoch("eeg")?)?;
  let masks = view.masks(&epochs, recipe.unit_kind())?;
  let splits = view.splits(&Split::new(Protocol::Loso, recipe.unit_kind()))?;
  let folded = view.frame(&epochs, &recipe.signal())?.fold(&masks, &splits, 0)?;
  let fitted = folded.fit(&recipe.fit_spec().ok_or("the demo fits a z-score")?)?;

  let frame = Arc::new(TrainFrame::new(folded.clone(), &splits)?);
  let source = FeedSource::new(Arc::clone(&frame), Some(&fitted))?;
  let plans = sampler(&frame, &recipe.sampler, 1)?;
  let mut feed = Feed::start(source, plans, (0, 0), &FeedOptions::from_recipe(&recipe, 1), &compute)?;
  let (batch, plan) = feed.next()?.ok_or("the first epoch has a batch")?;

  let config = recipe.model.config();
  let positions = folded.positions()?;
  let degree = match &config {
    the_nn::config::ModelConfig::Encoder(encoder) => encoder.degree,
    the_nn::config::ModelConfig::Windowed(windowed) => windowed.degree,
  };
  let montage = MontageBasis::from_positions(folded.channels(), &positions.xyz, degree)?;
  let mut model = Model::build(&config, &montage, folded.rate_hz(), HASHED_DIM, 1, &compute)?;
  let mut objective = Objective::new(&recipe.loss, &compute)?;
  let constant = SchedulePart::Constant(Constant {});
  let mut stepper = Stepper::new(&recipe.optim, &constant, &compute, 1)?;
  let fit = FitOp::new(feed.source().fit_tables(), &compute)?;

  let table: Vec<f32> = splits.stimuli().iter().flat_map(|&id| HashedText::vector(id)).collect();
  let table = Tensor::<2>::from_data(
    TensorData::new(table, [splits.stimuli().len(), HASHED_DIM]),
    compute.device(),
  );
  let step = StepMasks::new(&plan, compute.device())?;
  let texts = step.texts(&table);

  let mut losses = Vec::with_capacity(UPDATES);

  for update in 0..UPDATES {
    let z = model.encode(&batch, &fit, Mode::Train);
    let terms = objective.forward(z, texts.clone(), &step);

    (model, objective) = stepper.step(model, objective, terms, update as u64, UPDATES as u64);

    for (_, values) in stepper.drain()? {
      losses.push(values["loss/total"]);
    }
  }

  let (first, last) = (losses[0], losses[losses.len() - 1]);
  println!(
    "loss over {UPDATES} updates on one batch of {} readings: {first:.4} -> {last:.4}",
    plan.rows()
  );

  assert_eq!(losses.len(), UPDATES, "one loss per update");
  assert!(losses.iter().all(|loss| loss.is_finite()), "every loss is finite");
  assert!(
    last < BOUND,
    "the loss {last:.4} is not below {BOUND} after {UPDATES} updates"
  );
  assert!(last < first, "the loss fell");

  Ok(())
}

/// Updates of the windowed model on its one batch.
const WINDOWED_UPDATES: usize = 200;

// Measured on Flex with this build: 1.179 at the first update, 0.750 at the 200th, on 8 readings of fixated words.
// The bound sits between the start and the end.
/// The total loss the windowed model's batch must fall below by the last update.
const WINDOWED_BOUND: f64 = 0.95;

#[test]
fn a_windowed_model_overfits_one_batch_of_fixated_words() -> TestResult {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_reading_cohort(&store, "reading", 1)?;

  let compute = test_compute()?;
  // No dropout and a constant rate, at ten times the demo's.
  let recipe = windowed_recipe(&store, "reading")?
    .with("model.dropout", serde_json::json!(0.0))?
    .with("optim.lr", serde_json::json!(1e-2))?;

  let view = View::open(&store, "reading")?;
  let epochs = view.epochs(&recipe.epoch("eeg")?)?;
  let masks = view.masks(&epochs, recipe.unit_kind())?;
  let splits = view.splits(&Split::new(Protocol::Loso, recipe.unit_kind()))?;
  let folded = view.frame(&epochs, &recipe.signal())?.fold(&masks, &splits, 0)?;
  let fitted = folded.fit(&recipe.fit_spec().ok_or("the recipe fits a z-score")?)?;

  // The windowed layout is planned, then laid out from the plan, as a run lays it out.
  let frame = Arc::new(TrainFrame::new(folded.clone(), &splits)?);
  let source = FeedSource::new(Arc::clone(&frame), Some(&fitted))?;
  let plans = sampler(&frame, &recipe.sampler, 1)?;
  let options = FeedOptions {
    plan_only: true,
    mode: FeedMode::Stream,
    ..FeedOptions::from_recipe(&recipe, 1)
  };
  let mut feed = Feed::start(source, plans, (0, 0), &options, &compute)?;
  let plan = feed.next_plan()?.ok_or("the first epoch has a batch")?;
  let mut host = WindowedHost::default();
  host.build(feed.source(), &plan, WINDOWED_WINDOW as usize, &options.ladder)?;
  let batch = host.upload(&plan, 1, &compute);

  let config = recipe.model.config();
  let the_nn::config::ModelConfig::Windowed(windowed) = &config else {
    return Err("the recipe trains the windowed model".into());
  };
  let positions = folded.positions()?;
  let montage = MontageBasis::from_positions(folded.channels(), &positions.xyz, windowed.degree)?;
  let mut model = Model::build(&config, &montage, folded.rate_hz(), HASHED_DIM, 1, &compute)?;
  let mut objective = Objective::new(&recipe.loss, &compute)?;
  let constant = SchedulePart::Constant(Constant {});
  let mut stepper = Stepper::new(&recipe.optim, &constant, &compute, 1)?;
  let fit = FitOp::new(feed.source().fit_tables(), &compute)?;

  let table: Vec<f32> = splits.stimuli().iter().flat_map(|&id| HashedText::vector(id)).collect();
  let table = Tensor::<2>::from_data(
    TensorData::new(table, [splits.stimuli().len(), HASHED_DIM]),
    compute.device(),
  );
  let step = StepMasks::new(&plan, compute.device())?;
  let texts = step.texts(&table);

  let mut losses = Vec::with_capacity(WINDOWED_UPDATES);

  for update in 0..WINDOWED_UPDATES {
    let z = model.encode(&batch, &fit, Mode::Train);
    let terms = objective.forward(z, texts.clone(), &step);

    (model, objective) = stepper.step(model, objective, terms, update as u64, WINDOWED_UPDATES as u64);

    for (_, values) in stepper.drain()? {
      losses.push(values["loss/total"]);
    }
  }

  let (first, last) = (losses[0], losses[losses.len() - 1]);
  println!(
    "windowed loss over {WINDOWED_UPDATES} updates on one batch of {} readings: {first:.4} -> {last:.4}",
    plan.rows()
  );

  assert_eq!(losses.len(), WINDOWED_UPDATES, "one loss per update");
  assert!(losses.iter().all(|loss| loss.is_finite()), "every loss is finite");
  assert!(
    last < WINDOWED_BOUND,
    "the loss {last:.4} is not below {WINDOWED_BOUND} after {WINDOWED_UPDATES} updates"
  );
  assert!(last < first, "the loss fell");

  Ok(())
}
