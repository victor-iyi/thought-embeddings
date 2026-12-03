//! One `AdamW` step of the windowed model under `optim.decay = "all"`, its gradients all zero: every trainable
//! parameter shrinks by the decay alone, and the constant harmonics stay as they were.

use std::collections::BTreeMap;

use burn::store::{ModuleSnapshot, bridge};
use burn::tensor::{Bool, Int, Tensor, TensorData};
use the_compute::ops::sum_all;
use the_nn::batch::{FitOp, FitScale, FitTables};
use the_nn::config::ModelConfig;
use the_nn::dropout::{MaskSource, Mode};
use the_nn::harmonics::MontageBasis;
use the_nn::model::Model;
use the_nn::windowed::WindowedBatch;
use the_store::Store;
use the_train::optim::{Stepper, rate};
use the_train::parts::OptimPart;
use the_train::testing::{WINDOWED_WINDOW, flex_compute, windowed_recipe};
use the_view::{View, testing};

use super::{Result, objective, terms};

/// The path of the constant harmonics in a built model.
const HARMONICS: &str = "Windowed.frontend.spatial_mixer.pos.harmonics";

/// The updates the step's schedule spans.
const TOTAL: u64 = 10;

/// Every float parameter of `model` by path, as f32.
fn by_path(model: &Model) -> Result<BTreeMap<String, Vec<f32>>> {
  let mut values = BTreeMap::new();

  for tensor in model.collect(None, None, false) {
    let name = tensor.name.clone();
    let data = bridge::into_data(tensor).map_err(|error| format!("{error:?}"))?;

    values.insert(name, data.try_to_vec::<f32>().map_err(|error| format!("{error:?}"))?);
  }

  Ok(values)
}

/// A batch of two readings of three fixated words over `channels` channels, every sample recorded.
fn batch(channels: usize) -> Result<WindowedBatch> {
  let device = flex_compute()?.device();
  let (rows, words, window) = (2, 3, WINDOWED_WINDOW as usize);
  let windows = rows * words;
  let samples: Vec<f32> = (0..windows * window * channels)
    .map(|at| f32::from(u8::try_from(at % 13).unwrap_or(0)) / 13.0 - 0.5)
    .collect();
  let ids = |n: usize| -> Result<Tensor<1, Int>> {
    let ids: Vec<i32> = (0..i32::try_from(n)?).collect();

    Ok(Tensor::from_data(TensorData::new(ids, [n]), device))
  };

  Ok(WindowedBatch {
    samples: Tensor::from_data(TensorData::new(samples, [windows, window, channels]), device),
    valid: Tensor::<2, Bool>::from_data(TensorData::new(vec![true; windows * window], [windows, window]), device),
    class: Tensor::<1, Int>::zeros([windows], device),
    window_keys: ids(windows)?,
    slots: Tensor::<2, Bool>::from_data(TensorData::new(vec![true; windows], [rows, words]), device),
    fixated: Tensor::<2, Bool>::from_data(TensorData::new(vec![true; windows], [rows, words]), device),
    keys: ids(rows)?,
    rows,
    words,
    update: 0,
    seed: 1,
    masks: MaskSource::Device,
  })
}

#[test]
fn one_step_of_a_windowed_model_decays_every_trainable_parameter_and_not_its_harmonics() -> Result<()> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_reading_cohort(&store, "reading", 1)?;

  let recipe = windowed_recipe(&store, "reading")?;
  let view = View::open(&store, "reading")?;
  let frame = view.frame(&view.epochs(&recipe.epoch("eeg")?)?, &recipe.signal())?;
  let config = recipe.model.config();
  let ModelConfig::Windowed(windowed) = &config else {
    return Err("the recipe trains the windowed model".into());
  };
  let montage = MontageBasis::from_positions(frame.channels(), &frame.positions()?.xyz, windowed.degree)?;
  let compute = flex_compute()?;
  let model = Model::build(&config, &montage, frame.rate_hz(), 8, 1, compute)?;
  let before = by_path(&model)?;

  // The stepper the run builds, and a loss of zero times the model's output: every gradient is zero.
  let mut stepper = Stepper::new(&recipe.optim, &recipe.schedule, compute, 10)?;
  let tables = FitTables {
    shift: vec![0.0; frame.channels().len()],
    scale: FitScale::Diagonal(vec![1.0; frame.channels().len()]),
    good: vec![1; frame.channels().len()],
    class_group: vec![0],
    class_recording: vec![0],
    channels: frame.channels().len(),
    clamp: None,
  };
  let z = model.encode(
    &batch(frame.channels().len())?,
    &FitOp::new(&tables, compute)?,
    Mode::Train,
  );
  let loss = sum_all(z).mul_scalar(0.0).reshape([1]);
  let (model, _) = stepper.step(model, objective()?, terms(loss), 0, TOTAL);
  let after = by_path(&model)?;

  let OptimPart::Adamw(adamw) = &recipe.optim;
  let factor = 1.0 - rate(&recipe.schedule, adamw.lr, 0, TOTAL) * adamw.weight_decay;
  let mut decayed = 0;

  println!("one step decays by {factor}");

  assert!(factor < 1.0, "the step decays");
  assert_eq!(before.len(), after.len());

  for (path, values) in &before {
    let moved = &after[path];

    if path == HARMONICS {
      assert_eq!(moved, values, "the harmonics, bit for bit");
      continue;
    }

    for (got, was) in moved.iter().zip(values) {
      let want = f64::from(*was) * factor;
      let gap = (f64::from(*got) - want).abs();

      // Two f32 roundings: the factor's and the product's.
      assert!(
        gap <= 2.0 * f64::from(f32::EPSILON) * want.abs(),
        "{path}: {got} is not {was} decayed ({want})"
      );
    }

    decayed += 1;
  }

  assert!(before.contains_key(HARMONICS), "the model holds its harmonics");
  assert_eq!(decayed, before.len() - 1, "every trainable parameter decayed");

  Ok(())
}
