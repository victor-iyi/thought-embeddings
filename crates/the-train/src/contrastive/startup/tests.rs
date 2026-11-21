//! A fresh build reads no weight back, a program started early trains as one started at its first slice, and a
//! held-out model loaded over a skeleton embeds as one loaded over a fresh build.

use burn::module::Module;
use the_compute::NUMERICS_EPOCH;
use the_nn::weights::{from_bpk, to_bpk};
use the_runs::RunReader;
use the_runs::artifacts::SELECTED_MODEL;
use the_runs::event::Event;
use the_store::{Cancel, Store};
use the_view::testing;

use crate::contrastive::plain::built_over;
use crate::contrastive::state::tests::{RUNS, Result, built};
use crate::contrastive::{ContrastiveFit, Weights, load_model, model_only, read_state_file, rebuilt, run_with};
use crate::error::TrainError;
use crate::lifecycle::{Budget, Outcome, Program, ProgramInfo, Progress, RunCx, Scored, Snapshot, StatePart};
use crate::recipe::{Exec, Recipe};
use crate::testing::{HashedText, demo_stores, scratch_spec, test_compute};

#[test]
fn a_fresh_build_reads_and_uploads_no_weights_twice() -> Result<()> {
  for run in RUNS {
    let before = ContrastiveFit::device_reads();
    let built = built(run, Ok)?;

    assert_eq!(
      ContrastiveFit::device_reads() - before,
      0,
      "{}: no device read in a fresh build",
      run.0
    );

    // The model is named by its paths, as a load of its own bytes names it.
    let model = built.program.modules()?.0;
    let (loaded, _) = from_bpk(model.clone(), &to_bpk(model)?, &built.compute)?;

    assert_eq!(
      to_bpk(&loaded)?,
      to_bpk(model)?,
      "{}: ids and values as a reload makes them",
      run.0
    );
  }

  Ok(())
}

/// A contrastive program that starts nothing before its first slice: the feed starts lazily, as it once did.
struct Lazy(ContrastiveFit);

impl Program for Lazy {
  fn info(&self) -> ProgramInfo {
    self.0.info()
  }

  fn advance(&mut self, cx: &mut RunCx<'_>, budget: Budget) -> std::result::Result<Progress, TrainError> {
    self.0.advance(cx, budget)
  }

  fn evaluate(&mut self, cx: &mut RunCx<'_>) -> std::result::Result<Vec<Scored>, TrainError> {
    self.0.evaluate(cx)
  }

  fn settle(&mut self, cx: &mut RunCx<'_>) -> std::result::Result<(), TrainError> {
    self.0.settle(cx)
  }

  fn snapshot(&mut self, part: StatePart) -> std::result::Result<Snapshot, TrainError> {
    self.0.snapshot(part)
  }

  fn restore(&mut self, state: &the_store::Artifact) -> std::result::Result<(), TrainError> {
    self.0.restore(state)
  }

  fn packed(&self) -> [u64; 4] {
    self.0.packed()
  }
}

/// Every full state's weights and every non-time scalar of a run of `program` to its end.
fn trained_lines(early: bool, threads: usize) -> Result<Vec<String>> {
  let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;

  pool.install(|| {
    let built = built(RUNS[0], Ok)?;
    let (store, compute) = (built.store.clone(), built.compute.clone());
    let identity = crate::testing::identity(
      &store,
      "early",
      crate::lifecycle::Unit::Update,
      crate::lifecycle::SelectionRule::default(),
    )?;
    let key = identity.key();
    let exec = Exec::default();
    let cancel = Cancel::new();
    let program: Box<dyn Program> = if early {
      Box::new(built.program)
    } else {
      Box::new(Lazy(built.program))
    };

    let outcome = crate::lifecycle::Lifecycle::new(&store, &exec, &cancel)
      .with_compute(&compute)
      .with_unit_cadence(2)
      .run(identity, move |_| Ok(program))?;

    let Outcome::Finished(_) = outcome else {
      return Err(format!("the run ended {outcome:?}").into());
    };

    let reader = RunReader::open(&store, &key, NUMERICS_EPOCH)?;
    let mut lines = Vec::new();

    for read in reader.lines().iter().filter(|read| !read.lost) {
      match &read.line.event {
        Event::State {
          weights, unit, part, ..
        } => lines.push(format!("state {unit} {part:?} {weights}")),
        Event::Scalars { v, .. } => {
          for (name, value) in v.iter().filter(|(name, _)| !name.as_str().starts_with("time/")) {
            lines.push(format!(
              "scalar {} {} {:016x}",
              read.line.u,
              name.as_str(),
              value.to_bits()
            ));
          }
        }
        _ => {}
      }
    }

    Ok(lines)
  })
}

#[test]
fn a_program_started_early_trains_the_same_digests() -> Result<()> {
  for threads in [1, 0] {
    let early = trained_lines(true, threads)?;
    let lazy = trained_lines(false, threads)?;
    let differs = early.iter().zip(&lazy).find(|(a, b)| a != b);

    assert!(
      early.iter().any(|line| line.starts_with("state")),
      "the run published states"
    );
    assert!(
      early == lazy,
      "{threads} threads: the same weights and scalars; first difference {differs:?}"
    );
  }

  Ok(())
}

#[test]
fn a_held_out_load_from_a_skeleton_embeds_the_same_vectors() -> Result<()> {
  let (dataset, tasks, recipe) = RUNS[0];
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  demo_stores(&store)?;

  let compute = test_compute()?;
  let cancel = Cancel::new();
  let spec = scratch_spec(&store, dataset, tasks, Recipe::parse(recipe)?, 0, 1)?;
  let Outcome::Finished(run) = run_with(
    &store,
    &spec,
    &compute,
    &Exec::default(),
    &HashedText,
    &cancel,
    |life| life,
  )?
  else {
    return Err("the run did not finish".into());
  };

  // The reference: the weights loaded over a model built fresh, as a held-out load once did.
  let inputs = rebuilt(&store, &run, &cancel)?;
  let fresh = built_over(
    &inputs.frame,
    &inputs.spec.recipe,
    inputs.text.dim,
    inputs.spec.seed,
    &compute,
  )?;
  let (reference, _) = from_bpk(fresh.model, &read_state_file(run.artifact(), SELECTED_MODEL)?, &compute)?;
  let skeleton = model_only(&run, &inputs, Weights::Selected, &compute)?;

  assert_eq!(
    to_bpk(&skeleton.model)?,
    to_bpk(&reference.valid())?,
    "the same weights and ids"
  );
  assert_eq!(skeleton.montage, fresh.montage, "the same montage");
  assert!(skeleton.rate_hz.to_bits() == fresh.rate_hz.to_bits(), "the same rate");

  let mut loaded = load_model(&store, &run, Weights::Selected, &compute, &cancel)?;
  let units = loaded.units().to_vec();
  let vectors = loaded.embed(&units, &cancel)?;

  let held = crate::guard::HeldOutFrame::of(inputs.frame.clone(), &run, &inputs.spec)?;
  let mut embedder = crate::contrastive::fold::FoldEmbedder::new(
    reference.valid(),
    held.frame(),
    inputs.fitted.as_ref(),
    &inputs.spec,
    &compute,
  )?;
  let expected = embedder.embed(&units, &cancel)?;

  assert_eq!(vectors.len(), expected.len());
  assert!(
    vectors.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits()),
    "the same vectors, bit for bit"
  );

  Ok(())
}
