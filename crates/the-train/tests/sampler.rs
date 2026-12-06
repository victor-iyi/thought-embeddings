//! The five properties of the sampler: every training reading once an epoch, one task a batch, no stimulus twice a
//! batch, plan `n` rebuilt after a restart equal to plan `n`, and one thread equal to all cores; and the guard that
//! keeps a held-out unit out of what it samples.

use std::collections::BTreeMap;
use std::error::Error;
use std::sync::Arc;

use serde::de::DeserializeOwned;
use the_store::Store;
use the_train::guard::TrainFrame;
use the_train::parts::{LengthBands, SamplerPart, Uniform};
use the_train::sampler::{Sampler, SamplerError, sampler};
use the_view::{Epoch, Policy, Protocol, Role, Signal, Split, Splits, UNSET, View, testing};

/// The synthetic datasets the samplers are held to.
#[derive(Clone, Copy, Debug)]
enum Fixture {
  /// Six subjects, two tasks, shared and near-duplicate sentences: one epoch per sentence.
  Readers,
  /// Four subjects reading fixated words: one epoch per word.
  Reading,
  /// Five subjects' cued trials with class labels, no words: one length class.
  Trials,
}

const FIXTURES: [Fixture; 3] = [Fixture::Readers, Fixture::Reading, Fixture::Trials];

/// A fold of a fixture as training sees it, with the store it lives in.
struct Folded {
  /// Keeps the store's folder alive.
  _root: tempfile::TempDir,
  /// The fold's splits.
  splits: Splits,
  /// What training may see.
  train: TrainFrame,
}

/// The IR's value named `name` (an event or stream kind): this crate reaches the IR through the view.
fn ir<K: DeserializeOwned>(name: &str) -> Result<K, serde_json::Error> {
  serde_json::from_value(serde_json::Value::String(name.to_owned()))
}

/// Fold `fold` of `fixture` under leave-one-subject-out.
fn folded(fixture: Fixture, fold: usize) -> Result<Folded, Box<dyn Error>> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;

  let (anchor, unit, signal) = match fixture {
    Fixture::Readers => {
      testing::readers(&store, "data")?;
      (ir("sentence")?, ir("sentence")?, Signal::default())
    }
    Fixture::Reading => {
      testing::reading_cohort(&store, "data")?;
      (ir("fixation")?, ir("sentence")?, Signal::default())
    }
    Fixture::Trials => {
      testing::trial_cohort(&store, "data")?;
      (ir("trial")?, ir("trial")?, Signal::default().rate(250.0))
    }
  };

  let view = View::open(&store, "data")?;
  let stream = view.stream(ir("neural")?)?.to_owned();
  let epochs = view.epochs(&Epoch::new(anchor, stream).policy(Policy::Largest))?;
  let masks = view.masks(&epochs, unit)?;
  let splits = view.splits(&Split::new(Protocol::Loso, unit))?;
  let frame = view.frame(&epochs, &signal)?.fold(&masks, &splits, fold)?;
  let train = TrainFrame::new(frame, &splits)?;

  Ok(Folded {
    _root: root,
    splits,
    train,
  })
}

/// The two samplers at small sizes: length bands of 8 readings, 2 readers a stimulus, and uniform batches of 4.
fn parts() -> [SamplerPart; 2] {
  [
    SamplerPart::LengthBands(LengthBands {
      batch: 8,
      readers: 2,
      jitter: 1.0,
    }),
    SamplerPart::Uniform(Uniform { batch: 4 }),
  ]
}

/// The training units with a text: what every epoch must hold once.
fn sampled(train: &TrainFrame) -> Vec<u32> {
  train
    .train()
    .iter()
    .copied()
    .filter(|&unit| train.unit(unit).is_some_and(|info| info.stimulus != UNSET))
    .collect()
}

#[test]
fn every_training_reading_appears_once_an_epoch_and_a_batch_is_one_task() -> Result<(), Box<dyn Error>> {
  for fixture in FIXTURES {
    let folded = folded(fixture, 0)?;
    let expected = sampled(&folded.train);

    assert!(!expected.is_empty(), "{fixture:?}: the fold trains on something");

    for part in parts() {
      let sampler = sampler(&folded.train, &part, 7)?;

      for epoch in 0..3 {
        let plan = sampler.plan(epoch);
        let mut seen: Vec<u32> = plan.batches().flatten().copied().collect();
        seen.sort_unstable();

        assert_eq!(
          seen, expected,
          "{fixture:?} {part:?} epoch {epoch}: each training reading once"
        );

        for batch in plan.batches() {
          let tasks: Vec<u32> = batch
            .iter()
            .map(|&unit| folded.train.unit(unit).map_or(UNSET, |info| info.task))
            .collect();

          assert!(
            batch.len() <= part.batch() as usize,
            "{fixture:?}: a batch fits its size"
          );
          assert!(
            tasks.windows(2).all(|pair| pair[0] == pair[1]),
            "{fixture:?} {part:?}: one task a batch"
          );
        }

        assert_eq!(sampler.epoch_len(epoch), plan.len() as u64);
      }

      assert_eq!(
        sampler.total(3),
        (0..3).map(|epoch| sampler.epoch_len(epoch)).sum::<u64>(),
        "the total is the sum of the epochs' batches"
      );
    }
  }

  Ok(())
}

#[test]
fn a_stimulus_is_one_group_of_at_most_readers_readings_in_a_batch() -> Result<(), Box<dyn Error>> {
  for fixture in FIXTURES {
    let folded = folded(fixture, 1)?;
    let sampler = sampler(&folded.train, &parts()[0], 3)?;

    for epoch in 0..4 {
      for batch in sampler.plan(epoch).batches() {
        let mut stimuli: BTreeMap<u32, Vec<usize>> = BTreeMap::new();

        for (at, &unit) in batch.iter().enumerate() {
          let stimulus = folded.train.unit(unit).map_or(UNSET, |info| info.stimulus);
          stimuli.entry(stimulus).or_default().push(at);
        }

        for (stimulus, places) in stimuli {
          assert!(
            places.len() <= 2,
            "{fixture:?}: stimulus {stimulus} has {} readings",
            places.len()
          );
          assert!(
            places.windows(2).all(|pair| pair[1] == pair[0] + 1),
            "{fixture:?}: stimulus {stimulus}'s readings are one group, side by side"
          );
        }
      }
    }
  }

  Ok(())
}

#[test]
fn without_jitter_a_batch_runs_through_rising_lengths() -> Result<(), Box<dyn Error>> {
  let folded = folded(Fixture::Readers, 0)?;
  let part = SamplerPart::LengthBands(LengthBands {
    batch: 6,
    readers: 1,
    jitter: 0.0,
  });
  let sampler = sampler(&folded.train, &part, 11)?;

  for batch in sampler.plan(0).batches() {
    let words: Vec<u32> = batch
      .iter()
      .filter_map(|&unit| folded.train.unit(unit))
      .map(|info| info.words)
      .collect();

    assert!(
      words.windows(2).all(|pair| pair[0] <= pair[1]),
      "lengths {words:?} rise"
    );
  }

  Ok(())
}

#[test]
fn a_plan_rebuilt_after_a_restart_is_the_same_plan() -> Result<(), Box<dyn Error>> {
  for fixture in FIXTURES {
    let folded = folded(fixture, 0)?;

    for part in parts() {
      let first = sampler(&folded.train, &part, 5)?;
      let again = sampler(&folded.train, &part, 5)?;
      let other = sampler(&folded.train, &part, 6)?;
      let mut units = Vec::new();
      let mut more = Vec::new();

      for epoch in [2, 0, 1] {
        assert_eq!(
          first.plan(epoch),
          again.plan(epoch),
          "{fixture:?}: epoch {epoch} planned twice"
        );
        assert_eq!(first.digest(epoch), again.digest(epoch));
        again.check(epoch, first.digest(epoch))?;

        for index in 0..first.epoch_len(epoch) {
          first.batch(epoch, index, &mut units);
          again.batch(epoch, index, &mut more);
          assert_eq!(units, more, "{fixture:?}: batch {index} of epoch {epoch}");
        }
      }

      assert_ne!(first.digest(0), first.digest(1), "{fixture:?}: epochs differ");

      if first.plan(0).len() > 1 {
        assert_ne!(
          first.digest(0),
          other.digest(0),
          "{fixture:?}: another seed, another plan"
        );
      }

      let changed = other
        .check(0, first.digest(0))
        .map_or_else(|error| error.to_string(), |()| String::new());

      assert!(
        first.plan(0).len() <= 1 || changed.contains("the sampler changed since this run was sealed"),
        "{changed}"
      );
    }
  }

  Ok(())
}

#[test]
fn one_thread_plans_what_every_core_plans() -> Result<(), Box<dyn Error>> {
  let one = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;

  for fixture in FIXTURES {
    let folded = folded(fixture, 0)?;

    for part in parts() {
      let wide: Vec<_> = {
        let sampler = sampler(&folded.train, &part, 9)?;
        (0..3).map(|epoch| sampler.digest(epoch)).collect()
      };
      let narrow: Vec<_> = one.install(|| -> Result<_, String> {
        let sampler = sampler(&folded.train, &part, 9).map_err(|error| error.to_string())?;
        Ok((0..3).map(|epoch| sampler.digest(epoch)).collect())
      })?;

      assert_eq!(wide, narrow, "{fixture:?} {part:?}");
    }
  }

  Ok(())
}

#[test]
fn the_train_frame_holds_training_and_validation_units_only() -> Result<(), Box<dyn Error>> {
  for fixture in FIXTURES {
    let folded = folded(fixture, 0)?;
    let members = folded.splits.members(0);
    let train = &folded.train;

    assert_eq!(
      train.train(),
      members
        .role(Role::Train)
        .iter()
        .copied()
        .filter(|&unit| !train.members(unit).is_empty())
        .collect::<Vec<_>>()
    );
    assert!(
      train
        .validation()
        .iter()
        .all(|&unit| train.unit(unit).is_some_and(|info| info.role == Some(Role::Validation)))
    );

    for role in [Role::Test, Role::Calibration] {
      for &unit in members.role(role) {
        assert!(
          train.unit(unit).is_none(),
          "{fixture:?}: {role:?} unit {unit} is not training's"
        );
        assert_eq!(
          train.members(unit),
          &[] as &[u32],
          "{fixture:?}: a {role:?} unit has no members here"
        );
      }
    }

    let held: Vec<u32> = members.role(Role::Test).to_vec();
    let epochs = train.epochs();

    assert!(
      held
        .iter()
        .all(|&unit| train.members(unit).iter().all(|row| epochs.binary_search(row).is_err())),
      "{fixture:?}: no held-out epoch is listed"
    );
  }

  Ok(())
}

#[test]
fn a_frame_outside_a_fold_and_bad_settings_are_refused() -> Result<(), Box<dyn Error>> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  testing::readers(&store, "data")?;

  let view = View::open(&store, "data")?;
  let epochs = view.epochs(&Epoch::new(ir("sentence")?, "eeg"))?;
  let splits = view.splits(&Split::new(Protocol::Loso, ir("sentence")?))?;
  let frame = view.frame(&epochs, &Signal::default())?;
  let Err(refused) = TrainFrame::new(frame, &splits) else {
    return Err("a frame outside a fold is refused".into());
  };
  let refused = refused.to_string();

  assert!(refused.contains("fold"), "{refused}");

  let folded = folded(Fixture::Readers, 0)?;

  for (batch, readers, jitter) in [(0, 1, 1.0), (4, 0, 1.0), (4, 5, 1.0), (4, 2, -1.0), (4, 2, f64::NAN)] {
    let part = SamplerPart::LengthBands(LengthBands { batch, readers, jitter });
    let Err(error) = sampler(&folded.train, &part, 0) else {
      return Err(format!("{part:?} is refused").into());
    };

    assert!(
      matches!(error, the_train::error::TrainError::Sampler(SamplerError::Invalid(_))),
      "{error}"
    );
  }

  Ok(())
}

#[test]
fn the_sampler_is_shared_across_threads() -> Result<(), Box<dyn Error>> {
  let folded = folded(Fixture::Reading, 0)?;
  let sampler: Arc<dyn Sampler> = sampler(&folded.train, &parts()[0], 1)?;
  let expected = sampler.digest(4);
  let digests: Vec<_> = std::thread::scope(|scope| {
    let handles: Vec<_> = (0..4)
      .map(|_| {
        let sampler = Arc::clone(&sampler);
        scope.spawn(move || sampler.digest(4))
      })
      .collect();

    handles.into_iter().filter_map(|handle| handle.join().ok()).collect()
  });

  assert_eq!(digests, vec![expected; 4]);

  Ok(())
}
