//! `Bandit`: two arms with fixed win rates and an epsilon-greedy policy, the worked example of the boundary with
//! reinforcement learning. Every draw is a function of the seed and the step, so a restored run steps on exactly.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use serde_json::json;
use the_runs::event::Event;
use the_store::counter::draw;
use the_store::{Artifact, Key};

use super::{fixture_card, read_cursor_done, read_file, u64_of};
use crate::error::TrainError;
use crate::lifecycle::{
  Boundary, Budget, LifecycleError, Program, ProgramInfo, Progress, RunCx, Scored, Snapshot, StatePart, Unit,
};

/// The stream the arms' win rates are drawn from.
const RATES: u64 = 0;
/// The stream that decides whether a step explores.
const EXPLORE: u64 = 1;
/// The stream that picks the arm an exploring step pulls.
const PICK: u64 = 2;
/// The stream that decides whether a pull wins.
const WIN: u64 = 3;

/// How often an `episode` line aggregates the steps since the last one.
const EPISODE_EVERY: Duration = Duration::from_secs(1);

/// A uniform draw in `[0, 1)` from the top 53 bits of `bits`.
#[expect(clippy::cast_precision_loss, reason = "53 bits fit an f64's mantissa exactly")]
fn uniform(bits: u64) -> f64 {
  (bits >> 11) as f64 / (1_u64 << 53) as f64
}

/// A two-armed bandit learnt by an epsilon-greedy policy: its model is the two arms' value estimates.
#[derive(Clone, Debug)]
pub struct Bandit {
  /// The seed of every draw.
  seed: u64,
  /// Steps planned.
  total: u64,
  /// How often a step explores.
  epsilon: f64,
  /// Steps between two evaluations; 0 never evaluates.
  every: u64,
  /// How long each step sleeps.
  sleep: Duration,
  /// Each arm's win rate, drawn once from the seed.
  rates: [f64; 2],
  /// The policy: each arm's estimated value.
  values: [f64; 2],
  /// Pulls of each arm.
  pulls: [u64; 2],
  /// Steps done.
  done: u64,
  /// Rewards and steps since the last `episode` line, and when it was written.
  episode: (f64, u64, Instant),
}

impl Bandit {
  /// A bandit of `total` steps under `seed`, exploring one step in ten, evaluating every `every` steps.
  #[must_use]
  pub fn new(seed: u64, total: u64, every: u64) -> Self {
    Self {
      seed,
      total,
      epsilon: 0.1,
      every,
      sleep: Duration::ZERO,
      rates: [uniform(draw(seed, RATES, 0)), uniform(draw(seed, RATES, 1))],
      values: [0.0; 2],
      pulls: [0; 2],
      done: 0,
      episode: (0.0, 0, Instant::now()),
    }
  }

  /// The same, sleeping `sleep` per step.
  #[must_use]
  pub fn sleeping(self, sleep: Duration) -> Self {
    Self { sleep, ..self }
  }

  /// The arms' win rates.
  #[must_use]
  pub fn rates(&self) -> [f64; 2] {
    self.rates
  }

  /// The `model.bpk` this bandit holds once it has done every step: what a run of it must end with.
  #[must_use]
  pub fn final_model(&self) -> Vec<u8> {
    let mut bandit = self.clone();

    while bandit.done < bandit.total {
      bandit.step();
    }

    bandit.model()
  }

  /// The `optim.bpk` this bandit holds once it has done every step: each arm's pulls.
  #[must_use]
  pub fn final_optim(&self) -> Vec<u8> {
    let mut bandit = self.clone();

    while bandit.done < bandit.total {
      bandit.step();
    }

    bandit.pulls.iter().flat_map(|pulls| pulls.to_le_bytes()).collect()
  }

  /// The arm the policy pulls when it does not explore: the higher estimate, the first on a tie.
  fn greedy(&self) -> usize {
    usize::from(self.values[1] > self.values[0])
  }

  /// One environment step: pick an arm, pull it, update its estimate. Returns the reward.
  #[expect(clippy::cast_precision_loss, reason = "pulls of a test program are far below 2^52")]
  fn step(&mut self) -> f64 {
    let index = self.done;
    let arm = if uniform(draw(self.seed, EXPLORE, index)) < self.epsilon {
      usize::from(draw(self.seed, PICK, index) & 1 == 1)
    } else {
      self.greedy()
    };
    let reward = f64::from(u8::from(uniform(draw(self.seed, WIN, index)) < self.rates[arm]));

    self.pulls[arm] += 1;
    self.values[arm] += (reward - self.values[arm]) / self.pulls[arm] as f64;
    self.done += 1;

    reward
  }

  /// The policy's two floats, little-endian.
  fn model(&self) -> Vec<u8> {
    self.values.iter().flat_map(|value| value.to_le_bytes()).collect()
  }
}

impl Program for Bandit {
  fn info(&self) -> ProgramInfo {
    ProgramInfo {
      name: "bandit",
      unit: Unit::EnvStep,
      total: Some(self.total),
      done: self.done,
      parts: Vec::new(),
    }
  }

  #[expect(clippy::cast_precision_loss, reason = "steps of a test program are far below 2^52")]
  fn advance(&mut self, cx: &mut RunCx<'_>, budget: Budget) -> Result<Progress, TrainError> {
    let mut slice = 0;
    let mut boundary = Boundary::None;

    // At least one step a slice, so a budget that ended before the call still moves the run.
    while self.done < self.total {
      if !self.sleep.is_zero() {
        std::thread::sleep(self.sleep);
      }

      let reward = self.step();
      slice += 1;
      self.episode.0 += reward;
      self.episode.1 += 1;

      // At most one aggregated line a second, however many steps there were.
      if self.episode.2.elapsed() >= EPISODE_EVERY {
        let (rewards, steps, _) = self.episode;
        let values = BTreeMap::from([
          ("reward/mean".to_owned(), rewards / steps as f64),
          ("steps".to_owned(), steps as f64),
          ("value/greedy".to_owned(), self.values[self.greedy()]),
        ]);

        cx.events.emit(self.done, Event::Episode { v: values })?;
        self.episode = (0.0, 0, Instant::now());
      }

      if self.every > 0 && self.done.is_multiple_of(self.every) {
        boundary = Boundary::Selection;
        break;
      }

      if budget.spent(slice) {
        break;
      }
    }

    if self.done >= self.total && self.every > 0 {
      boundary = Boundary::Selection;
    }

    Ok(Progress {
      done: self.done,
      finished: self.done >= self.total,
      boundary,
    })
  }

  fn evaluate(&mut self, _cx: &mut RunCx<'_>) -> Result<Vec<Scored>, TrainError> {
    // The true win rate of the arm the policy would pull: what a perfect evaluation of the policy reads.
    Ok(vec![fixture_card("bandit", self.rates[self.greedy()])?])
  }

  fn snapshot(&mut self, part: StatePart) -> Result<Snapshot, TrainError> {
    let model = self.model();
    let weights: Key = blake3::hash(&model).into();

    let mut files = vec![("model.bpk".to_owned(), model)];

    if part == StatePart::Full {
      let pulls: Vec<u8> = self.pulls.iter().flat_map(|pulls| pulls.to_le_bytes()).collect();
      files.push(("optim.bpk".to_owned(), pulls));
    }

    Ok(Snapshot {
      files,
      cursor: json!({ "program": "bandit", "done": self.done, "seed": self.seed }),
      weights,
      extra: Vec::new(),
    })
  }

  fn restore(&mut self, state: &Artifact) -> Result<(), TrainError> {
    let key = state.manifest.key;
    let model = read_file(state, "model.bpk")?;
    let pulls = read_file(state, "optim.bpk")?;

    let (values, rest) = model.as_chunks::<8>();
    let (counts, left) = pulls.as_chunks::<8>();

    let ([first, second], [one, two], [], []) = (values, counts, rest, left) else {
      return Err(unreadable(key, "the policy is not two floats and the pulls two counts"));
    };

    self.values = [f64::from_le_bytes(*first), f64::from_le_bytes(*second)];
    self.pulls = [u64_of(one, key)?, u64_of(two, key)?];
    self.done = read_cursor_done(state)?;

    Ok(())
  }
}

/// A state this program cannot read.
fn unreadable(key: Key, reason: &str) -> TrainError {
  LifecycleError::Unreadable {
    key,
    reason: reason.to_owned(),
  }
  .into()
}
