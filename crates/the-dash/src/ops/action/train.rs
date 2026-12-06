//! The two training actions that start runs: one run (`train_run`) and a plan's matrix (`train_matrix`), each checked
//! against the catalogue and turned into its command.

use serde::Deserialize;

use super::check::setting;
use super::{Args, Context, Feed};
use crate::ops::estimate::Asked;
use crate::ops::{MANY, Name};

/// The fields of a `train_run` action.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TrainRun {
  /// The experiment.
  experiment: Name,
  /// The dataset.
  dataset: Name,
  /// The held-out subject.
  held_out: Name,
  /// The arm; the experiment's first when absent.
  arm: Option<Name>,
  /// The seed; the experiment's first when absent.
  seed: Option<u64>,
  /// The device.
  device: Option<Name>,
  /// The feed.
  feed: Option<Feed>,
  /// The seconds between two saved states.
  checkpoint_secs: Option<u64>,
  /// `exec.*` fields changed, `PATH=VALUE`.
  #[serde(default)]
  set: Vec<String>,
  /// Whether the held-out evaluation is skipped.
  #[serde(default)]
  no_eval: bool,
}

impl TrainRun {
  /// The label and arguments of `the train run`, its fields checked against `context`.
  pub(super) fn command(&self, context: &Context<'_>) -> Result<(String, Args), String> {
    let Self {
      experiment,
      dataset,
      held_out,
      arm,
      seed,
      device,
      feed,
      checkpoint_secs,
      set,
      no_eval,
    } = self;
    let known = context.experiment(experiment, dataset)?;
    context.subject(dataset, held_out)?;

    if let (Some(arm), Some(known)) = (arm, known)
      && !known.arms.contains(arm)
    {
      return Err(format!("the experiment `{experiment}` has no arm `{arm}`"));
    }

    if let (Some(seed), Some(known)) = (seed, known)
      && !known.seeds.contains(seed)
    {
      return Err(format!("the experiment `{experiment}` has no seed {seed}"));
    }

    if let Some(device) = device {
      context.device(device)?;
    }

    if *checkpoint_secs == Some(0) {
      return Err("`checkpoint_secs` is at least 1".to_owned());
    }

    if set.len() > MANY {
      return Err(format!("at most {MANY} `set` fields"));
    }

    let seed_text = seed.map(|seed| seed.to_string());
    let checkpoint_text = checkpoint_secs.map(|secs| secs.to_string());
    let mut args = Args::new(&["train", "run", experiment, "--dataset", dataset, "--held-out", held_out]);
    args
      .flag("--arm", arm.as_deref())
      .flag("--seed", seed_text.as_deref())
      .flag("--device", device.as_deref())
      .flag("--feed", feed.map(Feed::name))
      .flag("--checkpoint-secs", checkpoint_text.as_deref());

    for field in set {
      setting(field)?;
      args.push(&[&format!("--set={field}")]);
    }

    if *no_eval {
      args.push(&["--no-eval"]);
    }

    let arm = arm
      .as_ref()
      .or_else(|| known.and_then(|known| known.arms.first()))
      .map_or_else(|| "its first arm".to_owned(), ToString::to_string);
    let seed = seed
      .or_else(|| known.and_then(|known| known.seeds.first().copied()))
      .map_or_else(|| "its first seed".to_owned(), |seed| format!("seed {seed}"));

    Ok((
      format!("Train {experiment}/{arm} on {dataset}, held out {held_out}, {seed}"),
      args,
    ))
  }
}

impl TrainRun {
  /// The one run it asks for, as the estimate reads it; `None` when its arm or seed is left to a catalogue the host
  /// cannot read.
  pub(super) fn asked(&self, context: &Context<'_>) -> Option<Asked> {
    let known = context.experiment(&self.experiment, &self.dataset).ok().flatten();
    let arm = self.arm.as_ref().or_else(|| known?.arms.first())?;
    let seed = self.seed.or_else(|| known?.seeds.first().copied())?;

    Some(Asked {
      experiment: self.experiment.to_string(),
      dataset: self.dataset.to_string(),
      runs: vec![(arm.to_string(), self.held_out.to_string(), seed)],
      device: self.device.as_ref().map(ToString::to_string),
      workers: 1,
    })
  }
}

/// The fields of a `train_matrix` action; an empty list means all of them.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TrainMatrix {
  /// The experiment.
  experiment: Name,
  /// The dataset.
  dataset: Name,
  /// The arms.
  #[serde(default)]
  arms: Vec<Name>,
  /// The folds, by held-out subject.
  #[serde(default)]
  folds: Vec<Name>,
  /// The seeds.
  #[serde(default)]
  seeds: Vec<u64>,
  /// The devices, one worker each.
  #[serde(default)]
  devices: Vec<Name>,
}

impl TrainMatrix {
  /// Every run it asks for, as the estimate reads it; `None` when an empty list is left to a catalogue or an index the
  /// host cannot read.
  pub(super) fn asked(&self, context: &Context<'_>) -> Option<Asked> {
    let known = context.experiment(&self.experiment, &self.dataset).ok().flatten();
    let or_all = |listed: &[Name], all: Option<&[Name]>| {
      if listed.is_empty() {
        all.map(<[Name]>::to_vec)
      } else {
        Some(listed.to_vec())
      }
    };
    let arms = or_all(&self.arms, known.map(|known| known.arms.as_slice()))?;
    let folds = or_all(&self.folds, context.subjects(&self.dataset))?;
    let seeds = if self.seeds.is_empty() {
      known?.seeds.clone()
    } else {
      self.seeds.clone()
    };

    let runs = arms
      .iter()
      .flat_map(|arm| {
        folds
          .iter()
          .flat_map(|fold| seeds.iter().map(|&seed| (arm.to_string(), fold.to_string(), seed)))
      })
      .collect();
    let device = match self.devices.as_slice() {
      [one] => Some(one.to_string()),
      _ => None,
    };

    Some(Asked {
      experiment: self.experiment.to_string(),
      dataset: self.dataset.to_string(),
      runs,
      device,
      workers: self.devices.len().max(1),
    })
  }

  /// The training slots it takes: one per device it names, every slot when it names none (it then takes every usable
  /// device).
  pub(super) const fn slots(&self) -> usize {
    if self.devices.is_empty() {
      usize::MAX
    } else {
      self.devices.len()
    }
  }

  /// The label and arguments of `the train matrix`, its fields checked against `context`.
  pub(super) fn command(&self, context: &Context<'_>) -> Result<(String, Args), String> {
    let Self {
      experiment,
      dataset,
      arms,
      folds,
      seeds,
      devices,
    } = self;
    let known = context.experiment(experiment, dataset)?;

    for (field, count) in [
      ("arms", arms.len()),
      ("folds", folds.len()),
      ("seeds", seeds.len()),
      ("devices", devices.len()),
    ] {
      if count > MANY {
        return Err(format!("at most {MANY} {field}"));
      }
    }

    if let Some(arm) = known.and_then(|known| arms.iter().find(|arm| !known.arms.contains(arm))) {
      return Err(format!("the experiment `{experiment}` has no arm `{arm}`"));
    }

    for fold in folds {
      context.subject(dataset, fold)?;
    }

    if let Some(seed) = known.and_then(|known| seeds.iter().find(|seed| !known.seeds.contains(seed))) {
      return Err(format!("the experiment `{experiment}` has no seed {seed}"));
    }

    for device in devices {
      context.device(device)?;
    }

    let mut args = Args::new(&["train", "matrix", experiment, "--dataset", dataset]);
    let seeds: Vec<String> = seeds.iter().map(ToString::to_string).collect();
    let listed = |names: &[Name]| names.iter().map(ToString::to_string).collect::<Vec<_>>();

    for (flag, values) in [
      ("--arms", listed(arms)),
      ("--folds", listed(folds)),
      ("--seeds", seeds),
      ("--devices", listed(devices)),
    ] {
      if !values.is_empty() {
        args.push(&[&format!("{flag}={}", values.join(","))]);
      }
    }

    let workers = match devices.len() {
      0 => String::new(),
      1 => ", one worker".to_owned(),
      n => format!(", {n} workers"),
    };

    Ok((format!("Train the {experiment} matrix on {dataset}{workers}"), args))
  }
}
