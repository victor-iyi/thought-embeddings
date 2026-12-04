//! How long a training job is likely to take, read from the runs this store already holds: the wall time of finished
//! runs of the same experiment, arm and dataset on the same device, else a live or stopped one's rate. Never a guess:
//! with nothing to read from, the estimate says so and why.

use serde::Serialize;
use the_runs::list::RunSummary;
use the_runs::live::State;

/// The runs a training action asks for, as the estimate reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Asked {
  /// The experiment.
  pub(crate) experiment: String,
  /// The dataset.
  pub(crate) dataset: String,
  /// Each run asked for: its arm, held-out subject and seed.
  pub(crate) runs: Vec<(String, String, u64)>,
  /// The device it trains on; `None` when the action leaves it to the binary.
  pub(crate) device: Option<String>,
  /// How many runs train at once: one per device a matrix names.
  pub(crate) workers: usize,
}

/// What the page shows before a training job starts: the time it is likely to take, and what that rests on.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct Estimate {
  /// The seconds the whole job is likely to train; `None` when nothing here gives a basis.
  pub(crate) seconds: Option<f64>,
  /// The shortest and longest the basis allows, in seconds, when it holds more than one run.
  pub(crate) range: Option<[f64; 2]>,
  /// The runs the job will train: those asked for that the store does not hold finished.
  pub(crate) pending: usize,
  /// The runs asked for that are finished already, which the job skips or finds.
  pub(crate) done: usize,
  /// How many train at once.
  pub(crate) workers: usize,
  /// What the estimate rests on, in words; or why there is none.
  pub(crate) basis: String,
  /// The estimate in a few words, for the button's side: `About 20 min`, `No estimate yet`.
  pub(crate) summary: String,
}

/// One run's likely seconds, the spread of its basis, and that basis in words.
struct PerRun {
  /// The median seconds.
  seconds: f64,
  /// The shortest and longest of the basis.
  range: [f64; 2],
  /// What it rests on.
  basis: String,
}

/// The estimate of `asked` from `runs`, every run this store lists.
pub(crate) fn estimate(asked: &Asked, runs: &[RunSummary]) -> Estimate {
  let same = |run: &RunSummary| !run.scratch && run.experiment == asked.experiment && run.dataset == asked.dataset;
  let finished = |arm: &str, held: &str, seed: u64| {
    runs.iter().any(|run| {
      same(run) && run.state == State::Finished && run.arm == arm && run.held_out == held && run.seed == seed
    })
  };

  let pending: Vec<&(String, String, u64)> = asked
    .runs
    .iter()
    .filter(|(arm, held, seed)| !finished(arm, held, *seed))
    .collect();
  let done = asked.runs.len() - pending.len();
  let workers = asked.workers.max(1);
  let base = Estimate {
    seconds: None,
    range: None,
    pending: pending.len(),
    done,
    workers,
    basis: String::new(),
    summary: "No estimate yet".to_owned(),
  };

  if pending.is_empty() {
    return Estimate {
      seconds: Some(0.0),
      basis: "Every run asked for is finished already: the job finds them and trains nothing.".to_owned(),
      summary: "Nothing to train".to_owned(),
      ..base
    };
  }

  // Each arm is reckoned once: its runs differ only in fold and seed, which move the time far less than the recipe.
  let mut arms: Vec<&str> = pending.iter().map(|(arm, _, _)| arm.as_str()).collect();
  arms.sort_unstable();
  arms.dedup();

  let mut total = 0.0;
  let mut low = 0.0;
  let mut high = 0.0;
  let mut bases = Vec::with_capacity(arms.len());

  for arm in arms {
    let Some(per) = per_run(asked, arm, runs) else {
      let device = asked
        .device
        .as_deref()
        .map_or_else(String::new, |device| format!(" on {device}"));

      return Estimate {
        basis: format!(
          "No {}/{arm} run on {} has trained{device} in this store yet, so there is nothing to estimate from. Once \
           it starts, its page shows its rate and the time left.",
          asked.experiment, asked.dataset
        ),
        ..base
      };
    };

    let count = as_f64(pending.iter().filter(|(other, _, _)| other == arm).count());
    total += per.seconds * count;
    low += per.range[0] * count;
    high += per.range[1] * count;
    bases.push(per.basis);
  }

  // Runs spread over the workers; none starts before one ends, so the job lasts at least its longest run.
  let spread = |seconds: f64| seconds / as_f64(workers.min(pending.len()));

  let seconds = spread(total);
  let range = (high > low).then(|| [spread(low), spread(high)]);
  let runs = match (pending.len(), workers.min(pending.len())) {
    (1, _) => String::new(),
    (count, 1) => format!(" for {count} runs, one at a time"),
    (count, at_once) => format!(" for {count} runs, {at_once} at a time"),
  };

  Estimate {
    seconds: Some(seconds),
    range,
    basis: bases.join(" "),
    summary: format!("About {}{runs}", duration(seconds)),
    ..base
  }
}

/// One run of `arm`'s likely seconds: the median wall time of the finished runs like it, else the units left at a
/// live or stopped one's rate; `None` when no run like it has trained here.
fn per_run(asked: &Asked, arm: &str, runs: &[RunSummary]) -> Option<PerRun> {
  let device = asked.device.as_deref();
  let like = |run: &&RunSummary| {
    !run.scratch
      && run.experiment == asked.experiment
      && run.dataset == asked.dataset
      && run.arm == arm
      && device.is_none_or(|device| run.device == device)
  };
  let on = device.map_or_else(|| " on any device".to_owned(), |device| format!(" on {device}"));

  // A finished run's record is published when its training ends, before its held-out evaluation.
  let mut walls: Vec<f64> = runs
    .iter()
    .filter(like)
    .filter(|run| run.state == State::Finished && run.started_unix_ms > 0 && run.updated_unix_ms > run.started_unix_ms)
    .map(|run| float(run.updated_unix_ms - run.started_unix_ms) / 1000.0)
    .collect();

  if !walls.is_empty() {
    walls.sort_by(f64::total_cmp);
    let (first, last) = (walls[0], walls[walls.len() - 1]);
    let runs = if walls.len() == 1 { "run" } else { "runs" };

    return Some(PerRun {
      seconds: median(&walls),
      range: [first, last],
      basis: format!(
        "{}/{arm}: {} finished {runs} on {}{on} trained in {}. The held-out evaluation adds to it.",
        asked.experiment,
        walls.len(),
        asked.dataset,
        span(first, last)
      ),
    });
  }

  // No run finished: a run that trained a while gives its rate, over every unit a run of this recipe plans.
  runs
    .iter()
    .filter(like)
    .filter_map(|run| Some((run, run.rate.filter(|rate| *rate > 0.0)?, run.total?)))
    .max_by(|a, b| a.0.done.cmp(&b.0.done))
    .map(|(run, rate, total)| {
      let seconds = float(total) / rate;

      PerRun {
        seconds,
        range: [seconds, seconds],
        basis: format!(
          "{}/{arm}: run {} trained {rate:.2} updates a second{on}; a run plans {total} updates. No run like it \
           has finished here yet, so this is a first reading.",
          asked.experiment, run.id
        ),
      }
    })
}

/// The middle of `sorted`, or the mean of its two middles.
fn median(sorted: &[f64]) -> f64 {
  let middle = sorted.len() / 2;

  if sorted.len().is_multiple_of(2) {
    f64::midpoint(sorted[middle - 1], sorted[middle])
  } else {
    sorted[middle]
  }
}

/// `first` to `last` seconds in words: one duration when they match.
fn span(first: f64, last: f64) -> String {
  if (last - first).abs() < 30.0 {
    duration(first)
  } else {
    format!("{} to {}", duration(first), duration(last))
  }
}

/// A duration in seconds as a person reads it: `45 s`, `21 min`, `3 h 05 min`.
fn duration(seconds: f64) -> String {
  let whole = seconds.round();

  if whole < 60.0 {
    return format!("{whole} s");
  }

  let minutes = (seconds / 60.0).round();

  if minutes < 60.0 {
    return format!("{minutes} min");
  }

  let hours = (minutes / 60.0).floor();

  format!("{hours} h {:02} min", minutes - hours * 60.0)
}

/// A count as a float.
#[expect(clippy::cast_precision_loss, reason = "a count of runs is far below 2^53")]
fn as_f64(count: usize) -> f64 {
  count as f64
}

/// A run's milliseconds or units as a float.
#[expect(
  clippy::cast_precision_loss,
  reason = "a run's milliseconds and units are far below 2^53"
)]
fn float(value: u64) -> f64 {
  value as f64
}

#[cfg(test)]
mod tests;
