//! The lengths a step is made of: how many samples each word's window has, and how many words each reading has.
//!
//! A real run reads them from its frame (`--corpus ID` names a built dataset). Without one, a synthetic histogram
//! stands in: five quantiles of a window's samples and of a reading's words, one window per word, spread over as
//! many windows as the step needs. A step's cost depends on these lengths far more than on their order, so only the
//! quantiles are kept.

use the::store::counter::draw;

/// Where each quantile of a window's samples falls: the minimum, the median, the 90th and 99th percentiles, the
/// maximum.
const WINDOW_QUANTILES: [(f64, f64); 5] = [(0.0, 51.0), (0.5, 121.0), (0.9, 197.0), (0.99, 318.0), (1.0, 770.0)];

/// The same for the words of a reading.
const READING_QUANTILES: [(f64, f64); 5] = [(0.0, 1.0), (0.5, 11.0), (0.9, 20.0), (0.99, 28.0), (1.0, 37.0)];

/// The stream of draws that orders the lengths, so a step does not read them smallest first.
const ORDER: u64 = 0x006c_656e_6774_6873;

/// The lengths of one step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Workload {
  /// The samples of each word's window, reading by reading.
  pub(crate) windows: Vec<u32>,
  /// The words of each reading; they sum to `windows.len()`.
  pub(crate) readings: Vec<u32>,
}

impl Workload {
  /// `readings` readings drawn from the histogram, and one window of the histogram's for every word.
  pub(crate) fn histogram(readings: usize) -> Self {
    let words = spread(&READING_QUANTILES, readings, 1);
    let total = words.iter().map(|&count| count as usize).sum();

    Self {
      windows: spread(&WINDOW_QUANTILES, total, 2),
      readings: words,
    }
  }

  /// Where [`histogram`](Self::histogram)'s lengths come from, by the histogram's own numbers, for the note.
  pub(crate) fn histogram_origin() -> String {
    let [(_, shortest), (_, window), .., (_, longest)] = WINDOW_QUANTILES;
    let [(_, fewest), (_, words), .., (_, most)] = READING_QUANTILES;

    format!(
      "a synthetic histogram, {shortest} to {longest} samples a window (median {window}), {fewest} to {most} words a \
       reading (median {words})"
    )
  }

  /// A step of a few short windows, for a quick run: two readings of three and two words.
  pub(crate) fn tiny() -> Self {
    Self {
      windows: vec![57, 84, 121, 60, 90],
      readings: vec![3, 2],
    }
  }

  /// A step of a few short windows whose shape moves with `extra`: two readings, the second of `2 + extra` words.
  pub(crate) fn tiny_of(extra: usize) -> Self {
    let windows = (0..5 + extra)
      .map(|at| 57 + u32::try_from(at * 13 % 90).unwrap_or(0))
      .collect();

    Self {
      windows,
      readings: vec![3, 2 + u32::try_from(extra).unwrap_or(0)],
    }
  }

  /// This workload's first `readings` readings, with their windows.
  pub(crate) fn first(&self, readings: usize) -> Self {
    let readings = readings.min(self.readings.len());
    let words: usize = self.readings[..readings].iter().map(|&count| count as usize).sum();

    Self {
      windows: self.windows[..words].to_vec(),
      readings: self.readings[..readings].to_vec(),
    }
  }

  /// The most words any reading has.
  pub(crate) fn most_words(&self) -> usize {
    self.readings.iter().copied().max().unwrap_or(0) as usize
  }

  /// A one-line account of where the lengths came from, for the note under the table.
  pub(crate) fn describe(&self, origin: &str) -> String {
    let longest = self.windows.iter().copied().max().unwrap_or(0);

    format!(
      "lengths: {origin}: {} readings, {} windows of up to {longest} samples, up to {} words a reading",
      self.readings.len(),
      self.windows.len(),
      self.most_words()
    )
  }
}

/// `count` values whose quantiles follow `anchors`, in an order fixed by `stream`.
///
/// Value `i` is the quantile at `(i + 0.5) / count`, interpolated between the anchors and rounded; the values are
/// then shuffled by a stateless draw, so the same count always gives the same list.
fn spread(anchors: &[(f64, f64)], count: usize, stream: u64) -> Vec<u32> {
  let mut keyed: Vec<(u64, u32)> = (0..count)
    .map(|index| {
      #[expect(clippy::cast_precision_loss, reason = "a step has a few thousand windows at most")]
      let at = (index as f64 + 0.5) / count as f64;

      #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a length is a small positive count"
      )]
      let value = quantile(anchors, at).round() as u32;

      (draw(ORDER, stream, index as u64), value)
    })
    .collect();

  keyed.sort_unstable();

  keyed.into_iter().map(|(_, value)| value).collect()
}

/// The value at `at` of the piecewise-linear curve through `anchors`, whose first and last points sit at 0 and 1.
fn quantile(anchors: &[(f64, f64)], at: f64) -> f64 {
  for pair in anchors.windows(2) {
    let ((low_at, low), (high_at, high)) = (pair[0], pair[1]);

    if at <= high_at {
      return low + (high - low) * (at - low_at) / (high_at - low_at);
    }
  }

  anchors.last().map_or(0.0, |&(_, value)| value)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn the_histogram_keeps_the_quantiles_it_is_made_from() {
    let workload = Workload::histogram(400);
    let mut windows = workload.windows.clone();
    windows.sort_unstable();

    let at = |share: f64| {
      #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "an index of a test list of a few hundred windows"
      )]
      let index = (share * windows.len() as f64) as usize;

      windows[index.min(windows.len() - 1)]
    };

    assert!((115..=127).contains(&at(0.5)), "median {}", at(0.5));
    assert!((300..=335).contains(&at(0.99)), "99th percentile {}", at(0.99));
    assert!(
      windows.first().is_some_and(|&shortest| shortest >= 51),
      "no window under the shortest fixation"
    );
    assert!(
      windows.last().is_some_and(|&longest| longest <= 770),
      "no window over the longest fixation"
    );
  }

  #[test]
  fn the_windows_are_one_for_every_word_and_the_same_every_time() {
    let workload = Workload::histogram(32);
    let words: usize = workload.readings.iter().map(|&count| count as usize).sum();

    assert_eq!(workload.windows.len(), words);
    assert_eq!(workload, Workload::histogram(32));
    assert!(workload.readings.iter().all(|&count| (1..=37).contains(&count)));
  }

  #[test]
  fn the_histogram_is_described_by_its_own_numbers() {
    assert_eq!(
      Workload::histogram_origin(),
      "a synthetic histogram, 51 to 770 samples a window (median 121), 1 to 37 words a reading (median 11)"
    );
  }

  #[test]
  fn the_first_readings_take_their_own_windows() {
    let workload = Workload::histogram(10);
    let head = workload.first(3);
    let words: usize = head.readings.iter().map(|&count| count as usize).sum();

    assert_eq!(head.readings, workload.readings[..3]);
    assert_eq!(head.windows, workload.windows[..words]);
  }
}
