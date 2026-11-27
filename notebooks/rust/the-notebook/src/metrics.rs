//! The metric names every frame and figure of this crate uses: the names Verdict's cards print.

use the::verdict::MetricName;

/// Top-1 accuracy, as the cards print it.
pub const TOP_1: &str = "top-1";
/// Top-5 accuracy.
pub const TOP_5: &str = "top-5";
/// Top-10 accuracy.
pub const TOP_10: &str = "top-10";
/// The mean reciprocal rank.
pub const MRR: &str = "MRR";
/// The mean rank percentile.
pub const RANK_PERCENTILE: &str = "rank percentile";

/// Every metric a card holds, in the cards' order.
pub const ALL: [&str; 5] = [TOP_1, TOP_5, TOP_10, MRR, RANK_PERCENTILE];

/// The name frames give `metric`: the one the cards print.
#[must_use]
pub fn name(metric: MetricName) -> String {
  metric.to_string()
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn every_constant_is_the_name_the_cards_print() {
    let printed = [
      MetricName::Top(1),
      MetricName::Top(5),
      MetricName::Top(10),
      MetricName::Mrr,
      MetricName::RankPercentile,
    ]
    .map(name);

    assert_eq!(printed, ALL.map(str::to_owned));
  }
}
