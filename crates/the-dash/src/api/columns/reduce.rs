//! The reduction that sends at most two points per pixel: each bucket's minimum and maximum, plus the last value, for
//! the points that count and, apart, for each attempt's work that was done again.

use std::collections::BTreeMap;

use serde::Serialize;
use the_store::Key;

use super::{Axis, Point};
use crate::api::sourced::Source;

/// A point as a reply sends it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Sent {
  /// Where it sits on the axis asked for.
  pub x: f64,
  /// The value; `null` for one that is not finite.
  pub value: Option<f64>,
  /// Done again later, or from a copy that lost: drawn as a ghost.
  pub lost: bool,
  /// The attempt that wrote a lost point (0 when nothing says), so each attempt's lost work is drawn as a stretch of
  /// its own; absent on a point that counts.
  #[serde(skip_serializing_if = "Option::is_none")]
  pub attempt: Option<u32>,
  /// Where it was read.
  pub source: Source,
}

/// `points` reduced to at most two per pixel of `px`: each bucket's minimum and maximum, plus the last point, in x
/// order; all of them, in their order, when there are no more than `2 px`. The points that count are reduced on their
/// own and each attempt's lost points apart, so a lost value never takes the place of one that counts. Points with no
/// place on `axis` are left out; a value that is not finite is kept only where it is the last.
#[must_use]
pub fn reduce(run: &Key, points: &[Point], axis: Axis, px: usize) -> Vec<Sent> {
  let placed: Vec<(f64, &Point)> = points
    .iter()
    .filter_map(|point| axis.x(point).map(|x| (x, point)))
    .collect();
  let px = px.max(1);

  if placed.len() <= 2 * px {
    return placed.iter().map(|(x, point)| sent(run, *x, point)).collect();
  }

  // The points that count (`None`) and each attempt's lost points, in their order; one group when nothing was lost.
  let mut groups: BTreeMap<Option<u32>, Vec<(f64, &Point)>> = BTreeMap::new();

  for (x, point) in placed {
    groups
      .entry(point.lost.then_some(point.attempt))
      .or_default()
      .push((x, point));
  }

  let mut kept: Vec<(f64, &Point)> = groups
    .values()
    .flat_map(|group| buckets(group, px).into_iter().map(|index| group[index]))
    .collect();

  // Stable: at one x the points that count come first, as their group does.
  kept.sort_by(|a, b| a.0.total_cmp(&b.0));

  kept.into_iter().map(|(x, point)| sent(run, x, point)).collect()
}

/// The indexes `placed` keeps under `px` buckets: each bucket's minimum and maximum and the last point, in x order.
fn buckets(placed: &[(f64, &Point)], px: usize) -> Vec<usize> {
  if placed.len() <= 2 * px {
    return (0..placed.len()).collect();
  }

  let (low, high) = placed
    .iter()
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), (x, _)| {
      (low.min(*x), high.max(*x))
    });
  let width = (high - low).max(f64::MIN_POSITIVE);

  // Each bucket's (minimum, maximum) as indexes into `placed`.
  let mut buckets: Vec<Option<(usize, usize)>> = vec![None; px];

  for (index, (x, point)) in placed.iter().enumerate() {
    if !point.y.is_finite() {
      continue;
    }

    #[expect(
      clippy::cast_possible_truncation,
      clippy::cast_sign_loss,
      clippy::cast_precision_loss,
      reason = "the ratio is in [0, 1] and px is far below 2^52"
    )]
    let bucket = (((x - low) / width) * px as f64).floor().clamp(0.0, (px - 1) as f64) as usize;

    buckets[bucket] = Some(match buckets[bucket] {
      None => (index, index),
      Some((min, max)) => (
        if point.y < placed[min].1.y { index } else { min },
        if point.y > placed[max].1.y { index } else { max },
      ),
    });
  }

  let mut kept: Vec<usize> = buckets
    .into_iter()
    .flatten()
    .flat_map(|(min, max)| {
      if min == max {
        vec![min]
      } else {
        vec![min.min(max), min.max(max)]
      }
    })
    .collect();

  if let Some(last) = placed.len().checked_sub(1) {
    kept.push(last);
  }

  kept.sort_by(|a, b| placed[*a].0.total_cmp(&placed[*b].0).then(a.cmp(b)));
  kept.dedup();

  kept
}

/// A point of `run` as a reply sends it.
fn sent(run: &Key, x: f64, point: &Point) -> Sent {
  Sent {
    x,
    value: point.y.is_finite().then_some(point.y),
    lost: point.lost,
    attempt: point.lost.then_some(point.attempt),
    source: Source::line(run, point.artifact, point.seq),
  }
}
