//! UMAP: a picture of the rows' cosine neighbourhoods in three dimensions. Not evidence: it feeds no verdict.
//!
//! Exact nearest neighbours by cosine (the dense product, a block of rows at a time), a fuzzy simplicial set over
//! them, and a layout by gradient steps from the rows' PCA. Epochs run one after another; within one, every edge's
//! pull and push is computed in parallel and each point sums what reaches it in edge order, so the picture is the
//! same on any number of threads.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use the_store::Cancel;
use the_verdict::{Stream, draw_sorted, gemm_abt};

use super::pca::{COMPONENTS, Pca};
use crate::{LensError, as_f64};

/// The most rows a UMAP layout takes; above it, a seeded draw of this many, in row order.
pub const MAX_UMAP_ROWS: usize = 20_000;

/// The most neighbours a row keeps, whatever the parameters ask.
pub const MAX_NEIGHBOURS: usize = 100;

// 256 rows against 20 000 is 40 MB of products: large enough to keep the product fast, small enough to hold.
/// Rows whose similarities to every row are formed at once.
const KNN_BLOCK: usize = 256;

/// Points drawn per edge per epoch to push its head away from.
const NEGATIVE_SAMPLES: usize = 5;

/// Halvings of the binary search for each row's bandwidth.
const BANDWIDTH_STEPS: usize = 64;

/// The largest step of one coordinate in one epoch, before the learning rate.
const MAX_STEP: f64 = 4.0;

// The curve `1 / (1 + a d^(2b))` that fits a minimum distance of 0.1 at a spread of 1, as UMAP's authors fit it.
/// The curve's scale.
const CURVE_A: f64 = 1.577;

/// The curve's exponent.
const CURVE_B: f64 = 0.8951;

/// The largest absolute coordinate of the starting layout.
const INIT_SCALE: f64 = 10.0;

/// The seed of the row draw above [`MAX_UMAP_ROWS`].
const DRAW_SEED: u64 = 0x0a1b;

/// A UMAP layout's parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UmapParams {
  /// Neighbours per row, at most [`MAX_NEIGHBOURS`].
  pub neighbours: usize,
  /// Passes of the layout.
  pub epochs: usize,
  /// The seed of the layout's draws.
  pub seed: u64,
}

impl Default for UmapParams {
  fn default() -> Self {
    Self {
      neighbours: 15,
      epochs: 200,
      seed: 0,
    }
  }
}

/// At most [`MAX_UMAP_ROWS`] of `rows`: all of them when they fit, else a seeded draw of that many, in row order.
///
/// # Examples
///
/// ```
/// use the_lens::projection::umap::{MAX_UMAP_ROWS, bounded};
///
/// let rows: Vec<usize> = (0..MAX_UMAP_ROWS + 10).collect();
/// let kept = bounded(&rows);
///
/// assert_eq!(kept.len(), MAX_UMAP_ROWS);
/// assert!(kept.is_sorted());
/// assert_eq!(bounded(&rows[..5]), [0, 1, 2, 3, 4]);
/// ```
#[must_use]
pub fn bounded(rows: &[usize]) -> Vec<usize> {
  draw_sorted(rows.to_vec(), MAX_UMAP_ROWS, DRAW_SEED)
}

/// The UMAP layout of `values` (rows of `dim`): [`COMPONENTS`] values per row, row-major.
///
/// Fewer than three rows have no neighbourhoods to keep: their layout is the PCA start.
///
/// # Errors
///
/// [`LensError::NotApplicable`] for more than [`MAX_UMAP_ROWS`] rows or rows that are not whole;
/// [`LensError::Cancelled`] when `cancel` fires.
///
/// # Examples
///
/// ```
/// use the_lens::projection::umap::{UmapParams, layout};
///
/// // Two tight groups of ten rows in four dimensions.
/// let rows: Vec<f64> = (0..20)
///   .flat_map(|row| {
///     let side = if row < 10 { 1.0 } else { -1.0 };
///     [side, 0.1 * f64::from(row % 10), side, 0.05]
///   })
///   .collect();
/// let params = UmapParams { neighbours: 5, epochs: 50, seed: 0 };
/// let points = layout(&rows, 4, &params, &the_store::Cancel::new())?;
///
/// assert_eq!(points.len(), 20 * 3);
/// assert!(points.iter().all(|value| value.is_finite()));
/// # Ok::<(), the_lens::LensError>(())
/// ```
pub fn layout(values: &[f64], dim: usize, params: &UmapParams, cancel: &Cancel) -> Result<Vec<f64>, LensError> {
  let mut points = start(values, dim)?;
  let count = values.len() / dim;

  if count > MAX_UMAP_ROWS {
    return Err(LensError::NotApplicable(format!(
      "a UMAP takes at most {MAX_UMAP_ROWS} rows, not {count}"
    )));
  }

  if count < 3 {
    return Ok(points);
  }

  let neighbours = params.neighbours.clamp(1, MAX_NEIGHBOURS).min(count - 1);
  let graph = nearest(values, dim, neighbours, cancel)?;
  let edges = fuzzy(&graph, count, neighbours);
  let incident = Incident::of(&edges, count);

  for epoch in 0..params.epochs {
    cancel.check()?;

    let rate = 1.0 - as_f64(epoch) / as_f64(params.epochs);
    step(&mut points, &edges, &incident, params.seed, epoch, rate);
  }

  Ok(points)
}

/// The rows' PCA, scaled so the largest coordinate is [`INIT_SCALE`].
fn start(values: &[f64], dim: usize) -> Result<Vec<f64>, LensError> {
  let pca = Pca::fit(values, dim)?;
  let mut points = pca.project(values, dim);
  let largest = points.iter().fold(0.0_f64, |best, value| best.max(value.abs()));

  if largest > 0.0 {
    for value in &mut points {
      *value *= INIT_SCALE / largest;
    }
  }

  Ok(points)
}

/// Each row's `neighbours` nearest other rows by cosine distance, nearest first (ties by row): `(row, distance)`
/// pairs, `neighbours` per row, row-major.
fn nearest(values: &[f64], dim: usize, neighbours: usize, cancel: &Cancel) -> Result<Vec<(usize, f64)>, LensError> {
  let count = values.len() / dim;
  let unit: Vec<f64> = values
    .par_chunks_exact(dim)
    .flat_map_iter(|row| {
      let norm = row
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt()
        .max(f64::MIN_POSITIVE);

      row.iter().map(move |value| value / norm)
    })
    .collect();

  let mut graph = Vec::with_capacity(count * neighbours);
  let mut products = vec![0.0; KNN_BLOCK.min(count) * count];

  for first in (0..count).step_by(KNN_BLOCK) {
    cancel.check()?;

    let last = (first + KNN_BLOCK).min(count);
    let products = &mut products[..(last - first) * count];
    gemm_abt(&unit[first * dim..last * dim], &unit, dim, products);

    let block: Vec<Vec<(usize, f64)>> = products
      .par_chunks_exact(count)
      .enumerate()
      .map(|(offset, similarities)| {
        let row = first + offset;
        let mut candidates: Vec<(usize, f64)> = similarities
          .iter()
          .enumerate()
          .filter(|&(other, _)| other != row)
          .map(|(other, &similarity)| (other, (1.0 - similarity).max(0.0)))
          .collect();
        let closer = |a: &(usize, f64), b: &(usize, f64)| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0));

        candidates.select_nth_unstable_by(neighbours - 1, closer);
        candidates.truncate(neighbours);
        candidates.sort_unstable_by(closer);

        candidates
      })
      .collect();

    graph.extend(block.into_iter().flatten());
  }

  Ok(graph)
}

/// The fuzzy simplicial set of the neighbour graph: each row's memberships `exp(-(d - rho) / sigma)`, with `rho`
/// its nearest distance and `sigma` set so they sum to `log2(neighbours)`, joined as `a + b - ab` across the two
/// directions of an edge. Edges `(head, tail, weight)` with `head < tail`, in order.
fn fuzzy(graph: &[(usize, f64)], count: usize, neighbours: usize) -> Vec<(usize, usize, f64)> {
  let target = as_f64(neighbours).log2();
  let mut directed: Vec<(usize, usize, f64)> = graph
    .par_chunks_exact(neighbours)
    .enumerate()
    .flat_map_iter(|(row, near)| {
      let nearest = near
        .iter()
        .map(|&(_, distance)| distance)
        .find(|&distance| distance > 0.0)
        .unwrap_or(0.0);
      let sigma = bandwidth(near, nearest, target);

      near.iter().map(move |&(other, distance)| {
        let membership = if distance <= nearest {
          1.0
        } else {
          (-(distance - nearest) / sigma).exp()
        };

        (row.min(other), row.max(other), membership)
      })
    })
    .collect();
  directed.par_sort_unstable_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)).then(a.2.total_cmp(&b.2)));

  let mut edges: Vec<(usize, usize, f64)> = Vec::with_capacity(directed.len());

  for (head, tail, weight) in directed {
    match edges.last_mut() {
      Some(last) if (last.0, last.1) == (head, tail) => last.2 = last.2 + weight - last.2 * weight,
      _ => edges.push((head, tail, weight)),
    }
  }

  debug_assert!(edges.iter().all(|&(head, tail, _)| head < tail && tail < count));

  edges
}

/// The `sigma` at which a row's memberships beyond its nearest distance sum to `target`, by binary search.
fn bandwidth(near: &[(usize, f64)], nearest: f64, target: f64) -> f64 {
  let (mut low, mut high, mut sigma) = (0.0, f64::INFINITY, 1.0);

  for _ in 0..BANDWIDTH_STEPS {
    let total: f64 = near
      .iter()
      .map(|&(_, distance)| {
        if distance <= nearest {
          1.0
        } else {
          (-(distance - nearest) / sigma).exp()
        }
      })
      .sum();

    if total > target {
      high = sigma;
      sigma = f64::midpoint(low, high);
    } else {
      low = sigma;
      sigma = if high.is_finite() {
        f64::midpoint(low, high)
      } else {
        sigma * 2.0
      };
    }
  }

  // A floor of a thousandth of the mean distance, so rows whose neighbours all coincide keep a usable scale.
  let mean = near.iter().map(|&(_, distance)| distance).sum::<f64>() / as_f64(near.len());

  sigma.max(1e-3 * mean).max(f64::MIN_POSITIVE)
}

/// Each point's edges, in edge order, with the side it sits on: the order every point sums its moves in.
struct Incident {
  /// Where each point's run starts in `edges`; one past the last point holds the total.
  starts: Vec<usize>,
  /// `(edge, is_head)` runs, one per point.
  edges: Vec<(usize, bool)>,
  /// Each point's summed edge weight, the scale of its step.
  weights: Vec<f64>,
}

impl Incident {
  /// The incidence of `edges` over `count` points.
  fn of(edges: &[(usize, usize, f64)], count: usize) -> Self {
    let mut runs: Vec<Vec<(usize, bool)>> = vec![Vec::new(); count];
    let mut weights = vec![0.0; count];

    for (at, &(head, tail, weight)) in edges.iter().enumerate() {
      runs[head].push((at, true));
      runs[tail].push((at, false));
      weights[head] += weight;
      weights[tail] += weight;
    }

    let mut starts = Vec::with_capacity(count + 1);
    starts.push(0);

    for run in &runs {
      starts.push(starts.last().copied().unwrap_or(0) + run.len());
    }

    Self {
      starts,
      edges: runs.into_iter().flatten().collect(),
      weights,
    }
  }
}

/// One epoch: every edge's pull and its head's pushes computed in parallel, then each point moved by the
/// weighted mean of what reaches it, summed in edge order.
fn step(points: &mut [f64], edges: &[(usize, usize, f64)], incident: &Incident, seed: u64, epoch: usize, rate: f64) {
  let count = points.len() / COMPONENTS;
  let epoch_stream = (epoch as u64) << 32;
  let snapshot: &[f64] = points;

  // Per edge: the pull on its head (the tail takes its opposite) and the pushes on its head, both weighted.
  let moves: Vec<([f64; COMPONENTS], [f64; COMPONENTS])> = edges
    .par_iter()
    .enumerate()
    .map(|(at, &(head, tail, weight))| {
      let pull = attraction(position(snapshot, head), position(snapshot, tail));
      let mut push = [0.0; COMPONENTS];
      let mut stream = Stream::new(seed, epoch_stream | at as u64);

      for _ in 0..NEGATIVE_SAMPLES {
        let other = stream.index(count);

        if other != head && other != tail {
          let away = repulsion(position(snapshot, head), position(snapshot, other));

          for (slot, value) in push.iter_mut().zip(away) {
            *slot += value;
          }
        }
      }

      (pull.map(|value| value * weight), push.map(|value| value * weight))
    })
    .collect();

  let next: Vec<f64> = (0..count)
    .into_par_iter()
    .flat_map_iter(|point| {
      let mut total = [0.0; COMPONENTS];

      for &(edge, is_head) in &incident.edges[incident.starts[point]..incident.starts[point + 1]] {
        let (pull, push) = &moves[edge];

        for axis in 0..COMPONENTS {
          total[axis] += if is_head { pull[axis] + push[axis] } else { -pull[axis] };
        }
      }

      let scale = rate / incident.weights[point].max(f64::MIN_POSITIVE);
      let here = position(snapshot, point);

      (0..COMPONENTS).map(move |axis| here[axis] + scale * total[axis])
    })
    .collect();

  points.copy_from_slice(&next);
}

/// Point `at`'s coordinates.
fn position(points: &[f64], at: usize) -> [f64; COMPONENTS] {
  let mut out = [0.0; COMPONENTS];
  out.copy_from_slice(&points[at * COMPONENTS..(at + 1) * COMPONENTS]);

  out
}

/// The step that pulls `from` toward `to` along the curve's gradient, each coordinate clipped to [`MAX_STEP`].
fn attraction(from: [f64; COMPONENTS], to: [f64; COMPONENTS]) -> [f64; COMPONENTS] {
  let gap: [f64; COMPONENTS] = std::array::from_fn(|axis| from[axis] - to[axis]);
  let squared: f64 = gap.iter().map(|value| value * value).sum();

  if squared <= 0.0 {
    return [0.0; COMPONENTS];
  }

  let coefficient = -2.0 * CURVE_A * CURVE_B * squared.powf(CURVE_B - 1.0) / (1.0 + CURVE_A * squared.powf(CURVE_B));

  gap.map(|value| (coefficient * value).clamp(-MAX_STEP, MAX_STEP))
}

/// The step that pushes `from` away from `other` along the curve's gradient, each coordinate clipped to
/// [`MAX_STEP`]; points that coincide push by the full step.
fn repulsion(from: [f64; COMPONENTS], other: [f64; COMPONENTS]) -> [f64; COMPONENTS] {
  let gap: [f64; COMPONENTS] = std::array::from_fn(|axis| from[axis] - other[axis]);
  let squared: f64 = gap.iter().map(|value| value * value).sum();

  if squared <= 0.0 {
    return [MAX_STEP; COMPONENTS];
  }

  let coefficient = 2.0 * CURVE_B / ((0.001 + squared) * (1.0 + CURVE_A * squared.powf(CURVE_B)));

  gap.map(|value| (coefficient * value).clamp(-MAX_STEP, MAX_STEP))
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Three tight groups of 40 rows in 8 dimensions.
  fn clusters() -> Vec<f64> {
    let mut stream = Stream::new(7, 0);

    (0..120)
      .flat_map(|row| {
        let group = row / 40;
        let noise: Vec<f64> = (0..8).map(|_| 0.05 * (stream.unit() - 0.5)).collect();

        (0..8).map(move |axis| if axis == group { 1.0 } else { 0.0 } + noise[axis])
      })
      .collect()
  }

  fn on_threads(threads: usize, rows: &[f64]) -> Vec<f64> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();

    pool
      .install(|| layout(rows, 8, &UmapParams::default(), &Cancel::new()))
      .unwrap()
  }

  #[test]
  fn a_layout_is_the_same_on_one_and_eight_threads() {
    let rows = clusters();
    let one = on_threads(1, &rows);
    let eight = on_threads(8, &rows);

    assert_eq!(
      one.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
      eight.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
    );
  }

  #[test]
  fn a_layout_keeps_groups_together_and_apart() {
    let points = on_threads(4, &clusters());
    let distance = |a: usize, b: usize| {
      let (a, b) = (position(&points, a), position(&points, b));

      (0..COMPONENTS)
        .map(|axis| (a[axis] - b[axis]).powi(2))
        .sum::<f64>()
        .sqrt()
    };
    let within = (0..120)
      .filter(|&row| row % 40 != 0)
      .map(|row| distance(row, row - row % 40))
      .sum::<f64>()
      / 117.0;
    let between = (0..40)
      .map(|row| distance(row, row + 40) + distance(row, row + 80))
      .sum::<f64>()
      / 80.0;

    assert!(within * 3.0 < between, "within {within}, between {between}");
  }

  #[test]
  fn edges_are_unique_ordered_and_weighted_in_the_unit_interval() {
    let rows = clusters();
    let graph = nearest(&rows, 8, 10, &Cancel::new()).unwrap();
    let edges = fuzzy(&graph, 120, 10);

    assert!(
      edges
        .windows(2)
        .all(|pair| (pair[0].0, pair[0].1) < (pair[1].0, pair[1].1))
    );
    assert!(edges.iter().all(|&(_, _, weight)| weight > 0.0 && weight <= 1.0));
  }
}
