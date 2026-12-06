//! A series reply has at most two points per pixel and keeps minima and maxima, and a run's series holds the work an
//! attempt lost, marked lost, whether the run finished or still runs.

use std::time::{Duration, Instant};

use proptest::prelude::*;
use serde_json::Value;
use the_dash::api::{Axis, Point, reduce};
use the_runs::testing::{self, Attempt, Synthetic};
use the_store::{Key, Store};

use crate::support::{Checked, Failure, get, options, segment, serve};

#[test]
#[expect(clippy::cast_precision_loss, reason = "the synthetic run's units are far below 2^52")]
fn a_series_reply_has_at_most_two_points_per_pixel_and_keeps_minima_and_maxima() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let spec = Synthetic {
    seed: 720,
    segments: 3,
    units: 400,
    ..Synthetic::default()
  };
  testing::run(&store, &spec)?;
  let (dashboard, address) = serve(&store, &options())?;
  let px = 50;

  let reply = get(
    &address,
    &format!(
      "/api/runs/{}/series?names=loss/total&x=units&px={px}",
      segment(&spec.name())
    ),
  )?
  .json()?;
  let points = reply["series"]["loss/total"].as_array().ok_or("a series")?;
  let values: Vec<f64> = points.iter().filter_map(|point| point["value"].as_f64()).collect();
  let raw: Vec<f64> = (1..=spec.total()).map(|unit| 1.0 / (unit as f64 + 1.0)).collect();

  assert!(points.len() <= 2 * px + 1, "{} points for {px} pixels", points.len());
  assert!(points.len() > px, "every bucket kept its points");
  assert!(values.contains(&raw[0]), "the maximum");
  assert!(
    values.contains(&raw[raw.len() - 1]),
    "the minimum, which is the last value"
  );

  let wide = get(
    &address,
    &format!("/api/runs/{}/series?names=loss/total&px=100000", segment(&spec.name())),
  )?
  .json()?;
  assert_eq!(
    wide["series"]["loss/total"].as_array().map(Vec::len),
    Some(raw.len()),
    "raw below the bound"
  );

  dashboard.stop()?;

  Ok(())
}

/// A count as a float: the test's counts are far below 2^52.
#[expect(clippy::cast_precision_loss, reason = "the test's counts are far below 2^52")]
fn float(count: usize) -> f64 {
  count as f64
}

/// The bucket of `0..px` that point `index` of `count` evenly spaced points falls in.
#[expect(
  clippy::cast_possible_truncation,
  clippy::cast_sign_loss,
  reason = "the ratio is in [0, px], a small positive number"
)]
fn bucket_of(index: usize, count: usize, px: usize) -> usize {
  ((float(index) / float(count - 1) * float(px)).floor() as usize).min(px - 1)
}

proptest! {
  #[test]
  fn a_reduction_keeps_each_buckets_minimum_and_maximum_and_the_last_point(
    ys in proptest::collection::vec(-1000.0_f64..1000.0, 1..600),
    px in 1_usize..80,
  ) {
    let run = Key::from(blake3::hash(b"reduced"));
    let points: Vec<Point> = ys
      .iter()
      .enumerate()
      .map(|(index, y)| Point { u: index as u64, epoch: None, t: float(index), y: *y, seq: index as u64, lost: false,
        attempt: 0, artifact: None })
      .collect();
    let sent = reduce(&run, &points, Axis::Units, px);

    prop_assert!(sent.len() <= (2 * px + 1).max(1));
    prop_assert!(sent.windows(2).all(|pair| pair[0].x <= pair[1].x), "in x order");
    prop_assert_eq!(sent.last().map(|point| point.x), Some(float(points.len() - 1)));

    if points.len() > 2 * px {
      for bucket in 0..px {
        let members: Vec<&Point> = points
          .iter()
          .enumerate()
          .filter(|(index, _)| bucket_of(*index, points.len(), px) == bucket)
          .map(|(_, point)| point)
          .collect();
        let Some(low) = members.iter().map(|point| point.y).reduce(f64::min) else { continue };
        let high = members.iter().map(|point| point.y).fold(f64::MIN, f64::max);

        prop_assert!(sent.iter().any(|point| point.value == Some(low)), "bucket {} keeps its minimum", bucket);
        prop_assert!(sent.iter().any(|point| point.value == Some(high)), "bucket {} keeps its maximum", bucket);
      }
    }
  }
}

#[test]
#[expect(clippy::cast_precision_loss, reason = "the synthetic run's units are far below 2^52")]
fn a_finished_runs_series_holds_the_work_an_attempt_lost_marked_lost_and_sourced_to_the_record() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let spec = Synthetic {
    seed: 964,
    ..Synthetic::default()
  };

  // Attempt 2 works three units past the head and crashes before its first seal; attempt 3 does that work again and
  // finishes, so the record keeps attempt 2's tail.
  let mut attempt = Attempt::start(&store, &spec)?;
  attempt.work(3)?;
  drop(attempt);

  let mut attempt = Attempt::resume(&store, &spec)?;
  attempt.work(3)?;
  let run = attempt.finish()?;

  let (dashboard, address) = serve(&store, &options())?;
  let reply = get(
    &address,
    &format!("/api/runs/{}/series?names=loss/total&x=units&px=100000", run.to_hex()),
  )?
  .json()?;
  let points = reply["series"]["loss/total"].as_array().ok_or("a series")?;
  let lost: Vec<&Value> = points.iter().filter(|point| point["lost"] == true).collect();
  let total = spec.total();

  assert!(store.get(&run)?.is_some(), "the run has its record");
  assert_eq!(lost.len(), 3, "attempt 2's three units, drawn as a ghost: {points:?}");
  assert!(
    lost.iter().all(|point| point["source"]["artifact"] == run.to_hex()),
    "read from the record: {lost:?}"
  );
  assert_eq!(
    lost.iter().filter_map(|point| point["x"].as_f64()).collect::<Vec<_>>(),
    [total + 1, total + 2, total + 3].map(|unit| unit as f64),
    "past the head, where attempt 3 did the same units again"
  );
  assert!(
    lost.iter().all(|point| point["attempt"] == 2),
    "each lost point names the attempt that wrote it, so its stretch is drawn apart: {lost:?}"
  );
  assert!(
    points
      .iter()
      .filter(|point| point["lost"] == false)
      .all(|point| point.get("attempt").is_none()),
    "a point that counts names no attempt"
  );

  dashboard.stop()?;

  Ok(())
}

/// A series point as (x, lost, attempt).
type Placed = (f64, bool, Option<u64>);

/// The points of `loss/total` in a units series reply of `run`.
fn loss_points(address: &str, run: &Key) -> Result<Vec<Placed>, Failure> {
  let reply = get(
    address,
    &format!("/api/runs/{}/series?names=loss/total&x=units&px=100000", run.to_hex()),
  )?
  .json()?;
  let points = reply["series"]["loss/total"].as_array().ok_or("a series")?;

  Ok(
    points
      .iter()
      .filter_map(|point| Some((point["x"].as_f64()?, point["lost"] == true, point["attempt"].as_u64())))
      .collect(),
  )
}

#[test]
fn a_live_runs_series_read_before_a_crash_marks_the_redone_work_lost_once_the_next_attempt_resumes() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let spec = Synthetic {
    seed: 965,
    ..Synthetic::default()
  };

  // Attempt 2 works three units past the head; its series is read (and kept) while it runs.
  let mut attempt = Attempt::start(&store, &spec)?;
  let run = attempt.run();
  attempt.work(3)?;

  let (dashboard, address) = serve(&store, &options())?;
  let before = loss_points(&address, &run)?;
  assert!(
    before.iter().all(|(_, lost, _)| !lost),
    "nothing is lost yet: {before:?}"
  );

  // It crashes; attempt 3 starts from the head and does those units again.
  drop(attempt);
  let mut attempt = Attempt::resume(&store, &spec)?;
  attempt.work(1)?;

  // The tail reads attempt 3's `resume` and lets the kept columns go; the next request reads the run again.
  let deadline = Instant::now() + Duration::from_secs(20);
  let mut after = loss_points(&address, &run)?;

  while after.iter().filter(|(_, lost, _)| *lost).count() < 3 && Instant::now() < deadline {
    std::thread::sleep(Duration::from_millis(100));
    after = loss_points(&address, &run)?;
  }

  let lost: Vec<&Placed> = after.iter().filter(|(_, lost, _)| *lost).collect();
  assert_eq!(lost.len(), 3, "attempt 2's three units, now done again: {after:?}");
  assert!(lost.iter().all(|(_, _, attempt)| *attempt == Some(2)), "{lost:?}");

  drop(attempt);
  dashboard.stop()?;

  Ok(())
}
