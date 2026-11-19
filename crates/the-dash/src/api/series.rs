//! The series endpoints: a run's scalars from the column store, and its device samples, each reduced on the server
//! to at most two points per pixel.

use std::collections::BTreeMap;

use serde::Serialize;
use the_runs::probe::SystemSample;
use the_store::Key;

use super::columns::{Axis, Point, RunColumns, Sent, reduce};
use super::runs::px;
use super::sourced::Source;
use super::{ApiError, list_param};
use crate::error::DashError;
use crate::http::Shared;
use crate::http::request::Request;
use crate::http::response::Response;

/// The reply of a series request.
#[derive(Debug, Serialize)]
struct SeriesReply {
  /// The run.
  run: Key,
  /// The axis.
  x: &'static str,
  /// The width asked for, within the bound.
  px: usize,
  /// Every series name the run has.
  names: Vec<String>,
  /// The series asked for, reduced.
  series: BTreeMap<String, Vec<Sent>>,
}

/// `GET /api/runs/{id}/series?names=loss/total,lr&x=units&px=900`: the series named, from the column store, built
/// from the run's reader the first time it is asked for.
pub(super) fn series(shared: &Shared, id: &str, request: &Request) -> Result<Response, DashError> {
  let run = the_runs::list::resolve(&shared.store, id)?;
  let axis_name = request.param("x").unwrap_or("units");
  let axis = Axis::parse(axis_name)
    .ok_or_else(|| ApiError::BadRequest(format!("the axis `{axis_name}` is not units, epochs or time")))?;
  let px = px(shared, request)?;
  let names = list_param(request, "names");

  let held = crate::locked(&shared.columns).holds(&run);

  // Built outside the lock: a reader walks the chain and reads every segment, and other requests go on meanwhile.
  // Columns too large to keep come back from the store and serve this reply alone.
  let mut kept_out = None;

  if !held {
    let built = build(shared, &run)?;
    kept_out = crate::locked(&shared.columns).insert(run, built);
  }

  let reply = if let Some(built) = &kept_out {
    reply(run, axis, axis_name, px, &names, built)
  } else {
    let mut columns = crate::locked(&shared.columns);

    if let Some(held) = columns.read(&run) {
      reply(run, axis, axis_name, px, &names, held)
    } else {
      // Let go by another request's insert in between: read once more for this reply.
      drop(columns);
      reply(run, axis, axis_name, px, &names, &build(shared, &run)?)
    }
  };

  Ok(Response::json(200, &reply))
}

/// The columns of `run`, from its reader, with where a tail of its live journal starts.
fn build(shared: &Shared, run: &Key) -> Result<RunColumns, DashError> {
  // Taken before the reader opens: a line written in between is read twice and dropped by its `seq`, never missed.
  let tail_from = crate::stream::stretch_ends(&shared.store, run);
  let reader = the_runs::open(&shared.store, &run.to_hex())?;
  let sealed = reader.record().is_some();

  Ok(RunColumns::from_lines(reader.lines()).tailed_from(tail_from, sealed))
}

/// The reply for `names` of `columns`.
fn reply(run: Key, axis: Axis, axis_name: &str, px: usize, names: &[&str], columns: &RunColumns) -> SeriesReply {
  let series = names
    .iter()
    .map(|name| ((*name).to_owned(), reduce(&run, columns.series(name), axis, px)))
    .collect();

  SeriesReply {
    run,
    x: match axis_name {
      "epochs" => "epochs",
      "time" => "time",
      _ => "units",
    },
    px,
    names: columns.names().into_iter().map(str::to_owned).collect(),
    series,
  }
}

/// `GET /api/runs/{id}/system?px=900`: the run's device samples over wall time, one series per reading, reduced.
pub(super) fn system(shared: &Shared, id: &str, request: &Request) -> Result<Response, DashError> {
  let reader = the_runs::open(&shared.store, id)?;
  let run = *reader.run();
  let px = px(shared, request)?;
  let samples = reader.system();

  // The reader puts sealed samples first and the live folder's last, and says how many are live. A sealed sample is
  // sourced to the record, else to the chain's head, through which the earlier segments are reached.
  let live = reader.live_samples();
  let sealed_source = reader
    .record()
    .copied()
    .or_else(|| reader.chain().head().map(|link| link.key));

  let mut series: BTreeMap<String, Vec<Point>> = BTreeMap::new();

  for (index, sample) in samples.iter().enumerate() {
    let artifact = if index < samples.len() - live {
      sealed_source
    } else {
      None
    };
    readings(sample, |name, y| {
      series.entry(name).or_default().push(Point {
        u: 0,
        epoch: None,
        t: sample.t,
        y,
        seq: u64::try_from(index).unwrap_or(u64::MAX),
        lost: false,
        attempt: 0,
        artifact,
      });
    });
  }

  let series: BTreeMap<String, Vec<Sent>> = series
    .into_iter()
    .map(|(name, points)| (name, reduce(&run, &points, Axis::Time, px)))
    .collect();

  Ok(Response::json(
    200,
    &serde_json::json!({ "run": run, "x": "time", "px": px, "series": series,
      "source": sealed_source.map_or_else(|| Source::journal(run), Source::artifact) }),
  ))
}

/// Calls `add` with each reading of `sample` by name.
#[expect(
  clippy::cast_precision_loss,
  reason = "byte counts and levels are drawn as floats; their precision past 2^52 does not matter on a chart"
)]
fn readings(sample: &SystemSample, mut add: impl FnMut(String, f64)) {
  if let Some(cpu) = sample.cpu {
    add("cpu".to_owned(), cpu);
  }

  if let Some([used, total]) = sample.ram {
    add("ram/used".to_owned(), used as f64);
    add("ram/total".to_owned(), total as f64);
  }

  if let Some(pressure) = sample.pressure {
    add("pressure".to_owned(), f64::from(pressure));
  }

  if let Some(feed) = sample.feed {
    add("feed/queued".to_owned(), f64::from(feed.queued));
  }

  for device in &sample.dev {
    let id = &device.id;

    if let Some(util) = device.util {
      add(format!("{id}/util"), util);
    }

    if let Some(used) = device.mem[0] {
      add(format!("{id}/mem/used"), used as f64);
    }

    if let Some(total) = device.mem[1] {
      add(format!("{id}/mem/total"), total as f64);
    }

    if let Some(own) = device.proc_mem {
      add(format!("{id}/proc_mem"), own as f64);
    }

    if let Some(power) = device.power_w {
      add(format!("{id}/power_w"), power);
    }

    if let Some(temp) = device.temp_c {
      add(format!("{id}/temp_c"), temp);
    }
  }
}
