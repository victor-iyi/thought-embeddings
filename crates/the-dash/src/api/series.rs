//! The series endpoints: a run's scalars from the column store, and its device samples, each reduced on the server
//! to at most two points per pixel.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::Serialize;
use the_runs::probe::SystemSample;
use the_store::Key;

use super::columns::{Axis, Point, RunColumns, Sent, reduce};
use super::runs::px;
use super::serve::ViewRoute;
use super::sourced::Source;
use super::view::Needs;
use super::{ApiError, list_param};
use crate::error::DashError;
use crate::http::Shared;
use crate::http::request::Request;
use crate::http::response::Response;

/// The reply of a series request.
#[derive(Debug, Serialize)]
pub(crate) struct SeriesReply {
  /// The run.
  run: Key,
  /// The axis.
  x: Axis,
  /// The width asked for, within the bound.
  px: usize,
  /// Every series name the run has.
  names: Vec<String>,
  /// The series asked for, reduced.
  series: BTreeMap<String, Vec<Sent>>,
}

/// `GET /api/runs/{id}/series?names=loss/total,lr&x=units&px=900`: the series named, from the run's view.
pub(crate) struct SeriesRoute {
  /// The run as asked for.
  id: String,
  /// The axis, or why the request's does not read: refused once the run is found, as before.
  axis: Result<Axis, String>,
  /// The width, or why the request's does not read.
  px: Result<usize, String>,
  /// The series asked for.
  names: Vec<String>,
}

impl SeriesRoute {
  /// The route of run `id`'s series as `request` asks for them.
  ///
  /// # Errors
  ///
  /// None: a parameter that does not read is refused once the run is found, as it always was.
  #[expect(clippy::unnecessary_wraps, reason = "every route maker returns a Result")]
  pub(crate) fn new(shared: &Shared, id: &str, request: &Request) -> Result<Self, DashError> {
    let axis_name = request.param("x").unwrap_or("units");
    let axis = Axis::from_name(axis_name).ok_or_else(|| format!("the axis `{axis_name}` is not units, epochs or time"));

    Ok(Self {
      id: id.to_owned(),
      axis,
      px: px(shared, request).map_err(|error| error.to_string()),
      names: list_param(request, "names").into_iter().map(str::to_owned).collect(),
    })
  }
}

/// What a series request takes of a view under the column store's lock: the series it asked for, shared, and every
/// name; the reduction runs once the lock is let go.
pub(crate) struct Taken {
  /// The axis.
  axis: Axis,
  /// The width.
  px: usize,
  /// Each series asked for, in the order asked; `None` for one the run does not have.
  series: Vec<(String, Option<Arc<Vec<Point>>>)>,
  /// Every series name the run has.
  names: Vec<String>,
}

impl ViewRoute for SeriesRoute {
  type Picked = Taken;

  fn needs(&self) -> Needs {
    Needs::Series
  }

  fn ids(&self) -> Vec<String> {
    vec![self.id.clone()]
  }

  fn computes(&self) -> bool {
    true
  }

  fn pick(&self, _: &Shared, _: &Key, view: &RunColumns) -> Result<Taken, DashError> {
    let axis = self.axis.clone().map_err(ApiError::BadRequest)?;
    let px = self.px.clone().map_err(ApiError::BadRequest)?;

    Ok(Taken {
      axis,
      px,
      series: self
        .names
        .iter()
        .map(|name| (name.clone(), view.shared_series(name)))
        .collect(),
      names: view.names().into_iter().map(str::to_owned).collect(),
    })
  }

  fn answer(&self, _: &Shared, picked: Vec<(Key, Taken)>) -> Result<Response, DashError> {
    let (run, taken) = picked
      .into_iter()
      .next()
      .ok_or_else(|| ApiError::NotFound(self.id.clone()))?;

    Ok(Response::json(200, &reply(run, taken)))
  }
}

/// The reply of `run` from what was `taken` of its view: each series reduced.
fn reply(run: Key, taken: Taken) -> SeriesReply {
  let Taken {
    axis,
    px,
    series,
    names,
  } = taken;

  // A name asked for twice is reduced twice and kept once, the last, as a map keeps it.
  let series = series
    .into_iter()
    .map(|(name, points)| {
      let reduced = reduce(&run, points.as_deref().map_or(&[][..], Vec::as_slice), axis, px);

      (name, reduced)
    })
    .collect();

  SeriesReply {
    run,
    x: axis,
    px,
    names,
    series,
  }
}

/// `GET /api/runs/{id}/system?px=900`: the run's device samples over wall time, one series per reading, reduced.
pub(super) fn system(shared: &Shared, id: &str, request: &Request) -> Result<Response, DashError> {
  let reader = super::open_run(&shared.store, id, the_runs::ReadOptions::default())?;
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
