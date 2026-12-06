//! The reads of a dataset's recordings through THE-IR: the datasets the store holds, a recording's streams, and over a
//! time range its events, its waveform, its spectrogram and its band power. Nothing here names a dataset, and nothing
//! is written: every read maps the recording's samples and computes what it sends.
//!
//! Times are seconds on the stream's own clock (see [`timeline`]); a range is `[t0, t1)`.

mod events;
mod open;
mod signal;
mod timeline;
mod wave;

use serde_json::json;
use the_ir::{Channel, EventKind, Recording, Unit};

use super::route::Recording as At;
use super::{ApiError, ok};
use crate::error::DashError;
use crate::http::Shared;
use crate::http::request::Request;
use crate::http::response::Response;

// Ten minutes is far more than a screen shows at a readable zoom, and keeps one read of a 1 kHz MEG stream bounded.
/// The longest range one read covers, in seconds.
pub(crate) const MAX_SPAN_S: f64 = 600.0;

// Every channel of a 128-electrode cap in one read; a larger montage (MEG) is read a page of channels at a time.
/// The most channels one waveform read sends.
pub(crate) const MAX_CHANNELS_PER_READ: usize = 128;

/// The most pixel columns one waveform or spectrogram read sends.
pub(crate) const MAX_PX: usize = 4096;

// A read passes over every value of the rows it covers (the samples are time-major), so the bound is on those.
/// The most sample values (rows times the stream's channels) one waveform read passes over.
pub(crate) const MAX_WAVE_VALUES: usize = 64 << 20;

/// `GET /api/data`: the datasets the store holds, with their cards, recordings and streams.
///
/// # Examples
///
/// Crate-private: answered through `GET /api/data`.
pub(super) fn datasets(shared: &Shared, _request: &Request) -> Result<Response, DashError> {
  let store = shared.store.without_tier();
  let datasets: Vec<serde_json::Value> = open::indices(&store)?
    .into_iter()
    .map(|(key, index)| {
      let recordings: Vec<serde_json::Value> = index
        .recordings
        .iter()
        .map(|entry| {
          json!({ "name": open::name(&entry.id), "key": entry.key, "id": entry.id, "streams": entry.streams,
            "events": entry.events })
        })
        .collect();

      json!({ "id": index.card.id, "key": key, "card": index.card, "verified": index.verified,
        "verification": index.verification, "capabilities": index.capabilities, "subjects": index.subjects,
        "tasks": index.tasks, "recordings": recordings })
    })
    .collect();

  ok(&json!({ "datasets": datasets }))
}

/// `GET /api/data/{dataset}/{recording}`: the recording's streams and their montages.
///
/// # Examples
///
/// Crate-private: answered through `GET /api/data/{dataset}/{recording}`.
pub(super) fn recording(shared: &Shared, at: At<'_>, _request: &Request) -> Result<Response, DashError> {
  let opened = open::open(&shared.store.without_tier(), at)?;
  let meta = opened.recording.meta();

  let streams = (0..opened.recording.streams().len())
    .map(|index| {
      let stream = &meta.streams[index];
      let clock = timeline::Timeline::of(&opened.recording, index)?;

      Ok(
        json!({ "index": index, "name": stream.name, "kind": stream.kind, "rate_hz": stream.rate_hz,
        "rows": stream.rows, "spans": stream.spans, "duration_s": clock.duration(),
        "gaps": clock.gaps(0.0, clock.duration()).len(),
        "montage": { "name": stream.montage.name, "frame": stream.montage.frame,
          "provenance": stream.montage.provenance, "reference": stream.montage.reference,
          "channels": stream.montage.channels.iter().map(channel).collect::<Vec<_>>() } }),
      )
    })
    .collect::<Result<Vec<_>, DashError>>()?;

  ok(&json!({
    "dataset": opened.dataset.index().card.id, "dataset_key": opened.key, "name": open::name(&opened.entry.id),
    "key": opened.entry.key, "id": meta.id, "form": meta.form, "events": meta.counts.events,
    "features": meta.features, "provenance": meta.provenance, "modality": opened.dataset.index().card.modality,
    "streams": streams,
  }))
}

/// `GET /api/data/{dataset}/{recording}/events?stream&t0&t1&kind&whole`: the events with samples in the stream
/// overlapping a time range; `kind` keeps only those kinds (`sentence,trial`), `whole` takes the stream's whole length.
///
/// # Examples
///
/// Crate-private: answered through `GET /api/data/{dataset}/{recording}/events`.
pub(super) fn events(shared: &Shared, at: At<'_>, request: &Request) -> Result<Response, DashError> {
  let opened = open::open(&shared.store.without_tier(), at)?;
  let stream = stream_of(&opened.recording, request)?;
  let clock = timeline::Timeline::of(&opened.recording, stream)?;
  let kinds = request
    .param("kind")
    .map(|list| {
      list
        .split(',')
        .map(|name| {
          name
            .trim()
            .parse::<EventKind>()
            .map_err(|_| bad(format!("`{name}` is not an event kind")))
        })
        .collect::<Result<Vec<_>, _>>()
    })
    .transpose()?;

  // The whole stream is one read only of the kinds a page lists in full: a list of every fixation would pass the cap.
  let whole = request.param("whole").is_some();

  if whole && kinds.is_none() {
    return Err(bad(
      "`whole` needs `kind`: the whole stream is read only for the kinds named".to_owned(),
    ));
  }

  let range = if whole {
    (0.0, clock.duration())
  } else {
    range(request, &clock)?
  };

  ok(&events::read(
    &opened.recording,
    stream,
    &clock,
    range,
    kinds.as_deref(),
  )?)
}

/// `GET /api/data/{dataset}/{recording}/wave?stream&t0&t1&ch&px`: min and max per pixel column per channel, binary.
///
/// # Examples
///
/// Crate-private: answered through `GET /api/data/{dataset}/{recording}/wave`.
pub(super) fn wave(shared: &Shared, at: At<'_>, request: &Request) -> Result<Response, DashError> {
  let opened = open::open(&shared.store.without_tier(), at)?;
  let stream = stream_of(&opened.recording, request)?;
  let clock = timeline::Timeline::of(&opened.recording, stream)?;
  let (t0, t1) = range(request, &clock)?;
  let width = opened.recording.streams()[stream].meta.montage.channels.len();
  let channels = channels(request, width, MAX_CHANNELS_PER_READ)?;
  let px = pixels(request, 1200)?;

  wave::read(&opened.recording, stream, &clock, &channels, (t0, t1), px)
}

/// `GET /api/data/{dataset}/{recording}/spectrogram?stream&ch&t0&t1&px&nfft`: power in dB as `u8`, binary.
///
/// # Examples
///
/// Crate-private: answered through `GET /api/data/{dataset}/{recording}/spectrogram`.
pub(super) fn spectrogram(shared: &Shared, at: At<'_>, request: &Request) -> Result<Response, DashError> {
  let opened = open::open(&shared.store.without_tier(), at)?;
  let stream = stream_of(&opened.recording, request)?;
  let clock = timeline::Timeline::of(&opened.recording, stream)?;
  let (t0, t1) = range(request, &clock)?;
  let width = opened.recording.streams()[stream].meta.montage.channels.len();
  let channel = usize::try_from(super::number_param(request, "ch", 0)?).unwrap_or(usize::MAX);

  if channel >= width {
    return Err(bad(format!(
      "the stream has {width} channels; `ch` {channel} is not one"
    )));
  }

  let nfft = usize::try_from(super::number_param(request, "nfft", 256)?).unwrap_or(usize::MAX);
  let px = pixels(request, 1024)?;

  signal::spectrogram(&opened.recording, stream, &clock, channel, (t0, t1), px, nfft)
}

/// `GET /api/data/{dataset}/{recording}/bands?stream&t0&t1`: per channel, each classic band's log power, binary.
///
/// # Examples
///
/// Crate-private: answered through `GET /api/data/{dataset}/{recording}/bands`.
pub(super) fn bands(shared: &Shared, at: At<'_>, request: &Request) -> Result<Response, DashError> {
  let opened = open::open(&shared.store.without_tier(), at)?;
  let stream = stream_of(&opened.recording, request)?;
  let clock = timeline::Timeline::of(&opened.recording, stream)?;
  let (t0, t1) = range(request, &clock)?;

  signal::bands(&opened.recording, stream, &clock, (t0, t1))
}

/// A channel as the page reads it.
fn channel(channel: &Channel) -> serde_json::Value {
  json!({ "name": channel.name, "kind": channel.kind, "unit": channel.unit, "symbol": symbol(channel.unit),
    "position": channel.position, "status": channel.status })
}

/// How a unit is written beside a number.
pub(super) const fn symbol(unit: Unit) -> &'static str {
  match unit {
    Unit::Microvolt => "µV",
    Unit::Volt => "V",
    Unit::Tesla => "T",
    Unit::TeslaPerMetre => "T/m",
    Unit::Pixel => "px",
    Unit::Millisecond => "ms",
    Unit::Arbitrary => "a.u.",
  }
}

/// The stream `stream` names (by name or index), else the recording's first neural stream, else its first.
fn stream_of(recording: &Recording, request: &Request) -> Result<usize, DashError> {
  let streams = recording.streams();

  match request.param("stream").filter(|name| !name.is_empty()) {
    Some(name) => recording
      .stream_index(name)
      .or_else(|| name.parse().ok().filter(|&index: &usize| index < streams.len()))
      .ok_or_else(|| bad(format!("the recording has no stream `{name}`"))),
    None => Ok(
      streams
        .iter()
        .position(|stream| stream.meta.kind == the_ir::StreamKind::Neural)
        .unwrap_or_default(),
    )
    .and_then(|index| {
      if streams.is_empty() {
        Err(bad("the recording has no stream".to_owned()))
      } else {
        Ok(index)
      }
    }),
  }
}

/// The range `t0` and `t1` name (default: the first ten seconds), checked against the stream's clock.
fn range(request: &Request, clock: &timeline::Timeline) -> Result<(f64, f64), DashError> {
  let seconds = |name: &str, default: f64| -> Result<f64, DashError> {
    request.param(name).map_or(Ok(default), |value| {
      value
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
        .ok_or_else(|| bad(format!("the parameter `{name}` is not a number of seconds")))
    })
  };

  let t0 = seconds("t0", 0.0)?;
  let t1 = seconds("t1", t0 + 10.0)?;
  let duration = clock.duration();

  if t0 < 0.0 || t0 >= duration {
    return Err(bad(format!("t0 = {t0} s is outside the stream's 0 to {duration} s")));
  }

  if t1 <= t0 || t1 - t0 > MAX_SPAN_S {
    return Err(bad(format!(
      "t1 = {t1} s must be after t0 = {t0} s and at most {MAX_SPAN_S} s past it"
    )));
  }

  Ok((t0, t1))
}

/// The channels `ch` names (`0,3,5-9`), each below `width`; the first `limit` when absent; at most `limit`.
fn channels(request: &Request, width: usize, limit: usize) -> Result<Vec<usize>, DashError> {
  let Some(listed) = request.param("ch").filter(|value| !value.is_empty()) else {
    return Ok((0..width.min(limit)).collect());
  };

  let index = |text: &str| -> Result<usize, DashError> {
    text
      .trim()
      .parse::<usize>()
      .ok()
      .filter(|&index| index < width)
      .ok_or_else(|| bad(format!("`{text}` is not a channel of the stream's {width}")))
  };

  let mut out = Vec::new();

  for item in listed.split(',') {
    let (first, last) = match item.split_once('-') {
      Some((first, last)) => (index(first)?, index(last)?),
      None => (index(item)?, index(item)?),
    };

    if first > last || out.len() + (last - first + 1) > limit {
      return Err(bad(format!(
        "`ch` names more than {limit} channels, or a range that runs backwards"
      )));
    }

    out.extend(first..=last);
  }

  Ok(out)
}

/// The pixel columns `px` asks for, `default` when absent, from 1 to [`MAX_PX`].
fn pixels(request: &Request, default: u64) -> Result<usize, DashError> {
  let px = super::number_param(request, "px", default)?;

  usize::try_from(px)
    .ok()
    .filter(|px| (1..=MAX_PX).contains(px))
    .ok_or_else(|| bad(format!("`px` {px} is outside 1 to {MAX_PX}")))
}

/// A refusal of a parameter: 400.
pub(super) fn bad(message: String) -> DashError {
  ApiError::BadRequest(message).into()
}

/// A refusal of what the path names: 404.
pub(super) fn missing(message: String) -> DashError {
  ApiError::NotFound(message).into()
}
