//! Opens a view's frame: checks and plans every selected recording, then opens its source, resampling those that
//! need it.

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::epochs::Epochs;
use crate::error::ViewError;
use crate::resample::{Ratio, lowpass_cutoff};
use crate::signal::{Kept, Signal, kept};
use crate::view::View;

use super::pipeline::{Job, Resampler, resample};
use super::{Frame, Source, UNSET};

impl View {
  /// The frame that reads `epochs` as `signal` says, over the view's selected recordings.
  ///
  /// Resampling, when asked for, builds one artifact per recording the first time (on all cores) and maps it after.
  /// One recording computes at a time; its publish overlaps the next recording's build.
  ///
  /// # Errors
  ///
  /// [`ViewError::Request`], before any work, if `epochs` is of another dataset, the kept channels differ between
  /// recordings, the reference channel is not kept or is bad, the recordings' rates differ and no rate is given, or
  /// a rate cannot be reached; then as the store and the IR fail.
  ///
  /// # Examples
  ///
  /// See [`Frame`].
  pub fn frame(&self, epochs: &Epochs, signal: &Signal) -> Result<Frame, ViewError> {
    self.frame_by(epochs, signal, resample)
  }

  /// [`View::frame`], with the recordings that need it resampled by `resample`.
  ///
  /// # Errors
  ///
  /// As [`View::frame`].
  pub(super) fn frame_by(&self, epochs: &Epochs, signal: &Signal, resample: Resampler) -> Result<Frame, ViewError> {
    if epochs.dataset() != self.key() {
      return Err(ViewError::Request(format!(
        "the epochs were made over dataset index {}, not {}",
        epochs.dataset(),
        self.key()
      )));
    }

    let rows = epochs.tables().epochs().len();

    if u32::try_from(rows).is_err() {
      return Err(ViewError::Request(format!(
        "{rows} epochs do not fit a frame's u32 rows"
      )));
    }

    let subjects: Vec<String> = self
      .dataset()
      .index()
      .recordings
      .iter()
      .filter(|entry| !entry.id.aggregate)
      .map(|entry| entry.id.subject.to_string())
      .collect::<BTreeSet<_>>()
      .into_iter()
      .collect();

    let (channels, rate_hz, plans) = plan(epochs, signal, &subjects)?;

    // Opening a source that is not resampled costs nothing; the others are resampled one computing at a time, each
    // publish overlapping the next build.
    let jobs: Vec<Job> = plans
      .iter()
      .filter_map(|plan| {
        plan.ratio.map(|ratio| Job {
          position: plan.source.position,
          stream: plan.source.stream,
          ratio,
          lowpass_hz: plan.lowpass_hz,
        })
      })
      .collect();

    let mut resampled = resample(self, &jobs)?.into_iter();

    let sources: Vec<Source> = plans
      .into_iter()
      .map(|mut plan| {
        if plan.ratio.is_some() {
          plan.source.resampled = resampled.next();
        }

        plan.source
      })
      .collect();

    Ok(
      Frame::derive(
        self.store().clone(),
        epochs.clone(),
        signal.clone(),
        channels,
        rate_hz,
        subjects,
        sources,
      )
      .with_cancel(self.cancel().clone()),
    )
  }
}

/// One selected recording, checked and planned before anything is built.
struct Plan {
  /// The source, without its resampled stream.
  source: Source,
  /// The ratio from its rate to the frame's, when it differs or a low-pass filters it.
  ratio: Option<Ratio>,
  /// The low-pass cutoff in Hz, when it filters more than the ratio needs.
  lowpass_hz: Option<f64>,
}

/// The kept channels, the frame's rate and each selected recording's plan, checked against `signal`.
///
/// # Errors
///
/// [`ViewError::Request`] naming the first recording that does not fit.
fn plan(epochs: &Epochs, signal: &Signal, subjects: &[String]) -> Result<(Vec<String>, f64, Vec<Plan>), ViewError> {
  let refuse = |recording: &the_ir::Recording, what: String| {
    let id = &recording.meta().id;
    ViewError::Request(format!("recording {}/{}: {what}", id.subject, id.task))
  };

  let mut names: Option<Vec<String>> = None;
  let mut plain: Option<Vec<String>> = None;
  let mut rates = BTreeSet::new();
  let mut plans = Vec::with_capacity(epochs.opened().len());

  for (position, stream, recording) in epochs.opened() {
    let meta = &recording.streams()[*stream].meta;
    // Names, kinds and units: a channel of one name measured otherwise in another recording is another channel.
    let these: Vec<String> = kept(meta.kind, &meta.montage, signal.channels_of())
      .into_iter()
      .map(|(column, name)| {
        let channel = &meta.montage.channels[column];
        format!("{name} ({:?}, {:?})", channel.kind, channel.unit)
      })
      .collect();

    match &names {
      None => {
        plain = Some(
          kept(meta.kind, &meta.montage, signal.channels_of())
            .into_iter()
            .map(|(_, name)| name.to_owned())
            .collect(),
        );
        names = Some(these);
      }
      Some(first) if *first != these => {
        return Err(refuse(
          recording,
          format!("its kept channels {these:?} differ from the first recording's {first:?}"),
        ));
      }
      Some(_) => {}
    }

    let kept = Kept::new(meta.kind, &meta.montage, signal).map_err(|why| refuse(recording, why))?;

    // A low-pass is applied by the resampling filter, so a recording it filters is resampled even at its own rate.
    let (ratio, lowpass_hz) = match (signal.rate_hz(), signal.lowpass_hz()) {
      (None, None) => (None, None),
      (to, lowpass) => {
        let ratio = Ratio::between(meta.rate_hz, to.unwrap_or(meta.rate_hz)).map_err(|why| refuse(recording, why))?;
        let lowpass = match lowpass {
          None => None,
          Some(hz) => lowpass_cutoff(ratio, meta.rate_hz, hz)
            .map_err(|why| refuse(recording, why))?
            .map(|_| hz),
        };

        ((!ratio.is_identity() || lowpass.is_some()).then_some(ratio), lowpass)
      }
    };

    rates.insert(meta.rate_hz.to_bits());

    let id = &recording.meta().id;

    let subject = if id.aggregate {
      UNSET
    } else {
      subjects
        .binary_search_by(|subject| subject.as_str().cmp(&id.subject))
        .ok()
        .and_then(|at| u32::try_from(at).ok())
        .unwrap_or(UNSET)
    };

    plans.push(Plan {
      source: Source {
        position: *position,
        stream: *stream,
        recording: Arc::clone(recording),
        channels: meta.montage.channels.len(),
        kept,
        resampled: None,
        subject,
      },
      ratio,
      lowpass_hz,
    });
  }

  let rate_hz = match signal.rate_hz() {
    Some(to) => to,
    None if rates.len() <= 1 => rates.first().map_or(0.0, |&bits| f64::from_bits(bits)),
    None => {
      let listed: Vec<String> = rates.iter().map(|&bits| f64::from_bits(bits).to_string()).collect();

      return Err(ViewError::Request(format!(
        "the selected recordings have rates {} Hz; give the frame a rate",
        listed.join(", ")
      )));
    }
  };

  Ok((plain.unwrap_or_default(), rate_hz, plans))
}
