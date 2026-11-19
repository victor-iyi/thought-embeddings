//! The loop: slices of work, evaluations at selection boundaries, states on the cadence, answers to control, and the
//! ways an attempt ends.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use serde_json::json;
use the_runs::RunsError;
use the_runs::claims::{Note, RENEW_EVERY, Renewed};
use the_runs::control::Request;
use the_runs::event::{Event, Origin, Purpose, Why};
use the_runs::live::{State, Status, host_name};

use super::attempt::Attempt;
use super::selection::metric_of;
use super::{Boundary, Budget, LAST_UPLOAD, LifecycleError, Outcome, Point, RunCx, SLICE, StatePart, Supersession};
use crate::error::TrainError;

/// How often the heartbeat is rewritten, at most, while nothing changes.
const HEARTBEAT: Duration = Duration::from_secs(1);

/// The counter of the system samples a full queue dropped, the probe's and the journal's.
const DROPPED: &str = "system/dropped";

/// How an attempt's loop ended.
#[derive(Debug)]
pub(super) enum Ended {
  /// The work is done (or patience ended it): the record is next.
  Finished,
  /// A stop was answered.
  Stopped {
    /// Who asked.
    from: Origin,
    /// Whether a state and a segment were published for it: false when it came before the first update.
    kept: bool,
  },
  /// Another writer won a race this attempt lost.
  Superseded(Supersession),
}

impl Attempt<'_> {
  /// Runs slices until the work is finished, a stop is answered or the attempt is superseded.
  ///
  /// # Errors
  ///
  /// The program's errors and the errors of the run's writers.
  pub(super) fn drive(&mut self) -> Result<Ended, TrainError> {
    match self.slices() {
      Err(TrainError::Runs(RunsError::Superseded { ordinal, key, theirs })) => {
        Ok(Ended::Superseded(Supersession::Sealed { ordinal, key, theirs }))
      }
      other => other,
    }
  }

  /// The loop itself.
  ///
  /// # Errors
  ///
  /// As [`Attempt::drive`], with a local supersession still an error.
  fn slices(&mut self) -> Result<Ended, TrainError> {
    self.life.at(Point::Started)?;
    self.heartbeat(State::Running, true)?;

    loop {
      let progress = self.slice()?;
      self.side()?;

      if progress.boundary == Boundary::Selection && self.evaluate()? {
        self.early = Some(json!({
          "reason": "patience",
          "patience": self.selection.rule().patience,
          "unit": self.unit,
        }));

        return Ok(Ended::Finished);
      }

      if progress.finished {
        return Ok(Ended::Finished);
      }

      if let Some(lost) = self.superseded() {
        return Ok(Ended::Superseded(lost));
      }

      let request = match self.control.poll() {
        Some(request) => Some((request, self.control.from())),
        None => self.tier_request.take(),
      };

      match request {
        Some((Request::Pause, from)) => {
          if let Some(ended) = self.pause(from)? {
            return Ok(ended);
          }
        }
        Some((Request::Stop, from)) => {
          self.stop(from)?;

          return Ok(Ended::Stopped { from, kept: true });
        }
        Some((Request::Seal, from)) => {
          self.control_line(Request::Seal, from, State::Running)?;
          self.seal(Why::Request)?;
          self.answered(State::Running)?;
        }
        Some((Request::Resume, _)) => self.answered(State::Running)?,
        None if self.cadence_due() => self.seal(Why::Cadence)?,
        None => {}
      }

      self.heartbeat(State::Running, false)?;
    }
  }

  /// Whether a cadence state is due: the cadence's time has passed, or its units are done.
  fn cadence_due(&self) -> bool {
    self.cadence_from.0.elapsed() >= self.life.cadence || self.cadence_units_left() == 0
  }

  /// Units left before the cadence in units is met; unbounded without one.
  fn cadence_units_left(&self) -> u64 {
    self.life.cadence_units.map_or(u64::MAX, |units| {
      units.saturating_sub(self.unit.saturating_sub(self.cadence_from.1))
    })
  }

  /// One call to the program's `advance`, with a budget that ends at the slice's length or the cadence.
  ///
  /// # Errors
  ///
  /// The program's errors, and [`LifecycleError::WentBack`] for a slice that counts fewer units than before.
  fn slice(&mut self) -> Result<super::Progress, TrainError> {
    let left = self.life.cadence.saturating_sub(self.cadence_from.0.elapsed());
    let budget = Budget {
      units: self.cadence_units_left().max(1),
      until: Instant::now() + SLICE.min(left),
    };

    let Some(program) = self.program.as_mut() else {
      return Err(LifecycleError::Unbuilt.into());
    };
    let mut cx = RunCx {
      compute: self.life.compute,
      cancel: self.life.cancel,
      events: &mut self.sink,
      store: &self.life.store,
    };
    let progress = program.advance(&mut cx, budget)?;

    if progress.done < self.unit {
      return Err(
        LifecycleError::WentBack {
          before: self.unit,
          after: progress.done,
        }
        .into(),
      );
    }

    self.unit = progress.done;

    Ok(progress)
  }

  /// What runs beside the work between slices: the probe's samples, the uploader's warnings, the claim's renewal.
  ///
  /// # Errors
  ///
  /// The journal's errors, and the caller's own mistakes a renewal reports.
  fn side(&mut self) -> Result<(), TrainError> {
    if let Some(sampler) = &mut self.sampler
      && let Some(dropped) = sampler.drain(&self.sink)?
    {
      let counts = BTreeMap::from([(DROPPED.to_owned(), dropped)]);
      self.sink.emit(self.unit, Event::Counter { v: counts })?;
    }

    for warning in self.uploader.warnings() {
      self.sink.emit(self.unit, warning)?;
    }

    if let Some(claimer) = self.life.claimer
      && self.renewed_at.elapsed() >= RENEW_EVERY
    {
      self.renewed_at = Instant::now();

      let note = Note {
        unit: self.unit,
        segment: self.sealed.last().map(|sealed| sealed.key),
        state: self.last_state.as_ref().map(|state| state.manifest.key),
        status: Some(State::Running),
      };

      match claimer.renew(&note)? {
        Renewed::Held(request) => {
          if let Some(request) = request {
            self.tier_request = Some((request.request, request.from));
          }
        }
        Renewed::Lost { holder } => self.claim_lost = Some(Supersession::ClaimLost { holder }),
        Renewed::Failed(text) => {
          self.sink.emit(
            self.unit,
            Event::Warn {
              code: "claim_renewal_failed".to_owned(),
              text,
            },
          )?;
        }
      }
    }

    Ok(())
  }

  /// Scores the program at a selection boundary: a score line per card, a selection line for the first, and a new
  /// best's weights kept in host memory. `true` when patience is spent.
  ///
  /// # Errors
  ///
  /// The program's errors and the journal's.
  fn evaluate(&mut self) -> Result<bool, TrainError> {
    let Some(program) = self.program.as_mut() else {
      return Err(LifecycleError::Unbuilt.into());
    };
    let mut cx = RunCx {
      compute: self.life.compute,
      cancel: self.life.cancel,
      events: &mut self.sink,
      store: &self.life.store,
    };
    let cards = program.evaluate(&mut cx)?;
    let metric = self.selection.rule().metric.clone();

    for (index, scored) in cards.into_iter().enumerate() {
      let purpose = if index == 0 {
        Purpose::Selection
      } else {
        Purpose::Monitor
      };
      let named = (index == 0).then(|| metric_of(scored.card.get(), &metric)).flatten();
      let of = self
        .sink
        .score(self.unit, purpose, &scored.label, scored.key, scored.card)?;

      if index > 0 {
        continue;
      }

      let best = self.selection.offer(self.unit, scored.value, scored.key);
      self.sink.emit(
        self.unit,
        Event::Selection {
          of,
          scorecard: scored.key,
          value: scored.value,
          best,
          metric: Some(json!({ "metric": metric })),
        },
      )?;

      if best {
        self.selection.keep_metric(named);

        let weights = self.program()?.snapshot(StatePart::Weights)?;
        self.pending_best = Some((self.unit, weights));
      }
    }

    Ok(self.selection.exhausted())
  }

  /// A pause: a state and a segment, then park until a resume (`None`) or a stop.
  ///
  /// # Errors
  ///
  /// The errors of the seal and the heartbeat.
  fn pause(&mut self, from: Origin) -> Result<Option<Ended>, TrainError> {
    self.control_line(Request::Pause, from, State::Paused)?;
    self.seal(Why::Pause)?;
    self.answered(State::Paused)?;

    loop {
      match self.control.park() {
        Request::Resume => {
          self.control_line(Request::Resume, self.control.from(), State::Running)?;
          self.answered(State::Running)?;
          self.cadence_from = (Instant::now(), self.unit);

          return Ok(None);
        }
        Request::Stop => {
          let from = self.control.from();
          self.stop(from)?;

          return Ok(Some(Ended::Stopped { from, kept: true }));
        }
        Request::Pause | Request::Seal => {}
      }
    }
  }

  /// A stop: a state and a segment, answered.
  ///
  /// # Errors
  ///
  /// The errors of the seal and the heartbeat.
  fn stop(&mut self, from: Origin) -> Result<(), TrainError> {
    self.control_line(Request::Stop, from, State::Stopped)?;
    self.seal(Why::Stop)?;
    self.answered(State::Stopped)
  }

  /// Writes the `control` line of an answered request.
  ///
  /// # Errors
  ///
  /// The journal's errors.
  fn control_line(&mut self, request: Request, from: Origin, state: State) -> Result<(), TrainError> {
    self.sink.emit(self.unit, Event::Control { request, from, state })?;

    Ok(())
  }

  /// Acknowledges the last request in the heartbeat, in `state`.
  ///
  /// # Errors
  ///
  /// The heartbeat's errors.
  fn answered(&mut self, state: State) -> Result<(), TrainError> {
    self.ack = self.control.seen();

    self.heartbeat(state, true)
  }

  /// Rewrites `status.json` in `state`; at most once a second unless `now`.
  ///
  /// # Errors
  ///
  /// [`RunsError::Io`] or [`RunsError::Json`] if it cannot be written.
  #[expect(
    clippy::cast_precision_loss,
    reason = "units and seconds are far below 2^52; a rate is an estimate"
  )]
  pub(super) fn heartbeat(&mut self, state: State, now: bool) -> Result<(), TrainError> {
    if !now && self.beat_at.is_some_and(|at| at.elapsed() < HEARTBEAT) {
      return Ok(());
    }

    let elapsed = self.started.0.elapsed().as_secs_f64();
    let rate = (elapsed > 0.0).then(|| self.unit.saturating_sub(self.started.1) as f64 / elapsed);
    let eta_s = self
      .total
      .zip(rate)
      .filter(|(_, rate)| *rate > 0.0)
      .map(|(total, rate)| total.saturating_sub(self.unit) as f64 / rate);

    let status = Status {
      state,
      units: self.unit,
      total: self.total,
      rate,
      eta_s,
      heartbeat: the_store::now_unix_ms(),
      segment: self.sealed.last().map(|sealed| sealed.key).or(self.joined.after),
      state_key: self.last_state.as_ref().map(|state| state.manifest.key),
      control_ack: self.ack,
      pid: std::process::id(),
      host: host_name().to_owned(),
      device: self
        .id
        .open
        .device
        .get("id")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned),
    };

    self.live.write_status(&status)?;
    self.beat_at = Some(Instant::now());

    Ok(())
  }

  /// What lost a race, if anything did: a push, or the claim.
  pub(super) fn superseded(&self) -> Option<Supersession> {
    self
      .uploader
      .superseded()
      .map(Supersession::Uploaded)
      .or_else(|| self.claim_lost.clone())
  }

  /// Ends the attempt as `ended` says: the record, a stop, a supersession or a failure.
  ///
  /// # Errors
  ///
  /// The error that ended the attempt, written first as an `end` line in state `failed`; and the errors of the
  /// record and of closing the journal.
  pub(super) fn end(mut self, ended: Result<Ended, TrainError>) -> Result<Outcome, TrainError> {
    let outcome = match ended {
      Ok(Ended::Finished) => self.finish().map(|finished| match finished {
        Ok(run) => (Outcome::Finished(run), true),
        Err(lost) => (Outcome::Superseded(lost), false),
      }),
      Ok(Ended::Stopped { from, kept }) => {
        let _idle = self.uploader.settle(LAST_UPLOAD);

        Ok(match self.superseded() {
          Some(lost) => (Outcome::Superseded(lost), false),
          None => (
            Outcome::Stopped {
              unit: self.unit,
              from,
              kept,
            },
            false,
          ),
        })
      }
      Ok(Ended::Superseded(lost)) => Ok((Outcome::Superseded(lost), false)),
      Err(error) => Err(error),
    };

    match outcome {
      Ok((outcome, finished)) => {
        if let Outcome::Superseded(lost) = &outcome {
          self.sink.emit(
            self.unit,
            Event::Warn {
              code: "superseded".to_owned(),
              text: format!("another writer won a race this attempt lost: {lost:?}"),
            },
          )?;
          self.heartbeat(State::Stopped, true)?;
        }

        if matches!(outcome, Outcome::Stopped { .. }) {
          self.heartbeat(State::Stopped, true)?;
        }

        self.close(finished)?;

        Ok(outcome)
      }
      Err(error) => {
        self.fail(&error);

        if let Err(closing) = self.close(false) {
          tracing::warn!(%closing, "closing a failed attempt failed too");
        }

        Err(error)
      }
    }
  }

  /// Writes the failure as an `end` line and a heartbeat in state `failed`, as far as they can be written.
  fn fail(&mut self, error: &TrainError) {
    tracing::error!(run = %self.key, %error, "the run failed");

    let end = Event::End {
      state: State::Failed,
      run: None,
      output: None,
      error: Some(error.to_string()),
    };

    if let Err(writing) = self.sink.emit(self.unit, end).and_then(|_| self.sink.flush()) {
      tracing::warn!(%writing, "the failure's end line was not written");
    }

    if let Err(writing) = self.heartbeat(State::Failed, true) {
      tracing::warn!(%writing, "the failure's heartbeat was not written");
    }
  }

  /// Stops the side threads and the journal; a finished run's live folder goes with its lock.
  ///
  /// # Errors
  ///
  /// The journal's errors, and [`RunsError::Io`] if the live folder cannot be removed.
  fn close(self, finished: bool) -> Result<(), TrainError> {
    let Attempt {
      live,
      sink,
      uploader,
      sampler,
      ..
    } = self;

    drop(sampler);

    let counts = uploader.close();
    tracing::info!(?counts, "the uploader closed");

    sink.close()?;

    if finished {
      live.remove()?;
    }

    Ok(())
  }
}
