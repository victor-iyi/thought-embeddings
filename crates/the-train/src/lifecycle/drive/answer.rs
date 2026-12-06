//! Answers to control: a pause that parks until a resume or a stop, a stop, and the journal line and acknowledgement
//! each answer writes.

use std::time::Instant;

use the_runs::control::Request;
use the_runs::event::{Event, Origin, Why};
use the_runs::live::State;

use super::Ended;
use crate::error::TrainError;
use crate::lifecycle::attempt::Attempt;

impl Attempt<'_> {
  /// A pause: a state and a segment, then park until a resume (`None`) or a stop.
  ///
  /// # Errors
  ///
  /// The errors of the seal and the heartbeat.
  pub(super) fn pause(&mut self, from: Origin) -> Result<Option<Ended>, TrainError> {
    self.settle()?;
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
  pub(super) fn stop(&mut self, from: Origin) -> Result<(), TrainError> {
    self.settle()?;
    self.control_line(Request::Stop, from, State::Stopped)?;
    self.seal(Why::Stop)?;
    self.answered(State::Stopped)
  }

  /// Writes the `control` line of an answered request.
  ///
  /// # Errors
  ///
  /// The journal's errors.
  pub(super) fn control_line(&mut self, request: Request, from: Origin, state: State) -> Result<(), TrainError> {
    self.sink.emit(self.unit, Event::Control { request, from, state })?;

    Ok(())
  }

  /// Acknowledges the last request in the heartbeat, in `state`.
  ///
  /// # Errors
  ///
  /// The heartbeat's errors.
  pub(super) fn answered(&mut self, state: State) -> Result<(), TrainError> {
    self.ack = self.control.seen();

    self.heartbeat(state, true)
  }
}
