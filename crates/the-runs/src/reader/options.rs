//! What a reader reads beyond a run's events.

/// What a reader reads beyond a run's events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadOptions {
  /// Read the system samples too, sealed and live; `false` leaves [`RunReader::system`](super::RunReader::system) empty and
  /// [`RunReader::live_samples`](super::RunReader::live_samples) 0.
  pub system: bool,
}

impl Default for ReadOptions {
  fn default() -> Self {
    Self { system: true }
  }
}
