//! The status strip a figure carries in its footer: the device and whether its backend has been checked, the
//! text encoder's parity, and the scratch and fixture marks.
//!
//! A strip is built from records: the device a run's own record names, parity from a report. The one value a caller
//! states is the fixture mark, for a workspace it opened as synthetic data. The marks only ever turn on.

use std::fmt;

use serde_json::Value;
use the::train::Report;

use crate::report::RunLabel;

// The reference tests have run on Flex and Metal only; a result on any other backend is its first run anywhere. The
// Python package keeps the same list.
/// The backends whose numbers the system's tests have checked.
pub const CHECKED_BACKENDS: [&str; 2] = ["flex", "metal"];

/// The text encoder's parity, as a record says it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parity {
  /// The record says no parity check was made.
  None,
  /// A parity record that passed.
  Passed,
  /// A parity record that failed.
  Failed,
  /// A parity record of another shape.
  Recorded,
}

impl Parity {
  /// The parity a report's text card records (`null`: none; `{"passed": bool}`: passed or failed).
  #[must_use]
  pub fn of_report(report: &Report) -> Self {
    Self::of_card(&report.report().notes.parity)
  }

  /// The parity a text card's `parity` field records.
  fn of_card(card: &Value) -> Self {
    match card.get("parity") {
      None | Some(Value::Null) => Self::None,
      Some(record) => match record.get("passed").and_then(Value::as_bool) {
        Some(true) => Self::Passed,
        Some(false) => Self::Failed,
        None => Self::Recorded,
      },
    }
  }

  /// The word the strip prints.
  #[must_use]
  pub const fn word(self) -> &'static str {
    match self {
      Self::None => "none",
      Self::Passed => "passed",
      Self::Failed => "failed",
      Self::Recorded => "recorded",
    }
  }
}

/// What a reader must know beside a number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Status {
  /// The devices the numbers came from (`cuda:0`), joined with `; `, when known.
  device: Option<String>,
  /// The text encoder's parity.
  parity: Parity,
  /// Whether a scratch run (outside the catalogue) is shown.
  scratch: bool,
  /// Whether the numbers come from a demo or fixture workspace.
  fixture: bool,
}

impl Status {
  /// The strip of numbers made on `device` (as a run's record names it), from a demo or fixture workspace when
  /// `fixture`; parity none so far.
  ///
  /// # Examples
  ///
  /// ```
  /// let strip = the_notebook::Status::new(Some("flex:0"), true);
  ///
  /// assert!(strip.fixture());
  /// ```
  #[must_use]
  pub fn new(device: Option<&str>, fixture: bool) -> Self {
    Self {
      device: device.map(str::to_owned),
      parity: Parity::None,
      scratch: false,
      fixture,
    }
  }

  /// The same strip with the parity `report` records.
  #[must_use]
  pub fn report(mut self, report: &Report) -> Self {
    self.parity = Parity::of_report(report);

    self
  }

  /// The same strip, marked scratch or fixture when `run` is; a mark already on stays on.
  #[must_use]
  pub fn run(mut self, run: &RunLabel) -> Self {
    self.scratch |= run.scratch;
    self.fixture |= run.fixture;

    self
  }

  /// Whether a scratch run is shown.
  #[must_use]
  pub fn scratch(&self) -> bool {
    self.scratch
  }

  /// Whether the numbers come from a demo or fixture workspace.
  #[must_use]
  pub fn fixture(&self) -> bool {
    self.fixture
  }

  /// The strip's parts, one phrase each.
  #[must_use]
  pub fn parts(&self) -> Vec<String> {
    let mut parts = Vec::new();

    match &self.device {
      None => parts.push("device unknown".to_owned()),
      Some(device) if device.split("; ").all(checked) => parts.push(format!("device {device}")),
      Some(device) => parts.push(format!("device {device}: first runs on this backend, unverified")),
    }

    parts.push(format!("encoder parity: {}", self.parity.word()));

    if self.scratch {
      parts.push("scratch run: not identifiable".to_owned());
    }

    if self.fixture {
      parts.push("fixture: synthetic data, not a result".to_owned());
    }

    parts
  }
}

/// Whether `device` (`metal:0`) is on a backend the reference tests have checked.
fn checked(device: &str) -> bool {
  CHECKED_BACKENDS.contains(&device.split(':').next().unwrap_or(device))
}

impl fmt::Display for Status {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "status: {}", self.parts().join(" | "))
  }
}

#[cfg(test)]
mod tests {
  use serde_json::json;

  use super::*;

  /// A run label marked `scratch` and `fixture`.
  fn label(scratch: bool, fixture: bool) -> RunLabel {
    RunLabel {
      scratch,
      fixture,
      ..RunLabel::default()
    }
  }

  #[test]
  fn the_strip_names_an_unchecked_backend_and_the_marks() {
    let text = Status::new(Some("cuda:0"), true).run(&label(true, false)).to_string();

    assert!(text.contains("first runs on this backend, unverified"));
    assert!(text.contains("encoder parity: none"));
    assert!(text.contains("scratch run"));
    assert!(
      text.contains("fixture"),
      "the session's fixture mark is on without being asked for"
    );
  }

  #[test]
  fn only_the_checked_backends_read_as_checked_and_no_device_reads_as_unknown() {
    for checked in CHECKED_BACKENDS {
      assert!(
        !Status::new(Some(&format!("{checked}:0")), false)
          .to_string()
          .contains("unverified")
      );
    }

    for other in ["cuda:0", "rocm:0", "vulkan:0", "wgpu:0"] {
      assert!(
        Status::new(Some(other), false).to_string().contains("unverified"),
        "{other}"
      );
    }

    assert!(Status::new(None, false).to_string().contains("device unknown"));
  }

  #[test]
  fn a_mark_once_on_stays_on() {
    let status = Status::new(None, true)
      .run(&label(true, true))
      .run(&label(false, false));

    assert!(status.scratch() && status.fixture());
  }

  #[test]
  fn parity_is_read_from_the_record_never_typed() {
    assert_eq!(Parity::of_card(&json!({ "name": "m", "parity": null })), Parity::None);
    assert_eq!(Parity::of_card(&json!({ "name": "m" })), Parity::None);
    assert_eq!(
      Parity::of_card(&json!({ "parity": { "passed": true } })),
      Parity::Passed
    );
    assert_eq!(
      Parity::of_card(&json!({ "parity": { "passed": false } })),
      Parity::Failed
    );
    assert_eq!(Parity::of_card(&json!({ "parity": "passed" })), Parity::Recorded);
  }

  #[test]
  fn one_unchecked_device_among_several_marks_the_strip() {
    let mut status = Status::new(Some("flex:0; metal:0"), false);
    assert!(!status.to_string().contains("unverified"));

    status.device = Some("flex:0; cuda:0".to_owned());
    assert!(status.to_string().contains("unverified"));
  }
}
