//! The `view` slot: which epochs a run reads, cut how, and read at what reference and rate.

use serde::{Deserialize, Serialize};
use the_ir::EventKind;
use the_view::{Policy, Reference};

use super::{part, slot};

/// The event a reading is made of: a sentence, or a cued trial.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Unit {
  /// A sentence, read or heard.
  Sentence,
  /// A cued trial, labelled.
  Trial,
}

impl Unit {
  /// The unit's name, which is also the IR's name of its event kind.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Sentence => "sentence",
      Self::Trial => "trial",
    }
  }

  /// The IR's event kind of the unit.
  #[must_use]
  pub const fn event_kind(self) -> EventKind {
    match self {
      Self::Sentence => EventKind::Sentence,
      Self::Trial => EventKind::Trial,
    }
  }
}

/// Which rows of a stream an epoch takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ViewWindow {
  /// The anchor's own extent, as recorded: for a fixation, the gaze's duration.
  #[serde(rename = "extent")]
  Extent,
  /// A fixed span `[start, end)` in milliseconds from the anchor's onset: every epoch then has one length.
  #[serde(rename = "onset_ms")]
  OnsetMs([i64; 2]),
}

part! {
  /// One epoch per fixated word of a sentence: a reading is the words that have EEG.
  pub struct FixationView {
    policy: Policy = Policy::Largest, "\"largest\"",
      "Which fixations of a word make its epoch: `largest`, `first`, `concat` or `all`";
    window: ViewWindow = ViewWindow::Extent, "\"extent\"",
      "`extent`: the recorded fixation; `{ onset_ms = [a, b] }`: a fixed span from its start";
    unit: Unit = Unit::Sentence, "\"sentence\"", "The event a reading is made of; a fixation view reads sentences";
    reference: Reference = Reference::Native, "\"native\"", "`native`, `average`, or `{ channel = \"NAME\" }`";
    rate_hz: f64 = 0.0, "0.0", "The rate every recording is read at; 0 keeps each recording's own";
  }
}

part! {
  /// One epoch per unit event, its own extent: a cued trial, or a sentence as one span. No words and no gaze.
  pub struct TrialView {
    window: ViewWindow = ViewWindow::Extent, "\"extent\"",
      "`extent`: the event as recorded; `{ onset_ms = [a, b] }`: a fixed span from its start";
    unit: Unit = Unit::Trial, "\"trial\"", "The event a reading is made of: `trial` or `sentence`";
    reference: Reference = Reference::Native, "\"native\"", "`native`, `average`, or `{ channel = \"NAME\" }`";
    rate_hz: f64 = 0.0, "0.0", "The rate every recording is read at; 0 keeps each recording's own";
  }
}

slot! {
  /// The `view` slot: the epochs a run reads.
  pub enum ViewPart in "view" {
    /// One epoch per fixated word.
    Fixation(FixationView) = "fixation", version 1, requires ["neural.fixation"],
      "One epoch per fixated word of a sentence: the words that have EEG";
    /// One epoch per unit event.
    Trial(TrialView) = "trial", version 1, requires ["neural.trial|neural.sentence"],
      "One epoch per unit event, its own extent: a trial, or a sentence as one span";
  }
}

impl Default for ViewPart {
  fn default() -> Self {
    Self::Fixation(FixationView::default())
  }
}

impl ViewPart {
  /// The unit a reading is made of.
  #[must_use]
  pub const fn unit(&self) -> Unit {
    match self {
      Self::Fixation(view) => view.unit,
      Self::Trial(view) => view.unit,
    }
  }

  /// The window every epoch is cut with.
  #[must_use]
  pub const fn window(&self) -> ViewWindow {
    match self {
      Self::Fixation(view) => view.window,
      Self::Trial(view) => view.window,
    }
  }

  /// The reference the samples are read at.
  #[must_use]
  pub const fn reference(&self) -> &Reference {
    match self {
      Self::Fixation(view) => &view.reference,
      Self::Trial(view) => &view.reference,
    }
  }

  /// The rate the samples are read at, in Hz; 0 keeps each recording's own.
  #[must_use]
  pub const fn rate_hz(&self) -> f64 {
    match self {
      Self::Fixation(view) => view.rate_hz,
      Self::Trial(view) => view.rate_hz,
    }
  }

  /// What this view needs of a dataset: a trial view needs neural samples on its own unit.
  #[must_use]
  pub fn needs(&self) -> Vec<&'static str> {
    match self {
      Self::Fixation(_) => self.info().requires.to_vec(),
      Self::Trial(view) => vec![match view.unit {
        Unit::Sentence => "neural.sentence",
        Unit::Trial => "neural.trial",
      }],
    }
  }
}
