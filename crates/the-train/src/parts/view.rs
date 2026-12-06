//! The `view` slot: which epochs a run reads, cut how, and read at what reference and rate.

use serde::{Deserialize, Serialize};
use the_ir::{Capability, EventKind};
use the_store::Closed;
use the_view::{Channels, Policy, Reference};

use super::{Needs, part, slot};

/// The event a reading is made of: a sentence, a cued trial, or one word of a sentence.
///
/// A sentence's and a trial's name is also the IR's name of its event kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum Unit {
  /// A sentence, read or heard.
  Sentence,
  /// A cued trial, labelled.
  Trial,
  /// One word of a sentence: each word epoch is a reading with its own target, and the model sees the words of its
  /// sentence beside it.
  Word,
}

impl Unit {
  /// The IR's event kind the unit is placed by, in masks and splits: a word takes its sentence's place, so a
  /// sentence's words share one role.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::EventKind;
  /// use the_train::parts::Unit;
  ///
  /// assert_eq!(Unit::Word.event_kind(), EventKind::Sentence, "a word is held out with its sentence");
  /// assert_eq!(Unit::Trial.event_kind(), EventKind::Trial);
  /// ```
  #[must_use]
  pub const fn event_kind(self) -> EventKind {
    match self {
      Self::Sentence | Self::Word => EventKind::Sentence,
      Self::Trial => EventKind::Trial,
    }
  }

  /// Whether a reading is one word: decoded, scored and given its target word by word.
  #[must_use]
  pub const fn is_word(self) -> bool {
    matches!(self, Self::Word)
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

/// Whether `value` is zero: a conditioning field left at its default stays out of a recipe's keyed form, so every key
/// made before the field existed stands.
#[expect(
  clippy::trivially_copy_pass_by_ref,
  reason = "serde's `skip_serializing_if` passes the field by reference"
)]
fn is_zero(value: &f64) -> bool {
  *value == 0.0
}

part! {
  /// One epoch per fixated word of a sentence: a reading is the words that have EEG.
  pub struct FixationView {
    policy: Policy = Policy::Largest, "\"largest\"",
      "Which fixations of a word make its epoch: `largest`, `first`, `concat` or `all`";
    window: ViewWindow = ViewWindow::Extent, "\"extent\"",
      "`extent`: the recorded fixation; `{ onset_ms = [a, b] }`: a fixed span from its start";
    unit: Unit = Unit::Sentence, "\"sentence\"",
      "What a reading is: `sentence` (its fixated words together) or `word` (each word, its sentence beside it)";
    reference: Reference = Reference::Native, "\"native\"", "`native`, `average`, or `{ channel = \"NAME\" }`";
    rate_hz: f64 = 0.0, "0.0", "The rate every recording is read at; 0 keeps each recording's own";
    #[serde(skip_serializing_if = "is_zero")]
    lowpass_hz: f64 = 0.0, "0.0",
      "A low-pass cutoff in Hz, applied before resampling and before any epoch is cut; 0 filters only as the rate needs";
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    demean: bool = false, "false", "Whether each epoch's per-channel mean is removed";
    #[serde(skip_serializing_if = "Channels::is_neural")]
    channels: Channels = Channels::Neural, "\"neural\"",
      "Which channels of the neural stream are read, by kind: `neural`, or `eog` (the eye-movement leak test)";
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
    #[serde(skip_serializing_if = "is_zero")]
    lowpass_hz: f64 = 0.0, "0.0",
      "A low-pass cutoff in Hz, applied before resampling and before any epoch is cut; 0 filters only as the rate needs";
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    demean: bool = false, "false", "Whether each epoch's per-channel mean is removed";
    #[serde(skip_serializing_if = "Channels::is_neural")]
    channels: Channels = Channels::Neural, "\"neural\"",
      "Which channels of the neural stream are read, by kind: `neural`, or `eog` (the eye-movement leak test)";
  }
}

slot! {
  /// The `view` slot: the epochs a run reads.
  pub enum ViewPart in View {
    /// One epoch per fixated word.
    Fixation(FixationView) = "fixation", version 1, requires [NeuralFixation],
      "One epoch per fixated word of a sentence: the words that have EEG";
    /// One epoch per unit event.
    Trial(TrialView) = "trial", version 1, requires [NeuralTrial | NeuralSentence],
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

  /// The low-pass cutoff in Hz; 0 filters only as the rate needs.
  #[must_use]
  pub const fn lowpass_hz(&self) -> f64 {
    match self {
      Self::Fixation(view) => view.lowpass_hz,
      Self::Trial(view) => view.lowpass_hz,
    }
  }

  /// Whether each epoch's per-channel mean is removed.
  #[must_use]
  pub const fn demean(&self) -> bool {
    match self {
      Self::Fixation(view) => view.demean,
      Self::Trial(view) => view.demean,
    }
  }

  /// The channels read, by kind.
  #[must_use]
  pub const fn channels(&self) -> Channels {
    match self {
      Self::Fixation(view) => view.channels,
      Self::Trial(view) => view.channels,
    }
  }

  /// What this view needs of a dataset: a trial view needs neural samples on its own unit, and a view of the EOG
  /// channels a dataset that has them.
  #[must_use]
  pub const fn needs(&self) -> Needs {
    let eog = matches!(self.channels(), Channels::Eog);

    match self {
      Self::Fixation(_) if eog => Needs(&[&[Capability::NeuralFixation], &[Capability::ChannelsEog]]),
      Self::Fixation(_) => self.info().requires,
      Self::Trial(view) => match (view.unit, eog) {
        (Unit::Sentence | Unit::Word, false) => Needs(&[&[Capability::NeuralSentence]]),
        (Unit::Sentence | Unit::Word, true) => Needs(&[&[Capability::NeuralSentence], &[Capability::ChannelsEog]]),
        (Unit::Trial, false) => Needs(&[&[Capability::NeuralTrial]]),
        (Unit::Trial, true) => Needs(&[&[Capability::NeuralTrial], &[Capability::ChannelsEog]]),
      },
    }
  }
}
