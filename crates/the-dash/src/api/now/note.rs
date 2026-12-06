//! What one line says needs attention, found once as the line comes and kept beside it, so `/api/now` reads a held
//! line's note without parsing the line again.

use std::fmt;

use serde::Deserialize;
use serde::de::{Deserializer, IgnoredAny, SeqAccess, Visitor};
use the_runs::event::{Event, Line};

/// What a line says needs attention: a warning, a resume whose tuning digest changed, or a score with no floor.
///
/// # Examples
///
/// Shown by the `#[cfg(test)]` test `a_note_is_found_once_and_names_what_needs_attention`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Note {
  /// A `warn` line: its own code and words.
  Warned,
  /// A `resume` whose tuning digest is not the one before.
  TuningChanged,
  /// A `score` whose card holds a metric with an empty list of floors.
  FloorsMissing,
}

impl Note {
  /// What `line` says needs attention; `None` for a line that says nothing. A score's card is read for its floors
  /// alone, once: every other field is skipped unparsed.
  ///
  /// # Examples
  ///
  /// Shown by the `#[cfg(test)]` test `a_note_is_found_once_and_names_what_needs_attention`.
  pub(crate) fn of(line: &Line) -> Option<Self> {
    match &line.event {
      Event::Warn { .. } => Some(Self::Warned),
      Event::Resume { same, .. } if !same.tuning => Some(Self::TuningChanged),
      Event::Score { card, .. } if no_floor(card.get()) => Some(Self::FloorsMissing),
      _ => None,
    }
  }

  /// The note's code and words, `line` being the line it was found on; `None` for another line.
  ///
  /// # Examples
  ///
  /// Shown by the `#[cfg(test)]` test `a_note_is_found_once_and_names_what_needs_attention`.
  pub(crate) fn words(self, line: &Line) -> Option<(&str, &str)> {
    match (self, &line.event) {
      (Self::Warned, Event::Warn { code, text }) => Some((code, text)),
      (Self::TuningChanged, Event::Resume { .. }) => Some(("tuning_changed", "resumed with a different tuning digest")),
      (Self::FloorsMissing, Event::Score { .. }) => Some(("floors_missing", "a score was computed with no floor")),
      _ => None,
    }
  }
}

/// The one part of a scorecard [`no_floor`] reads; every other field is skipped by the parser, never built.
///
/// # Examples
///
/// Shown by the `#[cfg(test)]` test `a_card_lacks_a_floor_only_when_some_metric_lists_none`.
#[derive(Deserialize)]
struct Floors {
  /// Whether some metric's list of floors is empty.
  metrics: AnyEmpty,
}

/// One metric's floors, counted and never kept: an element of `IgnoredAny` takes no memory.
///
/// # Examples
///
/// Shown by the `#[cfg(test)]` test `a_card_lacks_a_floor_only_when_some_metric_lists_none`.
#[derive(Deserialize)]
struct MetricFloors {
  /// The floors, when the metric lists them.
  #[serde(default)]
  floors: Option<Vec<IgnoredAny>>,
}

/// Whether a list of metrics holds one with an empty list of floors, found as the list is walked.
///
/// # Examples
///
/// Shown by the `#[cfg(test)]` test `a_card_lacks_a_floor_only_when_some_metric_lists_none`.
struct AnyEmpty(bool);

impl<'de> Deserialize<'de> for AnyEmpty {
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    /// Walks the metrics, keeping none.
    struct Walk;

    impl<'de> Visitor<'de> for Walk {
      type Value = AnyEmpty;

      fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a list of metrics")
      }

      fn visit_seq<A: SeqAccess<'de>>(self, mut metrics: A) -> Result<AnyEmpty, A::Error> {
        let mut found = false;

        while let Some(metric) = metrics.next_element::<MetricFloors>()? {
          found |= metric.floors.is_some_and(|floors| floors.is_empty());
        }

        Ok(AnyEmpty(found))
      }
    }

    deserializer.deserialize_seq(Walk)
  }
}

/// Whether `card` holds a metric with an empty list of floors; a card that does not read holds none.
///
/// # Examples
///
/// Shown by the `#[cfg(test)]` test `a_card_lacks_a_floor_only_when_some_metric_lists_none`.
fn no_floor(card: &str) -> bool {
  serde_json::from_str::<Floors>(card).is_ok_and(|floors| floors.metrics.0)
}

#[cfg(test)]
mod tests {
  use the_runs::event::{Event, Line};

  use super::{Note, no_floor};

  /// A line of `event` at sequence `seq`.
  fn line(event: Event) -> Line {
    Line {
      seq: 1,
      t: 0.0,
      u: 0,
      event,
    }
  }

  #[test]
  fn a_card_lacks_a_floor_only_when_some_metric_lists_none() {
    let cases = [
      (r#"{"metrics":[{"name":"top","floors":[]}]}"#, true),
      (
        r#"{"metrics":[{"floors":[{"spec":"length:0"}]},{"floors":[]}],"per_query":{"x":[1,2]}}"#,
        true,
      ),
      (
        r#"{"metrics":[{"floors":[{"spec":"length:0","cleared":true}]}],"bits":{"refused":"one"}}"#,
        false,
      ),
      (r#"{"metrics":[{"name":"top"}]}"#, false),
      (r#"{"metrics":[]}"#, false),
      (r#"{"per_query":{}}"#, false),
      ("not json", false),
    ];

    for (card, expected) in cases {
      assert_eq!(no_floor(card), expected, "{card}");
    }
  }

  #[test]
  fn a_note_is_found_once_and_names_what_needs_attention() {
    let warned = line(Event::Warn {
      code: "nan_loss".to_owned(),
      text: "the loss was NaN".to_owned(),
    });

    assert_eq!(Note::of(&warned), Some(Note::Warned));
    assert_eq!(Note::Warned.words(&warned), Some(("nan_loss", "the loss was NaN")));
    assert_eq!(
      Note::FloorsMissing.words(&warned),
      None,
      "a note read against another line says nothing"
    );
  }
}
