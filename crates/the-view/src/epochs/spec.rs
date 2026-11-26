//! What an epoch is: the [`Epoch`] spec with its [`Window`], [`Policy`] and [`Containment`], and the
//! [`EpochReport`] a build fills for each recording. It also turns an onset window from nanoseconds into rows.

use serde::{Deserialize, Serialize};
use the_ir::{EventKind, SignalForm};
use the_store::Closed;

use crate::error::ViewError;

/// Which rows of the stream an anchor contributes.
///
/// # Examples
///
/// ```
/// use the_view::Window;
///
/// let json = serde_json::to_string(&Window::Onset { start_ns: -100_000_000, end_ns: 600_000_000 })?;
/// assert_eq!(json, r#"{"onset":{"start_ns":-100000000,"end_ns":600000000}}"#);
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Window {
  /// The anchor's own extent, as recorded: its length varies (for a fixation it is the gaze's duration).
  Extent,
  /// A fixed window, `start_ns..end_ns` from the first row of the anchor's first extent, turned into rows at each
  /// stream's rate. An epoch whose window would leave its span (a gap in the recording) is refused and counted.
  Onset {
    /// The window's start, in nanoseconds from onset (negative: before it).
    start_ns: i64,
    /// The window's end, exclusive, in nanoseconds from onset.
    end_ns: i64,
  },
}

/// What to keep when several anchors share a parent (a word fixated more than once).
///
/// The policy chooses first. If a chosen anchor's window is then refused, the whole epoch is refused: there is no
/// fallback to another anchor.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_view::{Epoch, Policy, View, testing};
///
/// let root = the_view::testing::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
/// testing::reading(&store, "reading")?;
/// let view = View::open(&store, "reading")?;
///
/// // Two recordings; in each, ten fixations with EEG lie on six words.
/// let epochs = |policy| view.epochs(&Epoch::new(EventKind::Fixation, "eeg").policy(policy));
/// assert_eq!(epochs(Policy::All)?.len(), 20, "an epoch per fixation");
/// assert_eq!(epochs(Policy::First)?.len(), 12, "an epoch per fixated word: its first fixation");
/// assert_eq!(epochs(Policy::Largest)?.len(), 12, "its longest");
/// assert_eq!(epochs(Policy::Concat)?.len(), 12, "all of them, as the epoch's segments");
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum Policy {
  /// Every anchor is an epoch of its own (with every extent it has in the stream, normally one).
  All,
  /// The parent's first anchor (lowest ordinal).
  First,
  /// The parent's anchor with the most rows over its extents; the first (lowest ordinal) on a tie.
  Largest,
  /// One epoch per parent: its anchors' segments in ordinal order, for a consumer to lay end to end.
  Concat,
}

// A source can store an event's samples somewhere other than inside the event that contains it; pairing such a
// segment with that event's text would mislabel it.
/// What to do with an anchor whose samples lie outside its ancestors'.
///
/// An anchor's extent is outside when an ancestor has an extent in the same span that does not contain it (a gap,
/// or across an edge). It is also outside when no ancestor has an extent there and another event of an ancestor's
/// kind holds its rows (a fixation stored in the next sentence's buffer). An extent in a span that no such extent
/// shares cannot be judged: it is counted as unchecked, and does not by itself take its anchor out.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_view::{Containment, Epoch, View, testing};
///
/// let root = the_view::testing::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
/// testing::reading(&store, "reading")?;
/// let view = View::open(&store, "reading")?;
///
/// // In each of the two recordings, one fixation's EEG lies in the previous sentence's buffer.
/// let fixations = Epoch::new(EventKind::Fixation, "eeg");
/// let excluded = view.epochs(&fixations)?;
/// let kept = view.epochs(&fixations.clone().containment(Containment::Keep))?;
/// assert_eq!((excluded.len(), kept.len()), (20, 22));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum Containment {
  /// Leave the anchor out, with all its extents, before the policy chooses; the report counts the extent.
  Exclude,
  /// Keep it, every segment of the anchor listed in [`OUTSIDE`](super::OUTSIDE); the report counts the extent.
  Keep,
}

/// An epochs view's spec: what an epoch is.
///
/// The spec is the view's parameters, so equal specs share one artifact.
///
/// # Examples
///
/// ```
/// use the_ir::EventKind;
/// use the_view::{Epoch, Policy, Window};
///
/// let fixations = Epoch::new(EventKind::Fixation, "eeg").policy(Policy::Largest);
/// assert_eq!((fixations.window, fixations.policy), (Window::Extent, Policy::Largest));
///
/// // A window from 100 ms before each fixation's onset to 600 ms after it.
/// let n400 = Epoch::new(EventKind::Fixation, "eeg").onset(-100_000_000, 600_000_000);
/// assert_eq!(n400.window, Window::Onset { start_ns: -100_000_000, end_ns: 600_000_000 });
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Epoch {
  /// The event kind whose extents make the epochs.
  pub anchor: EventKind,
  /// The stream the samples come from.
  pub stream: String,
  /// Which rows each anchor contributes.
  pub window: Window,
  /// What to keep when anchors share a parent.
  pub policy: Policy,
  /// What to do with anchor extents outside their ancestor's.
  pub containment: Containment,
}

impl Epoch {
  /// Epochs of `anchor` events in the stream named `stream`, with the defaults.
  ///
  /// The defaults: each anchor's own extent ([`Window::Extent`]), every anchor kept ([`Policy::All`]), and anchors
  /// outside their ancestors left out ([`Containment::Exclude`]). `stream` is the name the dataset gives the stream
  /// (`eeg`); [`View::stream`](crate::View::stream) finds it by kind.
  ///
  /// # Examples
  ///
  /// See [`Epoch`].
  #[must_use]
  pub fn new(anchor: EventKind, stream: impl Into<String>) -> Self {
    Self {
      anchor,
      stream: stream.into(),
      window: Window::Extent,
      policy: Policy::All,
      containment: Containment::Exclude,
    }
  }

  /// The same spec with a fixed window around each anchor's onset.
  ///
  /// The window is `start_ns..end_ns`, in nanoseconds from the onset: a negative start lies before it, and the end
  /// is exclusive.
  ///
  /// # Examples
  ///
  /// See [`Epoch`].
  #[must_use]
  pub fn onset(self, start_ns: i64, end_ns: i64) -> Self {
    Self {
      window: Window::Onset { start_ns, end_ns },
      ..self
    }
  }

  /// The same spec with another [`Policy`].
  ///
  /// # Examples
  ///
  /// See [`Epoch`].
  #[must_use]
  pub fn policy(self, policy: Policy) -> Self {
    Self { policy, ..self }
  }

  /// The same spec with another [`Containment`].
  ///
  /// # Examples
  ///
  /// See [`Epoch`].
  #[must_use]
  pub fn containment(self, containment: Containment) -> Self {
    Self { containment, ..self }
  }
}

/// What building one recording's epochs saw, kept and refused; the artifact stores one per recording.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpochReport {
  /// Whether the recording has the stream; one without it contributes no epoch.
  pub has_stream: bool,
  /// Events of the anchor kind.
  pub anchors: u64,
  /// Those with at least one extent in the stream; the rest have no samples there and make no epoch.
  pub anchors_with_samples: u64,
  /// Distinct group events (parents, or anchors without one) with samples.
  pub groups: u64,
  /// Epochs kept.
  pub epochs: u64,
  /// Segments over the kept epochs.
  pub segments: u64,
  /// Rows (time samples) over the kept epochs.
  pub rows: u64,
  /// Epochs refused because an onset window leaves its span.
  pub refused_window: u64,
  /// Anchor extents outside their ancestors' (see [`Containment`]): their anchors excluded, or kept and listed.
  pub outside: u64,
  /// Anchor extents in a span no ancestor's extent shares and no extent of an ancestor's kind overlaps (a span of
  /// their own, say): not judged.
  pub unchecked: u64,
}

// The conversion rounds to the nearest row, so a window's length in rows is the same for every anchor at one rate.
// f64 holds nanosecond counts exactly up to 2^53 (about 104 days), far beyond any window.
/// The row offset of `ns` nanoseconds at `rate_hz`.
#[expect(
  clippy::cast_precision_loss,
  clippy::cast_possible_truncation,
  reason = "a time offset in rows: far below 2^53, and rounded before the cast"
)]
fn rows_at(ns: i64, rate_hz: f64) -> i64 {
  (ns as f64 * rate_hz / 1e9).round() as i64
}

// An epoched release's windows are locked to the events the source cut them around; the check assumes the anchor is
// that kind. For any anchor the per-span check still holds, since each released window is a span.
/// The onset window `spec` asks for at `rate_hz`, as (first row from onset, rows), or `None` for each anchor's extent.
///
/// # Errors
///
/// [`ViewError::Request`] for a window outside an epoched release's window, or one holding no row.
pub(super) fn onset_window(spec: &Epoch, form: SignalForm, rate_hz: f64) -> Result<Option<(i64, i64)>, ViewError> {
  let Window::Onset { start_ns, end_ns } = spec.window else {
    return Ok(None);
  };

  if let SignalForm::Epoched { window_ns } = form
    && (start_ns < window_ns[0] || end_ns > window_ns[1])
  {
    return Err(ViewError::Request(format!(
      "window {start_ns}..{end_ns} ns leaves the released epochs' {}..{} ns",
      window_ns[0], window_ns[1]
    )));
  }

  let (start, end) = (rows_at(start_ns, rate_hz), rows_at(end_ns, rate_hz));

  if end <= start {
    return Err(ViewError::Request(format!(
      "window {start_ns}..{end_ns} ns holds no row at {rate_hz} Hz"
    )));
  }

  Ok(Some((start, end - start)))
}
