//! Epochs: which samples of which stream each event contributes, as an index into THE-IR, never a copy.
//!
//! An [`Epoch`] spec names an anchor event kind and a stream, a [`Window`] (the anchor's own extent, or a fixed window
//! locked to its onset) and a [`Policy`] for anchors that share a parent (a word's several fixations). Applied to a
//! dataset it gives one artifact, keyed by the spec and every recording's key, holding:
//!
//! | File | Shape, dtype | What |
//! | --- | --- | --- |
//! | [`EPOCHS`] | `(epochs, 5)` i64 | see [`epoch`]: recording, group event, first segment, segment count, rows |
//! | [`SEGMENTS`] | `(segments, 5)` i64 | see [`segment`]: event, span, part, start row in the part, rows |
//! | [`RECORDINGS`] | `(recordings, 2)` i64 | see [`recording`]: each recording's first epoch and epoch count |
//! | [`OUTSIDE`] | `(flagged,)` i64 | segment rows lying in another event's samples, sorted ([`Containment::Keep`]) |
//! | [`REPORT`] | JSON | one [`EpochReport`] per recording, in index order |
//!
//! Epochs are in (recording, group event) order, a group's segments in (ordinal, event, span, onset) order, so one
//! recording's epochs and segments are contiguous and a global epoch index needs no lookup table. A segment is a
//! contiguous run of rows of one part, so its samples are a slice of a memory map.

use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use the_ir::layout::{NONE, event, extent, span};
use the_ir::{EventKind, IrError, Recording, SignalForm};
use the_store::{FileEntry, Npy, NpyWriter};

use crate::error::ViewError;

/// The epochs table's file name.
pub const EPOCHS: &str = "epochs.npy";

/// The segments table's file name.
pub const SEGMENTS: &str = "segments.npy";

/// The per-recording table's file name.
pub const RECORDINGS: &str = "recordings.npy";

/// The flagged segments' file name.
pub const OUTSIDE: &str = "outside.npy";

/// The report's file name.
pub const REPORT: &str = "report.json";

// Closures hash no source code, so a change to what this module writes for the same spec and recordings must bump
// this, or stale epochs are served; `tests/epochs.rs` pins exact output for each policy and window to catch a change
// that forgot to.
/// The epochs producer's version.
pub const EPOCHS_VERSION: u32 = 8;

/// Columns of the epochs table.
pub mod epoch {
  /// The recording's position in the dataset index.
  pub const RECORDING: usize = 0;
  /// The group event's row in that recording: the anchors' parent, or the anchor itself when it has none.
  pub const GROUP: usize = 1;
  /// The epoch's first row in the segments table.
  pub const FIRST: usize = 2;
  /// How many segments the epoch has (more than one only under concatenation).
  pub const COUNT: usize = 3;
  /// Total rows (time samples) over its segments.
  pub const ROWS: usize = 4;
  /// The number of columns.
  pub const WIDTH: usize = 5;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["recording", "group", "first", "count", "rows"];
}

/// Columns of the segments table.
pub mod segment {
  /// The anchor event's row in its recording's events table.
  pub const EVENT: usize = 0;
  /// The span it lies in, in the stream's spans table.
  pub const SPAN: usize = 1;
  /// The part holding that span.
  pub const PART: usize = 2;
  /// The first row, counted from the part's start.
  pub const START: usize = 3;
  /// The number of rows.
  pub const ROWS: usize = 4;
  /// The number of columns.
  pub const WIDTH: usize = 5;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["event", "span", "part", "start", "rows"];
}

/// Columns of the per-recording table, one row per recording of the dataset index.
pub mod recording {
  /// The recording's first row in the epochs table.
  pub const FIRST: usize = 0;
  /// How many epochs it has.
  pub const COUNT: usize = 1;
  /// The number of columns.
  pub const WIDTH: usize = 2;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["first", "count"];
}

/// Which rows of the stream an anchor contributes.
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
  /// A fixed window, `start_ns..end_ns` relative to the first row of the anchor's first extent, converted at each
  /// stream's rate.
  /// An epoch whose window would leave its span (a gap in the recording) is refused and counted.
  Onset {
    /// The window's start, in nanoseconds from onset (negative: before it).
    start_ns: i64,
    /// The window's end, exclusive, in nanoseconds from onset.
    end_ns: i64,
  },
}

/// What to keep when several anchors share a parent (a word fixated more than once). The policy chooses first; if a
/// chosen anchor's window is then refused, the whole epoch is, with no fallback to another anchor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
/// What to do with an anchor whose extent lies outside its ancestors': an ancestor's extent in the same span does not
/// contain it (a gap, or across an edge), or, with none there, another event of an ancestor's kind holds its rows (a
/// fixation in the next sentence's buffer). An extent in a span no such extent shares is not judged: unchecked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Containment {
  /// Leave the anchor out, with all its extents, before the policy chooses; the report counts the extent.
  Exclude,
  /// Keep it, every segment of the anchor listed in [`OUTSIDE`]; the report counts the extent.
  Keep,
}

/// An epoch view's spec: what an epoch is. It is the view's parameters, so equal specs share their artifact.
///
/// ```
/// use the_ir::EventKind;
/// use the_view::{Epoch, Policy, Window};
///
/// let fixations = Epoch::new(EventKind::Fixation, "eeg").policy(Policy::Largest);
/// assert_eq!((fixations.window, fixations.policy), (Window::Extent, Policy::Largest));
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
  /// Epochs of `anchor` events in `stream`: each anchor's own extent, every anchor kept, extents outside their
  /// ancestor's excluded.
  ///
  /// # Arguments
  ///
  /// * `anchor` - the event kind whose extents make the epochs.
  /// * `stream` - the stream's name (`eeg`).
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

  /// The same spec with a fixed window `start_ns..end_ns` around each anchor's onset.
  ///
  /// # Arguments
  ///
  /// * `start_ns` - the window's start, in nanoseconds from onset.
  /// * `end_ns` - its end, exclusive.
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
  /// # Arguments
  ///
  /// * `policy` - what to keep when anchors share a parent.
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
  /// # Arguments
  ///
  /// * `containment` - what to do with anchor extents outside their ancestor's.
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

/// One candidate segment: an anchor's extent in the stream, before the policy and window apply.
#[derive(Debug, Clone, Copy)]
struct Candidate {
  /// The group event's row: the anchor's parent, or the anchor itself when it has none.
  group: i64,
  /// Whether the anchor has a parent. It keeps a parentless anchor apart from anchors nested in it (a block trial
  /// and the trials it holds), which share its row as `group`.
  nested: bool,
  /// The anchor's ordinal among its siblings.
  ordinal: i64,
  /// The anchor's event row.
  event: i64,
  /// The extent's row in the extents table: an anchor's several extents read in this order.
  table: i64,
  /// The span's row.
  span: i64,
  /// The first row, counted from the span's start.
  onset: i64,
  /// The extent's rows.
  duration: i64,
  /// Where the extent lies relative to its ancestors' extents.
  placement: Placement,
}

// A source can store an event's samples where another event's are (a fixation's EEG in the next sentence's buffer),
// or outside its parent's in the same recording; only an extent of an ancestor, or of an ancestor's kind, sharing the
// span says so, so an extent in a span of its own is unchecked.
/// Where an anchor extent lies relative to its ancestors' extents in the same span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Placement {
  /// An ancestor's extent in its span contains it.
  Inside,
  /// An ancestor has an extent in its span that does not contain it (a gap, or across an edge), or none does and an
  /// extent of another event of an ancestor's kind overlaps it (its samples lie in that event's).
  Outside,
  /// No ancestor's extent shares its span and no extent of an ancestor's kind overlaps it: nothing to judge by.
  Unchecked,
}

impl Candidate {
  /// The group the candidate belongs to.
  fn key(&self) -> (i64, bool) {
    (self.group, self.nested)
  }
}

/// One recording's epochs before they are stitched into the dataset's tables: rows with recording-local segment
/// offsets, the segments, the flagged segments (local rows), and the report.
type Local = (
  Vec<[i64; epoch::WIDTH]>,
  Vec<[i64; segment::WIDTH]>,
  Vec<i64>,
  EpochReport,
);

/// What one group of anchors gives: its epochs (segment offsets counted within the group), its segments, its flagged
/// segments (rows counted within the group), and how many epochs its window refused.
type Group = (Vec<[i64; epoch::WIDTH]>, Vec<[i64; segment::WIDTH]>, Vec<i64>, u64);

// The conversion rounds to the nearest row, so a window's length in rows is the same for every anchor at one rate.
// f64 holds nanosecond counts exactly up to 2^53 (about 104 days), far beyond any window.
/// The row offset of `ns` nanoseconds at `rate_hz`.
///
/// # Arguments
///
/// * `ns` - a time offset in nanoseconds.
/// * `rate_hz` - the stream's sampling rate.
#[expect(
  clippy::cast_precision_loss,
  clippy::cast_possible_truncation,
  reason = "a time offset in rows: far below 2^53, and rounded before the cast"
)]
fn rows_at(ns: i64, rate_hz: f64) -> i64 {
  (ns as f64 * rate_hz / 1e9).round() as i64
}

// Values of THE-IR's tables that `Recording::open` bounded; an impossible value saturates, and the slice index or
// `get` it feeds then fails rather than wrapping.
/// A table value as an index.
///
/// # Arguments
///
/// * `value` - a non-negative row index or count.
pub(crate) fn at(value: i64) -> usize {
  usize::try_from(value).unwrap_or(usize::MAX)
}

/// A count or index as a table value.
///
/// # Arguments
///
/// * `value` - a length or index.
pub(crate) fn code(value: usize) -> i64 {
  i64::try_from(value).unwrap_or(i64::MAX)
}

// An epoched release's windows are locked to the events the source cut them around; the check assumes the anchor is
// that kind. For any anchor the per-span check still holds, since each released window is a span.
/// The onset window `spec` asks for at `rate_hz`, as (first row from onset, rows), or `None` for each anchor's extent.
///
/// # Arguments
///
/// * `spec` - the epochs to make.
/// * `form` - the recording's signal form.
/// * `rate_hz` - the stream's rate.
///
/// # Errors
///
/// [`ViewError::Request`] for a window outside an epoched release's window, or one holding no row.
fn onset_window(spec: &Epoch, form: SignalForm, rate_hz: f64) -> Result<Option<(i64, i64)>, ViewError> {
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

/// One holder: an extent of a kind some anchor has among its ancestors.
#[derive(Debug, Clone, Copy)]
struct Holder {
  /// Its span.
  span: i64,
  /// Its event's kind.
  kind: i64,
  /// Its first row in the span.
  onset: i64,
  /// One past its last row.
  end: i64,
  /// Its event.
  event: i64,
}

/// The two furthest-reaching holders of a prefix of a (span, kind) group, as (end, event), of different events; a
/// missing second is `(i64::MIN, NONE)`.
type Reach = [(i64, i64); 2];

/// What judging an anchor extent's placement reads: the events, the stream's extents by event, and the holders by
/// (span, kind, onset) with each prefix's furthest reach, so "does another event of this kind hold these rows" is two
/// binary searches whatever the holders' lengths.
struct Placer<'a> {
  /// The recording's events table.
  events: &'a [[i64; event::WIDTH]],
  /// The stream's extents by (event, table order).
  by_event: Vec<&'a [i64; extent::WIDTH]>,
  /// The holders by (span, kind, onset).
  holders: Vec<Holder>,
  /// For each holder, the reach of its (span, kind) group up to and including it.
  reach: Vec<Reach>,
}

impl<'a> Placer<'a> {
  /// Indexes the stream's extents for judging extents of `anchor` events; on all cores.
  ///
  /// # Arguments
  ///
  /// * `events` - the recording's events table.
  /// * `in_stream` - the stream's extents, in table order.
  /// * `anchor` - the anchor kind's code.
  fn new(events: &'a [[i64; event::WIDTH]], in_stream: &[&'a [i64; extent::WIDTH]], anchor: i64) -> Self {
    let mut by_event = in_stream.to_vec();
    // Stable: an event's extents keep their table order.
    by_event.par_sort_by_key(|row| row[extent::EVENT]);

    let mut placer = Self {
      events,
      by_event,
      holders: Vec::new(),
      reach: Vec::new(),
    };

    let mut kinds: Vec<i64> = in_stream
      .par_iter()
      .filter(|row| events[at(row[extent::EVENT])][event::KIND] == anchor)
      .flat_map_iter(|row| placer.lineage(row[extent::EVENT]).map(|(_, kind)| kind))
      .collect();

    kinds.par_sort_unstable();
    kinds.dedup();

    let mut holders: Vec<Holder> = in_stream
      .par_iter()
      .filter_map(|row| {
        let kind = events[at(row[extent::EVENT])][event::KIND];

        kinds.binary_search(&kind).is_ok().then(|| Holder {
          span: row[extent::SPAN],
          kind,
          onset: row[extent::ONSET],
          end: row[extent::ONSET] + row[extent::DURATION],
          event: row[extent::EVENT],
        })
      })
      .collect();

    holders.par_sort_unstable_by_key(|h| (h.span, h.kind, h.onset, h.end, h.event));

    let reach: Vec<Reach> = holders
      .par_chunk_by(|a, b| (a.span, a.kind) == (b.span, b.kind))
      .flat_map_iter(|group| {
        group.iter().scan([(i64::MIN, NONE); 2], |best, h| {
          let [first, second] = *best;

          *best = if h.end > first.0 {
            [(h.end, h.event), if h.event == first.1 { second } else { first }]
          } else if h.event != first.1 && h.end > second.0 {
            [first, (h.end, h.event)]
          } else {
            *best
          };

          Some(*best)
        })
      })
      .collect();

    placer.holders = holders;
    placer.reach = reach;

    placer
  }

  /// An event's ancestors (row, kind), nearest first, without allocating; parents precede children in THE-IR, so the
  /// walk ends within as many steps as there are events.
  ///
  /// # Arguments
  ///
  /// * `row` - the event's row.
  fn lineage(&self, row: i64) -> impl Iterator<Item = (i64, i64)> + '_ {
    let parent = |row: i64| {
      self
        .events
        .get(at(row))
        .map(|found| found[event::PARENT])
        .filter(|&p| p != NONE)
    };

    std::iter::successors(parent(row), move |&row| parent(row))
      .take(self.events.len())
      .map(|row| (row, self.events[at(row)][event::KIND]))
  }

  /// The stream's extents of `event`, in table order.
  ///
  /// # Arguments
  ///
  /// * `event` - the event's row.
  fn extents_of(&self, event: i64) -> &[&'a [i64; extent::WIDTH]] {
    let first = self.by_event.partition_point(|row| row[extent::EVENT] < event);
    let end = self.by_event.partition_point(|row| row[extent::EVENT] <= event);

    &self.by_event[first..end]
  }

  /// Whether an extent of an event of `kind` other than `anchor` overlaps rows `onset..end` of `span`.
  ///
  /// # Arguments
  ///
  /// * `span`, `onset`, `end` - the rows.
  /// * `kind` - the holders' kind.
  /// * `anchor` - the event to leave out.
  fn held(&self, (span, onset, end): (i64, i64, i64), kind: i64, anchor: i64) -> bool {
    let first = self.holders.partition_point(|h| (h.span, h.kind) < (span, kind));
    let group = self.holders[first..].partition_point(|h| (h.span, h.kind) == (span, kind));
    // Holders starting before `end`; one of them overlaps iff the furthest-reaching one (not the anchor) ends past
    // `onset`.
    let before = self.holders[first..first + group].partition_point(|h| h.onset < end);

    let Some(&[best, second]) = before.checked_sub(1).map(|last| &self.reach[first + last]) else {
      return false;
    };

    if best.1 == anchor {
      second.0 > onset
    } else {
      best.0 > onset
    }
  }

  /// Where an anchor extent lies; see [`Placement`].
  ///
  /// # Arguments
  ///
  /// * `row` - the anchor's extent.
  fn place(&self, row: &[i64; extent::WIDTH]) -> Placement {
    let rows = (
      row[extent::SPAN],
      row[extent::ONSET],
      row[extent::ONSET] + row[extent::DURATION],
    );

    // An ancestor's own extent in this span: inside if one contains it, outside (a gap, or across an edge) if not.
    let mut shares = false;

    for (ancestor, _) in self.lineage(row[extent::EVENT]) {
      for holder in self
        .extents_of(ancestor)
        .iter()
        .filter(|holder| holder[extent::SPAN] == rows.0)
      {
        if holder[extent::ONSET] <= rows.1 && rows.2 <= holder[extent::ONSET] + holder[extent::DURATION] {
          return Placement::Inside;
        }

        shares = true;
      }
    }

    if shares {
      return Placement::Outside;
    }

    // No ancestor's extent here: outside if another event of an ancestor's kind holds these rows, else unchecked.
    let event = row[extent::EVENT];

    if self.lineage(event).any(|(_, kind)| self.held(rows, kind, event)) {
      Placement::Outside
    } else {
      Placement::Unchecked
    }
  }
}

/// Every extent of an `anchor` event in stream `stream`, with its group and placement, sorted as the epochs will be
/// (an anchor's several extents in table order); on all cores.
///
/// # Arguments
///
/// * `recording` - the recording.
/// * `stream` - the stream's index.
/// * `anchor` - the anchor kind.
///
/// # Errors
///
/// [`ViewError::Ir`] if a table does not read.
fn candidates(recording: &Recording, stream: usize, anchor: EventKind) -> Result<Vec<Candidate>, ViewError> {
  let events = recording.events()?;
  let (anchor, stream) = (anchor.code(), code(stream));

  let in_stream: Vec<(usize, &[i64; extent::WIDTH])> = recording
    .extents()?
    .par_iter()
    .enumerate()
    .filter(|(_, row)| row[extent::STREAM] == stream)
    .collect();

  let rows: Vec<&[i64; extent::WIDTH]> = in_stream.iter().map(|&(_, row)| row).collect();
  let placer = Placer::new(events, &rows, anchor);

  let mut found: Vec<Candidate> = in_stream
    .par_iter()
    .filter_map(|&(table, row)| {
      // `Recording::open` checked every extent's event, so this indexes without a check.
      let anchor_row = &events[at(row[extent::EVENT])];
      let parent = anchor_row[event::PARENT];

      (anchor_row[event::KIND] == anchor).then(|| Candidate {
        group: if parent == NONE { row[extent::EVENT] } else { parent },
        nested: parent != NONE,
        ordinal: anchor_row[event::ORDINAL],
        event: row[extent::EVENT],
        table: code(table),
        span: row[extent::SPAN],
        onset: row[extent::ONSET],
        duration: row[extent::DURATION],
        placement: placer.place(row),
      })
    })
    .collect();

  // Unique per extent (its table row), so an unstable sort gives one order; an anchor's extents in table order.
  found.par_sort_unstable_by_key(|c| (c.group, c.nested, c.ordinal, c.event, c.table));

  Ok(found)
}

/// The epochs one group of anchors gives under `policy`. An anchor is every extent it has in the stream (normally
/// one), so the policies choose among anchors, never among one anchor's extents.
///
/// # Arguments
///
/// * `group` - the group's candidates, sorted.
/// * `policy` - what to keep.
/// * `window` - the onset window in rows, or `None` for extents.
/// * `spans` - the stream's spans table.
/// * `flagged` - the anchors with an extent outside their ancestors', sorted.
fn choose(
  group: &[Candidate],
  policy: Policy,
  window: Option<(i64, i64)>,
  spans: &[[i64; span::WIDTH]],
  flagged: &[i64],
) -> Group {
  let anchors: Vec<&[Candidate]> = group.chunk_by(|a, b| a.event == b.event).collect();
  let rows_of = |anchor: &[Candidate]| anchor.iter().map(|c| c.duration).sum::<i64>();

  let members: Vec<&[Candidate]> = match policy {
    Policy::All => anchors,
    Policy::First => vec![anchors[0]],
    Policy::Largest => {
      // `max_by_key` keeps the last maximum; iterating backwards makes it the first, as the policy says.
      let index = (0..anchors.len())
        .rev()
        .max_by_key(|&i| rows_of(anchors[i]))
        .unwrap_or(0);

      vec![anchors[index]]
    }
    Policy::Concat => vec![group],
  };

  let (mut epochs, mut segments, mut outside, mut refused) =
    (Vec::with_capacity(members.len()), Vec::new(), Vec::new(), 0);

  'epochs: for member in members {
    let first = segments.len();

    // A window is locked to an anchor's onset: its first extent's, the only one a window is cut around.
    let windowed: Vec<&Candidate> = if window.is_some() {
      member
        .chunk_by(|a, b| a.event == b.event)
        .map(|anchor| &anchor[0])
        .collect()
    } else {
      member.iter().collect()
    };

    for c in windowed {
      let located = spans[at(c.span)];
      let (onset, rows) = window.map_or((c.onset, c.duration), |(start, rows)| (c.onset + start, rows));

      if onset < 0 || onset + rows > located[span::ROWS] {
        refused += 1;
        segments.truncate(first);

        while outside.last().is_some_and(|&row| row >= code(first)) {
          outside.pop();
        }

        continue 'epochs;
      }

      // Every segment of an anchor with an extent outside is listed, not only that extent's.
      if flagged.binary_search(&c.event).is_ok() {
        outside.push(code(segments.len()));
      }

      segments.push([c.event, c.span, located[span::PART], located[span::START] + onset, rows]);
    }

    let total: i64 = segments[first..].iter().map(|row| row[segment::ROWS]).sum();
    epochs.push([0, group[0].group, code(first), code(segments.len() - first), total]);
  }

  (epochs, segments, outside, refused)
}

/// One recording's epochs under `spec`, segments numbered from 0 within the recording; groups on all cores.
///
/// # Arguments
///
/// * `recording` - the recording.
/// * `spec` - the epochs to make.
///
/// # Errors
///
/// [`ViewError::Request`] for an empty window or one outside an epoched release's, [`ViewError::Ir`] if a table
/// does not read.
fn local(recording: &Recording, spec: &Epoch) -> Result<Local, ViewError> {
  let anchor = spec.anchor.code();

  let mut report = EpochReport {
    anchors: recording
      .events()?
      .par_iter()
      .filter(|row| row[event::KIND] == anchor)
      .count() as u64,
    ..EpochReport::default()
  };

  let Some(stream) = recording.stream_index(&spec.stream) else {
    return Ok((Vec::new(), Vec::new(), Vec::new(), report));
  };

  report.has_stream = true;

  let window = onset_window(spec, recording.meta().form, recording.streams()[stream].meta.rate_hz)?;
  let spans = recording.spans(stream)?;
  let mut candidates = candidates(recording, stream, spec.anchor)?;
  let mut anchors: Vec<i64> = candidates.par_iter().map(|c| c.event).collect();
  anchors.par_sort_unstable();
  anchors.dedup();
  report.anchors_with_samples = anchors.len() as u64;

  report.outside = candidates
    .par_iter()
    .filter(|c| c.placement == Placement::Outside)
    .count() as u64;

  report.unchecked = candidates
    .par_iter()
    .filter(|c| c.placement == Placement::Unchecked)
    .count() as u64;

  // An anchor goes whole: one extent outside excludes all of its extents, or, kept, lists all of its segments.
  let mut flagged: Vec<i64> = candidates
    .par_iter()
    .filter(|c| c.placement == Placement::Outside)
    .map(|c| c.event)
    .collect();

  flagged.par_sort_unstable();
  flagged.dedup();

  if spec.containment == Containment::Exclude && !flagged.is_empty() {
    candidates.retain(|c| flagged.binary_search(&c.event).is_err());
  }

  let groups: Vec<Group> = candidates
    .par_chunk_by(|a, b| a.key() == b.key())
    .map(|group| choose(group, spec.policy, window, spans, &flagged))
    .collect();

  report.groups = groups.len() as u64;

  let (epoch_count, segment_count) = groups.iter().fold((0, 0), |(e, s), (epochs, segments, _, _)| {
    (e + epochs.len(), s + segments.len())
  });

  let (mut epochs, mut segments) = (Vec::with_capacity(epoch_count), Vec::with_capacity(segment_count));
  let mut outside = Vec::new();

  for (group_epochs, group_segments, group_outside, refused) in groups {
    let offset = code(segments.len());

    epochs.extend(group_epochs.into_iter().map(|mut row| {
      row[epoch::FIRST] += offset;
      row
    }));

    outside.extend(group_outside.into_iter().map(|row| row + offset));
    segments.extend(group_segments);
    report.refused_window += refused;
  }

  report.epochs = epochs.len() as u64;
  report.segments = segments.len() as u64;
  report.rows = epochs.iter().map(|row| row[epoch::ROWS]).sum::<i64>().cast_unsigned();

  Ok((epochs, segments, outside, report))
}

// Recordings are computed a few per core at a time and appended in index order, so a build holds one batch's tables
// (and each recording's groups run on all cores, which is what a dataset of a few long recordings needs).
/// Writes `spec`'s epochs of every recording (in index order) into `dir`.
///
/// # Arguments
///
/// * `recordings` - every recording of the dataset index, opened, in index order.
/// * `spec` - the epochs to make.
/// * `dir` - an empty directory (a store producer's staging directory).
///
/// # Errors
///
/// [`ViewError::Request`] for an empty window or one outside an epoched release's, and [`ViewError::Ir`] or
/// [`ViewError::Store`] if a table cannot be read or written.
pub(crate) fn write(recordings: &[Arc<Recording>], spec: &Epoch, dir: &Path) -> Result<Vec<FileEntry>, ViewError> {
  let mut epochs_out = NpyWriter::<i64>::create(dir, EPOCHS, &[epoch::WIDTH as u64])?;
  let mut segments_out = NpyWriter::<i64>::create(dir, SEGMENTS, &[segment::WIDTH as u64])?;
  let mut ranges: Vec<i64> = Vec::with_capacity(recordings.len() * recording::WIDTH);
  let mut reports = Vec::with_capacity(recordings.len());
  let mut outside: Vec<i64> = Vec::new();
  let (mut epoch_rows, mut segment_rows) = (0_usize, 0_usize);
  let batch = rayon::current_num_threads().max(1) * 2;

  for (index, chunk) in recordings.chunks(batch).enumerate() {
    let locals = chunk
      .par_iter()
      .map(|recording| local(recording, spec))
      .collect::<Result<Vec<Local>, _>>()?;

    for (offset, (mut epochs, segments, flagged, report)) in locals.into_iter().enumerate() {
      let (position, first) = (code(index * batch + offset), code(segment_rows));
      outside.extend(flagged.into_iter().map(|row| row + first));

      epochs.par_iter_mut().for_each(|row| {
        row[epoch::RECORDING] = position;
        row[epoch::FIRST] += first;
      });

      ranges.extend([code(epoch_rows), code(epochs.len())]);
      epochs_out.write(epochs.as_flattened())?;
      segments_out.write(segments.as_flattened())?;
      (epoch_rows, segment_rows) = (epoch_rows + epochs.len(), segment_rows + segments.len());
      reports.push(report);
    }
  }

  let entries = vec![
    epochs_out.finish()?,
    segments_out.finish()?,
    NpyWriter::write_array(
      dir,
      RECORDINGS,
      &[recordings.len() as u64, recording::WIDTH as u64],
      &ranges,
    )?,
    NpyWriter::write_array(dir, OUTSIDE, &[outside.len() as u64], &outside)?,
  ];

  let path = dir.join(REPORT);

  let json = serde_json::to_vec_pretty(&reports).map_err(|source| IrError::Json {
    path: path.clone(),
    source,
  })?;

  std::fs::write(&path, json).map_err(|source| IrError::io(&path, source))?;

  Ok(entries)
}

/// An epochs artifact's tables, mapped and checked for shape and consistency.
#[derive(Debug)]
pub(crate) struct Tables {
  /// The epochs table.
  epochs: Npy,
  /// The segments table.
  segments: Npy,
  /// The per-recording table.
  ranges: Npy,
  /// The flagged segments, sorted.
  outside: Npy,
  /// One report per recording.
  reports: Vec<EpochReport>,
}

impl Tables {
  /// Opens the epochs artifact in `dir`, built over `recordings` recordings, checking what reading `selected` relies
  /// on.
  ///
  /// # Arguments
  ///
  /// * `dir` - the artifact's directory.
  /// * `recordings` - how many recordings the dataset index has.
  /// * `selected` - the positions (below `recordings`) whose rows will be read.
  ///
  /// # Errors
  ///
  /// [`ViewError::Store`] if a table does not map or has another dtype, [`ViewError::Ir`] if the report is malformed
  /// or a table breaks an invariant the accessors rely on.
  pub(crate) fn open(dir: &Path, recordings: usize, selected: &[usize]) -> Result<Self, ViewError> {
    let path = dir.join(REPORT);
    let text = std::fs::read(&path).map_err(|source| IrError::io(&path, source))?;
    let reports: Vec<EpochReport> = serde_json::from_slice(&text).map_err(|source| IrError::Json { path, source })?;

    let tables = Self {
      epochs: Npy::open(dir.join(EPOCHS))?,
      segments: Npy::open(dir.join(SEGMENTS))?,
      ranges: Npy::open(dir.join(RECORDINGS))?,
      outside: Npy::open(dir.join(OUTSIDE))?,
      reports,
    };

    tables.check(dir, recordings)?;

    selected
      .par_iter()
      .try_for_each(|&position| tables.check_recording(dir, position))?;

    Ok(tables)
  }

  /// Checks the whole artifact cheaply: shapes, one range and report per recording, and ranges that tile the epochs
  /// in order.
  ///
  /// # Arguments
  ///
  /// * `dir` - the artifact's directory, for messages.
  /// * `recordings` - how many recordings the dataset index has.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] naming the first broken invariant, [`ViewError::Store`] if a table has the wrong dtype.
  pub(crate) fn check(&self, dir: &Path, recordings: usize) -> Result<(), ViewError> {
    let invalid = |reason: String| ViewError::Ir(IrError::invalid(dir, reason));

    let shapes = [
      (&self.epochs, epoch::WIDTH),
      (&self.segments, segment::WIDTH),
      (&self.ranges, recording::WIDTH),
    ];

    for (table, width) in shapes {
      table.as_slice::<i64>()?;

      if table.shape().len() != 2 || table.shape()[1] != width as u64 {
        return Err(invalid(format!(
          "a table of shape {:?}, expected width {width}",
          table.shape()
        )));
      }
    }

    let (outside, segments) = (self.outside()?, self.segments().len());
    let sorted = outside.par_windows(2).all(|pair| pair[0] < pair[1]);

    if self.outside.shape().len() != 1 || !sorted || outside.last().is_some_and(|&row| at(row) >= segments) {
      return Err(invalid(format!(
        "{OUTSIDE} is not sorted segment rows below {segments}"
      )));
    }

    if self.ranges().len() != recordings || self.reports.len() != recordings {
      return Err(invalid(format!(
        "{} ranges and {} reports for {recordings} recordings",
        self.ranges().len(),
        self.reports.len()
      )));
    }

    // One row per recording, each following the last: sequential, and small.
    let mut next = 0_usize;

    for (position, range) in self.ranges().iter().enumerate() {
      let (first, count) = (at(range[recording::FIRST]), at(range[recording::COUNT]));

      if first != next || first.checked_add(count).is_none_or(|end| end > self.epochs().len()) {
        return Err(invalid(format!(
          "recording {position}'s range {range:?} does not follow epoch {next}"
        )));
      }

      next = first + count;
    }

    if next != self.epochs().len() {
      return Err(invalid(format!(
        "ranges cover {next} of {} epochs",
        self.epochs().len()
      )));
    }

    Ok(())
  }

  /// Checks one recording's rows, on all cores: each epoch names the recording, its segments follow the previous
  /// epoch's and lie in the table, are non-empty with positive rows, and sum to its rows.
  ///
  /// # Arguments
  ///
  /// * `dir` - the artifact's directory, for messages.
  /// * `position` - the recording's position, below the number of ranges.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] naming a broken invariant.
  pub(crate) fn check_recording(&self, dir: &Path, position: usize) -> Result<(), ViewError> {
    let invalid = |reason: String| ViewError::Ir(IrError::invalid(dir, reason));
    let (rows, segments) = (self.of(position).0, self.segments());

    rows.par_iter().enumerate().try_for_each(|(i, row)| {
      let (first, count) = (at(row[epoch::FIRST]), at(row[epoch::COUNT]));
      let follows = i == 0 || at(rows[i - 1][epoch::FIRST]).checked_add(at(rows[i - 1][epoch::COUNT])) == Some(first);
      let members = first.checked_add(count).and_then(|end| segments.get(first..end));

      let Some(members) = members.filter(|m| follows && !m.is_empty() && at(row[epoch::RECORDING]) == position) else {
        return Err(invalid(format!(
          "epoch {row:?} of recording {position} is out of place"
        )));
      };

      let positive = members.iter().all(|s| s[segment::ROWS] > 0 && s[segment::START] >= 0);

      let total = members
        .iter()
        .try_fold(0_i64, |sum, s| sum.checked_add(s[segment::ROWS]));

      if !positive || total != Some(row[epoch::ROWS]) {
        return Err(invalid(format!("epoch {row:?}'s rows are not its segments'")));
      }

      Ok(())
    })
  }

  /// Every epoch row.
  pub(crate) fn epochs(&self) -> &[[i64; epoch::WIDTH]] {
    self.epochs.as_slice::<i64>().map_or(&[], |values| values.as_chunks().0)
  }

  /// Every segment row.
  pub(crate) fn segments(&self) -> &[[i64; segment::WIDTH]] {
    self
      .segments
      .as_slice::<i64>()
      .map_or(&[], |values| values.as_chunks().0)
  }

  /// The flagged segment rows, sorted.
  ///
  /// # Errors
  ///
  /// [`ViewError::Store`] if the table is not i64.
  pub(crate) fn outside(&self) -> Result<&[i64], ViewError> {
    Ok(self.outside.as_slice::<i64>()?)
  }

  /// Every recording's range.
  pub(crate) fn ranges(&self) -> &[[i64; recording::WIDTH]] {
    self.ranges.as_slice::<i64>().map_or(&[], |values| values.as_chunks().0)
  }

  /// Recording `position`'s epoch rows and its report.
  ///
  /// # Arguments
  ///
  /// * `position` - the recording's position in the dataset index.
  pub(crate) fn of(&self, position: usize) -> (&[[i64; epoch::WIDTH]], &EpochReport) {
    let range = self.ranges()[position];
    let first = at(range[recording::FIRST]);

    (
      &self.epochs()[first..first + at(range[recording::COUNT])],
      &self.reports[position],
    )
  }
}

/// One recording's epochs: its rows of the dataset's tables and the recording, open for its samples.
#[derive(Debug, Clone, Copy)]
pub struct RecordingEpochs<'a> {
  /// The recording.
  recording: &'a Recording,
  /// The stream's index in the recording.
  stream: usize,
  /// The stream's channel count.
  channels: usize,
  /// This recording's epoch rows.
  epochs: &'a [[i64; epoch::WIDTH]],
  /// The dataset's whole segments table (epoch rows index it).
  segments: &'a [[i64; segment::WIDTH]],
  /// The dataset's flagged segment rows, sorted.
  outside: &'a [i64],
  /// What building them saw.
  report: &'a EpochReport,
}

impl<'a> RecordingEpochs<'a> {
  /// One recording's epochs from the dataset's tables.
  ///
  /// # Arguments
  ///
  /// * `recording` - the recording, opened.
  /// * `stream` - the stream's index in it.
  /// * `tables` - the dataset's epochs tables.
  /// * `position` - the recording's position in the dataset index.
  pub(crate) fn new(recording: &'a Recording, stream: usize, tables: &'a Tables, position: usize) -> Self {
    let (epochs, report) = tables.of(position);

    Self {
      recording,
      stream,
      channels: recording.streams()[stream].meta.montage.channels.len(),
      epochs,
      segments: tables.segments(),
      outside: tables.outside().unwrap_or(&[]),
      report,
    }
  }

  /// Whether segment row `segment` (an index into the dataset's segments table, as an epoch's first segment and
  /// count give it) lies outside its anchor's ancestor extent; only ever true under [`Containment::Keep`].
  ///
  /// # Arguments
  ///
  /// * `segment` - a row of the dataset's segments table.
  #[must_use]
  pub fn is_outside(&self, segment: usize) -> bool {
    self.outside.binary_search(&code(segment)).is_ok()
  }

  /// The recording the epochs index.
  #[must_use]
  pub fn recording(&self) -> &'a Recording {
    self.recording
  }

  /// The stream's channel count: each sample row holds this many values.
  #[must_use]
  pub fn channels(&self) -> usize {
    self.channels
  }

  /// What building these epochs saw, kept and refused.
  #[must_use]
  pub fn report(&self) -> &'a EpochReport {
    self.report
  }

  /// This recording's epoch rows (see [`epoch`]).
  #[must_use]
  pub fn epochs(&self) -> &'a [[i64; epoch::WIDTH]] {
    self.epochs
  }

  /// This recording's segment rows, in epoch order (see [`segment`]).
  #[must_use]
  pub fn segments(&self) -> &'a [[i64; segment::WIDTH]] {
    let (Some(first), Some(last)) = (self.epochs.first(), self.epochs.last()) else {
      return &[];
    };

    &self.segments[at(first[epoch::FIRST])..at(last[epoch::FIRST]) + at(last[epoch::COUNT])]
  }

  /// The number of epochs.
  #[must_use]
  pub fn len(&self) -> usize {
    self.epochs.len()
  }

  /// Whether there are no epochs.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.epochs.is_empty()
  }

  /// The segments of this recording's epoch `epoch`, in order.
  ///
  /// # Panics
  ///
  /// If `epoch` is out of range.
  #[must_use]
  pub fn segments_of(&self, epoch: usize) -> &'a [[i64; segment::WIDTH]] {
    let row = self.epochs[epoch];
    // The tables' check proved every epoch's segments lie in the table.
    let first = at(row[epoch::FIRST]);

    &self.segments[first..first + at(row[epoch::COUNT])]
  }

  /// A segment's samples, `rows x channels` row-major f32, a slice of the mapped part: nothing is copied.
  ///
  /// # Arguments
  ///
  /// * `segment` - a row of [`segments`](Self::segments).
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] if the row names a part the stream lacks or rows past its end.
  pub fn samples(&self, segment: &[i64; segment::WIDTH]) -> Result<&'a [f32], ViewError> {
    let invalid = || ViewError::Ir(IrError::invalid(self.recording.dir(), format!("segment {segment:?}")));
    let part = usize::try_from(segment[segment::PART]).map_err(|_| invalid())?;

    let start = usize::try_from(segment[segment::START])
      .ok()
      .and_then(|s| s.checked_mul(self.channels));

    let len = usize::try_from(segment[segment::ROWS])
      .ok()
      .and_then(|r| r.checked_mul(self.channels));

    let end = start.zip(len).and_then(|(start, len)| start.checked_add(len));

    let (Some(start), Some(end)) = (start, end) else {
      return Err(invalid());
    };

    self
      .recording
      .part(self.stream, part)?
      .get(start..end)
      .ok_or_else(invalid)
  }

  // A per-epoch value from THE-IR's features; computed values (band power) will join as a source of their own.
  /// The feature `name` per epoch, at the event of the kind the feature is declared on: the first segment's anchor or
  /// one of its ancestors. NaN where that event has no value or there is no such event, and for an anchor-kind
  /// feature on an epoch of several anchors, which has no single value.
  ///
  /// # Arguments
  ///
  /// * `name` - a feature the recording declares.
  ///
  /// # Errors
  ///
  /// [`ViewError::Request`] if the recording declares no such feature, [`ViewError::Ir`] if its table does not read.
  pub fn feature(&self, name: &str) -> Result<Vec<f32>, ViewError> {
    let declared = &self.recording.meta().features;

    let column = declared.iter().position(|spec| spec.name == name).ok_or_else(|| {
      let names: Vec<&str> = declared.iter().map(|spec| spec.name.as_str()).collect();
      ViewError::Request(format!("no feature {name}; the recording has {}", names.join(", ")))
    })?;

    let kind = declared[column].event.code();
    let (values, events) = (self.recording.features()?.unwrap_or(&[]), self.recording.events()?);
    let width = declared.len();

    let value = |row: &[i64; epoch::WIDTH]| -> f32 {
      let members = &self.segments[at(row[epoch::FIRST])..at(row[epoch::FIRST]) + at(row[epoch::COUNT])];
      let anchor = members[0][segment::EVENT];
      let several = members.iter().any(|s| s[segment::EVENT] != anchor);
      let mut current = anchor;

      // Parents precede children in THE-IR, so the walk ends within as many steps as there are events.
      for _ in 0..events.len() {
        let Some(found) = events.get(at(current)) else {
          return f32::NAN;
        };

        if found[event::KIND] == kind {
          if current == anchor && several {
            return f32::NAN;
          }

          let cell = at(current).checked_mul(width).and_then(|base| base.checked_add(column));

          return cell.and_then(|i| values.get(i)).copied().unwrap_or(f32::NAN);
        }

        if found[event::PARENT] == NONE {
          return f32::NAN;
        }

        current = found[event::PARENT];
      }

      f32::NAN
    };

    Ok(self.epochs.par_iter().map(value).collect())
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Writes an epochs artifact's tables into a fresh directory and opens it with every recording selected.
  fn open(epochs: &[[i64; 5]], segments: &[[i64; 5]], ranges: &[[i64; 2]]) -> Result<Tables, ViewError> {
    let dir = tempfile::tempdir().map_err(|e| ViewError::Request(e.to_string()))?;
    let rows = |n: usize, width: usize| [n as u64, width as u64];
    NpyWriter::write_array(dir.path(), EPOCHS, &rows(epochs.len(), 5), epochs.as_flattened())?;
    NpyWriter::write_array(dir.path(), SEGMENTS, &rows(segments.len(), 5), segments.as_flattened())?;
    NpyWriter::write_array(dir.path(), RECORDINGS, &rows(ranges.len(), 2), ranges.as_flattened())?;
    NpyWriter::write_array(dir.path(), OUTSIDE, &[0], &[] as &[i64])?;

    let reports = vec![EpochReport::default(); ranges.len()];
    let json = serde_json::to_vec(&reports).map_err(|e| ViewError::Request(e.to_string()))?;
    std::fs::write(dir.path().join(REPORT), json).map_err(|e| ViewError::Request(e.to_string()))?;

    let selected: Vec<usize> = (0..ranges.len()).collect();

    Tables::open(dir.path(), ranges.len(), &selected)
  }

  #[test]
  fn tables_that_break_an_invariant_the_accessors_rely_on_are_refused() {
    // Two recordings: epoch 0 (two segments) in recording 0, epoch 1 (one segment) in recording 1.
    let segments = [[0, 0, 0, 0, 10], [1, 0, 0, 10, 5], [0, 0, 0, 0, 7]];
    let epochs = [[0, 0, 0, 2, 15], [1, 0, 2, 1, 7]];
    let ranges = [[0, 1], [1, 1]];

    assert!(open(&epochs, &segments, &ranges).is_ok(), "the well-formed tables open");

    let refused = |epochs: &[[i64; 5]], segments: &[[i64; 5]], ranges: &[[i64; 2]], why: &str| {
      assert!(matches!(open(epochs, segments, ranges), Err(ViewError::Ir(_))), "{why}");
    };

    refused(&epochs, &segments, &[[0, 1]], "one range for two recordings' epochs");
    refused(&epochs, &segments, &[[0, 2], [1, 1]], "ranges overlap");
    refused(&epochs, &segments, &[[0, 1], [1, 5]], "a range past the table");

    refused(
      &[[0, 0, 0, 2, 16], epochs[1]],
      &segments,
      &ranges,
      "rows differ from the segments' sum",
    );

    refused(
      &[[1, 0, 0, 2, 15], epochs[1]],
      &segments,
      &ranges,
      "an epoch names another recording",
    );

    refused(
      &[epochs[0], [1, 0, 3, 1, 7]],
      &segments,
      &ranges,
      "segments past the table",
    );

    refused(
      &[[0, 0, 0, 1, 10], [0, 0, 2, 1, 7]],
      &segments,
      &[[0, 2], [2, 0]],
      "a gap between epochs' segments",
    );

    refused(
      &[[0, 0, 0, 0, 0], epochs[1]],
      &segments,
      &ranges,
      "an epoch without segments",
    );

    let negative = [[0, 0, 0, 0, 10], [1, 0, 0, -1, 5], [0, 0, 0, 0, 7]];
    refused(&epochs, &negative, &ranges, "a segment before its part");

    let empty = [[0, 0, 0, 0, 10], [1, 0, 0, 10, 0], [0, 0, 0, 0, 7]];
    refused(&[[0, 0, 0, 2, 10], epochs[1]], &empty, &ranges, "an empty segment");
  }

  #[test]
  fn onset_windows_round_to_rows_and_refuse_empty_or_unreleased_ones() {
    let spec = Epoch::new(EventKind::Fixation, "eeg").onset(-100_000_000, 700_000_000);

    assert_eq!(
      onset_window(&spec, SignalForm::Continuous, 500.0).ok(),
      Some(Some((-50, 400)))
    );

    assert_eq!(
      onset_window(&spec, SignalForm::Segmented, 256.0).ok(),
      Some(Some((-26, 205)))
    );

    let extent = Epoch::new(EventKind::Trial, "eeg");
    assert_eq!(onset_window(&extent, SignalForm::Continuous, 1.0).ok(), Some(None));

    let released = SignalForm::Epoched {
      window_ns: [-50_000_000, 550_000_000],
    };

    assert!(
      matches!(onset_window(&spec, released, 500.0), Err(ViewError::Request(_))),
      "outside the release"
    );

    let inside = Epoch::new(EventKind::Fixation, "eeg").onset(0, 500_000_000);
    assert_eq!(onset_window(&inside, released, 500.0).ok(), Some(Some((0, 250))));

    let empty = Epoch::new(EventKind::Fixation, "eeg").onset(0, 1_000_000);

    assert!(
      matches!(
        onset_window(&empty, SignalForm::Continuous, 100.0),
        Err(ViewError::Request(_))
      ),
      "no row"
    );
  }
}
