//! How long each epoch's anchor event lasted, and how its word was read, whatever window the epoch was cut with:
//! [`Frame::anchor_seconds`] and [`Frame::anchor_facts`], both read from the IR's events and extents.

use std::collections::HashMap;

use rayon::prelude::*;
use the_ir::EventKind;
use the_ir::layout::{NONE, event, extent};

use super::source::Source;
use super::{Frame, UNSET};
use crate::epochs::{epoch, segment};
use crate::error::ViewError;
use crate::table::at;

/// How an epoch's word was read: every event of the anchor's kind whose parent is that word.
///
/// # Examples
///
/// See [`Frame::anchor_facts`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WordReading {
  /// The word's event, as (recording position, event row): two epochs on one word share it.
  pub word: (usize, i64),
  /// How many anchor events the word has (fixations, under a fixation view).
  pub count: u32,
  /// The duration in seconds of its first one (lowest ordinal) that has an extent on the stream; `NaN` when none has.
  pub first: f64,
  /// The summed durations in seconds of all of them that have an extent on the stream.
  pub total: f64,
}

/// What the IR says about one epoch's anchor: how long it lasted, and how its word was read.
///
/// # Examples
///
/// See [`Frame::anchor_facts`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnchorFacts {
  /// The summed durations in seconds of the epoch's distinct anchor events (one, unless the policy concatenates);
  /// `NaN` when one of them has no extent on the frame's stream.
  pub seconds: f64,
  /// The word its first anchor lies on, when that anchor's parent is a word.
  pub word: Option<WordReading>,
}

/// One source's tables, read once: each event's duration on the frame's stream, and each word's readings.
struct SourceFacts {
  /// Each event's duration in seconds: the sum of its extents on the stream, which read end to end.
  seconds: HashMap<i64, f64>,
  /// Each word event's readings, by the word's event row.
  words: HashMap<i64, Tally>,
}

// A fixation the eye tracker saw but the neural stream did not record (before its start, or in a gap) has no extent
// there. It still counts as one of the word's fixations, but its duration is unknown on this stream, so the word's
// first fixation is the earliest one the stream holds: a word whose first fixation fell outside it still has a reading.
/// One word's readings so far: every anchor event under it, added in any order.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Tally {
  /// How many anchor events the word has, with an extent on the stream or not.
  count: u32,
  /// The lowest ordinal among those with an extent on the stream, or `i64::MAX` while none has one.
  ordinal: i64,
  /// That event's duration in seconds; `NaN` while none has an extent.
  first: f64,
  /// The summed durations in seconds of those with an extent.
  total: f64,
}

impl Tally {
  /// A word with no anchor event yet.
  const EMPTY: Self = Self {
    count: 0,
    ordinal: i64::MAX,
    first: f64::NAN,
    total: 0.0,
  };

  /// Adds the word's anchor event of `ordinal`, lasting `duration` seconds on the stream (`NaN`: no extent there).
  fn add(&mut self, ordinal: i64, duration: f64) {
    self.count += 1;

    if duration.is_nan() {
      return;
    }

    self.total += duration;

    if ordinal < self.ordinal {
      self.ordinal = ordinal;
      self.first = duration;
    }
  }
}

impl SourceFacts {
  /// Reads `source`'s events and extents; `anchor` is the kind whose events count as a word's readings.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] when the recording's tables do not read.
  fn read(source: &Source, anchor: EventKind) -> Result<Self, ViewError> {
    let rate = source.recording.streams()[source.stream].meta.rate_hz;
    let stream = i64::try_from(source.stream).unwrap_or(i64::MAX);
    let mut seconds: HashMap<i64, f64> = HashMap::new();

    // One pass in table order, so an event's extents add in the same order on any thread.
    for row in source.recording.extents()? {
      if row[extent::STREAM] == stream {
        *seconds.entry(row[extent::EVENT]).or_insert(0.0) += samples_to_seconds(row[extent::DURATION], rate);
      }
    }

    let events = source.recording.events()?;
    let mut words: HashMap<i64, Tally> = HashMap::new();

    // Each event of the anchor's kind under a word, in event order: kept sequential, it is one short pass per source
    // and the sources already run in parallel.
    for (row, values) in events.iter().enumerate() {
      let parent = values[event::PARENT];

      if event::kind(values) != Some(anchor) || parent == NONE {
        continue;
      }

      if events.get(at(parent)).and_then(event::kind) != Some(EventKind::Word) {
        continue;
      }

      let duration = seconds
        .get(&i64::try_from(row).unwrap_or(i64::MAX))
        .copied()
        .unwrap_or(f64::NAN);

      words
        .entry(parent)
        .or_insert(Tally::EMPTY)
        .add(values[event::ORDINAL], duration);
    }

    Ok(Self { seconds, words })
  }
}

/// A duration of `samples` at `rate` Hz, in seconds.
#[expect(clippy::cast_precision_loss, reason = "a duration in samples is far below 2^53")]
fn samples_to_seconds(samples: i64, rate: f64) -> f64 {
  samples as f64 / rate
}

impl Frame {
  /// The duration in seconds of each epoch of `rows`' first anchor event (a fixation, under a fixation view), read
  /// from that event's extents on the frame's stream at the recording's own rate; `NaN` for an epoch the frame does
  /// not hold or whose anchor has no extent there. An onset window cuts every epoch alike, so this is where the
  /// anchor's own length survives.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] when a recording's events or extents do not read.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_view::{Epoch, Policy, Signal, View, testing};
  ///
  /// let root = testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::reading(&store, "reading")?;
  ///
  /// let view = View::open(&store, "reading")?;
  /// let spec = Epoch::new(EventKind::Fixation, "eeg").policy(Policy::First);
  /// let frame = view.frame(&view.epochs(&spec)?, &Signal::default())?;
  ///
  /// // Without a window an epoch is its fixation, so its length at 500 Hz is its anchor's duration.
  /// for (&row, seconds) in frame.all().iter().zip(frame.anchor_seconds(frame.all())?) {
  ///   let rows = frame.length(row).ok_or("held")? as f32;
  ///   assert!((seconds - rows / 500.0).abs() < 1e-6, "{seconds}");
  /// }
  /// # Ok(())
  /// # }
  /// ```
  pub fn anchor_seconds(&self, rows: &[u32]) -> Result<Vec<f32>, ViewError> {
    let (wanted, facts) = self.source_facts(rows)?;

    Ok(
      rows
        .par_iter()
        .map(|&row| {
          self
            .anchors(row, &wanted)
            .and_then(|(at, events)| facts[at].seconds.get(events.first()?).copied())
            .map_or(f32::NAN, narrow)
        })
        .collect(),
    )
  }

  /// What the IR says about the anchor of each epoch of `rows`: how long its anchor events lasted, and how its word
  /// was read (every event of the anchor's kind under that word, the ones no epoch was cut from included). `None` for
  /// an epoch the frame does not hold.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] when a recording's events or extents do not read.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_view::{Epoch, Policy, Signal, View, testing};
  ///
  /// let root = testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::reading(&store, "reading")?;
  ///
  /// let view = View::open(&store, "reading")?;
  /// // A fixed 100 ms window from each word's first fixation: every epoch is 50 rows at 500 Hz.
  /// let spec = Epoch::new(EventKind::Fixation, "eeg").policy(Policy::First).onset(0, 100_000_000);
  /// let frame = view.frame(&view.epochs(&spec)?, &Signal::default())?;
  ///
  /// for facts in frame.anchor_facts(frame.all())? {
  ///   let facts = facts.ok_or("held")?;
  ///   let word = facts.word.ok_or("a fixation lies on a word")?;
  ///
  ///   assert!(facts.seconds < 0.1, "the fixation's own duration, not the window's");
  ///   assert!(word.total >= word.first && word.count >= 1);
  /// }
  /// # Ok(())
  /// # }
  /// ```
  pub fn anchor_facts(&self, rows: &[u32]) -> Result<Vec<Option<AnchorFacts>>, ViewError> {
    let (wanted, facts) = self.source_facts(rows)?;
    let position = |at: usize| self.sources[wanted[at]].position;

    Ok(
      rows
        .par_iter()
        .map(|&row| {
          let (at, events) = self.anchors(row, &wanted)?;
          let source = &facts[at];
          let seconds = events
            .iter()
            .map(|event| source.seconds.get(event).copied().unwrap_or(f64::NAN))
            .sum();
          let first = *events.first()?;
          let word = self.parent_of(first, &wanted, at).and_then(|parent| {
            source.words.get(&parent).map(|tally| WordReading {
              word: (position(at), parent),
              count: tally.count,
              first: tally.first,
              total: tally.total,
            })
          });

          Some(AnchorFacts { seconds, word })
        })
        .collect(),
    )
  }

  /// The sources `rows` read, sorted, and each one's [`SourceFacts`], read in parallel over sources; a row the frame does
  /// not hold reads none.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] when a recording's tables do not read.
  fn source_facts(&self, rows: &[u32]) -> Result<(Vec<usize>, Vec<SourceFacts>), ViewError> {
    let mut wanted: Vec<usize> = rows
      .iter()
      .filter_map(|&row| self.source_of.get(row as usize).copied())
      .filter(|&source| source != UNSET)
      .map(|source| source as usize)
      .collect();
    wanted.sort_unstable();
    wanted.dedup();

    let anchor = self.epochs.spec().anchor;
    let facts = wanted
      .par_iter()
      .map(|&index| SourceFacts::read(&self.sources[index], anchor))
      .collect::<Result<_, _>>()?;

    Ok((wanted, facts))
  }

  /// Epoch `row`'s place in `wanted` and its distinct anchor events, in segment order; `None` when the frame does not
  /// hold it.
  fn anchors(&self, row: u32, wanted: &[usize]) -> Option<(usize, Vec<i64>)> {
    let tables = self.epochs.tables();
    let found = tables.epochs().get(row as usize)?;
    let first = at(found[epoch::FIRST]);
    let segments = tables.segments().get(first..first + at(found[epoch::COUNT]))?;
    let at = wanted
      .binary_search(&(*self.source_of.get(row as usize)? as usize))
      .ok()?;
    let mut events: Vec<i64> = Vec::with_capacity(segments.len());

    for segment in segments {
      if !events.contains(&segment[segment::EVENT]) {
        events.push(segment[segment::EVENT]);
      }
    }

    Some((at, events))
  }

  /// The parent event of anchor event `anchor`, from the events table of source `wanted[at]`.
  fn parent_of(&self, anchor: i64, wanted: &[usize], at: usize) -> Option<i64> {
    let events = self.sources[wanted[at]].recording.events().ok()?;
    let parent = events.get(usize::try_from(anchor).ok()?)?[event::PARENT];

    (parent != NONE).then_some(parent)
  }
}

/// A duration in seconds as the f32 the labels hold.
#[expect(clippy::cast_possible_truncation, reason = "a duration in seconds")]
fn narrow(value: f64) -> f32 {
  value as f32
}

/// Tests of how a word's readings add up.
#[cfg(test)]
mod tests {
  use super::Tally;

  /// Adds `(ordinal, duration)` readings to an empty tally, in the order given.
  fn tally(readings: &[(i64, f64)]) -> Tally {
    let mut tally = Tally::EMPTY;

    for &(ordinal, duration) in readings {
      tally.add(ordinal, duration);
    }

    tally
  }

  /// The first fixation is the one of lowest ordinal, whatever order the events come in.
  #[test]
  fn the_first_fixation_is_the_lowest_ordinal_in_any_order() {
    let tally = tally(&[(2, 0.3), (0, 0.1), (1, 0.2)]);

    assert_eq!((tally.count, tally.first), (3, 0.1));
    assert!((tally.total - 0.6).abs() < 1e-12);
  }

  /// A first fixation with no extent still counts, but the earliest one on the stream gives the first duration.
  #[test]
  fn a_first_fixation_off_the_stream_gives_way_to_the_earliest_on_it() {
    let tally = tally(&[(1, 0.122), (0, f64::NAN)]);

    assert_eq!(
      (tally.count, tally.first, tally.total),
      (2, 0.122, 0.122),
      "counted, but timed by the one on the stream"
    );
  }

  /// A word none of whose fixations lies on the stream keeps a `NaN` first duration, never a stand-in.
  #[test]
  fn a_word_with_no_fixation_on_the_stream_has_no_first_duration() {
    let tally = tally(&[(0, f64::NAN), (1, f64::NAN)]);

    assert_eq!((tally.count, tally.total), (2, 0.0));
    assert!(tally.first.is_nan());
  }

  /// An epoch the frame does not hold has no facts, and asking about it beside held ones does not fail.
  #[test]
  fn an_epoch_the_frame_does_not_hold_has_no_facts() -> Result<(), Box<dyn std::error::Error>> {
    use the_ir::EventKind;

    use crate::frame::UNSET;
    use crate::{Epoch, Policy, Signal, View, testing};

    let root = testing::tempdir()?;
    let store = the_store::Store::open(root.path())?;
    testing::reading(&store, "reading")?;

    let view = View::open(&store, "reading")?;
    let spec = Epoch::new(EventKind::Fixation, "eeg")
      .policy(Policy::First)
      .onset(0, 100_000_000);
    let mut frame = view.frame(&view.epochs(&spec)?, &Signal::default())?;
    let rows: Vec<u32> = frame.all().to_vec();

    // The first epoch's recording is one the view does not select.
    let mut sources = frame.source_of.to_vec();
    sources[rows[0] as usize] = UNSET;
    frame.source_of = sources.into();

    let facts = frame.anchor_facts(&rows)?;
    let seconds = frame.anchor_seconds(&rows)?;

    assert!(facts[0].is_none() && seconds[0].is_nan());
    assert!(
      facts[1..].iter().all(Option::is_some),
      "the held epochs keep their facts"
    );

    Ok(())
  }
}
