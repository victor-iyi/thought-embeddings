//! Where an anchor's extent lies relative to its ancestors' extents: the [`Placement`] verdict, and the
//! [`Placer`], an index over one stream's extents that gives it without scanning them.

use rayon::prelude::*;
use the_ir::EventKind;
use the_ir::layout::{NONE, event, extent};

use crate::lineage::ancestors;
use crate::table::at;

// A source can store an event's samples where another event's are (a fixation's EEG in the next sentence's buffer),
// or outside its parent's in the same recording; only an extent of an ancestor, or of an ancestor's kind, sharing the
// span says so, so an extent in a span of its own is unchecked.
/// Where an anchor extent lies relative to its ancestors' extents in the same span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Placement {
  /// An ancestor's extent in its span contains it.
  Inside,
  /// An ancestor has an extent in its span that does not contain it (a gap, or across an edge), or none does and an
  /// extent of another event of an ancestor's kind overlaps it (its samples lie in that event's).
  Outside,
  /// No ancestor's extent shares its span and no extent of an ancestor's kind overlaps it: nothing to judge by.
  Unchecked,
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

// Every kind has a bit of a u64; a code past 63 would get none, and its extents would judge no placement.
/// Fails the build if an event kind's code does not fit a bit of a u64.
const _: () = {
  let mut at = 0;

  while at < EventKind::ALL.len() {
    let code = EventKind::ALL[at].code();
    assert!(code >= 0 && code < 64, "an event kind's code must name a bit of a u64");
    at += 1;
  }
};

/// An event kind's bit in a set of kinds; no bit for a code no kind has.
fn bit(kind: i64) -> u64 {
  u32::try_from(kind)
    .ok()
    .and_then(|shift| 1_u64.checked_shl(shift))
    .unwrap_or(0)
}

/// An index over one stream's extents, for judging where an anchor's extent lies.
///
/// It holds the events and the holders: the stream's extents of every kind an anchor has above it. The holders are
/// kept twice. By event, they answer "what are this ancestor's extents". By (span, kind, onset), with each prefix's
/// furthest reach, they answer "does another event of this kind hold these rows" in two binary searches, whatever
/// the holders' lengths.
pub(super) struct Placer<'a> {
  /// The recording's events table.
  events: &'a [[i64; event::WIDTH]],
  /// The holders' extents, grouped by event, an event's in table order.
  by_event: Vec<&'a [i64; extent::WIDTH]>,
  /// Event `e`'s extents are `by_event[starts[e]..starts[e + 1]]`; empty when there is no holder.
  starts: Vec<usize>,
  /// The holders by (span, kind, onset).
  holders: Vec<Holder>,
  /// For each holder, the reach of its (span, kind) group up to and including it.
  reach: Vec<Reach>,
}

impl<'a> Placer<'a> {
  /// Indexes the stream's extents for judging extents of `anchor` events; on all cores.
  ///
  /// When no anchor in the stream has a parent (sentences, flat trials) there is nothing to judge by, and nothing is
  /// indexed: every extent is then [`Placement::Unchecked`].
  ///
  /// # Arguments
  ///
  /// * `in_stream` - the stream's extents with their rows in the extents table, in table order.
  /// * `anchor` - the anchor kind's code.
  pub(super) fn new(
    events: &'a [[i64; event::WIDTH]],
    in_stream: &[(usize, &'a [i64; extent::WIDTH])],
    anchor: i64,
  ) -> Self {
    // The kinds some anchor has among its ancestors, as a set of bits: there are a handful of kinds, so nothing is
    // collected or sorted to find them. A bitwise or gives the same set in any order.
    let kinds = in_stream
      .par_iter()
      .filter(|(_, row)| events[extent::event(row)][event::KIND] == anchor)
      .map(|(_, row)| ancestors(events, row[extent::EVENT]).fold(0_u64, |kinds, (_, kind)| kinds | bit(kind)))
      .reduce(|| 0, |a, b| a | b);

    let mut placer = Self {
      events,
      by_event: Vec::new(),
      starts: Vec::new(),
      holders: Vec::new(),
      reach: Vec::new(),
    };

    if kinds == 0 {
      return placer;
    }

    let held: Vec<&'a [i64; extent::WIDTH]> = in_stream
      .par_iter()
      .map(|&(_, row)| row)
      .filter(|row| kinds & bit(events[extent::event(row)][event::KIND]) != 0)
      .collect();

    // A counting sort by event: one pass to count, one to place. Sequential, because the fill is what keeps an
    // event's extents in table order, and each step is one add.
    let mut starts = vec![0_usize; events.len() + 1];

    for row in &held {
      starts[extent::event(row) + 1] += 1;
    }

    for event in 1..starts.len() {
      starts[event] += starts[event - 1];
    }

    let mut next = starts.clone();
    let mut by_event = held.clone();

    for row in &held {
      let slot = &mut next[extent::event(row)];
      by_event[*slot] = row;
      *slot += 1;
    }

    drop(next);

    let mut holders: Vec<Holder> = held
      .par_iter()
      .map(|row| Holder {
        span: row[extent::SPAN],
        kind: events[extent::event(row)][event::KIND],
        onset: row[extent::ONSET],
        end: row[extent::ONSET] + row[extent::DURATION],
        event: row[extent::EVENT],
      })
      .collect();

    drop(held);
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

    (placer.by_event, placer.starts) = (by_event, starts);
    (placer.holders, placer.reach) = (holders, reach);

    placer
  }

  /// The stream's extents of `event`, in table order; none for an event that holds nothing.
  fn extents_of(&self, event: i64) -> &[&'a [i64; extent::WIDTH]] {
    let event = at(event);

    match (
      self.starts.get(event),
      event.checked_add(1).and_then(|next| self.starts.get(next)),
    ) {
      (Some(&first), Some(&end)) => &self.by_event[first..end],
      _ => &[],
    }
  }

  /// Whether an extent of an event of `kind` other than `anchor` overlaps rows `onset..end` of `span`.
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

  /// Where the anchor extent `row` lies; see [`Placement`].
  pub(super) fn place(&self, row: &[i64; extent::WIDTH]) -> Placement {
    let rows = (
      row[extent::SPAN],
      row[extent::ONSET],
      row[extent::ONSET] + row[extent::DURATION],
    );

    // An ancestor's own extent in this span: inside if one contains it, outside (a gap, or across an edge) if not.
    let mut shares = false;

    for (ancestor, _) in ancestors(self.events, row[extent::EVENT]) {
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

    if ancestors(self.events, event).any(|(_, kind)| self.held(rows, kind, event)) {
      Placement::Outside
    } else {
      Placement::Unchecked
    }
  }
}
