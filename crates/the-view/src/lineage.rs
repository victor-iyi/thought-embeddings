//! Walks up an event's parents in a recording's events table.

use the_ir::layout::{NONE, event};

use crate::table::at;

/// An event's ancestors as (row, kind), nearest first, without allocating.
///
/// Parents precede children in THE-IR, so the walk ends within as many steps as there are events.
pub(crate) fn ancestors(events: &[[i64; event::WIDTH]], event: i64) -> impl Iterator<Item = (i64, i64)> + '_ {
  let parent = move |row: i64| {
    events
      .get(at(row))
      .map(|found| found[event::PARENT])
      .filter(|&parent| parent != NONE)
  };

  std::iter::successors(parent(event), move |&row| parent(row))
    .take(events.len())
    .map_while(move |row| events.get(at(row)).map(|found| (row, found[event::KIND])))
}

/// The nearest event at or above `event` of kind `kind`, or `None` if its chain has none.
pub(crate) fn ancestor(events: &[[i64; event::WIDTH]], event: i64, kind: i64) -> Option<usize> {
  if events.get(at(event))?[event::KIND] == kind {
    return Some(at(event));
  }

  ancestors(events, event)
    .find(|&(_, found)| found == kind)
    .map(|(row, _)| at(row))
}

/// The outermost event at or above `event`: the last of its ancestors, or `event` itself when it has none; `None`
/// when `event` names no row.
pub(crate) fn root(events: &[[i64; event::WIDTH]], event: i64) -> Option<usize> {
  events.get(at(event))?;

  Some(ancestors(events, event).last().map_or(at(event), |(row, _)| at(row)))
}

#[cfg(test)]
mod tests {
  use super::*;

  /// An events row of `kind` under `parent`.
  fn row(kind: i64, parent: i64) -> [i64; event::WIDTH] {
    let mut row = [0; event::WIDTH];
    (row[event::KIND], row[event::PARENT]) = (kind, parent);

    row
  }

  #[test]
  fn ancestors_are_listed_nearest_first_and_the_nearest_of_a_kind_may_be_the_event_itself() {
    // A sentence (0), its word (1), the word's two fixations (2, 3), and a trial with no parent (4).
    let events = [row(0, NONE), row(1, 0), row(2, 1), row(2, 1), row(4, NONE)];

    assert_eq!(ancestors(&events, 3).collect::<Vec<_>>(), [(1, 1), (0, 0)]);
    assert_eq!(ancestors(&events, 4).count(), 0, "no parent");
    assert_eq!(ancestors(&events, 99).count(), 0, "no such event");

    assert_eq!(ancestor(&events, 3, 2), Some(3), "itself");
    assert_eq!(ancestor(&events, 3, 1), Some(1));
    assert_eq!(ancestor(&events, 3, 0), Some(0));
    assert_eq!(ancestor(&events, 3, 4), None, "no trial above a fixation");
    assert_eq!(ancestor(&events, 99, 0), None);
  }

  #[test]
  fn the_root_is_the_outermost_ancestor_or_the_event_itself() {
    let events = [row(0, NONE), row(1, 0), row(2, 1), row(2, 1), row(4, NONE)];

    assert_eq!(root(&events, 3), Some(0), "a fixation's sentence");
    assert_eq!(root(&events, 0), Some(0), "a sentence is its own root");
    assert_eq!(root(&events, 4), Some(4), "a trial without a parent");
    assert_eq!(root(&events, 99), None, "no such event");
  }

  #[test]
  fn a_parent_that_names_no_event_ends_the_walk() {
    let events = [row(2, 7), row(2, 0)];

    assert_eq!(
      ancestors(&events, 1).collect::<Vec<_>>(),
      [(0, 2)],
      "event 0's parent is out of range"
    );

    assert_eq!(ancestor(&events, 1, 0), None);
  }
}
