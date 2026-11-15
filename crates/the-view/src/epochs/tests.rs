//! Unit tests of the epochs module: tables that break an invariant are refused, onset windows turn into rows,
//! the placement index agrees with a scan of every extent, a refused epoch leaves nothing behind, and the tables do
//! not depend on how recordings are batched.

use the_ir::layout::{NONE, event, extent, span};
use the_ir::{EventKind, SignalForm};

use super::build::{Candidate, Rows, choose, write};
use super::placement::{Placement, Placer};
use super::spec::{Containment, Epoch, Policy, onset_window};
use super::tables::Tables;
use super::{REPORT, segment};
use crate::error::ViewError;

/// Writes an epochs artifact's tables into a fresh directory and opens it with every recording selected.
fn open(epochs: &[[i64; 5]], segments: &[[i64; 5]], ranges: &[[i64; 2]]) -> Result<Tables, ViewError> {
  let dir = crate::testing::tempdir().map_err(|error| ViewError::Request(error.to_string()))?;

  Tables::by_hand(dir.path(), epochs, segments, ranges)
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

/// Where `row` lies, found the slow way: every extent of the stream is looked at.
fn placed_by_scan(
  events: &[[i64; event::WIDTH]],
  in_stream: &[(usize, &[i64; extent::WIDTH])],
  row: &[i64; extent::WIDTH],
) -> Placement {
  let kind_of = |event: i64| events[usize::try_from(event).unwrap_or(usize::MAX)][event::KIND];
  let parent_of = |event: i64| events[usize::try_from(event).unwrap_or(usize::MAX)][event::PARENT];
  let mut ancestors = Vec::new();
  let mut current = parent_of(row[extent::EVENT]);

  while current != NONE {
    ancestors.push(current);
    current = parent_of(current);
  }

  let (span, onset, end) = (
    row[extent::SPAN],
    row[extent::ONSET],
    row[extent::ONSET] + row[extent::DURATION],
  );

  let mut shares = false;

  for (_, holder) in in_stream {
    if ancestors.contains(&holder[extent::EVENT]) && holder[extent::SPAN] == span {
      if holder[extent::ONSET] <= onset && end <= holder[extent::ONSET] + holder[extent::DURATION] {
        return Placement::Inside;
      }

      shares = true;
    }
  }

  if shares {
    return Placement::Outside;
  }

  let held = in_stream.iter().any(|(_, holder)| {
    holder[extent::EVENT] != row[extent::EVENT]
      && ancestors
        .iter()
        .any(|&ancestor| kind_of(ancestor) == kind_of(holder[extent::EVENT]))
      && holder[extent::SPAN] == span
      && holder[extent::ONSET] < end
      && holder[extent::ONSET] + holder[extent::DURATION] > onset
  });

  if held { Placement::Outside } else { Placement::Unchecked }
}

#[test]
fn the_placement_index_agrees_with_a_scan_of_every_extent() {
  // A seeded stream of values (splitmix64), so the tables are the same on every run.
  let mut state = 7_u64;

  let mut next = move |below: u64| {
    state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);

    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);

    i64::try_from((z ^ (z >> 31)) % below).unwrap_or(0)
  };

  // Sentences (kind 0) hold words (1), which hold fixations (2); block trials (4) hold trials (4). Parents come
  // first, as THE-IR writes them.
  let mut events: Vec<[i64; event::WIDTH]> = Vec::new();

  let add = |events: &mut Vec<[i64; event::WIDTH]>, kind: i64, parent: i64| {
    let mut row = [0; event::WIDTH];
    (row[event::KIND], row[event::PARENT]) = (kind, parent);
    events.push(row);

    i64::try_from(events.len() - 1).unwrap_or(0)
  };

  for _ in 0..40 {
    let sentence = add(&mut events, 0, NONE);

    for _ in 0..next(5) {
      let word = add(&mut events, 1, sentence);

      for _ in 0..next(4) {
        add(&mut events, 2, word);
      }
    }

    let block = add(&mut events, 4, NONE);

    for _ in 0..next(4) {
      add(&mut events, 4, block);
    }
  }

  // Zero to two extents per event over three spans of 400 rows: fixations short, the events above them long, so
  // extents fall inside, across an edge, in a gap and in a span of their own; some events have none, and some
  // extents are in another stream.
  let mut extents: Vec<[i64; extent::WIDTH]> = Vec::new();

  for (row, event) in events.iter().enumerate() {
    // Fixations and nested trials are short; the events above them are long.
    let short = event[event::KIND] == 2 || (event[event::KIND] == 4 && event[event::PARENT] != NONE);

    for _ in 0..next(3) {
      let mut extent = [0; extent::WIDTH];
      extent[extent::EVENT] = i64::try_from(row).unwrap_or(0);
      extent[extent::STREAM] = i64::from(next(6) == 0);
      extent[extent::SPAN] = next(3);
      extent[extent::ONSET] = next(if short { 400 } else { 150 });
      extent[extent::DURATION] = 1 + next(if short { 30 } else { 300 });
      extents.push(extent);
    }
  }

  let in_stream: Vec<(usize, &[i64; extent::WIDTH])> = extents
    .iter()
    .enumerate()
    .filter(|(_, row)| row[extent::STREAM] == 0)
    .collect();

  let mut seen = [0_usize; 3];

  // Fixations (two levels of ancestors), trials (an ancestor of their own kind), and sentences (none).
  for anchor in [2, 4, 0] {
    let placer = Placer::new(&events, &in_stream, anchor);

    for (table, row) in &in_stream {
      if events[usize::try_from(row[extent::EVENT]).unwrap_or(0)][event::KIND] != anchor {
        continue;
      }

      let expected = placed_by_scan(&events, &in_stream, row);

      assert_eq!(
        placer.place(row),
        expected,
        "anchor kind {anchor}, extent {table}: {row:?}"
      );

      seen[match expected {
        Placement::Inside => 0,
        Placement::Outside => 1,
        Placement::Unchecked => 2,
      }] += 1;

      if anchor == 0 {
        assert_eq!(expected, Placement::Unchecked, "a sentence has no ancestor");
      }
    }
  }

  assert!(
    seen.iter().all(|&count| count > 10),
    "every verdict is exercised: {seen:?}"
  );
}

/// An anchor's one extent at rows `onset..onset + 5` of span 0, under group event `group`.
fn candidate(group: i64, event: i64, onset: i64, flagged: bool) -> Candidate {
  Candidate {
    group,
    ordinal: event,
    event,
    table: event,
    span: 0,
    onset,
    duration: 5,
    nested: true,
    flagged,
    placement: if flagged { Placement::Outside } else { Placement::Inside },
  }
}

#[test]
fn an_epoch_whose_window_is_refused_leaves_no_segment_and_no_flag_behind() {
  // One span of 100 rows, at row 1,000 of part 0.
  let mut located = [0; span::WIDTH];
  (located[span::START], located[span::ROWS]) = (1000, 100);

  let spans = [located];

  // Group 100: anchor 101 is flagged and its window fits; anchor 102's window (rows 95..115) leaves the span.
  // Group 200: anchor 201, not flagged. Group 300: anchor 301, flagged.
  let groups = [
    vec![candidate(100, 101, 10, true), candidate(100, 102, 95, false)],
    vec![candidate(200, 201, 30, false)],
    vec![candidate(300, 301, 50, true)],
  ];

  let built = |policy: Policy| {
    let mut rows = Rows::default();

    for group in &groups {
      choose(group, policy, Some((0, 20)), &spans, &mut rows);
    }

    rows
  };

  // One epoch per group: the first is refused whole after its flagged segment was listed, and nothing of it stays.
  // A flag left behind would name row 0, which is group 200's segment and is not flagged.
  let whole = built(Policy::Concat);

  assert_eq!((whole.groups, whole.refused), (3, 1));
  assert_eq!(whole.epochs, [[0, 200, 0, 1, 20], [0, 300, 1, 1, 20]]);
  assert_eq!(whole.segments, [[201, 0, 0, 1030, 20], [301, 0, 0, 1050, 20]]);
  assert_eq!(whole.outside, [1], "only anchor 301's segment");

  // One epoch per anchor: anchor 101 is kept with its flag, anchor 102 alone is refused.
  let each = built(Policy::All);

  assert_eq!((each.groups, each.refused), (3, 1));
  assert_eq!(each.epochs.len(), 3);

  assert_eq!(
    each.segments.iter().map(|row| row[segment::EVENT]).collect::<Vec<_>>(),
    [101, 201, 301]
  );

  assert_eq!(each.outside, [0, 2]);
}

#[test]
fn a_candidate_is_one_cache_line() {
  // What a batch of recordings holds per anchor extent while it is built; `BATCH_ROWS` is sized against it.
  assert_eq!(size_of::<Candidate>(), 64);
}

#[test]
fn the_tables_are_the_same_bytes_however_the_recordings_are_batched() -> Result<(), Box<dyn std::error::Error>> {
  let root = crate::testing::tempdir()?;
  let store = the_store::Store::open(root.path())?;
  crate::testing::reading(&store, "reading")?;
  crate::testing::trials(&store, "trials")?;

  // Every table's entry (its bytes' hash) and the report, for one way of weighing the recordings.
  let written = |dataset: &str, spec: &Epoch, weights: &[u64]| -> Result<_, Box<dyn std::error::Error>> {
    let recordings = crate::View::open(&store, dataset)?.every_recording()?;
    let dir = crate::testing::tempdir()?;
    let entries = write(&recordings, weights, spec, &the_store::Cancel::new(), dir.path())?;

    Ok((entries, std::fs::read(dir.path().join(REPORT))?))
  };

  // Kept extents flag segments in both recordings of `reading`, so the flagged rows cross a batch's edge too.
  let fixations = Epoch::new(EventKind::Fixation, "eeg")
    .containment(Containment::Keep)
    .policy(Policy::Concat);

  let together = written("reading", &fixations, &[0, 0])?;
  assert_eq!(together.0.len(), 4, "four tables");

  assert_eq!(
    together,
    written("reading", &fixations, &[u64::MAX, u64::MAX])?,
    "a batch each"
  );

  let trials = Epoch::new(EventKind::Trial, "eeg");
  let together = written("trials", &trials, &[0, 0, 0])?;

  for weights in [[u64::MAX, 0, 0], [0, u64::MAX, 0], [u64::MAX; 3]] {
    assert_eq!(together, written("trials", &trials, &weights)?, "weights {weights:?}");
  }

  Ok(())
}
