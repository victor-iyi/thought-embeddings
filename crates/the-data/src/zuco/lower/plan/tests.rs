//! Tests of the fixation plan: which segment rows belong to which word of which sentence.

use super::*;
use crate::zuco::layout::{ALIGNMENT_NONE, NONE};

/// A segment row of (`sentence`, `word`, `cell`) with every other column absent.
fn slot(sentence: i64, word: i64, cell: i64) -> [i64; segment::WIDTH] {
  let mut row = [NONE; segment::WIDTH];
  row[segment::SENTENCE] = sentence;
  row[segment::WORD] = word;
  row[segment::CELL] = cell;
  row[segment::KIND] = SegmentKind::Absent as i64;
  row[segment::ET_KIND] = EtKind::Absent as i64;
  row[segment::ALIGNMENT] = ALIGNMENT_NONE;

  row
}

#[test]
fn a_words_fixations_come_in_cell_order_whatever_the_table_order_and_no_other_words_do() {
  // Out of order on purpose: the L2 writer never writes this, the plan sorts it.
  let rows = [
    slot(1, 0, 1),
    slot(0, 2, 0),
    slot(1, 0, 0),
    slot(0, 0, 0),
    slot(1, 3, 0),
  ];

  let plan = Plan::of(&rows);

  assert_eq!(plan.fixations(1, 0), [2, 0], "cells 0 then 1");
  assert_eq!(plan.fixations(0, 2), [1]);
  assert_eq!(plan.fixations(0, 0), [3]);
  assert_eq!(plan.fixations(0, 1), [] as [usize; 0], "a word without slots");
  assert_eq!(plan.fixations(7, 0), [] as [usize; 0], "a sentence without slots");

  // Two sentences of one word each: the slots of words 2 and 3 belong to no word.
  assert_eq!(
    plan.orphans(|sentence, word| (0..2).contains(&sentence) && word == 0),
    2
  );
}

#[test]
fn one_pass_gathers_every_list_in_its_columns_order_and_every_count() {
  let mut own_late = slot(0, 0, 0);
  own_late[segment::KIND] = SegmentKind::Own as i64;
  own_late[segment::OWN_START] = 7;
  own_late[segment::OWN_ROWS] = 3;
  own_late[segment::ET_KIND] = EtKind::Samples as i64;
  own_late[segment::ET_START] = 0;
  own_late[segment::ET_ROWS] = 4;

  let mut own_early = slot(0, 1, 0);
  own_early[segment::KIND] = SegmentKind::Own as i64;
  own_early[segment::OWN_START] = 0;
  own_early[segment::OWN_ROWS] = 7;
  own_early[segment::ET_KIND] = EtKind::Other as i64;

  let mut prefix = slot(1, 0, 0);
  prefix[segment::KIND] = SegmentKind::PrefixSlice as i64;
  prefix[segment::PREFIX_START] = 0;
  prefix[segment::ROWS_IN] = 2;
  prefix[segment::OWN_ROWS] = 5;
  prefix[segment::ALIGNMENT] = -1;

  let mut other = slot(1, 1, 0);
  other[segment::KIND] = SegmentKind::Other as i64;
  other[segment::ALIGNMENT] = 1;

  let rows = [own_late, own_early, prefix, other];
  let plan = Plan::of(&rows);

  assert_eq!((plan.own.as_slice(), plan.own_rows), (&[1, 0][..], 10), "by own_start");

  assert_eq!(
    (plan.prefix.as_slice(), plan.prefix_rows),
    (&[2][..], 7),
    "head and tail"
  );

  assert_eq!((plan.et.as_slice(), plan.et_rows), (&[0][..], 4));
  assert_eq!((plan.eeg_other, plan.et_other), (1, 1));
  assert_eq!(plan.shifted, [(1, -1), (1, 1)]);
  assert_eq!(plan.row(2)[segment::ROWS_IN], 2);
}
