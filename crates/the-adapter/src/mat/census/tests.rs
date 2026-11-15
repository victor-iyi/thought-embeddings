//! What the census counts: missing fields, the three states of a value, and NaNs on any number of threads.

use super::*;
use crate::crew::{Crew, on_pool};
use crate::mat::{Char, Numeric, Struct};

/// A `1x1` struct with the given fields, each holding one NaN.
fn word(fields: &[&str]) -> Value {
  let fields: Vec<String> = fields.iter().map(|&f| f.to_owned()).collect();

  let values = fields
    .iter()
    .map(|_| Value::Numeric(Numeric::new([1, 1], Data::F64(vec![f64::NAN]))))
    .collect();

  Value::Struct(Struct {
    dims: [1, 1].into(),
    fields,
    values,
  })
}

#[test]
fn a_field_one_struct_lacks_is_counted_missing_not_empty() {
  let mut census = Census::new();
  let root = census.root("w");
  census.walk(root, &word(&["a", "b"]));
  census.walk(root, &word(&["b"]));
  census.walk(root, &word(&["b", "a"]));
  census.finish();

  let a = census.child(root, "a");
  let b = census.child(root, "b");

  assert_eq!(census.paths()[a as usize].missing, 1);
  assert_eq!(census.paths()[a as usize].present, 2);
  assert_eq!(census.paths()[a as usize].empty, 0);
  assert_eq!(census.paths()[b as usize].missing, 0);
  assert_eq!(census.paths()[b as usize].nan, 3);
  assert_eq!(census.field_sets().len(), 3, "field order makes a distinct set");
}

#[test]
fn empty_zero_and_present_are_three_states() {
  let mut census = Census::new();
  let root = census.root("v");
  census.record(root, &Value::Empty);
  census.record(root, &Value::Numeric(Numeric::new([0, 0], Data::F64(vec![]))));
  census.record(root, &Value::Char(Char::from_text("St. Paul\u{FFFD}s")));

  let stats = &census.paths()[root as usize];
  assert_eq!((stats.empty, stats.zero, stats.present), (1, 1, 1));
  assert_eq!((stats.non_ascii, stats.replacement), (1, 1));
  assert_eq!(stats.classes.get("empty"), Some(&1));
  assert_eq!(stats.classes.get("double/miDOUBLE"), Some(&1));
}

#[test]
fn the_parts_of_a_census_are_its_paths_and_field_sets() {
  let mut census = Census::new();
  let root = census.root("w");
  census.walk(root, &word(&["a", "b"]));
  census.finish();

  let (paths, field_sets) = (census.paths().to_vec(), census.field_sets().to_vec());

  assert_eq!(census.into_parts(), (paths, field_sets));
}

#[test]
fn nans_are_counted_the_same_on_any_number_of_threads() {
  // Long enough to be split into several tasks, and not a whole number of them; every seventh value is a NaN.
  let n = PARALLEL_VALUES + TASK_VALUES + 3;
  let doubles: Vec<f64> = (0..n).map(|i| if i % 7 == 0 { f64::NAN } else { 1.5 }).collect();
  let singles: Vec<f32> = (0..n).map(|i| if i % 7 == 0 { -f32::NAN } else { 0.0 }).collect();
  let expected = n.div_ceil(7) as u64;
  let (doubles, singles) = (Data::F64(doubles), Data::F32(singles));

  for threads in [1, 2, 7] {
    let counted = on_pool(threads, || (nan_count(&doubles), nan_count(&singles)));

    assert_eq!(counted, (expected, expected), "{threads} threads");
  }

  assert_eq!(nan_count(&Data::I32(vec![0; n])), 0, "integers hold no NaN");
}

#[test]
fn a_long_buffer_is_scanned_by_several_threads_and_a_short_one_by_its_caller() {
  let long = vec![0.0_f32; 2 * PARALLEL_VALUES];
  let short = &long[..PARALLEL_VALUES - 1];

  let (long_threads, short_threads, caller) = on_pool(4, || {
    let (shared, alone) = (Crew::default(), Crew::default());

    let found = count(&long, |value| {
      shared.meet();

      value.is_nan()
    });

    assert_eq!(found, 0);

    count(short, |value| {
      alone.note();

      value.is_nan()
    });

    (shared.threads().len(), alone.threads(), std::thread::current().id())
  });

  assert!(
    long_threads > 1,
    "a buffer long enough to split was scanned by {long_threads} thread"
  );

  assert_eq!(short_threads, [caller], "a buffer too short to split stays where it is");
}
