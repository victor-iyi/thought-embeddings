//! `diff::paths` lists exactly the paths at which two canonical JSON values differ, in a fixed order.

use proptest::prelude::*;
use serde_json::{Value, json};
use the_runs::diff::paths;

#[test]
fn paths_lists_exactly_the_paths_that_differ_in_a_fixed_order() {
  let left = json!({
    "lr": 0.001,
    "model": { "width": 256, "depth": 4, "act": "gelu" },
    "folds": ["A", "B", "C"],
    "seeds": [1, 2],
    "a/b": { "c~d": 1 },
    "only_left": true,
    "kind": 3,
  });
  let right = json!({
    "lr": 0.001,
    "model": { "width": 512, "depth": 4, "act": "relu" },
    "folds": ["A", "X", "C"],
    "seeds": [1, 2, 3],
    "a/b": { "c~d": 2 },
    "only_right": null,
    "kind": "three",
  });

  let found: Vec<(String, Value, Value)> = paths(&left, &right)
    .into_iter()
    .map(|difference| (difference.path, difference.left, difference.right))
    .collect();

  let expected = vec![
    ("/a~1b/c~0d".to_owned(), json!(1), json!(2)),
    ("/folds/1".to_owned(), json!("B"), json!("X")),
    ("/kind".to_owned(), json!(3), json!("three")),
    ("/model/act".to_owned(), json!("gelu"), json!("relu")),
    ("/model/width".to_owned(), json!(256), json!(512)),
    ("/only_left".to_owned(), json!(true), Value::Null),
    ("/only_right".to_owned(), Value::Null, Value::Null),
    ("/seeds".to_owned(), json!([1, 2]), json!([1, 2, 3])),
  ];

  assert_eq!(
    found, expected,
    "equal paths are absent; a key on one side only is listed, its missing side null"
  );
}

#[test]
fn swapping_the_sides_swaps_the_values_and_keeps_the_order() {
  let left = json!({ "b": [1, { "x": 1 }], "a": "s" });
  let right = json!({ "b": [2, { "x": 1 }], "a": "t" });

  let forward = paths(&left, &right);
  let backward = paths(&right, &left);

  assert_eq!(forward.len(), 2);
  assert_eq!(
    forward.iter().map(|difference| &difference.path).collect::<Vec<_>>(),
    backward.iter().map(|difference| &difference.path).collect::<Vec<_>>()
  );

  for (one, other) in forward.iter().zip(&backward) {
    assert_eq!((&one.left, &one.right), (&other.right, &other.left));
  }
}

/// A small JSON value of any shape.
fn value() -> impl Strategy<Value = Value> {
  let leaf = prop_oneof![
    Just(Value::Null),
    any::<bool>().prop_map(Value::from),
    (-5_i64..5).prop_map(Value::from),
    "[a-c]{0,2}".prop_map(Value::from),
  ];

  leaf.prop_recursive(3, 24, 4, |inner| {
    prop_oneof![
      prop::collection::vec(inner.clone(), 0..4).prop_map(Value::from),
      prop::collection::btree_map("[a-d]", inner, 0..4).prop_map(|map| Value::Object(map.into_iter().collect())),
    ]
  })
}

proptest! {
  #[test]
  fn a_value_equals_itself_and_every_reported_path_names_the_values_it_reports(left in value(), right in value()) {
    prop_assert!(paths(&left, &left).is_empty());

    let differences = paths(&left, &right);
    prop_assert_eq!(differences.is_empty(), left == right);

    for difference in &differences {
      let (on_left, on_right) = (left.pointer(&difference.path), right.pointer(&difference.path));

      prop_assert_eq!(on_left.unwrap_or(&Value::Null), &difference.left);
      prop_assert_eq!(on_right.unwrap_or(&Value::Null), &difference.right);
      prop_assert!(on_left.is_none() || on_right.is_none() || on_left != on_right, "a path on both sides differs");
    }

    let order: Vec<&String> = differences.iter().map(|difference| &difference.path).collect();
    let mut sorted = order.clone();
    sorted.dedup();
    prop_assert_eq!(order.len(), sorted.len(), "each path once");
  }
}
