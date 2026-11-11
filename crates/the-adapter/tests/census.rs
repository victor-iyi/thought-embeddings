//! A census interns path patterns once, in first-seen order, and counts what it sees at each without double counting.

#![allow(clippy::unwrap_used, reason = "a test fails loudly on any error")]

use the_adapter::mat::{
  CELL, Cell, Census, Char, Data, DataType, Dims, DimsRange, Logical, Numeric, PathStats, Struct, Value,
};

fn double(dims: &[u32], values: &[f64]) -> Value {
  Value::Numeric(Numeric::new(Dims::new(dims), Data::F64(values.to_vec())))
}

fn stats(census: &Census, id: u32) -> &PathStats {
  &census.paths()[id as usize]
}

#[test]
fn patterns_get_dense_ids_in_first_seen_order_and_keep_them() {
  let mut census = Census::new();
  let root = census.root("v");
  let field = census.child(root, "a");
  let items = census.child(field, CELL);
  let nested = census.child(items, "b");

  assert_eq!([root, field, items, nested], [0, 1, 2, 3]);

  let patterns: Vec<&str> = [root, field, items, nested]
    .iter()
    .map(|&id| census.pattern(id))
    .collect();

  assert_eq!(patterns, ["v", "v.a", "v.a{}", "v.a{}.b"]);
  assert_eq!(census.child(root, "a"), field, "a child is interned once");

  assert_eq!(
    census.root("v.a"),
    field,
    "the same pattern reached another way has the same id"
  );

  assert_eq!(census.paths().len(), 4);
}

#[test]
fn an_unknown_id_has_no_pattern_and_records_nothing() {
  let mut census = Census::new();
  assert_eq!(census.pattern(7), "");

  census.record(7, &double(&[1, 1], &[f64::NAN]));

  assert_eq!(census.paths(), []);
}

#[test]
fn every_kind_of_value_is_counted_under_its_class_and_storage() {
  let mut census = Census::new();
  let root = census.root("v");

  let complex = Value::Numeric(Numeric {
    dims: Dims::row(2),
    storage: DataType::Double,
    real: Data::F64(vec![f64::NAN, 1.0]),
    imag: Some((DataType::Single, Data::F64(vec![f64::NAN, f64::NAN]))),
  });

  let values = [
    complex,
    Value::Logical(Logical {
      dims: Dims::row(1),
      storage: DataType::UInt8,
      data: vec![true],
    }),
    Value::Char(Char::from_text("x")),
    Value::Cell(Cell {
      dims: Dims::row(0),
      items: vec![],
    }),
    Value::Struct(Struct {
      dims: Dims::row(1),
      fields: vec![],
      values: vec![],
    }),
    Value::Numeric(Numeric::new([1, 1], Data::I8(vec![3]))),
    Value::Empty,
  ];

  for value in &values {
    census.record(root, value);
  }

  let stats = stats(&census, root);
  let classes: Vec<(&str, u64)> = stats.classes.iter().map(|(k, &v)| (k.as_str(), v)).collect();

  assert_eq!(
    classes,
    [
      ("cell", 1),
      ("char/miUTF8", 1),
      ("double/miDOUBLE+complex", 1),
      ("empty", 1),
      ("int8/miINT8", 1),
      ("logical/miUINT8", 1),
      ("struct", 1),
    ]
  );

  assert_eq!((stats.present, stats.zero, stats.empty), (5, 1, 1));

  assert_eq!(
    (stats.nan, stats.with_nan),
    (3, 1),
    "NaNs of both parts count; the value counts once"
  );
}

#[test]
fn dims_ranges_are_kept_per_number_of_dimensions_and_per_dimension() {
  let mut census = Census::new();
  let root = census.root("v");

  for dims in [[3, 1], [1, 5], [2, 2]] {
    census.record(root, &double(&dims, &vec![0.0; (dims[0] * dims[1]) as usize]));
  }

  census.record(root, &double(&[1, 1, 4], &[0.0; 4]));

  let ranges = &stats(&census, root).dims;

  assert_eq!(
    ranges[&2],
    DimsRange {
      min: vec![1, 1],
      max: vec![3, 5]
    }
  );

  assert_eq!(
    ranges[&3],
    DimsRange {
      min: vec![1, 1, 4],
      max: vec![1, 1, 4]
    }
  );
}

#[test]
fn walking_a_value_records_every_nested_value_once() {
  let inner = Value::Struct(Struct {
    dims: Dims::row(2),
    fields: vec!["x".into()],
    values: vec![double(&[1, 1], &[1.0]), double(&[1, 1], &[f64::NAN])],
  });

  let value = Value::Cell(Cell {
    dims: Dims::row(2),
    items: vec![inner, Value::Empty],
  });

  let mut census = Census::new();
  let root = census.root("c");

  census.walk(root, &value);

  let items = census.child(root, CELL);
  let x = census.child(items, "x");

  assert_eq!(stats(&census, root).present, 1);
  assert_eq!((stats(&census, items).present, stats(&census, items).empty), (1, 1));
  assert_eq!((stats(&census, x).present, stats(&census, x).nan), (2, 1));
  assert_eq!(census.struct_elements().get(&(items, 0)), Some(&2));
  assert_eq!(census.field_sets(), [vec!["x".to_owned()]]);
}

#[test]
fn a_streamed_root_struct_is_recorded_like_a_walked_one() {
  let fields = vec!["a".to_owned(), "b".to_owned()];

  let elements = [
    [double(&[1, 1], &[1.0]), Value::Empty],
    [double(&[1, 1], &[2.0]), double(&[0, 0], &[])],
  ];

  let whole = Value::Struct(Struct {
    dims: Dims::row(2),
    fields: fields.clone(),
    values: elements.iter().flatten().cloned().collect(),
  });

  let mut walked = Census::new();
  let root = walked.root("s");
  walked.walk(root, &whole);
  walked.finish();

  let mut streamed = Census::new();
  let root = streamed.root("s");
  let (set, ids) = streamed.record_root(root, &Dims::row(2), &fields);

  for element in &elements {
    for (&id, value) in ids.iter().zip(element) {
      streamed.walk(id, value);
    }
  }

  streamed.finish();

  assert_eq!(set, 0);
  assert_eq!(ids, [1, 2]);
  assert_eq!(streamed.paths(), walked.paths());
  assert_eq!(streamed.field_sets(), walked.field_sets());
  assert_eq!(streamed.struct_elements(), walked.struct_elements());
}

#[test]
fn a_field_set_is_interned_by_its_names_in_order() {
  let mut census = Census::new();
  let ab = census.field_set(&["a".into(), "b".into()]);
  let ba = census.field_set(&["b".into(), "a".into()]);

  assert_ne!(ab, ba);
  assert_eq!(census.field_set(&["a".into(), "b".into()]), ab);
  assert_eq!(census.field_sets().len(), 2);
}

#[test]
fn finishing_twice_sets_the_same_missing_counts() {
  let one = |fields: &[&str]| {
    Value::Struct(Struct {
      dims: Dims::row(1),
      fields: fields.iter().map(|&f| f.to_owned()).collect(),
      values: fields.iter().map(|_| Value::Empty).collect(),
    })
  };

  let mut census = Census::new();
  let root = census.root("s");
  census.walk(root, &one(&["a"]));
  census.walk(root, &one(&["b"]));
  census.walk(root, &one(&["a", "b"]));

  census.finish();

  let first = census.paths().to_vec();
  census.finish();

  assert_eq!(census.paths(), first);

  let a = census.child(root, "a");
  let b = census.child(root, "b");

  assert_eq!((stats(&census, a).missing, stats(&census, b).missing), (1, 1));
}
