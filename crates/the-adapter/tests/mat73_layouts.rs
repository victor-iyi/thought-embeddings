//! The layouts a large MAT v7.3 file has and a small one does not.
//!
//! Groups listed by several symbol nodes under a B-tree of several levels, and object headers continued in further
//! blocks. Values read back the same from each.

#![expect(clippy::unwrap_used, reason = "a test fails loudly on any error")]

use std::io::Cursor;

use the_adapter::hdf5::Hdf5File;
use the_adapter::mat::{Cell, Char, Data, Dims, Numeric, Struct, Value};
use the_adapter::mat73::Mat73File;
use the_adapter::mat73::testing::{WriteOptions, write_mat73};

/// A `1 x 1` double.
fn scalar(value: f64) -> Value {
  Value::Numeric(Numeric::new([1, 1], Data::F64(vec![value])))
}

/// 23 names in no order: each sorts somewhere else than it is listed.
fn names() -> Vec<String> {
  (0..23_u32).map(|i| format!("v{:02}", (i * 7) % 23)).collect()
}

/// A struct of `elements` elements with the 23 fields of [`names`], in that order, each holding a number.
fn wide(elements: u32) -> Value {
  let fields = names();
  let values = (0..elements * 23).map(|i| scalar(f64::from(i))).collect();

  Value::Struct(Struct {
    dims: Dims::row(elements),
    fields,
    values,
  })
}

#[test]
fn a_group_of_many_members_is_listed_in_name_order_whatever_the_shape_of_its_tree() {
  let names = names();
  let values: Vec<Value> = (0..23).map(|i| scalar(f64::from(i))).collect();
  let variables: Vec<(&str, &Value)> = names.iter().map(String::as_str).zip(&values).collect();

  let mut sorted = names.clone();
  sorted.sort();

  // One node, then symbol nodes of 2, 3, 7 and 22 members under one to five levels of B-tree.
  for fanout in [None, Some(2), Some(3), Some(7), Some(22)] {
    let options = WriteOptions {
      fanout,
      ..WriteOptions::default()
    };

    let bytes = write_mat73(&variables, options).unwrap();
    let mut file = Hdf5File::open(Cursor::new(&bytes)).unwrap();
    let root = file.object(file.root()).unwrap();
    let group = root.as_group().unwrap();
    let members = file.members(group).unwrap();

    let listed: Vec<&str> = members.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(listed, sorted, "{fanout:?}");

    // Looking a member up by name finds the address the listing gives, and no other name finds anything.
    for (name, address) in &members {
      assert_eq!(file.child(group, name).unwrap(), Some(*address), "{name}, {fanout:?}");
    }

    assert_eq!(file.child(group, "v").unwrap(), None);
    assert_eq!(file.child(group, "v000").unwrap(), None);

    // Every variable reads back as the value written under its name.
    let mut file = Mat73File::open(Cursor::new(&bytes)).unwrap();
    assert_eq!(file.list().unwrap(), sorted, "{fanout:?}");

    for (name, value) in names.iter().zip(&values) {
      assert_eq!(file.read(name).unwrap().as_ref(), Some(value), "{name}, {fanout:?}");
    }
  }
}

#[test]
fn a_struct_keeps_its_fields_in_matlabs_order_however_its_group_lists_them() {
  for fanout in [None, Some(2), Some(5)] {
    let options = WriteOptions {
      fanout,
      ..WriteOptions::default()
    };

    // A 1 x 1 struct holds its values as members; an array holds a list of references per field.
    for elements in [1, 4] {
      let value = wide(elements);
      let bytes = write_mat73(&[("s", &value)], options).unwrap();
      let mut file = Mat73File::open(Cursor::new(&bytes)).unwrap();

      assert_eq!(
        file.read("s").unwrap().as_ref(),
        Some(&value),
        "{elements} elements, {fanout:?}"
      );

      let array = file.struct_array("s").unwrap().unwrap();
      assert_eq!(array.fields(), &names()[..]);
      assert_eq!(array.len(), elements as usize);

      let streamed: Vec<Value> = array.flat_map(|element| element.unwrap().into_values()).collect();
      assert_eq!(Some(&streamed), value.as_struct().map(|s| &s.values));
    }
  }
}

#[test]
fn object_headers_continued_in_further_blocks_read_back() {
  let matrix = Value::Numeric(Numeric::new([105, 40], Data::F64((0..4200).map(f64::from).collect())));

  // A struct array whose elements hold a char (three attribute-bearing messages), a chunked matrix in a cell (a
  // layout, a filter pipeline and a class) and a value never assigned.
  let value = Value::Struct(Struct {
    dims: Dims::row(3),
    fields: vec!["content".into(), "rawEEG".into(), "unset".into()],
    values: (0..3)
      .flat_map(|i| {
        [
          Value::Char(Char::from_text(&format!("sentence {i}"))),
          Value::Cell(Cell {
            dims: Dims::row(1),
            items: vec![matrix.clone()],
          }),
          Value::Empty,
        ]
      })
      .collect(),
  });

  let expected = Mat73File::open(Cursor::new(
    write_mat73(&[("s", &value)], WriteOptions::default()).unwrap(),
  ))
  .unwrap()
  .read("s")
  .unwrap();

  assert!(expected.is_some());

  // One message to a block, a few, and most of a header: the chain is one to several blocks long.
  for header_block in [1, 24, 40, 64, 100, 160] {
    let options = WriteOptions {
      header_block: Some(header_block),
      ..WriteOptions::default()
    };

    let bytes = write_mat73(&[("s", &value)], options).unwrap();

    for in_order in [true, false] {
      let mut file = Mat73File::open_with(Cursor::new(&bytes), in_order).unwrap();

      assert_eq!(file.read("s").unwrap(), expected, "blocks of {header_block} bytes");
    }
  }
}
