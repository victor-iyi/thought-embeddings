//! The arrays that hold other values: cells and structs.

use super::Value;
use crate::mat::types::Dims;

/// A `cell` array.
///
/// Its items may be of any kind, each with its own class and dimensions.
///
/// # Examples
///
/// ```
/// use the_adapter::mat::{Cell, Char, Dims, Value};
///
/// // MATLAB `{'left', []}`.
/// let labels = Value::Cell(Cell {
///   dims: Dims::row(2),
///   items: vec![Value::Char(Char::from_text("left")), Value::Empty],
/// });
///
/// let cell = labels.as_cell().expect("built as a cell");
/// assert_eq!(cell.items[0].as_char().map(Char::text).as_deref(), Some("left"));
/// assert_eq!(cell.items[1], Value::Empty);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cell {
  /// Dimensions.
  pub dims: Dims,
  /// Elements, column-major.
  pub items: Vec<Value>,
}

/// A `struct` array with its own field names, in file order.
///
/// Two struct values in one file may hold different fields, or the same fields in a different order. Look fields up
/// by name, never by position across values.
///
/// # Examples
///
/// Within one struct array every element has the same fields, so a field is resolved once and then indexed:
///
/// ```
/// use the_adapter::mat::{Char, Dims, Struct, Value};
///
/// let words = Struct {
///   dims: Dims::row(2),
///   fields: vec!["content".into(), "length".into()],
///   values: vec![
///     Value::Char(Char::from_text("thought")),
///     Value::Empty,
///     Value::Char(Char::from_text("embedding")),
///     Value::Empty,
///   ],
/// };
///
/// let content = words.field_index("content").expect("the struct has the field");
/// let texts: Vec<String> = words
///   .elements()
///   .filter_map(|element| element[content].as_char().map(Char::text))
///   .collect();
///
/// assert_eq!(texts, ["thought", "embedding"]);
/// assert_eq!(words.get(1, "content"), words.element(1).map(|element| &element[content]));
/// assert_eq!((words.len(), words.element(2)), (2, None));
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Struct {
  /// Dimensions.
  pub dims: Dims,
  /// Field names, in file order.
  pub fields: Vec<String>,
  /// Values, element-major and field-minor: element `i`, field `f` is at `i * fields.len() + f`.
  pub values: Vec<Value>,
}

impl Struct {
  /// The position of the field named `name` in [`Struct::fields`], if the struct has it.
  #[must_use]
  pub fn field_index(&self, name: &str) -> Option<usize> {
    self.fields.iter().position(|f| f == name)
  }

  /// The field values of element `index` (a linear, column-major index from 0), in field order.
  ///
  /// `None` past the end.
  #[must_use]
  pub fn element(&self, index: usize) -> Option<&[Value]> {
    let n = self.fields.len();
    let start = index.checked_mul(n)?;

    self.values.get(start..start.checked_add(n)?)
  }

  /// The value of field `field` of element `index` (a linear, column-major index from 0), if both exist.
  #[must_use]
  pub fn get(&self, index: usize, field: &str) -> Option<&Value> {
    self.element(index)?.get(self.field_index(field)?)
  }

  /// The number of elements.
  #[must_use]
  pub fn len(&self) -> usize {
    self.dims.numel()
  }

  /// Whether the array has no elements.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Every element's field values, in element order.
  ///
  /// A struct with no fields still yields one (empty) slice per element.
  pub fn elements(&self) -> impl ExactSizeIterator<Item = &[Value]> + '_ {
    let n = self.fields.len();
    let count = self.values.len().checked_div(n).unwrap_or_else(|| self.len());

    (0..count).map(move |i| &self.values[i * n..(i + 1) * n])
  }
}
