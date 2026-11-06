//! Path patterns and what was seen at each: classes, storage types, dims, presence, NaNs and text.
//!
//! A *path pattern* is a value's dotted field path with indices removed and cell items written `{}`, as in
//! `sentenceData.word.rawEEG{}`. Patterns get dense ids in first-seen order, so ids are deterministic per file.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

use serde::Serialize;

use crate::mat::{Data, Dims, Value};

/// The child name that stands for a cell's items.
pub const CELL: &str = "{}";

/// The smallest and largest size seen in each dimension, for one number of dims.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DimsRange {
  /// Per-dimension minimum.
  pub min: Vec<u32>,
  /// Per-dimension maximum.
  pub max: Vec<u32>,
}

/// Everything recorded about one path pattern.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct PathStats {
  /// The pattern, such as `sentenceData.word.FFD`.
  pub pattern: String,
  /// Values with at least one element.
  pub present: u64,
  /// Values of a class with zero elements (a `0 x 0` double, `''`, an empty cell).
  pub zero: u64,
  /// Zero-byte `[]` values (no class at all).
  pub empty: u64,
  /// Struct elements of the parent pattern that lack this field.
  pub missing: u64,
  /// NaN values (real and imaginary parts counted separately).
  pub nan: u64,
  /// Values holding at least one NaN.
  pub with_nan: u64,
  /// Char values holding a code unit above 0x7F.
  pub non_ascii: u64,
  /// Char values holding U+FFFD, the replacement character.
  pub replacement: u64,
  /// Values per `class/storage` (`double/miUINT8`, `char/miUTF8`, `struct`, `empty`, ...).
  pub classes: BTreeMap<String, u64>,
  /// Dims ranges per number of dims.
  pub dims: BTreeMap<usize, DimsRange>,
}

/// The registry of path patterns and struct field sets, with per-pattern statistics.
#[derive(Debug, Default)]
pub struct Census {
  paths: Vec<PathStats>,
  ids: HashMap<String, u32>,
  children: Vec<HashMap<String, u32>>,
  field_sets: Vec<Vec<String>>,
  field_set_ids: HashMap<Vec<String>, u32>,
  // (struct pattern, field set) -> struct elements carrying that field set, for the `missing` counts.
  struct_elements: BTreeMap<(u32, u32), u64>,
  key: String,
}

impl Census {
  /// An empty census.
  #[must_use]
  pub fn new() -> Self {
    Self::default()
  }

  /// The id of a root pattern (a variable name).
  pub fn root(&mut self, name: &str) -> u32 {
    self.intern(name)
  }

  /// The id of `parent`'s child `name` (a field name, or [`CELL`]).
  pub fn child(&mut self, parent: u32, name: &str) -> u32 {
    if let Some(&id) = self
      .children
      .get(parent as usize)
      .and_then(|children| children.get(name))
    {
      return id;
    }

    let parent_pattern = self.paths.get(parent as usize).map_or("", |p| p.pattern.as_str());
    let pattern = if name == CELL {
      format!("{parent_pattern}{CELL}")
    } else {
      format!("{parent_pattern}.{name}")
    };
    let id = self.intern(&pattern);
    if let Some(children) = self.children.get_mut(parent as usize) {
      children.insert(name.to_owned(), id);
    }

    id
  }

  /// The id of a struct's field list (in its own order).
  pub fn field_set(&mut self, names: &[String]) -> u32 {
    if let Some(&id) = self.field_set_ids.get(names) {
      return id;
    }

    let id = dense_id(self.field_sets.len());
    self.field_sets.push(names.to_vec());
    self.field_set_ids.insert(names.to_vec(), id);

    id
  }

  /// The pattern of an id.
  #[must_use]
  pub fn pattern(&self, id: u32) -> &str {
    self.paths.get(id as usize).map_or("", |p| p.pattern.as_str())
  }

  /// Every pattern, by id.
  #[must_use]
  pub fn paths(&self) -> &[PathStats] {
    &self.paths
  }

  /// Every field set, by id.
  #[must_use]
  pub fn field_sets(&self) -> &[Vec<String>] {
    &self.field_sets
  }

  /// Struct elements per (struct pattern, field set id).
  #[must_use]
  pub fn struct_elements(&self) -> &BTreeMap<(u32, u32), u64> {
    &self.struct_elements
  }

  /// Records one value seen at `path` (its own class, dims, NaNs and text; not its children).
  pub fn record(&mut self, path: u32, value: &Value) {
    self.key.clear();
    // Writing to a String cannot fail.
    let _ = match value {
      Value::Empty => write!(self.key, "empty"),
      Value::Numeric(n) if n.imag.is_some() => write!(self.key, "{}/{}+complex", n.class(), n.storage),
      Value::Numeric(n) => write!(self.key, "{}/{}", n.class(), n.storage),
      Value::Logical(l) => write!(self.key, "logical/{}", l.storage),
      Value::Char(c) => write!(self.key, "char/{}", c.storage),
      Value::Cell(_) => write!(self.key, "cell"),
      Value::Struct(_) => write!(self.key, "struct"),
    };
    let Some(stats) = self.record_shape(path, value.dims().map(Dims::as_slice), value.numel()) else {
      return;
    };

    match value {
      Value::Numeric(n) => {
        let nan = nan_count(&n.real) + n.imag.as_ref().map_or(0, |(_, imag)| nan_count(imag));
        stats.nan += nan;
        stats.with_nan += u64::from(nan > 0);
      }
      Value::Char(c) => {
        stats.non_ascii += u64::from(c.units.iter().any(|&u| u > 0x7F));
        stats.replacement += u64::from(c.has_replacement());
      }
      _ => {}
    }
  }

  /// Records the root struct array at `path` (its class and dims, not its elements); returns its field set and the
  /// ids of its fields.
  pub fn record_root(&mut self, path: u32, dims: &Dims, fields: &[String]) -> (u32, Vec<u32>) {
    let set = self.field_set(fields);
    self.key.clear();
    self.key.push_str("struct");
    self.record_shape(path, Some(dims.as_slice()), dims.numel());
    self.record_struct(path, set, dims.numel());
    let ids = fields.iter().map(|name| self.child(path, name)).collect();

    (set, ids)
  }

  // Counts the class in `self.key`, the presence and the dims of one value; `None` if `path` is unknown or the value
  // is a zero-byte `[]` (nothing more to record).
  fn record_shape(&mut self, path: u32, dims: Option<&[u32]>, numel: usize) -> Option<&mut PathStats> {
    let stats = self.paths.get_mut(path as usize)?;
    if let Some(count) = stats.classes.get_mut(self.key.as_str()) {
      *count += 1;
    } else {
      stats.classes.insert(self.key.clone(), 1);
    }

    let Some(dims) = dims else {
      stats.empty += 1;
      return None;
    };
    if numel == 0 {
      stats.zero += 1;
    } else {
      stats.present += 1;
    }
    match stats.dims.get_mut(&dims.len()) {
      Some(range) => {
        for ((low, high), &d) in range.min.iter_mut().zip(&mut range.max).zip(dims.iter()) {
          *low = (*low).min(d);
          *high = (*high).max(d);
        }
      }
      None => {
        stats.dims.insert(
          dims.len(),
          DimsRange {
            min: dims.to_vec(),
            max: dims.to_vec(),
          },
        );
      }
    }

    Some(stats)
  }

  /// Records that a struct value at `path` with field set `set` has `elements` elements.
  pub fn record_struct(&mut self, path: u32, set: u32, elements: usize) {
    *self.struct_elements.entry((path, set)).or_default() += elements as u64;
  }

  /// Records `value` at `path` and everything inside it (the walk `probe` uses; the L2 writer walks on its own).
  pub fn walk(&mut self, path: u32, value: &Value) {
    self.record(path, value);
    match value {
      Value::Cell(cell) => {
        let items = self.child(path, CELL);
        for item in &cell.items {
          self.walk(items, item);
        }
      }
      Value::Struct(s) => {
        let set = self.field_set(&s.fields);
        self.record_struct(path, set, s.len());
        let ids: Vec<u32> = s.fields.iter().map(|name| self.child(path, name)).collect();
        for element in s.elements() {
          for (&id, item) in ids.iter().zip(element) {
            self.walk(id, item);
          }
        }
      }
      _ => {}
    }
  }

  /// Fills in `missing`: for each struct pattern, the elements whose field set lacks a field another set has.
  pub fn finish(&mut self) {
    let mut union: BTreeMap<u32, Vec<String>> = BTreeMap::new();
    for &(path, set) in self.struct_elements.keys() {
      let names = union.entry(path).or_default();
      for name in self.field_sets.get(set as usize).into_iter().flatten() {
        if !names.contains(name) {
          names.push(name.clone());
        }
      }
    }

    let counts: Vec<((u32, u32), u64)> = self.struct_elements.iter().map(|(&k, &v)| (k, v)).collect();
    for (path, names) in union {
      for name in names {
        let missing: u64 = counts
          .iter()
          .filter(|((p, set), _)| *p == path && !self.field_sets[*set as usize].contains(&name))
          .map(|(_, elements)| elements)
          .sum();
        let child = self.child(path, &name);
        if let Some(stats) = self.paths.get_mut(child as usize) {
          stats.missing = missing;
        }
      }
    }
  }

  fn intern(&mut self, pattern: &str) -> u32 {
    if let Some(&id) = self.ids.get(pattern) {
      return id;
    }

    let id = dense_id(self.paths.len());
    self.paths.push(PathStats {
      pattern: pattern.to_owned(),
      ..PathStats::default()
    });
    self.children.push(HashMap::new());
    self.ids.insert(pattern.to_owned(), id);

    id
  }
}

// Ids index in-memory vectors of patterns and field sets; a file would need four billion of them to overflow.
fn dense_id(len: usize) -> u32 {
  u32::try_from(len).unwrap_or(u32::MAX)
}

/// NaN values in a floating buffer (integers hold none).
#[must_use]
pub fn nan_count(data: &Data) -> u64 {
  match data {
    Data::F64(v) => v.iter().filter(|x| x.is_nan()).count() as u64,
    Data::F32(v) => v.iter().filter(|x| x.is_nan()).count() as u64,
    _ => 0,
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::mat::{Char, Numeric, Struct};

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
}
