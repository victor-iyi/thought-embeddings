//! Path patterns and what was seen at each: classes, storage types, dims, presence, NaNs and text.
//!
//! A *path pattern* is a value's dotted field path with indices removed and cell items written `{}`, as in
//! `trials.channel.data{}`. Patterns get dense ids in first-seen order, so ids are deterministic per file.
//!
//! # Examples
//!
//! ```
//! use the_adapter::mat::{CELL, Census, Cell, Char, Dims, Value};
//!
//! let words = Value::Cell(Cell {
//!   dims: Dims::row(2),
//!   items: vec![Value::Char(Char::from_text("caf\u{e9}")), Value::Empty],
//! });
//! let mut census = Census::new();
//! let root = census.root("words");
//! census.walk(root, &words);
//! census.finish();
//!
//! let items = census.child(root, CELL);
//! assert_eq!(census.pattern(items), "words{}");
//! let stats = &census.paths()[items as usize];
//! assert_eq!((stats.present, stats.empty, stats.non_ascii), (1, 1, 1));
//! assert_eq!(stats.classes.get("char/miUTF8"), Some(&1));
//! ```

mod stats;

use std::collections::{BTreeMap, HashMap};

use rayon::prelude::*;

pub use stats::{DimsRange, PathStats};

use super::{Data, Dims, Value};

/// The child name that stands for a cell's items.
pub const CELL: &str = "{}";

// A NaN test is one compare per value, which one core does for hundreds of thousands of values in the time it takes
// to wake a second thread. A buffer is split only when it is long enough to win that time back; a shorter one is
// scanned where it is.
/// The shortest buffer scanned for NaNs on more than one thread.
const PARALLEL_VALUES: usize = 1 << 20;

/// The fewest values one rayon task scans for NaNs when a buffer is split.
const TASK_VALUES: usize = 1 << 16;

/// The registry of path patterns and struct field sets, with per-pattern statistics.
#[derive(Debug, Default)]
pub struct Census {
  /// Every pattern's statistics, indexed by id.
  paths: Vec<PathStats>,
  /// Pattern -> id.
  ids: HashMap<String, u32>,
  /// Per pattern id, child name -> child id, so a walk interns each child once.
  children: Vec<HashMap<String, u32>>,
  /// Every field set, indexed by id.
  field_sets: Vec<Vec<String>>,
  /// Field set -> id.
  field_set_ids: HashMap<Vec<String>, u32>,
  /// (struct pattern, field set) -> struct elements carrying that field set, for the `missing` counts.
  struct_elements: BTreeMap<(u32, u32), u64>,
  /// Scratch space for a value's `class/storage` key, reused so recording a value does not allocate.
  key: String,
}

impl Census {
  /// An empty census.
  #[must_use]
  pub fn new() -> Self {
    Self::default()
  }

  /// The id of the root pattern `name` (a variable name), interning it if new.
  ///
  /// # Arguments
  ///
  /// * `name` - The top-level variable's name, which is its pattern.
  pub fn root(&mut self, name: &str) -> u32 {
    self.intern(name)
  }

  /// The id of `parent`'s child `name` (a field name, or [`CELL`]), interning it if new.
  ///
  /// A field child's pattern is `parent.name`; a cell's items are `parent{}`. An unknown `parent` gets the pattern
  /// `.name` (or `{}`) and is not remembered as its child.
  ///
  /// # Arguments
  ///
  /// * `parent` - The id of the containing pattern, from [`Census::root`] or an earlier [`Census::child`].
  /// * `name` - A field name, or [`CELL`] for the items of a cell array.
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

  /// The id of a struct's field list `names` (in its own order: `[a, b]` and `[b, a]` are two sets).
  ///
  /// # Arguments
  ///
  /// * `names` - The struct's field names, in file order; interned (copied) if new.
  pub fn field_set(&mut self, names: &[String]) -> u32 {
    if let Some(&id) = self.field_set_ids.get(names) {
      return id;
    }

    let id = dense_id(self.field_sets.len());
    self.field_sets.push(names.to_vec());
    self.field_set_ids.insert(names.to_vec(), id);

    id
  }

  /// The pattern of id `id`; empty for an unknown id.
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

  /// Every pattern and every field set, by id, giving up the census.
  ///
  /// Returns what [`Census::paths`] and [`Census::field_sets`] lend, moved out without a copy.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::mat::{Census, Char, Value};
  ///
  /// let mut census = Census::new();
  /// let root = census.root("note");
  /// census.walk(root, &Value::Char(Char::from_text("hi")));
  /// census.finish();
  ///
  /// let (paths, field_sets) = census.into_parts();
  /// assert_eq!(paths[0].pattern, "note");
  /// assert!(field_sets.is_empty(), "no struct was seen");
  /// ```
  #[must_use]
  pub fn into_parts(self) -> (Vec<PathStats>, Vec<Vec<String>>) {
    (self.paths, self.field_sets)
  }

  /// Records one value seen at pattern `path` (its own class, dims, NaNs and text; not its children).
  ///
  /// An unknown id records nothing.
  ///
  /// # Arguments
  ///
  /// * `value` - The value seen there; only its own class, storage, dims, NaN count and text flags are read.
  pub fn record(&mut self, path: u32, value: &Value) {
    // The key is pieced together from the types' static names: this runs once per value of a file, and a formatter
    // call per value would cost more than the map lookup the key is for.
    let (class, storage, complex) = match value {
      Value::Empty => ("empty", None, false),
      Value::Numeric(n) => (n.class().name(), Some(n.storage), n.imag.is_some()),
      Value::Logical(l) => ("logical", Some(l.storage), false),
      Value::Char(c) => ("char", Some(c.storage), false),
      Value::Cell(_) => ("cell", None, false),
      Value::Struct(_) => ("struct", None, false),
    };

    self.key.clear();
    self.key.push_str(class);

    if let Some(storage) = storage {
      self.key.push('/');
      self.key.push_str(storage.name());
    }

    if complex {
      self.key.push_str("+complex");
    }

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

  /// Records the root struct array at `path` (its class and dims, not its elements).
  ///
  /// Returns its field set and the ids of its fields, in field order.
  ///
  /// This is how a streamed struct array is recorded: its elements are then walked one at a time under the returned
  /// field ids.
  ///
  /// # Arguments
  ///
  /// * `path` - The id of the struct array's pattern (normally from [`Census::root`]).
  /// * `dims` - The array's dimensions; their product is the element count recorded.
  /// * `fields` - The array's field names, in file order.
  ///
  /// # Examples
  ///
  /// Recording a struct array as it streams, never holding more than one element:
  ///
  /// ```
  /// use std::io::Cursor;
  ///
  /// use the_adapter::mat::testing::{WriteOptions, write_mat};
  /// use the_adapter::mat::{Census, Char, Dims, MatFile, Struct, Value};
  ///
  /// let trials = Value::Struct(Struct {
  ///   dims: Dims::row(2),
  ///   fields: vec!["content".into()],
  ///   values: vec![Value::Char(Char::from_text("one")), Value::Empty],
  /// });
  /// let bytes = write_mat(&[("trials", &trials)], WriteOptions::default())?;
  ///
  /// let mut file = MatFile::from_reader(Cursor::new(bytes))?;
  /// let mut reader = file.next_variable()?.expect("the file holds it").into_struct_array()?;
  ///
  /// let mut census = Census::new();
  /// let root = census.root("trials");
  /// let dims = reader.header().dims.clone();
  /// let (_, fields) = census.record_root(root, &dims, reader.fields());
  ///
  /// while let Some(element) = reader.next_element()? {
  ///   for (&field, value) in fields.iter().zip(element.values()) {
  ///     census.walk(field, value);
  ///   }
  /// }
  /// census.finish();
  ///
  /// let content = &census.paths()[fields[0] as usize];
  /// assert_eq!(content.pattern, "trials.content");
  /// assert_eq!((content.present, content.empty), (1, 1));
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn record_root(&mut self, path: u32, dims: &Dims, fields: &[String]) -> (u32, Vec<u32>) {
    let set = self.field_set(fields);
    self.key.clear();
    self.key.push_str("struct");
    self.record_shape(path, Some(dims.as_slice()), dims.numel());
    self.record_struct(path, set, dims.numel());

    let ids = fields.iter().map(|name| self.child(path, name)).collect();

    (set, ids)
  }

  /// Counts the class in `self.key`, the presence and the dims of one value.
  ///
  /// `None` if `path` is unknown or the value is a zero-byte `[]` (nothing more to record).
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
  ///
  /// # Arguments
  ///
  /// * `set` - The id of its field list, from [`Census::field_set`].
  /// * `elements` - Its element count, added to that pair's running total.
  pub fn record_struct(&mut self, path: u32, set: u32, elements: usize) {
    *self.struct_elements.entry((path, set)).or_default() += elements as u64;
  }

  /// Records `value` at `path` and everything inside it (the walk `probe` uses; the L2 writer walks on its own).
  ///
  /// # Arguments
  ///
  /// * `path` - The id of `value`'s pattern; cell items and struct fields are recorded under its children.
  /// * `value` - The value to record, recursively.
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
  ///
  /// Call it once, after everything is recorded; it sets the counts rather than adding to them.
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

  /// The id of `pattern`, adding it with empty statistics if new.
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
/// The id of the next entry of a vector holding `len` entries.
fn dense_id(len: usize) -> u32 {
  u32::try_from(len).unwrap_or(u32::MAX)
}

/// The number of NaN values in `data` (integer buffers hold none).
///
/// A long buffer is scanned on the current rayon pool. The count is a sum of whole numbers, so it is the same for
/// any number of threads.
///
/// # Examples
///
/// ```
/// use the_adapter::mat::Data;
/// use the_adapter::mat::census::nan_count;
///
/// assert_eq!(nan_count(&Data::F32(vec![f32::NAN, 1.0, f32::NAN])), 2);
/// assert_eq!(nan_count(&Data::I8(vec![0])), 0);
/// ```
#[must_use]
pub fn nan_count(data: &Data) -> u64 {
  match data {
    Data::F64(v) => count(v, |x| x.is_nan()),
    Data::F32(v) => count(v, |x| x.is_nan()),
    _ => 0,
  }
}

/// How many of `values` satisfy `wanted`.
///
/// Counted on the current rayon pool when there are at least [`PARALLEL_VALUES`], else on the calling thread.
fn count<T: Sync>(values: &[T], wanted: impl Fn(&T) -> bool + Sync + Send) -> u64 {
  let count = |part: &[T]| part.iter().filter(|value| wanted(value)).count() as u64;

  if values.len() < PARALLEL_VALUES {
    count(values)
  } else {
    values.par_chunks(TASK_VALUES).map(count).sum()
  }
}

#[cfg(test)]
mod tests;
