//! Structs: how a struct's fields are laid out in the file, and a struct array streamed element by element.

use std::io::{Read, Seek};
use std::sync::Arc;

use super::class::{Class, class, class_bytes, class_name};
use super::error::{Mat73Error, Result, malformed};
use super::file::Mat73File;
use super::value::matlab_dims;
use crate::hdf5::{Dtype, Object, ObjectKind};
use crate::mat::{Dims, StructElement, Value};

impl<R: Read + Seek> Mat73File<R> {
  /// Opens variable `name` as a struct array to stream element by element, or `None` if the file has no such variable.
  ///
  /// A `1 x 1` struct is a one-element array, and an empty struct array one of no elements (and, as a v7.3 file keeps
  /// no field names for it, of no fields).
  ///
  /// Opening reads each field's list of references, one address per element. An element's values are read only
  /// when the element is asked for, so memory stays bounded by one element however long the array is.
  ///
  /// # Errors
  ///
  /// [`Mat73Error::WrongClass`] if the variable is not a struct, and any error of its HDF5 objects.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::Cursor;
  ///
  /// use the_adapter::mat::{Char, Data, Dims, Numeric, Struct, Value};
  /// use the_adapter::mat73::Mat73File;
  /// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
  ///
  /// let trials = Value::Struct(Struct {
  ///   dims: Dims::row(3),
  ///   fields: vec!["id".into()],
  ///   values: (0..3).map(|i| Value::Numeric(Numeric::new([1, 1], Data::F64(vec![f64::from(i)])))).collect(),
  /// });
  /// let info = Value::Struct(Struct {
  ///   dims: Dims::row(1),
  ///   fields: vec!["subject".into()],
  ///   values: vec![Value::Char(Char::from_text("S01"))],
  /// });
  /// let bytes = write_mat73(&[("info", &info), ("trials", &trials)], WriteOptions::default())?;
  /// let mut file = Mat73File::open(Cursor::new(bytes))?;
  ///
  /// // The array is an iterator of its elements, in MATLAB's linear order.
  /// let trials = file.struct_array("trials")?.expect("the file holds it");
  /// assert_eq!((trials.len(), trials.fields()), (3, &["id".to_owned()][..]));
  ///
  /// let mut ids = Vec::new();
  /// for trial in trials {
  ///   ids.push(trial?.get("id").and_then(Value::as_numeric).and_then(|n| n.real.as_f64()).map(|v| v[0]));
  /// }
  /// assert_eq!(ids, [Some(0.0), Some(1.0), Some(2.0)]);
  ///
  /// // A 1 x 1 struct streams as an array of one element.
  /// let mut info = file.struct_array("info")?.expect("the file holds it");
  /// assert_eq!(info.len(), 1);
  /// assert!(info.next_element()?.is_some() && info.next_element()?.is_none());
  ///
  /// assert!(file.struct_array("missing")?.is_none());
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn struct_array(&mut self, name: &str) -> Result<Option<StructArray<'_, R>>> {
    let Some(address) = self.variable(name) else {
      return Ok(None);
    };

    let object = self.h5.object(address)?;

    if class(&object) != Some(Class::Struct) {
      let found = match class_name(&object) {
        class if class.is_empty() => "no class".to_owned(),
        class => class,
      };

      return Err(Mat73Error::WrongClass {
        name: name.to_owned(),
        expected: "struct",
        found,
      });
    }

    let layout = match &object.kind {
      ObjectKind::Group(_) => self.struct_layout(&object),
      // An empty struct array is no group: a dataset that holds only its dims.
      ObjectKind::Dataset(_) => self.value_of(&object, 0).and_then(|value| match value {
        Value::Struct(empty) if empty.is_empty() => Ok(StructLayout {
          dims: empty.dims,
          fields: empty.fields,
          members: Members::Refs(Vec::new()),
        }),
        _ => Err(malformed("a struct that is neither a group nor empty")),
      }),
    };

    let StructLayout { dims, fields, members } = layout.map_err(|e| e.within(name))?;

    Ok(Some(StructArray {
      file: self,
      name: name.to_owned(),
      dims,
      fields: fields.into(),
      members,
      next: 0,
    }))
  }

  /// The dims, field names and members of the struct group `object`.
  pub(super) fn struct_layout(&mut self, object: &Object) -> Result<StructLayout> {
    let ObjectKind::Group(group) = &object.kind else {
      return Err(malformed("a struct that is not a group"));
    };

    let fields = match object.attribute("MATLAB_fields") {
      Some(attribute) => self.h5.strings(attribute)?,
      None => Vec::new(),
    };

    // The group lists its members in name order, the attribute its fields in MATLAB's: each field takes the first
    // member of its name, found by comparing the name where the file holds it.
    let mut addresses = vec![None; fields.len()];
    let mut members = 0_usize;

    self.h5.for_each_member(group, |name, address| {
      let name = String::from_utf8_lossy(name);
      members += 1;

      for (slot, field) in addresses.iter_mut().zip(&fields) {
        if slot.is_none() && *field == name {
          *slot = Some(address);
        }
      }
    })?;

    if members != fields.len() {
      return Err(malformed(format!(
        "{members} members for the {} fields of MATLAB_fields",
        fields.len()
      )));
    }

    // A struct array stores every field as a dataset of references (no MATLAB_class); a 1 x 1 struct its values.
    let mut values = Vec::with_capacity(fields.len());
    let mut arrays = Vec::new();

    for (field, address) in fields.iter().zip(addresses) {
      let address = address.ok_or_else(|| malformed(format!("field {field} has no member")))?;
      let member = self.h5.object(address)?;

      if let (None, ObjectKind::Dataset(dataset)) = (class_bytes(&member), &member.kind)
        && matches!(dataset.dtype, Dtype::Reference { .. })
      {
        let refs = self.h5.read_references(dataset)?;
        arrays.push((matlab_dims(&dataset.space.shape)?, refs));
      }

      values.push(member);
    }

    if arrays.is_empty() {
      return Ok(StructLayout {
        dims: Dims::new(&[1, 1]),
        fields,
        members: Members::Values(values),
      });
    }

    if arrays.len() != fields.len() {
      return Err(malformed(
        "a struct mixing reference fields (an array) and value fields (1 x 1)",
      ));
    }

    let dims = arrays[0].0.clone();

    if arrays.iter().any(|(d, r)| *d != dims || r.len() != dims.numel()) {
      return Err(malformed("struct array fields of different shapes"));
    }

    Ok(StructLayout {
      dims,
      fields,
      members: Members::Refs(arrays.into_iter().map(|(_, r)| r).collect()),
    })
  }

  /// The values of element `element` of a struct of `fields` and `members`, in field order.
  pub(super) fn element(
    &mut self,
    fields: &[String],
    members: &Members,
    element: usize,
    depth: usize,
  ) -> Result<Vec<Value>> {
    let mut values = Vec::with_capacity(fields.len());

    // One after another: every value is read through the one reader this file has.
    for (index, field) in fields.iter().enumerate() {
      let value = match members {
        Members::Values(objects) => self.value_of(&objects[index], depth + 1),
        Members::Refs(refs) => self.value(refs[index][element], depth + 1),
      };

      values.push(value.map_err(|e| e.within(&format!(".{field}")))?);
    }

    Ok(values)
  }
}

/// A struct's shape, field names and members.
pub(super) struct StructLayout {
  /// The struct's MATLAB dims.
  pub(super) dims: Dims,
  /// Field names, in MATLAB order.
  pub(super) fields: Vec<String>,
  /// Where each field's values are.
  pub(super) members: Members,
}

impl StructLayout {
  /// Elements.
  pub(super) fn len(&self) -> usize {
    self.dims.numel()
  }
}

/// Where the values of a struct's fields are, per field, in field order.
pub(super) enum Members {
  /// A `1 x 1` struct.
  ///
  /// It is the object holding each field's value. Its header was read to tell the struct from an array and is kept, so
  /// decoding the value does not read it again.
  Values(Vec<Object>),
  /// A struct array: the address of each element's value, column-major.
  Refs(Vec<Vec<u64>>),
}

/// A struct array read element by element; see [`Mat73File::struct_array`].
///
/// It is an [`Iterator`] over its elements, so it can be driven by a `for` loop or handed to
/// [`ahead`](crate::ahead()), which decodes the next element while the caller works on the current one.
pub struct StructArray<'a, R> {
  /// The file.
  file: &'a mut Mat73File<R>,
  /// The variable's name, for errors.
  name: String,
  /// The array's MATLAB dims.
  dims: Dims,
  /// Field names, in MATLAB order, shared with every element handed out.
  fields: Arc<[String]>,
  /// Where each field's values are.
  members: Members,
  /// The next element.
  next: usize,
}

impl<R: Read + Seek> StructArray<'_, R> {
  /// The array's MATLAB dims.
  #[must_use]
  pub fn dims(&self) -> &Dims {
    &self.dims
  }

  /// The field names, in MATLAB order.
  #[must_use]
  pub fn fields(&self) -> &[String] {
    &self.fields
  }

  /// The number of elements in the array.
  #[must_use]
  pub fn len(&self) -> usize {
    self.dims.numel()
  }

  /// Whether the array has no elements.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Makes element `index` (column-major, from 0) the next one read.
  ///
  /// At or past [`StructArray::len`], nothing is left.
  ///
  /// Elements are found by address, so skipping reads nothing: a reader can resume after the elements an earlier
  /// run finished, or take one part of the array while other readers of the same file take the rest.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::Cursor;
  ///
  /// use the_adapter::mat::{Char, Dims, Struct, Value};
  /// use the_adapter::mat73::Mat73File;
  /// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
  ///
  /// let words = Value::Struct(Struct {
  ///   dims: Dims::row(4),
  ///   fields: vec!["content".into()],
  ///   values: ["a", "b", "c", "d"].map(|word| Value::Char(Char::from_text(word))).to_vec(),
  /// });
  /// let bytes = write_mat73(&[("words", &words)], WriteOptions::default())?;
  /// let mut file = Mat73File::open(Cursor::new(bytes))?;
  /// let mut words = file.struct_array("words")?.expect("the file holds it");
  ///
  /// words.skip_to(2);
  /// let third = words.next_element()?.expect("element 2 of 4");
  /// assert_eq!(third.index(), 2);
  /// assert_eq!(third.get("content").and_then(Value::as_char).map(Char::text).as_deref(), Some("c"));
  ///
  /// words.skip_to(0);
  /// assert_eq!(words.next_element()?.map(|first| first.index()), Some(0), "back to the start");
  ///
  /// words.skip_to(9);
  /// assert!(words.next_element()?.is_none());
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn skip_to(&mut self, index: usize) {
    self.next = index.min(self.len());
  }

  /// The next element (column-major), or `None` after the last.
  ///
  /// # Errors
  ///
  /// Any error decoding one of its values, its MATLAB path naming the element (`sentenceData(3).word`). The array
  /// has moved past the element by then: the next call reads the element after it.
  pub fn next_element(&mut self) -> Result<Option<StructElement>> {
    if self.next >= self.len() {
      return Ok(None);
    }

    let index = self.next;
    self.next += 1;

    let values = self
      .file
      .element(&self.fields, &self.members, index, 0)
      .map_err(|e| e.within(&format!("{}({})", self.name, index + 1)))?;

    Ok(Some(StructElement::new(index, Arc::clone(&self.fields), values)))
  }
}

impl<R: Read + Seek> Iterator for StructArray<'_, R> {
  type Item = Result<StructElement>;

  fn next(&mut self) -> Option<Self::Item> {
    self.next_element().transpose()
  }

  fn size_hint(&self) -> (usize, Option<usize>) {
    let left = self.len() - self.next;

    (left, Some(left))
  }
}
