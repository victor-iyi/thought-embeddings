//! A reader for MAT v7.3 files (MATLAB `-v7.3`, HDF5 underneath) that yields the same [`Value`] trees as the
//! MAT v5 reader, so everything downstream of a [`Value`] reads either format.
//!
//! MATLAB lays a v7.3 file out as an HDF5 file after a 512-byte text header: each variable is a root member whose
//! `MATLAB_class` attribute names its class; a numeric, char or logical array is a dataset whose HDF5 shape lists
//! MATLAB's dims in reverse (so its bytes are already column-major); a cell is a dataset of object references; a
//! `1 x 1` struct is a group holding its fields, a struct array a group whose every field is a dataset of
//! references (one per element); `MATLAB_fields` gives the field order; an empty array is a dataset marked
//! `MATLAB_empty` holding its dims, and a never-assigned value is the shared `canonical empty`, read as
//! [`Value::Empty`] (the v5 reader's zero-byte `[]`). Referenced objects live in the hidden `#refs#` group.
//!
//! What a v7.3 file cannot say, [`Value`] gets by rule: each array's storage type is its class's own (a v7.3 file
//! never narrows storage), and a char's storage is `miUINT16` (HDF5 holds its UTF-16 code units as `uint16`).
//! Complex, sparse, object, function-handle and `MATLAB_object_decode` values are refused as
//! [`Mat73Error::Unsupported`].
//!
//! [`Mat73File::struct_array`] streams a struct array element by element: the field references are read once, and
//! each element's values only when it is asked for, so memory stays bounded by one element.
//!
//! # Examples
//!
//! ```
//! use std::io::Cursor;
//!
//! use the_adapter::mat::{Char, Dims, Struct, Value};
//! use the_adapter::mat73::Mat73File;
//! use the_adapter::mat73::testing::{WriteOptions, write_mat73};
//!
//! let trials = Value::Struct(Struct {
//!   dims: Dims::row(2),
//!   fields: vec!["content".into()],
//!   values: vec![Value::Char(Char::from_text("first")), Value::Char(Char::from_text("second"))],
//! });
//! let bytes = write_mat73(&[("trials", &trials)], WriteOptions::default())?;
//!
//! let mut file = Mat73File::open(Cursor::new(bytes))?;
//! assert_eq!(file.list()?, ["trials"]);
//! let mut array = file.struct_array("trials")?.expect("the file holds it");
//! assert_eq!(array.dims().as_slice(), &[1, 2]);
//! let mut texts = Vec::new();
//! while let Some(element) = array.next_element()? {
//!   texts.push(element.get("content").and_then(Value::as_char).map(Char::text));
//! }
//! assert_eq!(texts, [Some("first".to_owned()), Some("second".to_owned())]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#[cfg(feature = "testing")]
pub mod testing;

use std::io::{Read, Seek};
use std::sync::Arc;

use crate::hdf5::{Attribute, Dataset, Dtype, Hdf5Error, Hdf5File, Object, ObjectKind};
use crate::mat::Value;
use crate::mat::{Cell, Char, Data, DataType, Dims, Logical, MAX_DEPTH, Numeric, NumericClass, Struct, StructElement};

/// The text every v7.3 header starts with.
pub const MAGIC: &str = "MATLAB 7.3 MAT-file";

/// The class MATLAB gives a value never assigned (a struct field left unset): the v5 reader's zero-byte `[]`.
pub const CANONICAL_EMPTY: &str = "canonical empty";

/// What went wrong reading a MAT v7.3 file.
#[derive(Debug, thiserror::Error)]
pub enum Mat73Error {
  /// The HDF5 layer failed.
  #[error(transparent)]
  Hdf5(#[from] Hdf5Error),
  /// The file is HDF5 but its header is not a MAT v7.3 header.
  #[error("not a MAT v7.3 file: header {header:?}")]
  NotMat73 {
    /// The header's first characters.
    header: String,
  },
  /// A value this reader does not decode (complex, sparse, an object, a function handle).
  #[error("unsupported MATLAB value at {path}: {what}")]
  Unsupported {
    /// The MATLAB path, such as `sentenceData(3).word(2).rawEEG{1}`.
    path: String,
    /// What it is.
    what: String,
  },
  /// A value whose HDF5 objects do not hold together as MATLAB writes them.
  #[error("malformed MATLAB value at {path}: {what}")]
  Malformed {
    /// The MATLAB path.
    path: String,
    /// What is wrong.
    what: String,
  },
}

impl Mat73Error {
  /// Prefixes the path of a value-level error with `segment` (`name`, `(3)`, `.field`, `{2}`), as it bubbles up.
  fn within(mut self, segment: &str) -> Self {
    if let Self::Unsupported { path, .. } | Self::Malformed { path, .. } = &mut self {
      path.insert_str(0, segment);
    }

    self
  }
}

/// A result of the MAT v7.3 reader.
pub type Result<T> = std::result::Result<T, Mat73Error>;

/// A [`Mat73Error::Malformed`] at an empty path (filled in as the error bubbles up).
fn malformed(what: impl Into<String>) -> Mat73Error {
  Mat73Error::Malformed {
    path: String::new(),
    what: what.into(),
  }
}

/// A [`Mat73Error::Unsupported`] at an empty path.
fn unsupported(what: impl Into<String>) -> Mat73Error {
  Mat73Error::Unsupported {
    path: String::new(),
    what: what.into(),
  }
}

/// An open MAT v7.3 file.
pub struct Mat73File<R> {
  /// The HDF5 layer.
  h5: Hdf5File<R>,
  /// The header text, trailing spaces and NULs removed.
  header: String,
  /// Values left to decode before the file is refused as forged.
  budget: u64,
}

// References may share objects (every unset field points at one `canonical empty`), so a forged file could make a few
// objects decode as exponentially many values; real ones decode under one value per 1,000 bytes (812,502 leaf and cell values in
// the 1.09 GB resultsYDR_TSR.mat), so one per 16 bytes, at least a million, refuses only forgeries.
/// The values a file of `len` bytes may decode.
fn budget(len: u64) -> u64 {
  (len / 16).max(1 << 20)
}

impl<R: Read + Seek> Mat73File<R> {
  /// Opens a MAT v7.3 file and checks its header.
  ///
  /// # Errors
  ///
  /// [`Mat73Error::Hdf5`] if it is not a readable HDF5 file, [`Mat73Error::NotMat73`] if its header does not start
  /// with [`MAGIC`].
  pub fn open(source: R) -> Result<Self> {
    Self::open_with(source, false)
  }

  /// Opens a MAT v7.3 file as [`Mat73File::open`] does, choosing whether the source is read in order.
  ///
  /// # Arguments
  ///
  /// * `source` - The file.
  /// * `in_order` - As for [`Hdf5File::open_with`]: `true` when the source fingerprints the bytes it reads in order
  ///   (pass [`crate::Source::is_hashing`]), `false` to read only what the parse needs. The values are the same.
  ///
  /// # Errors
  ///
  /// As [`Mat73File::open`].
  pub fn open_with(source: R, in_order: bool) -> Result<Self> {
    let mut h5 = Hdf5File::open_with(source, in_order)?;
    let block = h5.user_block()?;
    let text = &block[..block.len().min(116)];
    let header = String::from_utf8_lossy(text).trim_end_matches(['\0', ' ']).to_owned();

    if !header.starts_with(MAGIC) {
      return Err(Mat73Error::NotMat73 {
        header: header.chars().take(40).collect(),
      });
    }

    let budget = budget(h5.len());

    Ok(Self { h5, header, budget })
  }

  /// The file's length in bytes.
  #[must_use]
  pub fn len(&self) -> u64 {
    self.h5.len()
  }

  /// Whether the file is empty (it never is: an empty file has no header).
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.h5.is_empty()
  }

  /// The header text (platform, creation date).
  #[must_use]
  pub fn header(&self) -> &str {
    &self.header
  }

  /// The variables, in name order: the root group's members, without MATLAB's hidden `#refs#` and `#subsystem#`.
  ///
  /// # Errors
  ///
  /// [`Mat73Error::Hdf5`] if the root group cannot be read.
  pub fn list(&mut self) -> Result<Vec<String>> {
    Ok(
      self
        .root_members()?
        .into_iter()
        .map(|(name, _)| name)
        .filter(|name| !name.starts_with('#'))
        .collect(),
    )
  }

  /// The root group's members.
  fn root_members(&mut self) -> Result<Vec<(String, u64)>> {
    let root = self.h5.object(self.h5.root())?;

    let ObjectKind::Group(group) = root.kind else {
      return Err(malformed("the root is not a group"));
    };

    Ok(self.h5.members(&group)?)
  }

  /// The address of variable `name`, if the file has it.
  fn variable(&mut self, name: &str) -> Result<Option<u64>> {
    Ok(
      self
        .root_members()?
        .into_iter()
        .find(|(n, _)| n == name)
        .map(|(_, a)| a),
    )
  }

  /// Reads variable `name` whole, or `None` if the file has no such variable.
  ///
  /// # Errors
  ///
  /// As [`Mat73File::struct_array`], for any value inside it.
  pub fn read(&mut self, name: &str) -> Result<Option<Value>> {
    let Some(address) = self.variable(name)? else {
      return Ok(None);
    };

    self.value(address, 0).map(Some).map_err(|e| e.within(name))
  }

  /// Opens variable `name` as a struct array to stream element by element, or `None` if the file has no such
  /// variable. A `1 x 1` struct is a one-element array.
  ///
  /// # Errors
  ///
  /// [`Mat73Error::Malformed`] if the variable is not a struct, and any error of its HDF5 objects.
  pub fn struct_array(&mut self, name: &str) -> Result<Option<StructArray<'_, R>>> {
    let Some(address) = self.variable(name)? else {
      return Ok(None);
    };

    let object = self.h5.object(address)?;

    if class(&object) != Some(Class::Struct) || !matches!(object.kind, ObjectKind::Group(_)) {
      return Err(malformed("not a struct").within(name));
    }

    let layout = self.struct_layout(&object).map_err(|e| e.within(name))?;

    Ok(Some(StructArray {
      file: self,
      name: name.to_owned(),
      layout,
      next: 0,
    }))
  }

  /// Decodes the object at `address` into a value, `depth` levels below a variable.
  fn value(&mut self, address: u64, depth: usize) -> Result<Value> {
    if depth > MAX_DEPTH {
      return Err(malformed(format!("nested deeper than {MAX_DEPTH} levels")));
    }

    self.budget = self
      .budget
      .checked_sub(1)
      .ok_or_else(|| malformed("more values than a file of this size could hold (shared references?)"))?;

    let object = self.h5.object(address)?;
    let class = class(&object).ok_or_else(|| malformed("no MATLAB_class attribute"))?;

    for refused in ["MATLAB_sparse", "MATLAB_object_decode"] {
      if object.attribute(refused).is_some() {
        return Err(unsupported(format!("a {} value marked {refused}", class_name(&object))));
      }
    }

    match &object.kind {
      ObjectKind::Group(_) if class == Class::Struct => {
        let layout = self.struct_layout(&object)?;
        let mut values = Vec::with_capacity(layout.len() * layout.fields.len());

        for element in 0..layout.len() {
          values.extend(self.element(&layout, element, depth)?);
        }

        Ok(Value::Struct(Struct {
          dims: layout.dims,
          fields: layout.fields.to_vec(),
          values,
        }))
      }
      ObjectKind::Group(_) => Err(unsupported(format!("a group of class {}", class_name(&object)))),
      ObjectKind::Dataset(dataset) => self.dataset(&object, dataset, class, depth),
    }
  }

  /// Decodes a dataset of class `class`.
  fn dataset(&mut self, object: &Object, dataset: &Dataset, class: Class, depth: usize) -> Result<Value> {
    let empty = object
      .attribute("MATLAB_empty")
      .and_then(Attribute::integer)
      .is_some_and(|e| e != 0);

    if class == Class::CanonicalEmpty {
      return if empty {
        Ok(Value::Empty)
      } else {
        Err(malformed("a canonical empty not marked MATLAB_empty"))
      };
    }

    if empty {
      let data = self.h5.read(dataset)?;
      return empty_value(class, object, &data);
    }

    let dims = matlab_dims(&dataset.space.shape)?;

    match class {
      Class::Char => {
        let units = match dataset.dtype {
          Dtype::Int { size: 2, .. } => self.h5.read_as::<u16>(dataset)?,
          Dtype::Int { size: 1, .. } => self.h5.read(dataset)?.into_iter().map(u16::from).collect(),
          ref other => return Err(malformed(format!("a char of HDF5 type {other:?}"))),
        };

        Ok(Value::Char(Char {
          dims,
          storage: DataType::UInt16,
          units,
        }))
      }
      Class::Logical => {
        if !matches!(dataset.dtype, Dtype::Int { size: 1, .. }) {
          return Err(malformed(format!("a logical of HDF5 type {:?}", dataset.dtype)));
        }

        Ok(Value::Logical(Logical {
          dims,
          storage: DataType::UInt8,
          data: self.h5.read(dataset)?.into_iter().map(|b| b != 0).collect(),
        }))
      }
      Class::Cell => {
        if !matches!(dataset.dtype, Dtype::Reference { .. }) {
          return Err(malformed(format!("a cell of HDF5 type {:?}", dataset.dtype)));
        }

        let refs = self.references(dataset, object.address)?;
        let mut items = Vec::with_capacity(refs.len());

        for (index, address) in refs.into_iter().enumerate() {
          items.push(
            self
              .value(address, depth + 1)
              .map_err(|e| e.within(&format!("{{{}}}", index + 1)))?,
          );
        }

        Ok(Value::Cell(Cell { dims, items }))
      }
      Class::Numeric(class) => {
        if matches!(
          dataset.dtype,
          Dtype::VarLen { .. } | Dtype::String { .. } | Dtype::Reference { .. }
        ) {
          return Err(unsupported(format!(
            "a {} of HDF5 type {:?} (complex?)",
            class.name(),
            dataset.dtype
          )));
        }

        let real = self.numeric(class, dataset)?;

        Ok(Value::Numeric(Numeric::new(dims, real)))
      }
      Class::Struct | Class::Other | Class::CanonicalEmpty => Err(unsupported(format!("class {}", class_name(object)))),
    }
  }

  /// The object addresses a reference dataset holds, decoded straight from its data when references are 8 bytes.
  fn references(&mut self, dataset: &Dataset, at: u64) -> Result<Vec<u64>> {
    if self.h5.address_size() == 8 && dataset.dtype.size(8) == 8 {
      return Ok(self.h5.read_as::<u64>(dataset)?);
    }

    let data = self.h5.read(dataset)?;

    Ok(self.h5.references(&data, at)?)
  }

  /// Decodes the data of `dataset` as values of `class`, whose own HDF5 type it must have.
  fn numeric(&mut self, class: NumericClass, dataset: &Dataset) -> Result<Data> {
    let expected = match class {
      NumericClass::Double => Dtype::Float { size: 8 },
      NumericClass::Single => Dtype::Float { size: 4 },
      NumericClass::Int8 => Dtype::Int { size: 1, signed: true },
      NumericClass::UInt8 => Dtype::Int { size: 1, signed: false },
      NumericClass::Int16 => Dtype::Int { size: 2, signed: true },
      NumericClass::UInt16 => Dtype::Int { size: 2, signed: false },
      NumericClass::Int32 => Dtype::Int { size: 4, signed: true },
      NumericClass::UInt32 => Dtype::Int { size: 4, signed: false },
      NumericClass::Int64 => Dtype::Int { size: 8, signed: true },
      NumericClass::UInt64 => Dtype::Int { size: 8, signed: false },
    };

    if dataset.dtype != expected {
      return Err(malformed(format!(
        "a {} stored as HDF5 {:?}",
        class.name(),
        dataset.dtype
      )));
    }

    let h5 = &mut self.h5;

    Ok(match class {
      NumericClass::Double => Data::F64(h5.read_as(dataset)?),
      NumericClass::Single => Data::F32(h5.read_as(dataset)?),
      NumericClass::Int8 => Data::I8(h5.read_as(dataset)?),
      NumericClass::UInt8 => Data::U8(h5.read_as(dataset)?),
      NumericClass::Int16 => Data::I16(h5.read_as(dataset)?),
      NumericClass::UInt16 => Data::U16(h5.read_as(dataset)?),
      NumericClass::Int32 => Data::I32(h5.read_as(dataset)?),
      NumericClass::UInt32 => Data::U32(h5.read_as(dataset)?),
      NumericClass::Int64 => Data::I64(h5.read_as(dataset)?),
      NumericClass::UInt64 => Data::U64(h5.read_as(dataset)?),
    })
  }

  /// The dims, field names and per-field element references of the struct group `object`.
  fn struct_layout(&mut self, object: &Object) -> Result<StructLayout> {
    let ObjectKind::Group(group) = &object.kind else {
      return Err(malformed("a struct that is not a group"));
    };

    let fields: Vec<String> = match object.attribute("MATLAB_fields") {
      Some(attribute) => self
        .h5
        .sequences(attribute)?
        .into_iter()
        .map(|name| String::from_utf8_lossy(&name).into_owned())
        .collect(),
      None => Vec::new(),
    };

    let members = self.h5.members(group)?;

    if members.len() != fields.len() {
      return Err(malformed(format!(
        "{} members for the {} fields of MATLAB_fields",
        members.len(),
        fields.len()
      )));
    }

    // A struct array stores every field as a dataset of references (no MATLAB_class); a 1 x 1 struct its values.
    let mut addresses = Vec::with_capacity(fields.len());
    let mut arrays = Vec::new();

    for field in &fields {
      let address = members
        .iter()
        .find(|(name, _)| name == field)
        .map(|&(_, a)| a)
        .ok_or_else(|| malformed(format!("field {field} has no member")))?;

      let member = self.h5.object(address)?;

      if let (None, ObjectKind::Dataset(dataset)) = (class_bytes(&member), &member.kind)
        && matches!(dataset.dtype, Dtype::Reference { .. })
      {
        let refs = self.references(dataset, address)?;
        arrays.push((matlab_dims(&dataset.space.shape)?, refs));
      }

      addresses.push(address);
    }

    if arrays.is_empty() {
      return Ok(StructLayout {
        dims: Dims::new(&[1, 1]),
        fields: fields.into(),
        refs: addresses.into_iter().map(|a| vec![a]).collect(),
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
      fields: fields.into(),
      refs: arrays.into_iter().map(|(_, r)| r).collect(),
    })
  }

  /// The values of element `element` of a struct, in field order.
  fn element(&mut self, layout: &StructLayout, element: usize, depth: usize) -> Result<Vec<Value>> {
    let mut values = Vec::with_capacity(layout.fields.len());

    for (field, refs) in layout.fields.iter().zip(&layout.refs) {
      let address = refs[element];

      let value = self
        .value(address, depth + 1)
        .map_err(|e| e.within(&format!(".{field}")))?;

      values.push(value);
    }

    Ok(values)
  }
}

/// A struct's shape, field names and, per field, each element's object address.
struct StructLayout {
  /// The struct's MATLAB dims.
  dims: Dims,
  /// Field names, in MATLAB order.
  fields: Arc<[String]>,
  /// Per field, the address of each element's value, column-major.
  refs: Vec<Vec<u64>>,
}

impl StructLayout {
  /// Elements.
  fn len(&self) -> usize {
    self.dims.numel()
  }
}

/// A struct array read element by element; see [`Mat73File::struct_array`].
pub struct StructArray<'a, R> {
  /// The file.
  file: &'a mut Mat73File<R>,
  /// The variable's name, for errors.
  name: String,
  /// Its layout.
  layout: StructLayout,
  /// The next element.
  next: usize,
}

impl<R: Read + Seek> StructArray<'_, R> {
  /// The array's MATLAB dims.
  #[must_use]
  pub fn dims(&self) -> &Dims {
    &self.layout.dims
  }

  /// The field names, in MATLAB order.
  #[must_use]
  pub fn fields(&self) -> &[String] {
    &self.layout.fields
  }

  /// The next element (column-major), or `None` after the last.
  ///
  /// # Errors
  ///
  /// Any error decoding one of its values, its MATLAB path naming the element (`sentenceData(3).word`).
  pub fn next_element(&mut self) -> Result<Option<StructElement>> {
    if self.next >= self.layout.len() {
      return Ok(None);
    }

    let index = self.next;
    self.next += 1;

    let values = self
      .file
      .element(&self.layout, index, 0)
      .map_err(|e| e.within(&format!("{}({})", self.name, index + 1)))?;

    Ok(Some(StructElement::new(index, Arc::clone(&self.layout.fields), values)))
  }
}

/// A `MATLAB_class`, as this reader tells classes apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
  /// `struct`.
  Struct,
  /// `cell`.
  Cell,
  /// `char`.
  Char,
  /// `logical`.
  Logical,
  /// A numeric class (`double` .. `uint64`).
  Numeric(NumericClass),
  /// [`CANONICAL_EMPTY`].
  CanonicalEmpty,
  /// Any other class (`function_handle`, an object's class name, ...), refused where it is decoded.
  Other,
}

impl Class {
  /// The class named `name` (the attribute's bytes, trailing NULs and spaces removed).
  fn from_name(name: &[u8]) -> Self {
    match name {
      b"struct" => Self::Struct,
      b"cell" => Self::Cell,
      b"char" => Self::Char,
      b"logical" => Self::Logical,
      b"double" => Self::Numeric(NumericClass::Double),
      b"single" => Self::Numeric(NumericClass::Single),
      b"int8" => Self::Numeric(NumericClass::Int8),
      b"uint8" => Self::Numeric(NumericClass::UInt8),
      b"int16" => Self::Numeric(NumericClass::Int16),
      b"uint16" => Self::Numeric(NumericClass::UInt16),
      b"int32" => Self::Numeric(NumericClass::Int32),
      b"uint32" => Self::Numeric(NumericClass::UInt32),
      b"int64" => Self::Numeric(NumericClass::Int64),
      b"uint64" => Self::Numeric(NumericClass::UInt64),
      name if name == CANONICAL_EMPTY.as_bytes() => Self::CanonicalEmpty,
      _ => Self::Other,
    }
  }
}

/// The bytes of an object's `MATLAB_class`, if it has one (a string attribute).
fn class_bytes(object: &Object) -> Option<&[u8]> {
  object.attribute("MATLAB_class").and_then(Attribute::text_bytes)
}

/// The `MATLAB_class` of an object, if it has one, without allocating.
fn class(object: &Object) -> Option<Class> {
  class_bytes(object).map(Class::from_name)
}

/// The `MATLAB_class` of an object as text, for an error message.
fn class_name(object: &Object) -> String {
  object
    .attribute("MATLAB_class")
    .and_then(Attribute::text)
    .unwrap_or_default()
}

/// MATLAB dims from an HDF5 shape: reversed, at least two (a scalar dataspace is `1 x 1`).
fn matlab_dims(shape: &[u64]) -> Result<Dims> {
  let convert = |d: u64| u32::try_from(d).map_err(|_| malformed(format!("dimension {d} exceeds MATLAB's")));

  // Almost every array has two or three dims: decoded on the stack, as `Dims` keeps up to four inline.
  if shape.len() <= 4 {
    let mut dims = [1_u32; 4];

    for (slot, &d) in dims.iter_mut().zip(shape.iter().rev()) {
      *slot = convert(d)?;
    }

    return Ok(Dims::new(&dims[..shape.len().max(2)]));
  }

  let dims: Vec<u32> = shape.iter().rev().map(|&d| convert(d)).collect::<Result<_>>()?;

  Ok(Dims::new(&dims))
}

/// An empty value of class `class` (of `object`) whose dataset holds its MATLAB dims (as unsigned integers, in MATLAB
/// order).
fn empty_value(class: Class, object: &Object, data: &[u8]) -> Result<Value> {
  let dims: Vec<u32> = data
    .as_chunks::<8>()
    .0
    .iter()
    .map(|&b| u32::try_from(u64::from_le_bytes(b)))
    .collect::<std::result::Result<_, _>>()
    .map_err(|_| malformed("an empty array's dims exceed MATLAB's"))?;

  if dims.len() < 2 || !data.len().is_multiple_of(8) || dims.iter().all(|&d| d > 0) {
    return Err(malformed(format!("an empty array with dims {dims:?}")));
  }

  let dims = Dims::new(&dims);

  Ok(match class {
    Class::Char => Value::Char(Char {
      dims,
      storage: DataType::UInt16,
      units: Vec::new(),
    }),
    Class::Logical => Value::Logical(Logical {
      dims,
      storage: DataType::UInt8,
      data: Vec::new(),
    }),
    Class::Cell => Value::Cell(Cell {
      dims,
      items: Vec::new(),
    }),
    Class::Struct => Value::Struct(Struct {
      dims,
      fields: Vec::new(),
      values: Vec::new(),
    }),
    Class::Numeric(class) => Value::Numeric(Numeric::new(dims, empty_data(class))),
    Class::CanonicalEmpty | Class::Other => return Err(unsupported(format!("class {}", class_name(object)))),
  })
}

/// No values of `class`.
fn empty_data(class: NumericClass) -> Data {
  match class {
    NumericClass::Double => Data::F64(Vec::new()),
    NumericClass::Single => Data::F32(Vec::new()),
    NumericClass::Int8 => Data::I8(Vec::new()),
    NumericClass::UInt8 => Data::U8(Vec::new()),
    NumericClass::Int16 => Data::I16(Vec::new()),
    NumericClass::UInt16 => Data::U16(Vec::new()),
    NumericClass::Int32 => Data::I32(Vec::new()),
    NumericClass::UInt32 => Data::U32(Vec::new()),
    NumericClass::Int64 => Data::I64(Vec::new()),
    NumericClass::UInt64 => Data::U64(Vec::new()),
  }
}
