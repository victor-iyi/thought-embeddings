//! Decoding one object into a [`Value`]: a struct, a cell, or a numeric, char or logical dataset.

use std::io::{Read, Seek};

use super::class::{Class, class, class_name};
use super::error::{Result, malformed, unsupported};
use super::file::Mat73File;
use crate::hdf5::{Attribute, Dataset, Dtype, Object, ObjectKind};
use crate::mat::{Cell, Char, Data, DataType, Dims, Logical, MAX_DEPTH, Numeric, NumericClass, Struct, Value};

/// The [`Data`] of a numeric class, from an expression that yields the `Vec` of that class's element type.
macro_rules! data_of {
  ($class:expr, $values:expr) => {
    match $class {
      NumericClass::Double => Data::F64($values),
      NumericClass::Single => Data::F32($values),
      NumericClass::Int8 => Data::I8($values),
      NumericClass::UInt8 => Data::U8($values),
      NumericClass::Int16 => Data::I16($values),
      NumericClass::UInt16 => Data::U16($values),
      NumericClass::Int32 => Data::I32($values),
      NumericClass::UInt32 => Data::U32($values),
      NumericClass::Int64 => Data::I64($values),
      NumericClass::UInt64 => Data::U64($values),
    }
  };
}

/// The HDF5 type a dataset of numeric class `class` has: a v7.3 file stores every class as itself.
fn dtype_of(class: NumericClass) -> Dtype {
  match class {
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
  }
}

impl<R: Read + Seek> Mat73File<R> {
  /// Decodes the object at `address` into a value, `depth` levels below a variable.
  pub(super) fn value(&mut self, address: u64, depth: usize) -> Result<Value> {
    self.charge(depth)?;

    // Every value never assigned refers to the one `canonical empty` object: once decoded, it is known by its
    // address and its header is not read again.
    if self.canonical_empty == Some(address) {
      return Ok(Value::Empty);
    }

    let object = self.h5.object(address)?;

    self.decode(&object, depth)
  }

  /// Decodes `object`, whose header the caller has read already, into a value, `depth` levels below a variable.
  pub(super) fn value_of(&mut self, object: &Object, depth: usize) -> Result<Value> {
    self.charge(depth)?;

    self.decode(object, depth)
  }

  /// Counts one value against the file's budget and checks it is not nested too deep.
  fn charge(&mut self, depth: usize) -> Result<()> {
    if depth > MAX_DEPTH {
      return Err(malformed(format!("nested deeper than {MAX_DEPTH} levels")));
    }

    self.budget = self
      .budget
      .checked_sub(1)
      .ok_or_else(|| malformed("more values than a file of this size could hold (shared references?)"))?;

    Ok(())
  }

  /// Decodes `object` into a value, `depth` levels below a variable.
  fn decode(&mut self, object: &Object, depth: usize) -> Result<Value> {
    let class = class(object).ok_or_else(|| malformed("no MATLAB_class attribute"))?;

    for refused in ["MATLAB_sparse", "MATLAB_object_decode"] {
      if object.attribute(refused).is_some() {
        return Err(unsupported(format!("a {} value marked {refused}", class_name(object))));
      }
    }

    match &object.kind {
      ObjectKind::Group(_) if class == Class::Struct => {
        let layout = self.struct_layout(object)?;
        let mut values = Vec::with_capacity(layout.len() * layout.fields.len());

        for element in 0..layout.len() {
          values.extend(self.element(&layout.fields, &layout.members, element, depth)?);
        }

        Ok(Value::Struct(Struct {
          dims: layout.dims,
          fields: layout.fields,
          values,
        }))
      }
      ObjectKind::Group(_) => Err(unsupported(format!("a group of class {}", class_name(object)))),
      ObjectKind::Dataset(dataset) => self.dataset(object, dataset, class, depth),
    }
  }

  /// Decodes a dataset of class `class`.
  fn dataset(&mut self, object: &Object, dataset: &Dataset, class: Class, depth: usize) -> Result<Value> {
    let empty = object
      .attribute("MATLAB_empty")
      .and_then(Attribute::integer)
      .is_some_and(|e| e != 0);

    if class == Class::CanonicalEmpty {
      if !empty {
        return Err(malformed("a canonical empty not marked MATLAB_empty"));
      }

      self.canonical_empty = Some(object.address);

      return Ok(Value::Empty);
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
          // The v5 reader refuses any byte but 0 and 1, so the same data is an error in both formats.
          data: Data::U8(self.h5.read(dataset)?)
            .to_logical()
            .ok_or_else(|| malformed("a logical holding a value other than 0 or 1"))?,
        }))
      }
      Class::Cell => {
        if !matches!(dataset.dtype, Dtype::Reference { .. }) {
          return Err(malformed(format!("a cell of HDF5 type {:?}", dataset.dtype)));
        }

        let refs = self.h5.read_references(dataset)?;
        let mut items = Vec::with_capacity(refs.len());

        // One after another: every item is read through the one reader this file has.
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

  /// Decodes the data of `dataset` as values of `class`, whose own HDF5 type it must have.
  fn numeric(&mut self, class: NumericClass, dataset: &Dataset) -> Result<Data> {
    if dataset.dtype != dtype_of(class) {
      return Err(malformed(format!(
        "a {} stored as HDF5 {:?}",
        class.name(),
        dataset.dtype
      )));
    }

    Ok(data_of!(class, self.h5.read_as(dataset)?))
  }
}

/// MATLAB dims from an HDF5 shape: reversed, at least two (a scalar dataspace is `1 x 1`).
pub(super) fn matlab_dims(shape: &[u64]) -> Result<Dims> {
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

/// An empty value of class `class` (of `object`), whose dataset `data` holds its MATLAB dims.
///
/// The dims are unsigned integers, in MATLAB order.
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
    Class::Numeric(class) => Value::Numeric(Numeric::new(dims, data_of!(class, Vec::new()))),
    Class::CanonicalEmpty | Class::Other => return Err(unsupported(format!("class {}", class_name(object)))),
  })
}
