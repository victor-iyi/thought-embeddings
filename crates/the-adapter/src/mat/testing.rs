//! A MAT v5 writer for building test files, including deliberately malformed ones.
//!
//! It writes every layout the reader accepts: either byte order, compressed or plain elements, small data elements,
//! narrow storage types and every char encoding, as recorded in each [`Value`]. It checks nothing a reader would
//! refuse (dims that disagree with the data, say), so tests can write broken files on purpose.
//!
//! Behind the `testing` feature, meant for dev-dependencies only, so no producer's build carries it.
//!
//! # Examples
//!
//! ```
//! use std::io::Cursor;
//!
//! use the_adapter::mat::testing::{WriteOptions, write_mat};
//! use the_adapter::mat::{ByteOrder, Data, DataType, Dims, MatFile, Numeric, Value};
//!
//! // A double array stored as miUINT8, big-endian and uncompressed, as an old MATLAB might write it.
//! let value = Value::Numeric(Numeric {
//!   dims: Dims::row(2),
//!   storage: DataType::UInt8,
//!   real: Data::F64(vec![1.0, 200.0]),
//!   imag: None,
//! });
//! let options = WriteOptions { order: ByteOrder::Big, compress: false, small_elements: true };
//! let bytes = write_mat(&[("v", &value)], options)?;
//!
//! let mut file = MatFile::from_reader(Cursor::new(bytes))?;
//! assert_eq!(file.next_variable()?.expect("one variable").read()?, value);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::io::Write as _;

use flate2::Compression;
use flate2::write::ZlibEncoder;

use super::stream::Element;
use super::types::{ArrayClass, ArrayFlags, ByteOrder, DataType, Dims, NumericClass};
use super::value::{Data, Value};

/// How to lay out a file; the default is MATLAB's own: little-endian, compressed, small elements packed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteOptions {
  /// Byte order of every number.
  pub order: ByteOrder,
  /// Wrap each top-level variable in a `miCOMPRESSED` element.
  pub compress: bool,
  /// Pack payloads of at most 4 bytes into their tags, as MATLAB does.
  pub small_elements: bool,
}

impl Default for WriteOptions {
  fn default() -> Self {
    Self {
      order: ByteOrder::Little,
      compress: true,
      small_elements: true,
    }
  }
}

/// A value the writer cannot encode as its storage type says.
///
/// # Examples
///
/// ```
/// use the_adapter::mat::DataType;
/// use the_adapter::mat::testing::EncodeError;
///
/// let error = EncodeError::BadStorage(DataType::Utf8);
/// assert_eq!(error.to_string(), "storage type miUTF8 cannot hold this array");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EncodeError {
  /// A value does not fit the storage type exactly.
  #[error("class {class} data does not fit storage type {storage}")]
  NotRepresentable {
    /// The class.
    class: NumericClass,
    /// The storage type.
    storage: DataType,
  },
  /// A storage type that cannot hold this kind of array.
  #[error("storage type {0} cannot hold this array")]
  BadStorage(DataType),
  /// An element longer than a 32-bit length field.
  #[error("element longer than 4 GiB")]
  TooLarge,
}

/// The 128-byte file header for byte order `order`, with a descriptive text naming this writer.
#[must_use]
pub fn header(order: ByteOrder) -> Vec<u8> {
  let mut bytes = format!("MATLAB 5.0 MAT-file, Platform: the-ingest testing, byte order {order:?}").into_bytes();
  bytes.resize(116, b' ');
  bytes.extend_from_slice(&[0; 8]);

  bytes.extend_from_slice(&match order {
    ByteOrder::Little => [0x00, 0x01],
    ByteOrder::Big => [0x01, 0x00],
  });

  bytes.extend_from_slice(match order {
    ByteOrder::Little => b"IM",
    ByteOrder::Big => b"MI",
  });

  bytes
}

/// A complete file holding `variables`, as `(name, value)` pairs in file order.
///
/// # Errors
///
/// As [`variable_element`], for any of `variables`.
pub fn write_mat(variables: &[(&str, &Value)], options: WriteOptions) -> Result<Vec<u8>, EncodeError> {
  let mut bytes = header(options.order);

  for (name, value) in variables {
    bytes.extend(variable_element(name, value, options)?);
  }

  Ok(bytes)
}

/// One top-level element: a `miMATRIX`, wrapped in `miCOMPRESSED` when `options.compress` is set.
///
/// # Errors
///
/// As [`matrix_element`]; [`EncodeError::TooLarge`] if the compressed element exceeds 4 GiB.
pub fn variable_element(name: &str, value: &Value, options: WriteOptions) -> Result<Vec<u8>, EncodeError> {
  let element = matrix_element(name, value, options)?;

  if options.compress {
    compressed_element(&element, options.order)
  } else {
    Ok(element)
  }
}

/// An uncompressed `miMATRIX` element, tag included.
///
/// # Errors
///
/// [`EncodeError::NotRepresentable`] or [`EncodeError::BadStorage`] if `options` asks for a storage type
/// the data does not fit, and [`EncodeError::TooLarge`] for an element longer than 4 GiB.
pub fn matrix_element(name: &str, value: &Value, options: WriteOptions) -> Result<Vec<u8>, EncodeError> {
  let mut encoder = Encoder {
    bytes: Vec::new(),
    options,
  };

  encoder.matrix(name, value)?;

  Ok(encoder.bytes)
}

/// Wraps an element in a `miCOMPRESSED` element.
///
/// # Errors
///
/// [`EncodeError::TooLarge`] if the compressed element exceeds 4 GiB.
pub fn compressed_element(element: &[u8], order: ByteOrder) -> Result<Vec<u8>, EncodeError> {
  let mut zlib = ZlibEncoder::new(Vec::new(), Compression::default());
  // Writing to a Vec cannot fail.
  let compressed = zlib.write_all(element).and_then(|()| zlib.finish()).unwrap_or_default();
  let len = u32::try_from(compressed.len()).map_err(|_| EncodeError::TooLarge)?;
  let mut bytes = Vec::with_capacity(compressed.len() + 8);
  bytes.extend_from_slice(&order.u32_bytes(DataType::Compressed.code()));
  bytes.extend_from_slice(&order.u32_bytes(len));
  bytes.extend_from_slice(&compressed);

  Ok(bytes)
}

/// A `miMATRIX` element of `depth` nested `1x1` cells around an empty array, built without recursion.
///
/// A depth far beyond [`crate::mat::MAX_DEPTH`] (100 000, say) is how tests check the reader refuses a depth bomb
/// without overflowing its stack.
#[must_use]
pub fn nested_cells(depth: u32, order: ByteOrder) -> Vec<u8> {
  // Each level adds a tag (8), array flags (16), 1x1 dims (16) and an empty name (8): 48 bytes.
  let word = |bytes: &mut Vec<u8>, value: u32| bytes.extend_from_slice(&order.u32_bytes(value));
  let mut bytes = Vec::with_capacity(48 * depth as usize + 8);

  for level in (1..=depth).rev() {
    word(&mut bytes, DataType::Matrix.code());
    word(&mut bytes, 48 * level);

    for value in [DataType::UInt32.code(), 8, u32::from(ArrayClass::Cell.code()), 0] {
      word(&mut bytes, value);
    }

    for value in [DataType::Int32.code(), 8, 1, 1, DataType::Int8.code(), 0] {
      word(&mut bytes, value);
    }
  }

  word(&mut bytes, DataType::Matrix.code());
  word(&mut bytes, 0);

  bytes
}

/// Writes elements into a byte buffer in the layout `options` asks for.
struct Encoder {
  /// The bytes written so far.
  bytes: Vec<u8>,
  /// The layout.
  options: WriteOptions,
}

impl Encoder {
  /// Appends `value` in the file's byte order.
  fn word(&mut self, value: u32) {
    self.bytes.extend_from_slice(&self.options.order.u32_bytes(value));
  }

  /// Writes a data element whose payload is already in file byte order.
  fn element(&mut self, dtype: DataType, payload: &[u8]) -> Result<(), EncodeError> {
    let len = u32::try_from(payload.len()).map_err(|_| EncodeError::TooLarge)?;

    if self.options.small_elements && len <= 4 && len > 0 {
      self.word(len << 16 | dtype.code());
      self.bytes.extend_from_slice(payload);
      self.bytes.resize(self.bytes.len() + (4 - payload.len()), 0);
    } else {
      self.word(dtype.code());
      self.word(len);
      self.bytes.extend_from_slice(payload);
      self.bytes.resize(self.bytes.len().next_multiple_of(8), 0);
    }

    Ok(())
  }

  /// Writes a data element of type `dtype` holding `values`, swapped to the file's byte order.
  fn values<T: Element>(&mut self, dtype: DataType, values: &[T]) -> Result<(), EncodeError> {
    if self.options.order == ByteOrder::NATIVE {
      self.element(dtype, bytemuck::cast_slice(values))
    } else {
      let swapped: Vec<T> = values.iter().map(|v| v.swap()).collect();
      self.element(dtype, bytemuck::cast_slice(&swapped))
    }
  }

  /// Writes `data` as storage type `storage`, converting each value exactly.
  fn data(&mut self, storage: DataType, data: &Data) -> Result<(), EncodeError> {
    let class = data.class();
    let target = storage.numeric_class().ok_or(EncodeError::BadStorage(storage))?;

    let data = data
      .clone()
      .into_class(target)
      .ok_or(EncodeError::NotRepresentable { class, storage })?;

    match &data {
      Data::F64(v) => self.values(storage, v),
      Data::F32(v) => self.values(storage, v),
      Data::I8(v) => self.values(storage, v),
      Data::U8(v) => self.values(storage, v),
      Data::I16(v) => self.values(storage, v),
      Data::U16(v) => self.values(storage, v),
      Data::I32(v) => self.values(storage, v),
      Data::U32(v) => self.values(storage, v),
      Data::I64(v) => self.values(storage, v),
      Data::U64(v) => self.values(storage, v),
    }
  }

  /// Writes `value` as an `miMATRIX` element named `name`: a zero-byte element for [`Value::Empty`].
  fn matrix(&mut self, name: &str, value: &Value) -> Result<(), EncodeError> {
    self.word(DataType::Matrix.code());

    let len_at = self.bytes.len();
    self.word(0);

    let Some(class) = value.class() else {
      return Ok(());
    };

    let start = self.bytes.len();

    let flags = match value {
      Value::Numeric(n) => ArrayFlags {
        complex: n.imag.is_some(),
        ..ArrayFlags::default()
      },
      Value::Logical(_) => ArrayFlags {
        logical: true,
        ..ArrayFlags::default()
      },
      _ => ArrayFlags::default(),
    };

    let word = u32::from(class.code()) | u32::from(flags.to_byte()) << 8;
    // Array flags are always a full 8-byte element.
    self.word(DataType::UInt32.code());
    self.word(8);
    self.word(word);
    self.word(0);

    let dims = value.dims().cloned().unwrap_or_else(|| Dims::new(&[0, 0]));

    #[expect(
      clippy::cast_possible_wrap,
      reason = "deliberately unchecked: tests write out-of-range dimensions to exercise the reader's checks"
    )]
    let dims: Vec<i32> = dims.iter().map(|&d| d as i32).collect();

    self.values(DataType::Int32, &dims)?;
    self.element(DataType::Int8, name.as_bytes())?;
    self.body(value)?;

    let len = u32::try_from(self.bytes.len() - start).map_err(|_| EncodeError::TooLarge)?;
    self.bytes[len_at..len_at + 4].copy_from_slice(&self.options.order.u32_bytes(len));

    Ok(())
  }

  /// Writes the payload of `value`, after its flags, dims and name.
  fn body(&mut self, value: &Value) -> Result<(), EncodeError> {
    match value {
      Value::Empty => Ok(()),
      Value::Numeric(numeric) => {
        self.data(numeric.storage, &numeric.real)?;

        if let Some((storage, imag)) = &numeric.imag {
          self.data(*storage, imag)?;
        }

        Ok(())
      }
      Value::Logical(logical) => {
        let data = Data::U8(logical.data.iter().map(|&b| u8::from(b)).collect());
        self.data(logical.storage, &data)
      }
      Value::Char(char) => match char.storage {
        DataType::Utf8 => self.element(DataType::Utf8, String::from_utf16_lossy(&char.units).as_bytes()),
        DataType::Utf16 | DataType::UInt16 => self.values(char.storage, &char.units),
        DataType::Utf32 => {
          let points: Vec<u32> = char::decode_utf16(char.units.iter().copied())
            .map(|c| u32::from(c.unwrap_or('\u{FFFD}')))
            .collect();

          self.values(DataType::Utf32, &points)
        }
        DataType::UInt8 | DataType::Int8 => {
          let bytes: Option<Vec<u8>> = char.units.iter().map(|&u| u8::try_from(u).ok()).collect();
          self.element(char.storage, &bytes.ok_or(EncodeError::BadStorage(char.storage))?)
        }
        other => Err(EncodeError::BadStorage(other)),
      },
      Value::Cell(cell) => cell.items.iter().try_for_each(|item| self.matrix("", item)),
      Value::Struct(record) => {
        let width = record.fields.iter().map(String::len).max().unwrap_or(0) + 1;

        self.values(
          DataType::Int32,
          &[i32::try_from(width).map_err(|_| EncodeError::TooLarge)?],
        )?;

        let mut names = Vec::new();

        for field in &record.fields {
          names.extend_from_slice(field.as_bytes());
          names.resize(names.len() + (width - field.len()), 0);
        }

        self.element(DataType::Int8, &names)?;

        record.values.iter().try_for_each(|item| self.matrix("", item))
      }
    }
  }
}
