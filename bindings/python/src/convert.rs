//! Rust values as plain Python objects: serde records as `dict`/`list` trees, and values as Python spells them.
//!
//! The Rust crates already define the shape of every record they return (a source index, a fetch summary, a MAT
//! schema), so the bindings serialise it with serde and hand Python the tree, rather than mirroring each struct as a
//! class that would have to be kept in step. [`plain`] builds the Python objects straight from the serde calls.

use std::borrow::Cow;
use std::convert::Infallible;
use std::fmt::{self, Display};

use pyo3::BoundObject as _;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};
use serde::Serialize;
use serde::ser::{
  Error as _, Impossible, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant, SerializeTuple,
  SerializeTupleStruct, SerializeTupleVariant, Serializer,
};
use serde_json::Value;

use crate::store::to_py;

// A `RawValue` reaches a serializer as a struct and a field of this name: it must equal `serde_json`'s private token.
/// The name `serde_json` gives the struct (and its field) that a raw JSON value serialises as.
const RAW_VALUE_TOKEN: &str = "$serde_json::private::RawValue";

/// Why a conversion stopped: serde's own complaint, or Python refusing to build an object.
#[derive(Debug)]
enum ConvertError {
  /// The value cannot be serialised; the text is serde's message.
  Serde(String),
  /// Python raised while an object was built (in practice only `MemoryError`).
  Python(PyErr),
}

impl Display for ConvertError {
  fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Serde(message) => out.write_str(message),
      Self::Python(error) => Display::fmt(error, out),
    }
  }
}

impl std::error::Error for ConvertError {}

impl serde::ser::Error for ConvertError {
  fn custom<T: Display>(message: T) -> Self {
    Self::Serde(message.to_string())
  }
}

impl From<PyErr> for ConvertError {
  fn from(error: PyErr) -> Self {
    Self::Python(error)
  }
}

impl From<Infallible> for ConvertError {
  fn from(never: Infallible) -> Self {
    match never {}
  }
}

impl From<ConvertError> for PyErr {
  fn from(error: ConvertError) -> Self {
    match error {
      ConvertError::Serde(message) => to_py(message),
      ConvertError::Python(error) => error,
    }
  }
}

/// `value` as `None`, `bool`, `int`, `float`, `str`, `list` and `dict` objects, built as it serialises.
///
/// Keys of every `dict` come sorted, a repeated key keeps its last value, and a number that is not finite is `None`.
///
/// # Errors
///
/// A `StoreError` carrying the serialiser's message if the value cannot be serialised; any `PyErr` Python raises
/// while building an object (in practice only `MemoryError`) comes back as it is.
pub(crate) fn plain<'py>(py: Python<'py>, value: &impl Serialize) -> PyResult<Bound<'py, PyAny>> {
  value.serialize(ToPython { py }).map_err(PyErr::from)
}

/// A serde serializer whose output is the Python object.
#[derive(Clone, Copy)]
struct ToPython<'py> {
  /// The interpreter the objects belong to.
  py: Python<'py>,
}

impl<'py> ToPython<'py> {
  /// Any value PyO3 can convert, as an object.
  fn object<T>(self, value: T) -> Result<Bound<'py, PyAny>, ConvertError>
  where
    T: IntoPyObject<'py>,
    T::Error: Into<PyErr>,
  {
    match value.into_pyobject(self.py) {
      Ok(object) => Ok(object.into_bound().into_any()),
      Err(error) => Err(ConvertError::Python(error.into())),
    }
  }

  /// `None`.
  fn none(self) -> Bound<'py, PyAny> {
    self.py.None().into_bound(self.py)
  }

  /// `{variant: inner}`.
  fn tagged(self, variant: &'static str, inner: Bound<'py, PyAny>) -> Result<Bound<'py, PyAny>, ConvertError> {
    let dict = PyDict::new(self.py);

    dict.set_item(PyString::intern(self.py, variant), inner)?;

    Ok(dict.into_any())
  }
}

impl<'py> Serializer for ToPython<'py> {
  type Ok = Bound<'py, PyAny>;
  type Error = ConvertError;
  type SerializeSeq = Items<'py>;
  type SerializeTuple = Items<'py>;
  type SerializeTupleStruct = Items<'py>;
  type SerializeTupleVariant = VariantItems<'py>;
  type SerializeMap = Entries<'py>;
  type SerializeStruct = Fields<'py>;
  type SerializeStructVariant = Entries<'py>;

  fn serialize_bool(self, value: bool) -> Result<Self::Ok, Self::Error> {
    self.object(value)
  }

  fn serialize_i8(self, value: i8) -> Result<Self::Ok, Self::Error> {
    self.object(i64::from(value))
  }

  fn serialize_i16(self, value: i16) -> Result<Self::Ok, Self::Error> {
    self.object(i64::from(value))
  }

  fn serialize_i32(self, value: i32) -> Result<Self::Ok, Self::Error> {
    self.object(i64::from(value))
  }

  fn serialize_i64(self, value: i64) -> Result<Self::Ok, Self::Error> {
    self.object(value)
  }

  fn serialize_i128(self, value: i128) -> Result<Self::Ok, Self::Error> {
    if let Ok(value) = u64::try_from(value) {
      self.object(value)
    } else if let Ok(value) = i64::try_from(value) {
      self.object(value)
    } else {
      Err(ConvertError::Serde(NUMBER_OUT_OF_RANGE.to_owned()))
    }
  }

  fn serialize_u8(self, value: u8) -> Result<Self::Ok, Self::Error> {
    self.object(u64::from(value))
  }

  fn serialize_u16(self, value: u16) -> Result<Self::Ok, Self::Error> {
    self.object(u64::from(value))
  }

  fn serialize_u32(self, value: u32) -> Result<Self::Ok, Self::Error> {
    self.object(u64::from(value))
  }

  fn serialize_u64(self, value: u64) -> Result<Self::Ok, Self::Error> {
    self.object(value)
  }

  fn serialize_u128(self, value: u128) -> Result<Self::Ok, Self::Error> {
    match u64::try_from(value) {
      Ok(value) => self.object(value),
      Err(_) => Err(ConvertError::Serde(NUMBER_OUT_OF_RANGE.to_owned())),
    }
  }

  fn serialize_f32(self, value: f32) -> Result<Self::Ok, Self::Error> {
    self.serialize_f64(f64::from(value))
  }

  fn serialize_f64(self, value: f64) -> Result<Self::Ok, Self::Error> {
    // JSON has no spelling for NaN or infinity, so neither has the record.
    if value.is_finite() {
      self.object(value)
    } else {
      Ok(self.none())
    }
  }

  fn serialize_char(self, value: char) -> Result<Self::Ok, Self::Error> {
    let mut buffer = [0_u8; 4];

    self.object(&*value.encode_utf8(&mut buffer))
  }

  fn serialize_str(self, value: &str) -> Result<Self::Ok, Self::Error> {
    self.object(value)
  }

  fn serialize_bytes(self, value: &[u8]) -> Result<Self::Ok, Self::Error> {
    Ok(PyList::new(self.py, value.iter().copied())?.into_any())
  }

  fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
    Ok(self.none())
  }

  fn serialize_some<T>(self, value: &T) -> Result<Self::Ok, Self::Error>
  where
    T: ?Sized + Serialize,
  {
    value.serialize(self)
  }

  fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
    Ok(self.none())
  }

  fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
    Ok(self.none())
  }

  fn serialize_unit_variant(
    self,
    _name: &'static str,
    _index: u32,
    variant: &'static str,
  ) -> Result<Self::Ok, Self::Error> {
    self.object(variant)
  }

  fn serialize_newtype_struct<T>(self, _name: &'static str, value: &T) -> Result<Self::Ok, Self::Error>
  where
    T: ?Sized + Serialize,
  {
    value.serialize(self)
  }

  fn serialize_newtype_variant<T>(
    self,
    _name: &'static str,
    _index: u32,
    variant: &'static str,
    value: &T,
  ) -> Result<Self::Ok, Self::Error>
  where
    T: ?Sized + Serialize,
  {
    self.tagged(variant, value.serialize(self)?)
  }

  fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
    Ok(Items::new(self, len.unwrap_or(0)))
  }

  fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, Self::Error> {
    Ok(Items::new(self, len))
  }

  fn serialize_tuple_struct(self, _name: &'static str, len: usize) -> Result<Self::SerializeTupleStruct, Self::Error> {
    Ok(Items::new(self, len))
  }

  fn serialize_tuple_variant(
    self,
    _name: &'static str,
    _index: u32,
    variant: &'static str,
    len: usize,
  ) -> Result<Self::SerializeTupleVariant, Self::Error> {
    Ok(VariantItems {
      variant,
      items: Items::new(self, len),
    })
  }

  fn serialize_map(self, len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
    Ok(Entries::new(self, len.unwrap_or(0), None))
  }

  fn serialize_struct(self, name: &'static str, len: usize) -> Result<Self::SerializeStruct, Self::Error> {
    if name == RAW_VALUE_TOKEN {
      Ok(Fields::Raw { to: self, parsed: None })
    } else {
      Ok(Fields::Entries(Entries::new(self, len, None)))
    }
  }

  fn serialize_struct_variant(
    self,
    _name: &'static str,
    _index: u32,
    variant: &'static str,
    len: usize,
  ) -> Result<Self::SerializeStructVariant, Self::Error> {
    Ok(Entries::new(self, len, Some(variant)))
  }
}

/// The message `serde_json` gives an integer wider than 64 bits.
const NUMBER_OUT_OF_RANGE: &str = "number out of range";

/// The message `serde_json` gives a map key that is not text or a number.
const KEY_MUST_BE_A_STRING: &str = "key must be a string";

/// The message `serde_json` gives a float key that is NaN or infinite.
const FLOAT_KEY_MUST_BE_FINITE: &str = "float key must be finite (got NaN or +/-inf)";

/// The items of a list while its elements arrive.
struct Items<'py> {
  /// Where the elements are built.
  to: ToPython<'py>,
  /// The elements so far, in order.
  items: Vec<Bound<'py, PyAny>>,
}

impl<'py> Items<'py> {
  /// An empty list expecting `len` elements.
  fn new(to: ToPython<'py>, len: usize) -> Self {
    Self {
      to,
      items: Vec::with_capacity(len),
    }
  }

  /// Adds one element.
  fn push<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), ConvertError> {
    self.items.push(value.serialize(self.to)?);

    Ok(())
  }

  /// The finished `list`.
  fn finish(self) -> Result<Bound<'py, PyAny>, ConvertError> {
    Ok(PyList::new(self.to.py, self.items)?.into_any())
  }
}

impl<'py> SerializeSeq for Items<'py> {
  type Ok = Bound<'py, PyAny>;
  type Error = ConvertError;

  fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), ConvertError> {
    self.push(value)
  }

  fn end(self) -> Result<Self::Ok, ConvertError> {
    self.finish()
  }
}

impl<'py> SerializeTuple for Items<'py> {
  type Ok = Bound<'py, PyAny>;
  type Error = ConvertError;

  fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), ConvertError> {
    self.push(value)
  }

  fn end(self) -> Result<Self::Ok, ConvertError> {
    self.finish()
  }
}

impl<'py> SerializeTupleStruct for Items<'py> {
  type Ok = Bound<'py, PyAny>;
  type Error = ConvertError;

  fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), ConvertError> {
    self.push(value)
  }

  fn end(self) -> Result<Self::Ok, ConvertError> {
    self.finish()
  }
}

/// The items of a tuple variant, which ends as `{variant: [items]}`.
struct VariantItems<'py> {
  /// The variant's name.
  variant: &'static str,
  /// The items so far.
  items: Items<'py>,
}

impl<'py> SerializeTupleVariant for VariantItems<'py> {
  type Ok = Bound<'py, PyAny>;
  type Error = ConvertError;

  fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), ConvertError> {
    self.items.push(value)
  }

  fn end(self) -> Result<Self::Ok, ConvertError> {
    let to = self.items.to;

    to.tagged(self.variant, self.items.finish()?)
  }
}

/// The entries of a `dict` while they arrive; a struct variant ends as `{variant: {entries}}`.
struct Entries<'py> {
  /// Where the values are built.
  to: ToPython<'py>,
  /// Key and value of each entry, in arrival order.
  pairs: Vec<(Cow<'static, str>, Bound<'py, PyAny>)>,
  /// A key that has arrived and waits for its value.
  pending: Option<String>,
  /// The variant to wrap the finished `dict` in, for a struct variant.
  variant: Option<&'static str>,
}

impl<'py> Entries<'py> {
  /// No entries yet, expecting `len`.
  fn new(to: ToPython<'py>, len: usize, variant: Option<&'static str>) -> Self {
    Self {
      to,
      pairs: Vec::with_capacity(len),
      pending: None,
      variant,
    }
  }

  /// Adds the entry of a struct field, whose name is a constant.
  fn field<T: ?Sized + Serialize>(&mut self, key: &'static str, value: &T) -> Result<(), ConvertError> {
    self.pairs.push((Cow::Borrowed(key), value.serialize(self.to)?));

    Ok(())
  }

  /// The finished `dict`: keys ascending, a repeated key holding its last value in the place of its first.
  fn finish(mut self) -> Result<Bound<'py, PyAny>, ConvertError> {
    let py = self.to.py;

    if !self.pairs.is_sorted_by(|a, b| a.0 <= b.0) {
      self.pairs.sort_by(|a, b| a.0.cmp(&b.0));
    }

    let dict = PyDict::new(py);

    for (key, value) in self.pairs {
      match key {
        Cow::Borrowed(name) => dict.set_item(PyString::intern(py, name), value)?,
        Cow::Owned(name) => dict.set_item(name, value)?,
      }
    }

    match self.variant {
      Some(variant) => self.to.tagged(variant, dict.into_any()),
      None => Ok(dict.into_any()),
    }
  }
}

impl<'py> SerializeMap for Entries<'py> {
  type Ok = Bound<'py, PyAny>;
  type Error = ConvertError;

  fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), ConvertError> {
    self.pending = Some(key.serialize(MapKey)?);

    Ok(())
  }

  fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), ConvertError> {
    let Some(key) = self.pending.take() else {
      return Err(ConvertError::custom("serialize_value called before serialize_key"));
    };

    self.pairs.push((Cow::Owned(key), value.serialize(self.to)?));

    Ok(())
  }

  fn end(self) -> Result<Self::Ok, ConvertError> {
    self.finish()
  }
}

impl<'py> SerializeStructVariant for Entries<'py> {
  type Ok = Bound<'py, PyAny>;
  type Error = ConvertError;

  fn serialize_field<T: ?Sized + Serialize>(&mut self, key: &'static str, value: &T) -> Result<(), ConvertError> {
    self.field(key, value)
  }

  fn end(self) -> Result<Self::Ok, ConvertError> {
    self.finish()
  }
}

/// A struct while its fields arrive: an ordinary one, or the single field of a raw JSON value.
enum Fields<'py> {
  /// An ordinary struct.
  Entries(Entries<'py>),
  /// A raw JSON value: its text arrives as one field and is parsed.
  Raw {
    /// Where the parsed value is built.
    to: ToPython<'py>,
    /// The parsed value, once the field has arrived.
    parsed: Option<Bound<'py, PyAny>>,
  },
}

impl<'py> SerializeStruct for Fields<'py> {
  type Ok = Bound<'py, PyAny>;
  type Error = ConvertError;

  fn serialize_field<T: ?Sized + Serialize>(&mut self, key: &'static str, value: &T) -> Result<(), ConvertError> {
    match self {
      Self::Entries(entries) => entries.field(key, value),
      Self::Raw { to, parsed } => {
        if key != RAW_VALUE_TOKEN {
          return Err(ConvertError::Serde(EXPECTED_VALUE.to_owned()));
        }

        // The one `Value` this path builds: from the raw text, which has no tree to borrow.
        let text: String = value.serialize(*to)?.extract()?;
        let tree = serde_json::from_str::<Value>(&text).map_err(|error| ConvertError::Serde(error.to_string()))?;

        *parsed = Some(to_python(to.py, &tree)?);

        Ok(())
      }
    }
  }

  fn end(self) -> Result<Self::Ok, ConvertError> {
    match self {
      Self::Entries(entries) => entries.finish(),
      Self::Raw { parsed, .. } => parsed.ok_or_else(|| ConvertError::Serde(EXPECTED_VALUE.to_owned())),
    }
  }
}

/// The message `serde_json` gives a raw value that did not arrive as its one text field.
const EXPECTED_VALUE: &str = "expected value";

/// A map key as text, the way `serde_json` writes one: text as it is, a number or `bool` as its digits or word.
struct MapKey;

/// The `Serializer` methods that write a key as its `Display` text.
macro_rules! key_as_text {
  ($($method:ident($type:ty)),* $(,)?) => {
    $(
      fn $method(self, value: $type) -> Result<String, ConvertError> {
        Ok(value.to_string())
      }
    )*
  };
}

/// The `Serializer` methods that refuse a key, whatever it holds.
macro_rules! key_refused {
  ($($method:ident($($argument:ident: $type:ty),*) -> $output:ty),* $(,)?) => {
    $(
      fn $method(self, $($argument: $type),*) -> Result<$output, ConvertError> {
        Err(not_a_string())
      }
    )*
  };
}

impl Serializer for MapKey {
  type Ok = String;
  type Error = ConvertError;
  type SerializeSeq = Impossible<String, ConvertError>;
  type SerializeTuple = Impossible<String, ConvertError>;
  type SerializeTupleStruct = Impossible<String, ConvertError>;
  type SerializeTupleVariant = Impossible<String, ConvertError>;
  type SerializeMap = Impossible<String, ConvertError>;
  type SerializeStruct = Impossible<String, ConvertError>;
  type SerializeStructVariant = Impossible<String, ConvertError>;

  key_as_text! {
    serialize_i8(i8), serialize_i16(i16), serialize_i32(i32), serialize_i64(i64), serialize_i128(i128),
    serialize_u8(u8), serialize_u16(u16), serialize_u32(u32), serialize_u64(u64), serialize_u128(u128),
    serialize_char(char), serialize_str(&str),
  }

  key_refused! {
    serialize_bytes(_value: &[u8]) -> String,
    serialize_none() -> String,
    serialize_unit() -> String,
    serialize_unit_struct(_name: &'static str) -> String,
    serialize_seq(_len: Option<usize>) -> Self::SerializeSeq,
    serialize_tuple(_len: usize) -> Self::SerializeTuple,
    serialize_tuple_struct(_name: &'static str, _len: usize) -> Self::SerializeTupleStruct,
    serialize_tuple_variant(_name: &'static str, _index: u32, _variant: &'static str, _len: usize)
      -> Self::SerializeTupleVariant,
    serialize_map(_len: Option<usize>) -> Self::SerializeMap,
    serialize_struct(_name: &'static str, _len: usize) -> Self::SerializeStruct,
    serialize_struct_variant(_name: &'static str, _index: u32, _variant: &'static str, _len: usize)
      -> Self::SerializeStructVariant,
  }

  fn serialize_bool(self, value: bool) -> Result<String, ConvertError> {
    Ok(if value { "true" } else { "false" }.to_owned())
  }

  fn serialize_f32(self, value: f32) -> Result<String, ConvertError> {
    float_key(&value, value.is_finite())
  }

  fn serialize_f64(self, value: f64) -> Result<String, ConvertError> {
    float_key(&value, value.is_finite())
  }

  fn serialize_some<T>(self, _value: &T) -> Result<String, ConvertError>
  where
    T: ?Sized + Serialize,
  {
    Err(not_a_string())
  }

  fn serialize_unit_variant(
    self,
    _name: &'static str,
    _index: u32,
    variant: &'static str,
  ) -> Result<String, ConvertError> {
    Ok(variant.to_owned())
  }

  fn serialize_newtype_struct<T>(self, _name: &'static str, value: &T) -> Result<String, ConvertError>
  where
    T: ?Sized + Serialize,
  {
    value.serialize(self)
  }

  fn serialize_newtype_variant<T>(
    self,
    _name: &'static str,
    _index: u32,
    _variant: &'static str,
    _value: &T,
  ) -> Result<String, ConvertError>
  where
    T: ?Sized + Serialize,
  {
    Err(not_a_string())
  }
}

/// The refusal of a key that is not text or a number.
fn not_a_string() -> ConvertError {
  ConvertError::Serde(KEY_MUST_BE_A_STRING.to_owned())
}

/// A float as the text `serde_json` writes it; NaN and infinity cannot be a key.
fn float_key<F: Serialize>(value: &F, finite: bool) -> Result<String, ConvertError> {
  if finite {
    serde_json::to_string(value).map_err(|error| ConvertError::Serde(error.to_string()))
  } else {
    Err(ConvertError::Serde(FLOAT_KEY_MUST_BE_FINITE.to_owned()))
  }
}

/// Converts a JSON value to `None`, `bool`, `int`, `float`, `str`, `list` or `dict`, recursively.
///
/// Integers stay exact: an unsigned value above `i64::MAX` (a 64-bit content id, say) becomes the same Python `int`,
/// never a float. Object keys arrive sorted, as `serde_json` stores them.
///
/// # Errors
///
/// Any `PyErr` Python raises while building a `list` or `dict` (in practice only `MemoryError`).
pub(crate) fn to_python<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
  Ok(match value {
    Value::Null => py.None().into_bound(py),
    Value::Bool(flag) => flag.into_pyobject(py)?.to_owned().into_any(),
    Value::Number(number) => {
      if let Some(n) = number.as_u64() {
        n.into_pyobject(py)?.into_any()
      } else if let Some(n) = number.as_i64() {
        n.into_pyobject(py)?.into_any()
      } else {
        // serde_json holds only finite floats, so a number that is neither integer is always an `f64`.
        number.as_f64().unwrap_or(f64::NAN).into_pyobject(py)?.into_any()
      }
    }
    Value::String(text) => text.into_pyobject(py)?.into_any(),
    Value::Array(items) => {
      let list = PyList::empty(py);

      for item in items {
        list.append(to_python(py, item)?)?;
      }

      list.into_any()
    }
    Value::Object(entries) => {
      let dict = PyDict::new(py);

      for (name, item) in entries {
        dict.set_item(name, to_python(py, item)?)?;
      }

      dict.into_any()
    }
  })
}

/// `repr(value)` as Python computes it, for `__repr__` methods that must quote the way Python does.
///
/// Rust's `{:?}` quotes strings with `"` and prints `true`; Python's `repr` quotes with `'` (switching to `"` when the
/// text holds a `'`) and prints `True`, so a `__repr__` built from it reads as Python. `value` is anything PyO3 can
/// convert, such as `&str`, `bool` or `&Path`.
///
/// # Errors
///
/// The conversion's error, or whatever the object's own `__repr__` raises.
pub(crate) fn repr<'py, T>(py: Python<'py>, value: T) -> PyResult<String>
where
  T: IntoPyObject<'py>,
{
  let object = value.into_pyobject(py).map_err(Into::into)?.into_bound().into_any();

  Ok(object.repr()?.to_string())
}
