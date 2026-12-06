//! The sequence, map and struct states of the serializer, while their elements arrive.
//!
//! # Examples
//!
//! Shown in use by `tests/package/test_convert.py::test_every_dict_has_string_keys_in_sorted_order`.

use std::borrow::Cow;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};
use serde::Serialize;
use serde::ser::Error as _;
use serde::ser::{
  SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant, SerializeTuple, SerializeTupleStruct,
  SerializeTupleVariant,
};
use serde_json::Value;

use super::error::ConvertError;
use super::key::MapKey;
use super::serializer::{RAW_VALUE_TOKEN, ToPython};
use super::value::to_python;

/// The items of a list while its elements arrive.
pub(super) struct Items<'py> {
  /// Where the elements are built.
  to: ToPython<'py>,
  /// The elements so far, in order.
  items: Vec<Bound<'py, PyAny>>,
}

impl<'py> Items<'py> {
  /// An empty list expecting `len` elements.
  pub(super) fn new(to: ToPython<'py>, len: usize) -> Self {
    Self {
      to,
      items: Vec::with_capacity(len),
    }
  }

  /// Adds one element.
  pub(super) fn push<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), ConvertError> {
    self.items.push(value.serialize(self.to)?);

    Ok(())
  }

  /// The finished `list`.
  pub(super) fn finish(self) -> Result<Bound<'py, PyAny>, ConvertError> {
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
pub(super) struct VariantItems<'py> {
  /// The variant's name.
  pub(super) variant: &'static str,
  /// The items so far.
  pub(super) items: Items<'py>,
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
pub(super) struct Entries<'py> {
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
  pub(super) fn new(to: ToPython<'py>, len: usize, variant: Option<&'static str>) -> Self {
    Self {
      to,
      pairs: Vec::with_capacity(len),
      pending: None,
      variant,
    }
  }

  /// Adds the entry of a struct field, whose name is a constant.
  pub(super) fn field<T: ?Sized + Serialize>(&mut self, key: &'static str, value: &T) -> Result<(), ConvertError> {
    self.pairs.push((Cow::Borrowed(key), value.serialize(self.to)?));

    Ok(())
  }

  /// The finished `dict`: keys ascending, a repeated key holding its last value in the place of its first.
  pub(super) fn finish(mut self) -> Result<Bound<'py, PyAny>, ConvertError> {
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
pub(super) enum Fields<'py> {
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
