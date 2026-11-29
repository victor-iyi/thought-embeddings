//! Values typed in the stubs by a hint Rust's own types cannot spell: a tuple or a dict of a named class, a
//! `TypedDict` the package declares, or a JSON tree.

use std::convert::Infallible;
use std::marker::PhantomData;

use pyo3::inspect::PyStaticExpr;
use pyo3::prelude::*;

/// The type hint of a [`Typed`] value.
pub(crate) trait Hint {
  /// The hint, as it is written in the stubs.
  const TYPE: PyStaticExpr;
}

/// A Python object returned under the type hint `H`.
pub(crate) struct Typed<'py, H>(Bound<'py, PyAny>, PhantomData<H>);

impl<'py, H: Hint> Typed<'py, H> {
  /// Marks `value` as the type `H` names.
  pub(crate) fn new(value: Bound<'py, PyAny>) -> Self {
    Self(value, PhantomData)
  }
}

impl<'py, H: Hint> IntoPyObject<'py> for Typed<'py, H> {
  type Target = PyAny;
  type Output = Bound<'py, PyAny>;
  type Error = Infallible;

  const OUTPUT_TYPE: PyStaticExpr = H::TYPE;

  fn into_pyobject(self, _: Python<'py>) -> Result<Self::Output, Self::Error> {
    Ok(self.0)
  }
}

/// A Python argument taken under the type hint `H`: read as it is, typed in the stubs as `H` names.
///
/// # Examples
///
/// Shown in use by `train.Recipe.from_dict`, whose argument is a `Given<JsonObjectHint>`.
pub(crate) struct Given<'py, H>(pub(crate) Bound<'py, PyAny>, PhantomData<H>);

impl<'a, 'py, H: Hint> FromPyObject<'a, 'py> for Given<'py, H> {
  type Error = std::convert::Infallible;

  const INPUT_TYPE: PyStaticExpr = H::TYPE;

  fn extract(obj: Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
    Ok(Self(obj.to_owned(), PhantomData))
  }
}

/// Declares the hint `tuple[$element, ...]` as the type `$name`, `$element` being a [`PyStaticExpr`].
macro_rules! tuple_hint {
  ($name:ident, $element:expr) => {
    #[doc = concat!("`tuple[", stringify!($element), ", ...]`, in a type hint.")]
    pub(crate) struct $name;

    impl $crate::view::Hint for $name {
      const TYPE: ::pyo3::inspect::PyStaticExpr = ::pyo3::inspect::PyStaticExpr::Subscript {
        value: &::pyo3::inspect::PyStaticExpr::Name { id: "tuple" },
        slice: &::pyo3::inspect::PyStaticExpr::Tuple {
          elts: &[
            $element,
            ::pyo3::inspect::PyStaticExpr::Constant {
              value: ::pyo3::inspect::PyStaticConstant::Ellipsis,
            },
          ],
        },
      };
    }
  };
}

/// Declares the hint `dict[str, $element]` as the type `$name`, `$element` being a [`PyStaticExpr`].
macro_rules! dict_hint {
  ($name:ident, $element:expr) => {
    #[doc = concat!("`dict[str, ", stringify!($element), "]`, in a type hint.")]
    pub(crate) struct $name;

    impl $crate::view::Hint for $name {
      const TYPE: ::pyo3::inspect::PyStaticExpr = ::pyo3::inspect::PyStaticExpr::Subscript {
        value: &::pyo3::inspect::PyStaticExpr::Name { id: "dict" },
        slice: &::pyo3::inspect::PyStaticExpr::Tuple {
          elts: &[::pyo3::inspect::PyStaticExpr::Name { id: "str" }, $element],
        },
      };
    }
  };
}

/// Declares the hint of the `TypedDict` `$class`, declared by the package module `$module`, as the type `$name`; and
/// `list[$class]` as the type `$list`, when one is named.
///
/// The class is written once, in Python beside the code that reads the record; the stubs import it from there.
macro_rules! record_hint {
  ($name:ident, $module:literal, $class:literal) => {
    #[doc = concat!("`", $module, ".", $class, "`, in a type hint.")]
    pub(crate) struct $name;

    impl $crate::view::Hint for $name {
      const TYPE: ::pyo3::inspect::PyStaticExpr = ::pyo3::inspect::PyStaticExpr::Attribute {
        value: &::pyo3::inspect::PyStaticExpr::Name { id: $module },
        attr: $class,
      };
    }
  };
  ($name:ident, $list:ident, $module:literal, $class:literal) => {
    $crate::view::record_hint!($name, $module, $class);

    #[doc = concat!("`list[", $module, ".", $class, "]`, in a type hint.")]
    pub(crate) struct $list;

    impl $crate::view::Hint for $list {
      const TYPE: ::pyo3::inspect::PyStaticExpr = ::pyo3::inspect::PyStaticExpr::Subscript {
        value: &::pyo3::inspect::PyStaticExpr::Name { id: "list" },
        slice: &<$name as $crate::view::Hint>::TYPE,
      };
    }
  };
}

pub(crate) use {dict_hint, record_hint, tuple_hint};

record_hint!(JsonHint, "thought_embeddings.store", "Json");

/// `dict[str, thought_embeddings.store.Json]`, in a type hint: a JSON object whose keys are open.
pub(crate) struct JsonObjectHint;

impl Hint for JsonObjectHint {
  const TYPE: PyStaticExpr = PyStaticExpr::Subscript {
    value: &PyStaticExpr::Name { id: "dict" },
    slice: &PyStaticExpr::Tuple {
      elts: &[PyStaticExpr::Name { id: "str" }, JsonHint::TYPE],
    },
  };
}

/// `collections.abc.Mapping[str, thought_embeddings.store.Json]`, in a type hint: a JSON object a caller passes in.
pub(crate) struct JsonMappingHint;

impl Hint for JsonMappingHint {
  const TYPE: PyStaticExpr = PyStaticExpr::Subscript {
    value: &PyStaticExpr::Attribute {
      value: &PyStaticExpr::Name { id: "collections.abc" },
      attr: "Mapping",
    },
    slice: &PyStaticExpr::Tuple {
      elts: &[PyStaticExpr::Name { id: "str" }, JsonHint::TYPE],
    },
  };
}
