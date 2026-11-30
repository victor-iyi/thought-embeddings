//! Closed sets of names at the Python boundary: one argument and return type for each, typed in the stubs by an alias
//! the stubs declare once (`type Backend = Literal['flex', ...]`), and the `CHOICES` table that lists them.
//!
//! A closed set is a Rust enum with `#[derive(Closed)]`. [`choices!`] gives it its Python alias and the native module
//! that declares it; then a `#[pyfunction]` takes or returns [`Choice<T>`] and the stubs name the alias, so neither a
//! `typing.Literal[...]` written by hand nor a parser of its own can drift from the enum. A module declares the alias
//! itself with `#[pymodule_export] const Backend: Alias<Backend> = Alias::NEW;`: at run time a `typing.TypeAliasType`,
//! in the stubs (rewritten by `the-stub-gen`) `type Backend = Literal[...]`.

use std::convert::Infallible;
use std::marker::PhantomData;

use pyo3::exceptions::PyValueError;
use pyo3::inspect::{PyStaticConstant, PyStaticExpr};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyList, PyString, PyTuple};
use the::store::Closed;

/// `typing.Literal`, the subscripted name of every alias.
pub(crate) const TYPING_LITERAL: PyStaticExpr = PyStaticExpr::Attribute {
  value: &PyStaticExpr::Name { id: "typing" },
  attr: "Literal",
};

/// `typing.TypeAliasType`: what an [`Alias`] export is in the introspection data, which `the-stub-gen` rewrites into
/// a `type` statement.
pub(crate) const TYPE_ALIAS: PyStaticExpr = PyStaticExpr::Attribute {
  value: &PyStaticExpr::Name { id: "typing" },
  attr: "TypeAliasType",
};

/// A closed set of names with a Python alias: what [`choices!`] gives an enum.
pub(crate) trait PyChoice: Closed {
  /// The native module that declares the alias, from the introspection root: `_native.compute`.
  const MODULE: &'static str;
  /// The alias's name in that module: `Backend`.
  const ALIAS: &'static str;
  /// The alias, as an argument or a return value names it in the stubs.
  const HINT: PyStaticExpr = PyStaticExpr::Attribute {
    value: &PyStaticExpr::Name { id: Self::MODULE },
    attr: Self::ALIAS,
  };
  /// `typing.Literal[...]` of every name, in declaration order: what the alias stands for.
  const LITERAL: PyStaticExpr;
}

/// Every name of `names` as a `str` constant of a type hint, in order.
pub(crate) const fn literal_elements<const N: usize>(names: [&'static str; N]) -> [PyStaticExpr; N] {
  let mut elements = [PyStaticExpr::Constant {
    value: PyStaticConstant::None,
  }; N];

  let mut at = 0;

  while at < N {
    elements[at] = PyStaticExpr::Constant {
      value: PyStaticConstant::Str(names[at]),
    };
    at += 1;
  }

  elements
}

/// Gives each enum its Python alias, the native module that declares it, and lists them all in [`CHOICES`].
///
/// One entry per enum: `module { Alias = path::to::Enum, ... }`, `module` being the native submodule (`_native`
/// itself for the root).
macro_rules! choices {
  ($($module:ident { $($alias:ident = $ty:ty),+ $(,)? })+) => {
    $($(
      impl $crate::choice::PyChoice for $ty {
        const MODULE: &'static str = $crate::choice::module_path!($module);
        const ALIAS: &'static str = stringify!($alias);
        const LITERAL: ::pyo3::inspect::PyStaticExpr = {
          const ELEMENTS: &[::pyo3::inspect::PyStaticExpr] = &$crate::choice::literal_elements(<$ty>::NAMES);

          // One name stays bare, so it reads `Literal['all']` rather than a one-tuple.
          match ELEMENTS {
            [one] => ::pyo3::inspect::PyStaticExpr::Subscript {
              value: &$crate::choice::TYPING_LITERAL,
              slice: one,
            },
            _ => ::pyo3::inspect::PyStaticExpr::Subscript {
              value: &$crate::choice::TYPING_LITERAL,
              slice: &::pyo3::inspect::PyStaticExpr::Tuple { elts: ELEMENTS },
            },
          }
        };
      }
    )+)+

    /// Every closed set with a Python alias: `(module, alias, names)`, the module dotted from the native module.
    pub(crate) const CHOICES: [(&str, &str, &[&str]); [$($(stringify!($alias)),+),+].len()] = [
      $($(
        (
          $crate::choice::module_path!($module),
          stringify!($alias),
          <$ty as ::the::store::Closed>::NAMES,
        ),
      )+)+
    ];
  };
}

/// The introspection path of a native module: `_native` for the root, `_native.<name>` for a submodule.
macro_rules! module_path {
  (_native) => {
    "_native"
  };
  ($module:ident) => {
    concat!("_native.", stringify!($module))
  };
}

pub(crate) use module_path;

/// A value of the closed set `T` at the Python boundary: read from one of its names, written as its name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Choice<T>(pub T);

/// `name` as a value of `T`.
///
/// # Errors
///
/// `ValueError` naming what `T` is and listing its names, for a name that is none of them.
pub(crate) fn parse<T: Closed>(name: &str) -> PyResult<T> {
  T::from_name(name).ok_or_else(|| unknown::<T>(name))
}

/// The `ValueError` for `name`, which is no name of `T`: `unknown policy 'any'; choose one of all, first, ...`.
pub(crate) fn unknown<T: Closed>(name: &str) -> PyErr {
  PyValueError::new_err(the::store::UnknownName::new::<T>(name).to_string())
}

impl<'a, 'py, T: PyChoice> FromPyObject<'a, 'py> for Choice<T> {
  type Error = PyErr;

  const INPUT_TYPE: PyStaticExpr = T::HINT;

  fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
    let name: PyBackedStr = obj.extract()?;

    parse(&name).map(Self)
  }
}

impl<'py, T: PyChoice> IntoPyObject<'py> for Choice<T> {
  type Target = PyString;
  type Output = Bound<'py, PyString>;
  type Error = Infallible;

  const OUTPUT_TYPE: PyStaticExpr = T::HINT;

  fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
    Ok(PyString::intern(py, self.0.name()))
  }
}

impl<T> From<T> for Choice<T> {
  fn from(value: T) -> Self {
    Self(value)
  }
}

/// Some values of the closed set `T`, by name: a module's constant such as `BACKENDS`, typed `list[Backend]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Names<T: 'static>(&'static [T]);

impl<T: PyChoice> Names<T> {
  /// Every value, in declaration order.
  pub(crate) const ALL: Self = Self(T::ALL);

  /// Some of the values, in the order given.
  pub(crate) const fn of(values: &'static [T]) -> Self {
    Self(values)
  }
}

impl<'py, T: PyChoice> IntoPyObject<'py> for Names<T> {
  type Target = PyList;
  type Output = Bound<'py, PyList>;
  type Error = PyErr;

  const OUTPUT_TYPE: PyStaticExpr = PyStaticExpr::Subscript {
    value: &PyStaticExpr::Name { id: "list" },
    slice: &T::HINT,
  };

  fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
    PyList::new(py, self.0.iter().map(|value| PyString::intern(py, value.name())))
  }
}

/// The alias of the closed set `T` as a module declares it: a `typing.TypeAliasType` at run time, `type Alias =
/// Literal[...]` in the stubs.
pub(crate) struct Alias<T>(PhantomData<T>);

impl<T> Alias<T> {
  /// The alias of `T`.
  pub(crate) const NEW: Self = Self(PhantomData);
}

impl<'py, T: PyChoice> IntoPyObject<'py> for Alias<T> {
  type Target = PyAny;
  type Output = Bound<'py, PyAny>;
  type Error = PyErr;

  const OUTPUT_TYPE: PyStaticExpr = PyStaticExpr::Subscript {
    value: &TYPE_ALIAS,
    slice: &T::LITERAL,
  };

  fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
    /// `typing.Literal` and `typing.TypeAliasType`, looked up once per interpreter.
    static TYPING: PyOnceLock<(Py<PyAny>, Py<PyAny>)> = PyOnceLock::new();

    let (literal, alias) = TYPING.get_or_try_init(py, || -> PyResult<_> {
      let typing = py.import("typing")?;

      Ok((
        typing.getattr("Literal")?.unbind(),
        typing.getattr("TypeAliasType")?.unbind(),
      ))
    })?;

    let names = PyTuple::new(py, T::NAMES)?;
    let value = literal.bind(py).get_item(names)?;

    alias.bind(py).call1((T::ALIAS, value))
  }
}

choices! {
  _native { LogLevel = crate::logging::LogLevel }
  store { Outcome = the::store::Outcome, Verification = the::store::Verification }
  ingest { ParityState = the::ingest::ParityState, FetchOutcome = the::ingest::Fetched }
  compute { Backend = the::compute::Backend, Precision = the::compute::Precision, FloatKind = the::compute::FloatKind }
  models {
    ModelStatus = the::hub::source::Status,
    ModelRole = the::hub::source::Role,
    LicenseClass = the::hub::source::LicenseClass,
  }
  text { TextLevel = the::verdict::artifacts::text::TextLevel }
  nn { ModelKind = the::nn::config::ModelKind, EmbedRole = the::train::EmbedRole }
  weights { Format = the::nn::weights::Format, Naming = the::nn::weights::Naming }
  train { Slot = the::train::parts::Slot, FeedMode = the::train::recipe::FeedMode, Keep = the::train::recipe::Keep }
  runs {
    RunState = the::runs::list::State,
    EventKind = the::runs::event::EventKind,
    ExportFormat = the::runs::export::Format,
  }
  view {
    Role = the::view::Role,
    Policy = the::view::Policy,
    Containment = the::view::Containment,
    Protocol = the::train::catalog::ProtocolName,
    Transform = crate::view::TransformName,
    Per = the::view::Per,
    Measure = the::view::Measure,
    SyntheticKind = crate::view::SyntheticKind,
  }
  verdict {
    Gallery = the::verdict::GalleryName,
    Positives = the::verdict::Positives,
    FitKind = crate::verdict::FitKind,
    ModelFitKind = crate::verdict::ModelFitKind,
    PresentationOrder = crate::verdict::PresentationOrder,
  }
  ir {
    EventKind = the::ir::EventKind,
    Level = the::ir::Level,
    Timing = the::ir::Timing,
    Role = the::ir::Role,
    StreamKind = the::ir::StreamKind,
    Capability = the::ir::Capability,
    Modality = the::ir::Modality,
    Paradigm = the::ir::Paradigm,
    Access = the::ir::Access,
  }
  zuco {
    Task = the::data::zuco::Task,
    SegmentKind = the::data::zuco::layout::SegmentKind,
    EtKind = the::data::zuco::layout::EtKind,
  }
}
