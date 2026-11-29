//! The defaults a typed argument shows in the stubs: `device: DeviceName = 'auto'` rather than `= ...`.
//!
//! PyO3 records a default only when it is a Rust literal, and a typed argument's default is a Rust value
//! (`DeviceName::AUTO`, `Choice(Policy::All)`), so the introspection data says `...`. A rendered awaitable of `the.aio`
//! copies that default into code that runs, and `...` is no device. [`fill`] writes each such default back as the
//! Python value it stands for, from [`BY_TYPE`] (a type whose default is the same at every call) and [`BY_ARGUMENT`]
//! (one call whose default differs), and [`unfilled`] names every `...` left on a typed argument, which `main` refuses.

use pyo3_introspection::model::{Argument, Class, Constant, Expr, Function, Module};

/// The default of every argument of a type, by the type's last name as the stub spells it.
///
/// # Examples
///
/// Shown in use by `tests::a_typed_default_is_written_as_its_python_value`.
pub(crate) const BY_TYPE: &[(&str, &str)] = &[
  ("Containment", "exclude"),
  ("DeviceName", "auto"),
  ("EmbedRole", "test"),
  ("ExportFormat", "csv"),
  ("Format", "safetensors"),
  ("Gallery", "cross-reader"),
  ("LogLevel", "INFO"),
  ("Measure", "amplitude"),
  ("Naming", "burn"),
  ("Policy", "all"),
  ("Protocol", "loso"),
  ("TextLevel", "sentence"),
];

/// The default of one argument that departs from [`BY_TYPE`]: `(module, function, argument, value)`, the module dotted
/// from the native module and a method named `Class.method`.
///
/// # Examples
///
/// Shown in use by `tests::an_argument_entry_wins_over_its_type_entry`.
pub(crate) const BY_ARGUMENT: &[(&str, &str, &str, &str)] = &[
  // A text encoder runs where the tests and the wheel always can: the CPU.
  ("_native.text", "encode", "device", "flex"),
  ("_native.text", "start_encode", "device", "flex"),
  ("_native.text", "open_encoder", "device", "flex"),
  ("_native.text", "start_open_encoder", "device", "flex"),
];

/// The last dotted name an annotation spells, unwrapping `X | None`: `DeviceName` for `thought_embeddings.compute.
/// DeviceName`; `None` for anything else (a subscript, a literal).
fn type_name(annotation: &Expr) -> Option<&str> {
  match annotation {
    Expr::Name { id } => id.rsplit('.').next(),
    Expr::Attribute { attr, .. } => Some(attr),
    Expr::Constant {
      value: Constant::Str(text),
    } => text.rsplit('.').next(),
    _ => None,
  }
}

/// The Python default of `argument` of `function` in `module`, if a table names it.
fn default_of(module: &str, function: &str, argument: &Argument) -> Option<&'static str> {
  let named = BY_ARGUMENT
    .iter()
    .find(|&&(at, name, arg, _)| at == module && name == function && arg == argument.name)
    .map(|&(.., value)| value);

  named.or_else(|| {
    let name = type_name(argument.annotation.as_ref()?)?;

    BY_TYPE.iter().find(|&&(ty, _)| ty == name).map(|&(_, value)| value)
  })
}

/// Whether `argument` has the default `...`.
fn elided(argument: &Argument) -> bool {
  matches!(
    argument.default_value,
    Some(Expr::Constant {
      value: Constant::Ellipsis
    })
  )
}

/// Each argument of `function` (in `module`, named `qualified`): `visit(module, qualified, argument)`.
fn each_argument(
  function: &mut Function,
  module: &str,
  qualified: &str,
  visit: &mut impl FnMut(&str, &str, &mut Argument),
) {
  let arguments = &mut function.arguments;

  let all = arguments
    .positional_only_arguments
    .iter_mut()
    .chain(&mut arguments.arguments)
    .chain(&mut arguments.keyword_only_arguments);

  for argument in all {
    visit(module, qualified, argument);
  }
}

/// Every function and method of `module` (at `path`) and its submodules, with its module and qualified name.
fn walk(module: &mut Module, path: &str, visit: &mut impl FnMut(&str, &str, &mut Argument)) {
  for function in &mut module.functions {
    let name = function.name.clone();

    each_argument(function, path, &name, visit);
  }

  for class in &mut module.classes {
    walk_class(class, path, "", visit);
  }

  for submodule in &mut module.modules {
    let path = format!("{path}.{}", submodule.name);

    walk(submodule, &path, visit);
  }
}

/// [`walk`] for a class's methods (named `Class.method`) and its inner classes.
fn walk_class(class: &mut Class, path: &str, outer: &str, visit: &mut impl FnMut(&str, &str, &mut Argument)) {
  let prefix = format!("{outer}{}.", class.name);

  for method in &mut class.methods {
    let name = format!("{prefix}{}", method.name);

    each_argument(method, path, &name, visit);
  }

  for inner in &mut class.inner_classes {
    walk_class(inner, path, &prefix, visit);
  }
}

/// Writes every `...` default a table names as its Python string, in `module` (at `path`) and its submodules.
pub(crate) fn fill(module: &mut Module, path: &str) {
  walk(module, path, &mut |module, function, argument| {
    if elided(argument)
      && let Some(value) = default_of(module, function, argument)
    {
      argument.default_value = Some(Expr::Constant {
        value: Constant::Str(value.to_owned()),
      });
    }
  });
}

/// Every argument still defaulting to `...` whose type the package declares (an alias such as `_native.view.Policy`,
/// or a type such as `thought_embeddings.compute.DeviceName`): `module.function(argument)`, sorted. A new typed
/// default appears here until a table gives its value; a `str` or `typing.SupportsIndex` default the binding computes
/// stays `...`.
pub(crate) fn unfilled(module: &mut Module, path: &str) -> Vec<String> {
  let mut found = Vec::new();

  walk(module, path, &mut |module, function, argument| {
    let typed = matches!(
      &argument.annotation,
      Some(Expr::Attribute { value, .. })
        if matches!(&**value, Expr::Name { id } if id.starts_with("_native") || id.starts_with("thought_embeddings"))
    );

    if elided(argument) && typed {
      found.push(format!("{module}.{function}({})", argument.name));
    }
  });

  found.sort();

  found
}

#[cfg(test)]
mod tests {
  use super::*;

  /// The annotation `text` names: `module.Name` as an attribute of the module, a bare name as a name.
  fn annotation(text: &str) -> Expr {
    match text.rsplit_once('.') {
      Some((module, attr)) => Expr::Attribute {
        value: Box::new(Expr::Name { id: module.into() }),
        attr: attr.into(),
      },
      None => Expr::Name { id: text.into() },
    }
  }

  /// A module `_native` holding `text` with one function whose keyword arguments are `(name, annotation)`, each
  /// defaulting to `...`.
  fn module(function: &str, arguments: &[(&str, &str)]) -> Module {
    let keyword_only_arguments = arguments
      .iter()
      .map(|&(name, text)| Argument {
        name: name.to_owned(),
        default_value: Some(Expr::Constant {
          value: Constant::Ellipsis,
        }),
        annotation: Some(annotation(text)),
      })
      .collect();

    let function = Function {
      name: function.into(),
      decorators: Vec::new(),
      arguments: pyo3_introspection::model::Arguments {
        positional_only_arguments: Vec::new(),
        arguments: Vec::new(),
        vararg: None,
        keyword_only_arguments,
        kwarg: None,
      },
      returns: None,
      is_async: false,
      docstring: None,
    };

    let empty = |name: &str| Module {
      name: name.into(),
      modules: Vec::new(),
      classes: Vec::new(),
      functions: Vec::new(),
      attributes: Vec::new(),
      incomplete: false,
      docstring: None,
    };

    let mut text = empty("text");
    let mut root = empty("_native");

    text.functions.push(function);
    root.modules.push(text);

    root
  }

  /// The default of the first function's argument `at` in `module`'s first submodule.
  fn default_at(module: &Module, at: usize) -> Option<&Expr> {
    module.modules[0].functions[0].arguments.keyword_only_arguments[at]
      .default_value
      .as_ref()
  }

  #[test]
  fn a_typed_default_is_written_as_its_python_value() {
    let mut root = module("piece_table", &[("level", "_native.text.TextLevel"), ("other", "str")]);

    fill(&mut root, "_native");

    assert_eq!(
      default_at(&root, 0),
      Some(&Expr::Constant {
        value: Constant::Str("sentence".into())
      })
    );
    assert_eq!(
      default_at(&root, 1),
      Some(&Expr::Constant {
        value: Constant::Ellipsis
      })
    );
    assert_eq!(unfilled(&mut root, "_native"), Vec::<String>::new());
  }

  #[test]
  fn an_argument_entry_wins_over_its_type_entry() {
    let mut root = module("encode", &[("device", "thought_embeddings.compute.DeviceName")]);

    fill(&mut root, "_native");

    assert_eq!(
      default_at(&root, 0),
      Some(&Expr::Constant {
        value: Constant::Str("flex".into())
      })
    );
  }

  #[test]
  fn a_typed_default_no_table_fills_is_reported() {
    let mut root = module("f", &[("kind", "_native.text.NewKind"), ("name", "str")]);

    fill(&mut root, "_native");

    assert_eq!(unfilled(&mut root, "_native"), ["_native.text.f(kind)"]);
  }
}
