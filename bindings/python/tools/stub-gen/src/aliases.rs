//! The closed sets' type aliases: each declared once, in the stub of the module that exports it, and named by every
//! signature that takes or returns one of its values.
//!
//! The extension exports an alias as a module constant whose type hint is `typing.TypeAliasType[X]` (`X` being
//! `typing.Literal[...]`, or `str` for a key). [`declare`] turns each into `Name = X`, which [`as_type_statements`]
//! writes as `type Name = X`. An argument or return value typed by its Rust type names the alias already; one written
//! as text in `#[pyo3(signature = ...)]` (`"Policy"`, `"ir.EventKind | None"`) is linked to it by [`link`], so the
//! stub imports it from its module.

use std::collections::{BTreeMap, BTreeSet};

use pyo3_introspection::model::{Argument, Class, Constant, Expr, Function, Module, Operator};

/// The aliases each module declares: its dotted path from the native module (`_native.view`) to their names.
#[derive(Debug, Default)]
pub(crate) struct Aliases {
  /// Module path to alias names.
  by_module: BTreeMap<String, BTreeSet<String>>,
}

impl Aliases {
  /// The aliases `module` declares; empty for a module that declares none.
  pub(crate) fn of(&self, module: &str) -> impl Iterator<Item = &str> {
    self.by_module.get(module).into_iter().flatten().map(String::as_str)
  }

  /// Whether `module` declares the alias `name`.
  fn declares(&self, module: &str, name: &str) -> bool {
    self.by_module.get(module).is_some_and(|names| names.contains(name))
  }
}

/// `typing.<attr>`, as the introspection data spells it.
fn typing(attr: &str) -> Expr {
  Expr::Attribute {
    value: Box::new(Expr::Name { id: "typing".into() }),
    attr: attr.into(),
  }
}

/// What an alias stands for, if `annotation` is the hint of an alias export: `typing.Final[typing.TypeAliasType[X]]`.
fn aliased(annotation: &Expr) -> Option<&Expr> {
  let Expr::Subscript { value, slice } = annotation else {
    return None;
  };

  if **value != typing("Final") {
    return None;
  }

  let Expr::Subscript { value, slice } = &**slice else {
    return None;
  };

  (**value == typing("TypeAliasType")).then_some(&**slice)
}

/// Turns every alias export under `module` (whose dotted path is `path`) into an assignment of what it stands for,
/// and returns the aliases each module declares.
pub(crate) fn declare(module: &mut Module, path: &str) -> Aliases {
  let mut aliases = Aliases::default();

  declare_in(module, path, &mut aliases);

  aliases
}

/// [`declare`] for one module and its submodules, adding to `aliases`.
fn declare_in(module: &mut Module, path: &str, aliases: &mut Aliases) {
  for attribute in &mut module.attributes {
    let Some(value) = attribute.annotation.as_ref().and_then(aliased).cloned() else {
      continue;
    };

    attribute.annotation = None;
    attribute.value = Some(value);

    aliases
      .by_module
      .entry(path.to_owned())
      .or_default()
      .insert(attribute.name.clone());
  }

  for submodule in &mut module.modules {
    let path = format!("{path}.{}", submodule.name);

    declare_in(submodule, &path, aliases);
  }
}

/// Links every annotation written as text that names an alias to that alias, in `module` (at `path`) and its
/// submodules.
///
/// A part of a union (`"Role | typing.Iterable[str] | None"`) names an alias by its bare name when its own module
/// declares it, or as `module.Alias` (`"ir.EventKind"`) for another native module's. An annotation naming no alias is
/// left as it is.
pub(crate) fn link(module: &mut Module, path: &str, aliases: &Aliases) {
  for function in &mut module.functions {
    link_function(function, path, aliases);
  }

  for class in &mut module.classes {
    link_class(class, path, aliases);
  }

  for submodule in &mut module.modules {
    let path = format!("{path}.{}", submodule.name);

    link(submodule, &path, aliases);
  }
}

/// [`link`] for a class's methods and its inner classes.
fn link_class(class: &mut Class, path: &str, aliases: &Aliases) {
  for method in &mut class.methods {
    link_function(method, path, aliases);
  }

  for inner in &mut class.inner_classes {
    link_class(inner, path, aliases);
  }
}

/// [`link`] for a function's arguments and its return value.
fn link_function(function: &mut Function, path: &str, aliases: &Aliases) {
  let arguments = &mut function.arguments;

  let all = arguments
    .positional_only_arguments
    .iter_mut()
    .chain(&mut arguments.arguments)
    .chain(&mut arguments.keyword_only_arguments);

  for Argument { annotation, .. } in all {
    link_annotation(annotation, path, aliases);
  }

  link_annotation(&mut function.returns, path, aliases);
}

/// Replaces `annotation` by its linked form when it is text naming an alias.
fn link_annotation(annotation: &mut Option<Expr>, path: &str, aliases: &Aliases) {
  if let Some(Expr::Constant {
    value: Constant::Str(text),
  }) = annotation
    && let Some(linked) = linked(text, path, aliases)
  {
    *annotation = Some(linked);
  }
}

/// The annotation `text` with each part of its union that names an alias linked to it, or `None` when no part does.
pub(crate) fn linked(text: &str, path: &str, aliases: &Aliases) -> Option<Expr> {
  let parts: Vec<&str> = union_parts(text);

  let resolved: Vec<Option<Expr>> = parts.iter().map(|part| alias_of(part, path, aliases)).collect();

  if resolved.iter().all(Option::is_none) {
    return None;
  }

  parts
    .into_iter()
    .zip(resolved)
    .map(|(part, alias)| alias.unwrap_or_else(|| Expr::Name { id: part.to_owned() }))
    .reduce(|left, right| Expr::BinOp {
      left: Box::new(left),
      op: Operator::BitOr,
      right: Box::new(right),
    })
}

/// The alias `part` names, as the module attribute it is, if any.
fn alias_of(part: &str, path: &str, aliases: &Aliases) -> Option<Expr> {
  let (module, name) = match part.split_once('.') {
    Some((native, name)) => {
      let root = path.split('.').next().unwrap_or(path);

      (format!("{root}.{native}"), name)
    }
    None => (path.to_owned(), part),
  };

  aliases.declares(&module, name).then(|| Expr::Attribute {
    value: Box::new(Expr::Name { id: module }),
    attr: name.to_owned(),
  })
}

/// The parts of a union written as text, split on the `|` outside brackets, each trimmed.
pub(crate) fn union_parts(text: &str) -> Vec<&str> {
  let mut parts = Vec::new();
  let (mut depth, mut start) = (0_usize, 0);

  for (at, character) in text.char_indices() {
    match character {
      '[' | '(' => depth += 1,
      ']' | ')' => depth = depth.saturating_sub(1),
      '|' if depth == 0 => {
        parts.push(text[start..at].trim());
        start = at + 1;
      }
      _ => {}
    }
  }

  parts.push(text[start..].trim());

  parts
}

/// `body` with each assignment of an alias of `names` (`Name = ...` at the start of a line) written as a `type`
/// statement.
pub(crate) fn as_type_statements<'a>(body: &str, names: impl IntoIterator<Item = &'a str>) -> String {
  let names: BTreeSet<&str> = names.into_iter().collect();

  if names.is_empty() {
    return body.to_owned();
  }

  let mut out = String::with_capacity(body.len() + names.len() * 5);

  for line in body.split_inclusive('\n') {
    let declares = line.split_once(" = ").is_some_and(|(name, _)| names.contains(name));

    if declares {
      out.push_str("type ");
    }

    out.push_str(line);
  }

  out
}
