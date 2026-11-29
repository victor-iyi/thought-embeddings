//! Tests of the generator's own steps: the command line, the `typing` import, orphaned stubs and the installed
//! extension.

use std::fs::{self, File};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, SystemTime};

use super::*;

/// Parses `args` as if typed after the program name.
fn parse(args: &[&str]) -> Result<Arguments> {
  parse_arguments(args.iter().map(OsString::from))
}

#[test]
fn no_arguments_rewrite_the_stubs_from_the_installed_extension() {
  let arguments = parse(&[]).expect("parses");

  assert!(!arguments.check);
  assert!(arguments.library.is_none());
}

#[test]
fn check_and_library_are_read_in_any_order() {
  let arguments = parse(&["--library", "lib/_native.so", "--check"]).expect("parses");

  assert!(arguments.check);
  assert_eq!(arguments.library, Some(PathBuf::from("lib/_native.so")));
}

#[test]
fn library_without_a_path_is_an_error() {
  let error = parse(&["--check", "--library"]).err().expect("refused");

  assert!(error.to_string().contains("--library needs a path"), "{error}");
}

#[test]
fn an_unknown_argument_is_named_in_the_error() {
  let error = parse(&["--fix"]).err().expect("refused");

  assert!(error.to_string().contains("unknown argument --fix"), "{error}");
}

#[test]
fn typing_is_imported_after_the_module_docstring_before_the_first_import() {
  let body = "\"\"\"Doc.\"\"\"\n\nfrom os import PathLike\n\ndef f(a: typing.Literal['x']) -> None: ...\n";

  assert_eq!(
    with_typing_import(body.to_owned()),
    "\"\"\"Doc.\"\"\"\n\nimport typing\nfrom os import PathLike\n\ndef f(a: typing.Literal['x']) -> None: ...\n"
  );
}

#[test]
fn typing_goes_before_a_plain_import_when_there_is_no_from_import() {
  let body = "# Header.\nimport os\nX: typing.Final[int]\n";

  assert_eq!(
    with_typing_import(body.to_owned()),
    "# Header.\nimport typing\nimport os\nX: typing.Final[int]\n"
  );
}

#[test]
fn typing_opens_a_stub_with_no_imports() {
  assert_eq!(
    with_typing_import("X: typing.Final[int]\n".to_owned()),
    "import typing\nX: typing.Final[int]\n"
  );
}

#[test]
fn typing_goes_after_the_module_docstring_when_there_are_no_imports() {
  assert_eq!(
    with_typing_import("\"\"\"Doc,\nmore.\"\"\"\nX: typing.Final[int]\n".to_owned()),
    "\"\"\"Doc,\nmore.\"\"\"\nimport typing\nX: typing.Final[int]\n"
  );
}

#[test]
fn a_stub_that_imports_typing_or_never_uses_it_is_unchanged() {
  for body in [
    "import typing\nX: typing.Final[int]\n",
    "from typing import Final\nX: Final[int]\n",
  ] {
    assert_eq!(with_typing_import(body.to_owned()), body);
  }
}

#[test]
fn numpy_typing_is_imported_beside_typing_and_does_not_count_as_typing() {
  let body = "from os import PathLike\n\ndef f(a: numpy.typing.ArrayLike, b: typing.Literal['x']) -> None: ...\n";

  assert_eq!(
    with_typing_import(body.to_owned()),
    "import typing\nimport numpy.typing\nfrom os import PathLike\n\ndef f(a: numpy.typing.ArrayLike, b: typing.Literal['x']) -> None: ...\n"
  );
  assert_eq!(
    with_typing_import("def f(a: numpy.typing.ArrayLike) -> None: ...\n".to_owned()),
    "import numpy.typing\ndef f(a: numpy.typing.ArrayLike) -> None: ...\n"
  );
}

#[test]
fn collections_abc_is_imported_where_a_text_annotation_names_it() {
  assert_eq!(
    with_typing_import("def f(a: collections.abc.Buffer) -> None: ...\n".to_owned()),
    "import collections.abc\ndef f(a: collections.abc.Buffer) -> None: ...\n"
  );
  assert_eq!(
    with_typing_import("from collections.abc import Buffer\ndef f(a: Buffer) -> None: ...\n".to_owned()),
    "from collections.abc import Buffer\ndef f(a: Buffer) -> None: ...\n"
  );
}

#[test]
fn orphans_are_the_stubs_at_any_depth_this_run_did_not_write() {
  let dir = tempfile::tempdir().expect("temp dir");
  let stubs = dir.path();

  fs::create_dir_all(stubs.join("sub")).expect("sub dir");

  for name in ["__init__.pyi", "store.pyi", "gone.pyi", "sub/old.pyi", "notes.txt"] {
    File::create(stubs.join(name)).expect("file");
  }

  let generated = [stubs.join("__init__.pyi"), stubs.join("store.pyi")];

  let found = orphans(stubs, &generated).expect("lists");

  assert_eq!(found, vec![stubs.join("gone.pyi"), stubs.join("sub/old.pyi")]);
}

#[test]
fn a_missing_stub_folder_has_no_orphans() {
  let dir = tempfile::tempdir().expect("temp dir");

  assert_eq!(
    orphans(&dir.path().join("absent"), &[]).expect("lists"),
    Vec::<PathBuf>::new()
  );
}

#[test]
fn the_newest_native_library_is_the_installed_extension() {
  let dir = tempfile::tempdir().expect("temp dir");
  let package = dir.path();
  let old = package.join("_native.cpython-313-darwin.so");
  let new = package.join("_native.cpython-314-darwin.so");
  let now = SystemTime::now();

  // Newer than both libraries, so picking any of them would pick it.
  for name in ["_native.pyi", "_nativeX.so", "other.so", "_native.cpython-314.so.bak"] {
    File::create(package.join(name))
      .and_then(|file| file.set_modified(now + Duration::from_secs(60)))
      .expect("decoy");
  }

  File::create(&old)
    .and_then(|file| file.set_modified(now - Duration::from_secs(60)))
    .expect("old library");

  File::create(&new)
    .and_then(|file| file.set_modified(now))
    .expect("new library");

  assert_eq!(installed_extension(package), Some(new));
}

#[test]
fn a_windows_extension_is_found_whatever_the_case_of_its_suffix() {
  let dir = tempfile::tempdir().expect("temp dir");
  let library = dir.path().join("_native.cp314-win_amd64.PYD");

  File::create(&library).expect("library");

  assert_eq!(installed_extension(dir.path()), Some(library));
}

#[test]
fn a_package_without_an_extension_has_none() {
  let dir = tempfile::tempdir().expect("temp dir");

  File::create(dir.path().join("__init__.py")).expect("file");

  assert_eq!(installed_extension(dir.path()), None);
  assert_eq!(installed_extension(&dir.path().join("absent")), None);
}

#[test]
fn every_item_is_worked_on_at_once_and_the_results_keep_the_order_given() {
  const ITEMS: usize = 4;

  // Each worker waits until all of them have started: only items worked on side by side all get there. One after
  // another, the first would wait alone until its time ran out.
  let arrived = Mutex::new(0_usize);
  let all_arrived = Condvar::new();

  let results = in_order((0..ITEMS).collect(), |item| {
    let mut count = arrived.lock().expect("lock");

    *count += 1;
    all_arrived.notify_all();

    let (_count, waited) = all_arrived
      .wait_timeout_while(count, Duration::from_secs(5), |count| *count < ITEMS)
      .expect("lock");

    // The last item finishes first, so completion order is not the order given.
    std::thread::sleep(Duration::from_millis(5 * (ITEMS - item) as u64));

    Ok((item, !waited.timed_out()))
  })
  .expect("every item succeeds");

  assert_eq!(results, (0..ITEMS).map(|item| (item, true)).collect::<Vec<_>>());
}

#[test]
fn the_first_failure_in_the_order_given_is_the_one_reported() {
  let error = in_order(vec![0_u32, 1, 2, 3], |item| {
    // The later failure happens first in time.
    std::thread::sleep(Duration::from_millis(u64::from(3 - item) * 10));

    if item % 2 == 1 {
      bail!("item {item} failed");
    }

    Ok(item)
  })
  .expect_err("two items fail");

  assert_eq!(error.to_string(), "item 1 failed");
}

#[test]
fn no_items_give_no_results() {
  let results = in_order(Vec::<u8>::new(), Ok).expect("nothing to do");

  assert_eq!(results, Vec::<u8>::new());
}

/// A module of the introspection data named `name`, holding `attributes` and `modules` only.
fn module_of(
  name: &str,
  attributes: Vec<pyo3_introspection::model::Attribute>,
  modules: Vec<pyo3_introspection::model::Module>,
) -> pyo3_introspection::model::Module {
  pyo3_introspection::model::Module {
    name: name.into(),
    modules,
    classes: Vec::new(),
    functions: Vec::new(),
    attributes,
    incomplete: false,
    docstring: None,
  }
}

/// `module.attr`, as the introspection data spells an attribute.
fn attribute_of(module: &str, attr: &str) -> pyo3_introspection::model::Expr {
  pyo3_introspection::model::Expr::Attribute {
    value: Box::new(pyo3_introspection::model::Expr::Name { id: module.into() }),
    attr: attr.into(),
  }
}

/// `value[slice]`.
fn subscript_of(
  value: pyo3_introspection::model::Expr,
  slice: pyo3_introspection::model::Expr,
) -> pyo3_introspection::model::Expr {
  pyo3_introspection::model::Expr::Subscript {
    value: Box::new(value),
    slice: Box::new(slice),
  }
}

/// An alias export named `name` standing for `value`, as the extension's introspection data holds one.
fn alias_export(name: &str, value: pyo3_introspection::model::Expr) -> pyo3_introspection::model::Attribute {
  pyo3_introspection::model::Attribute {
    name: name.into(),
    value: None,
    annotation: Some(subscript_of(
      attribute_of("typing", "Final"),
      subscript_of(attribute_of("typing", "TypeAliasType"), value),
    )),
    docstring: None,
  }
}

#[test]
fn an_alias_export_becomes_an_assignment_its_module_declares() {
  use pyo3_introspection::model::{Attribute, Expr};

  let literal = subscript_of(attribute_of("typing", "Literal"), Expr::Name { id: "x".into() });
  let constant = Attribute {
    name: "ROLES".into(),
    value: None,
    annotation: Some(attribute_of("typing", "Final")),
    docstring: None,
  };

  let view = module_of(
    "view",
    vec![alias_export("Policy", literal.clone()), constant],
    Vec::new(),
  );
  let mut root = module_of("_native", Vec::new(), vec![view]);

  let aliases = aliases::declare(&mut root, "_native");

  assert_eq!(aliases.of("_native.view").collect::<Vec<_>>(), ["Policy"]);
  assert_eq!(aliases.of("_native").count(), 0);
  assert_eq!(root.modules[0].attributes[0].value, Some(literal));
  assert_eq!(root.modules[0].attributes[0].annotation, None);
  assert!(root.modules[0].attributes[1].annotation.is_some());
}

#[test]
fn a_text_annotation_links_a_local_or_a_qualified_alias_and_leaves_the_rest() {
  use pyo3_introspection::model::{Expr, Operator};

  let text = || Expr::Name { id: "str".into() };
  let view = module_of("view", vec![alias_export("Role", text())], Vec::new());
  let ir = module_of("ir", vec![alias_export("EventKind", text())], Vec::new());
  let mut root = module_of("_native", Vec::new(), vec![view, ir]);

  let aliases = aliases::declare(&mut root, "_native");

  let union = Expr::BinOp {
    left: Box::new(Expr::BinOp {
      left: Box::new(attribute_of("_native.view", "Role")),
      op: Operator::BitOr,
      right: Box::new(Expr::Name {
        id: "typing.Iterable[str]".into(),
      }),
    }),
    op: Operator::BitOr,
    right: Box::new(Expr::Name { id: "None".into() }),
  };

  assert_eq!(
    aliases::linked("ir.EventKind", "_native.view", &aliases),
    Some(attribute_of("_native.ir", "EventKind"))
  );
  assert_eq!(
    aliases::linked("Role | typing.Iterable[str] | None", "_native.view", &aliases),
    Some(union)
  );
  assert_eq!(aliases::linked("Role", "_native.ir", &aliases), None);
  assert_eq!(aliases::linked("Epochs", "_native.view", &aliases), None);
}

#[test]
fn a_union_splits_outside_brackets_only() {
  assert_eq!(
    aliases::union_parts("tuple[int | str, ...] | dict[str, int]|None"),
    ["tuple[int | str, ...]", "dict[str, int]", "None"]
  );
}

#[test]
fn an_alias_assignment_becomes_a_type_statement_and_nothing_else_does() {
  let body = "Policy = Literal['all']\n\"\"\"Doc.\"\"\"\nROLES: Final[list[Role]]\nx = Policy\n";

  assert_eq!(
    aliases::as_type_statements(body, ["Policy"]),
    "type Policy = Literal['all']\n\"\"\"Doc.\"\"\"\nROLES: Final[list[Role]]\nx = Policy\n"
  );
}

#[test]
fn a_stub_path_names_its_module_from_the_native_module() {
  assert_eq!(module_path(Path::new("__init__.pyi")), "_native");
  assert_eq!(module_path(Path::new("view.pyi")), "_native.view");
}
