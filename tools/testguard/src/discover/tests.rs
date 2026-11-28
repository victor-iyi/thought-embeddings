//! Tests of reading cargo's JSON messages and splitting the argument list.

use super::*;

/// A `compiler-artifact` line.
fn artifact(id: &str, name: &str, kind: &str, test: bool, executable: Option<&str>) -> String {
  let executable = executable.map_or("null".to_owned(), |path| format!("\"{path}\""));

  format!(
    "{{\"reason\":\"compiler-artifact\",\"package_id\":\"{id}\",\"manifest_path\":\"/w/crates/p/Cargo.toml\",\
     \"target\":{{\"name\":\"{name}\",\"kind\":[\"{kind}\"]}},\"profile\":{{\"test\":{test}}},\
     \"executable\":{executable}}}"
  )
}

#[test]
fn only_test_profile_artifacts_with_an_executable_are_binaries() {
  let output = [
    artifact("path+file:///w/crates/p#p@0.1.0", "p", "lib", false, None),
    artifact("path+file:///w/crates/p#p@0.1.0", "p", "lib", true, Some("/t/deps/p-1")),
    artifact(
      "path+file:///w/crates/p#p@0.1.0",
      "store",
      "test",
      true,
      Some("/t/deps/store-2"),
    ),
    artifact("path+file:///w/crates/p#p@0.1.0", "p", "bin", false, Some("/t/p")),
    "{\"reason\":\"build-finished\",\"success\":true}".to_owned(),
    "not json at all".to_owned(),
  ]
  .join("\n");

  let binaries = parse_artifacts(&output);
  let keys: Vec<String> = binaries.iter().map(TestBinary::key).collect();

  assert_eq!(keys, ["p:lib", "p:store"]);
  assert_eq!(binaries[0].manifest_dir, PathBuf::from("/w/crates/p"));
  assert_eq!(binaries[1].executable, PathBuf::from("/t/deps/store-2"));
}

#[test]
fn a_binary_target_is_named_after_the_binary_and_a_duplicate_runs_once() {
  let line = artifact(
    "path+file:///w/crates/p#p@0.1.0",
    "the",
    "bin",
    true,
    Some("/t/deps/the-3"),
  );
  let binaries = parse_artifacts(&format!("{line}\n{line}\n"));

  assert_eq!(binaries.len(), 1);
  assert_eq!(binaries[0].key(), "p:bin/the");
}

#[test]
fn package_ids_in_every_format_give_the_name() {
  assert_eq!(package_name("path+file:///w/crates/the-store#0.1.0"), "the-store");
  assert_eq!(package_name("path+file:///w/crates/dir#the-store@0.1.0"), "the-store");
  assert_eq!(
    package_name("registry+https://github.com/rust-lang/crates.io-index#serde@1.0.2"),
    "serde"
  );
  assert_eq!(
    package_name("the-store 0.1.0 (path+file:///w/crates/the-store)"),
    "the-store"
  );
  assert_eq!(package_name("path+file:///w/crates/x#name"), "name");
}

#[test]
fn arguments_split_at_the_first_double_dash() {
  let arguments: Vec<String> = ["-p", "a", "--", "--nocapture", "--", "x"].map(str::to_owned).to_vec();
  let (cargo, binary) = split_arguments(&arguments);

  assert_eq!(cargo, ["-p", "a"]);
  assert_eq!(binary, ["--nocapture", "--", "x"]);

  let plain: Vec<String> = vec!["--workspace".to_owned()];

  assert_eq!(split_arguments(&plain), (&plain[..], &[][..]));
}

#[test]
fn a_benchmark_is_keyed_apart_from_an_integration_test_of_the_same_name() {
  let test = artifact(
    "path+file:///w/crates/p#p@0.1.0",
    "corpus",
    "test",
    true,
    Some("/t/deps/corpus-1"),
  );
  let bench = artifact(
    "path+file:///w/crates/p#p@0.1.0",
    "corpus",
    "bench",
    true,
    Some("/t/deps/corpus-2"),
  );

  let keys: Vec<String> = parse_artifacts(&format!("{test}\n{bench}\n"))
    .iter()
    .map(TestBinary::key)
    .collect();

  assert_eq!(keys, ["p:bench/corpus", "p:corpus"]);
}

#[test]
fn programs_are_the_executables_that_are_not_test_harnesses() {
  let output = [
    artifact("path+file:///w/crates/p#p@0.1.0", "p", "bin", false, Some("/t/p")),
    artifact("path+file:///w/crates/p#p@0.1.0", "p", "bin", false, Some("/t/p")),
    artifact(
      "path+file:///w/crates/p#p@0.1.0",
      "ex",
      "example",
      false,
      Some("/t/examples/ex"),
    ),
    artifact("path+file:///w/crates/p#p@0.1.0", "p", "lib", false, None),
    artifact("path+file:///w/crates/p#p@0.1.0", "p", "lib", true, Some("/t/deps/p-1")),
  ]
  .join("\n");

  assert_eq!(
    parse_programs(&output),
    [PathBuf::from("/t/examples/ex"), PathBuf::from("/t/p")]
  );
}

#[test]
fn every_kind_and_reason_cargo_writes_reads_and_one_it_may_add_reads_as_other() {
  let kinds: Vec<CargoKind> = serde_json::from_str(
    r#"["lib","rlib","proc-macro","cdylib","dylib","bin","bench","example","test","custom-build","staticlib","new"]"#,
  )
  .unwrap_or_default();

  assert_eq!(
    kinds,
    [
      CargoKind::Lib,
      CargoKind::Rlib,
      CargoKind::ProcMacro,
      CargoKind::Cdylib,
      CargoKind::Dylib,
      CargoKind::Bin,
      CargoKind::Bench,
      CargoKind::Example,
      CargoKind::Other,
      CargoKind::Other,
      CargoKind::Other,
      CargoKind::Other,
    ]
  );

  let reasons: Vec<Reason> =
    serde_json::from_str(r#"["compiler-artifact","compiler-message","build-finished"]"#).unwrap_or_default();

  assert_eq!(reasons, [Reason::CompilerArtifact, Reason::Other, Reason::Other]);
}

#[test]
fn a_failed_build_shows_the_errors_rustc_wrote_as_json_and_no_warnings() {
  let stdout = [
    r#"{"reason":"compiler-message","message":{"level":"warning","rendered":"warning: unused\n"}}"#,
    r#"{"reason":"compiler-message","message":{"level":"error","rendered":"error: linking failed\n"}}"#,
    r#"{"reason":"build-finished","success":false}"#,
  ]
  .join("\n");

  assert_eq!(rendered_errors(&stdout), "error: linking failed\n");
}
