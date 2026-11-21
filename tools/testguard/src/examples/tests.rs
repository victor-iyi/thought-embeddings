//! Tests of reading an example spec, choosing the example build's arguments and reading its messages.

use super::*;

/// Arguments from words.
fn words(list: &[&str]) -> Vec<String> {
  list.iter().map(|word| (*word).to_owned()).collect()
}

#[test]
fn a_spec_is_a_package_a_name_and_the_arguments_split_on_whitespace() -> Result<(), GuardError> {
  let example = Example::parse("the-data:zuco_walkthrough  --dataset\tzuco1")?;

  assert_eq!(example.package, "the-data");
  assert_eq!(example.name, "zuco_walkthrough");
  assert_eq!(example.arguments, words(&["--dataset", "zuco1"]));
  assert_eq!(example.key(), "the-data:example/zuco_walkthrough");

  assert_eq!(Example::parse("the-store:walkthrough")?.arguments, Vec::<String>::new());

  Ok(())
}

#[test]
fn a_spec_without_a_package_and_a_name_is_refused_and_says_what_a_spec_is() {
  for bad in ["", "walkthrough", ":walkthrough", "the-store:"] {
    let message = Example::parse(bad).map_or_else(|error| error.to_string(), |_| String::new());

    assert!(!message.is_empty(), "`{bad}` is refused");
  }

  let message = Example::parse("nope").map_or_else(|error| error.to_string(), |_| String::new());

  assert!(message.contains("PACKAGE:NAME"), "{message}");
  assert!(message.contains("no argument may hold a space"), "{message}");
}

#[test]
fn every_target_flag_is_dropped_with_its_value_and_every_other_flag_is_kept() {
  for dropped in [
    "--lib",
    "--bins",
    "--tests",
    "--benches",
    "--examples",
    "--all-targets",
    "--doc",
  ] {
    assert_eq!(
      selection_arguments(&words(&["--workspace", dropped])),
      words(&["--workspace"])
    );
  }

  for name_flag in ["--bin", "--test", "--bench", "--example"] {
    assert_eq!(
      selection_arguments(&words(&["-p", "a", name_flag, "x", "--release"])),
      words(&["-p", "a", "--release"]),
      "{name_flag} and its name"
    );
    assert_eq!(
      selection_arguments(&words(&["-p", "a", &format!("{name_flag}=x"), "--release"])),
      words(&["-p", "a", "--release"]),
      "{name_flag}=x"
    );
  }

  let kept = words(&[
    "--workspace",
    "--exclude",
    "the-py",
    "-p",
    "the-data",
    "--manifest-path",
    "a/Cargo.toml",
    "--features",
    "x,y",
    "--features=z",
    "--release",
    "--profile",
    "dev",
  ]);

  assert_eq!(selection_arguments(&kept), kept);
}

#[test]
fn the_test_only_flags_cargo_build_rejects_are_dropped_too() {
  assert_eq!(
    selection_arguments(&words(&["--no-run", "--no-fail-fast", "--workspace"])),
    words(&["--workspace"])
  );
}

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
fn only_example_artifacts_with_an_executable_are_read_and_they_come_back_sorted() {
  let id = "path+file:///w/crates/p#p@0.1.0";
  let output = [
    artifact(id, "p", "lib", false, Some("/t/libp")),
    artifact(id, "zed", "example", false, Some("/t/examples/zed")),
    artifact(id, "alpha", "example", false, Some("/t/examples/alpha")),
    artifact(id, "alpha", "example", false, Some("/t/examples/alpha")),
    artifact(id, "library_like", "example", false, None),
    artifact(id, "harness", "example", true, Some("/t/examples/harness-1")),
    "{\"reason\":\"build-finished\",\"success\":true}".to_owned(),
    "not json".to_owned(),
  ]
  .join("\n");

  let found = parse_examples(&output);
  let names: Vec<&str> = found.iter().map(|binary| binary.name.as_str()).collect();

  assert_eq!(names, ["alpha", "zed"]);
  assert_eq!(found[0].package, "p");
  assert_eq!(found[0].executable, PathBuf::from("/t/examples/alpha"));
  assert_eq!(found[0].manifest_dir, PathBuf::from("/w/crates/p"));
}
