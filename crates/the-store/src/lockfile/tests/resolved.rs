//! Closures cargo resolves for real: small workspaces of path packages (nothing to download, so they run offline on
//! any machine), and the workspace's own `closures.lock`.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::path::Path;
use std::process::Command;

use super::super::closure::{entry, fresh, parse, tree};
use super::super::manifests::{Entry, check, manifests};
use super::{workspace, workspace_at};
use crate::testing::TestResult;

/// What a test returns when it builds a fixture.
type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

/// The cargo that runs these tests.
fn cargo() -> &'static OsStr {
  OsStr::new(env!("CARGO"))
}

/// A package manifest for `name`, then `rest` (its dependency tables).
fn package(name: &str, rest: &str) -> String {
  format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n{rest}")
}

// Packages under `vendor/` are excluded from the workspace: cargo resolves them like registry packages, so the lock
// records only the features some member turns on, as it does for a crate from crates.io.
/// A workspace of members under `crates/` and outside packages under `vendor/`, with its lock written offline.
fn resolved(crates: &[(&str, String)]) -> Fallible<tempfile::TempDir> {
  let crates: Vec<(&str, &str)> = crates.iter().map(|(dir, manifest)| (*dir, manifest.as_str())).collect();
  let root = workspace_at("[\"crates/*\"]\nexclude = [\"vendor\"]", &crates)?;

  relock(root.path())?;

  Ok(root)
}

/// Writes the lock of the workspace at `root` again, offline.
fn relock(root: &Path) -> TestResult {
  let output = Command::new(cargo())
    .args(["generate-lockfile", "--offline", "--color", "never"])
    .current_dir(root)
    .output()?;

  if !output.status.success() {
    return Err(format!("cargo generate-lockfile: {}", String::from_utf8_lossy(&output.stderr)).into());
  }

  Ok(())
}

/// Every closure of the workspace at `root`, as `closures` would write them.
fn closures_of(root: &Path) -> Fallible<BTreeMap<String, Entry>> {
  Ok(fresh(cargo(), root)?.closures)
}

/// The dependencies a lock entry of `package` records, by name.
fn locked_edges(root: &Path, package: &str) -> Fallible<Vec<String>> {
  let lock: toml::Table = std::fs::read_to_string(root.join("Cargo.lock"))?.parse()?;

  let entry = lock
    .get("package")
    .and_then(toml::Value::as_array)
    .into_iter()
    .flatten()
    .find(|entry| entry.get("name").and_then(toml::Value::as_str) == Some(package))
    .ok_or_else(|| format!("no {package} in the lock"))?;

  Ok(
    entry
      .get("dependencies")
      .and_then(toml::Value::as_array)
      .into_iter()
      .flatten()
      .filter_map(toml::Value::as_str)
      .map(str::to_owned)
      .collect(),
  )
}

/// The models, a view and a data crate over one outside crate, `shared`, whose `fast` feature pulls `heavy`.
fn three_sides(models: &str) -> Vec<(&'static str, String)> {
  let shared = "shared = { path = \"../../vendor/shared\" }";

  vec![
    ("crates/view", package("view", &format!("[dependencies]\n{shared}\n"))),
    ("crates/data", package("data", &format!("[dependencies]\n{shared}\n"))),
    ("crates/models", package("models", models)),
    (
      "vendor/shared",
      package(
        "shared",
        "[dependencies]\nheavy = { path = \"../heavy\", optional = true }\n\n[features]\nfast = [\"dep:heavy\"]\n",
      ),
    ),
    ("vendor/heavy", package("heavy", "")),
    ("crates/tensor", package("tensor", "")),
  ]
}

#[test]
fn a_new_dependency_of_the_models_leaves_the_view_and_the_data_closures_alone() -> TestResult {
  let root = resolved(&three_sides(
    "[dependencies]\nshared = { path = \"../../vendor/shared\" }\n",
  ))?;

  let before = closures_of(root.path())?;
  assert_eq!(locked_edges(root.path(), "shared")?, [] as [String; 0]);

  // The models take a new dependency and turn on a feature of the crate all three share, as Burn does to `hashbrown`.
  std::fs::write(
    root.path().join("crates/models/Cargo.toml"),
    package(
      "models",
      "[dependencies]\nshared = { path = \"../../vendor/shared\", features = [\"fast\"] }\ntensor = { path = \
       \"../tensor\" }\n",
    ),
  )?;

  relock(root.path())?;

  let after = closures_of(root.path())?;

  // The lock entry of the shared crate gained an edge: a walk of the lock would re-key the view and the data.
  assert_eq!(locked_edges(root.path(), "shared")?, ["heavy"]);

  assert_eq!(before["view"], after["view"]);
  assert_eq!(before["data"], after["data"]);
  assert_eq!(after["view"].list, ["shared", "view"]);

  assert_ne!(before["models"].hash, after["models"].hash);
  assert_eq!(after["models"].list, ["heavy", "models", "shared", "tensor"]);

  // In the workspace's own file: what Burn turns on in crates the others share stays in the model crates.
  let real = real_closures()?;
  let turned_on = [
    "libm",
    "foldhash",
    "allocator-api2",
    "portable-atomic",
    "critical-section",
    "js-sys",
  ];

  for package in turned_on {
    assert!(real["the-nn"].contains(package), "the-nn compiles {package}");

    for side in ["the-view", "the-data"] {
      assert!(!real[side].contains(package), "{side} compiles {package}");
    }
  }

  Ok(())
}

#[test]
fn a_feature_another_crate_turns_on_does_not_enter_a_closure() -> TestResult {
  let plain = "[dependencies]\nshared = { path = \"../../vendor/shared\" }\n";
  let fast = "[dependencies]\nshared = { path = \"../../vendor/shared\", features = [\"fast\"] }\n";

  let (off, on) = (resolved(&three_sides(plain))?, resolved(&three_sides(fast))?);
  let (off, on) = (closures_of(off.path())?, closures_of(on.path())?);

  assert_eq!(
    off["view"], on["view"],
    "the view compiles `shared` without `fast` either way"
  );
  assert_eq!(on["models"].list, ["heavy", "models", "shared"]);

  // In the workspace's own file: Burn turns on `libm` in `num-traits`, which the view compiles without it.
  let real = real_closures()?;

  assert!(real["the-view"].contains("num-traits") && !real["the-view"].contains("libm"));
  assert!(real["the-nn"].contains("num-traits") && real["the-nn"].contains("libm"));

  Ok(())
}

#[test]
fn a_closure_is_the_same_on_every_target() -> TestResult {
  let target = |cfg: &str, name: &str| format!("[target.'{cfg}'.dependencies]\n{name} = {{ path = \"../{name}\" }}\n");

  let view = [
    target("cfg(windows)", "windows-only"),
    target("cfg(target_os = \"macos\")", "macos-only"),
    target("cfg(target_arch = \"wasm32\")", "wasm-only"),
  ]
  .join("\n");

  let root = resolved(&[
    ("crates/view", package("view", &view)),
    ("crates/windows-only", package("windows-only", "")),
    ("crates/macos-only", package("macos-only", "")),
    ("crates/wasm-only", package("wasm-only", "")),
  ])?;

  // Whatever this machine is, at least two of the three are foreign to it, and all three are in the closure.
  assert_eq!(
    closures_of(root.path())?["view"].list,
    ["macos-only", "view", "wasm-only", "windows-only"]
  );

  // In the workspace's own file: the dashboard reads the Apple sensors on macOS only, and Windows crates elsewhere.
  let real = real_closures()?;

  assert!(real["the-dash"].contains("macmon"));
  assert!(real["the-dash"].iter().any(|name| name.starts_with("windows")));

  Ok(())
}

#[test]
fn a_dev_dependency_never_enters_a_closure_and_a_build_dependency_does() -> TestResult {
  let root = resolved(&[
    (
      "crates/view",
      package(
        "view",
        "[build-dependencies]\nbuild-tool = { path = \"../build-tool\" }\n\n[dev-dependencies]\ntest-tool = { \
         path = \"../test-tool\" }\n",
      ),
    ),
    ("crates/build-tool", package("build-tool", "")),
    ("crates/test-tool", package("test-tool", "")),
  ])?;

  assert_eq!(closures_of(root.path())?["view"].list, ["build-tool", "view"]);

  // In the workspace's own file: test tools of the engine and the store stay out.
  let real = real_closures()?;

  for tool in ["proptest", "tempfile"] {
    assert!(!real["the-ingest"].contains(tool), "the-ingest compiles {tool}");
    assert!(!real["the-store"].contains(tool), "the-store compiles {tool}");
  }

  Ok(())
}

#[test]
fn a_path_proc_macro_never_enters_a_closure_and_its_dependencies_do() -> TestResult {
  let derive = package(
    "derive",
    "[lib]\nproc-macro = true\n\n[dependencies]\nparser = { path = \"../parser\" }\n",
  );
  let parser = "parser = { path = \"../parser\" }";

  let before = resolved(&[
    ("crates/view", package("view", &format!("[dependencies]\n{parser}\n"))),
    ("crates/derive", derive.clone()),
    ("crates/parser", package("parser", "")),
  ])?;

  // The view starts using the derive: a dependency it compiles, but whose expansion is the view's own source.
  let after = resolved(&[
    (
      "crates/view",
      package(
        "view",
        &format!("[dependencies]\n{parser}\nderive = {{ path = \"../derive\" }}\n"),
      ),
    ),
    ("crates/derive", derive),
    ("crates/parser", package("parser", "")),
  ])?;

  let (before, after) = (closures_of(before.path())?, closures_of(after.path())?);

  assert_eq!(before["view"], after["view"], "the view's keys do not move");
  assert_eq!(after["view"].list, ["parser", "view"]);
  assert_eq!(after["derive"].list, ["parser"], "the derive's own dependencies stay");

  // In the workspace's own file: the store derives with `the-macros` and its closure never names it.
  let real = real_closures()?;

  assert!(proc_macros(&workspace())?.contains("the-macros"));
  assert!(!real["the-store"].contains("the-macros"));
  assert!(real["the-store"].contains("syn"));

  Ok(())
}

/// The workspace packages under `root` whose library is a proc-macro.
fn proc_macros(root: &Path) -> Fallible<BTreeSet<String>> {
  let mut found = BTreeSet::new();

  for manifest in manifests(root)? {
    let table: toml::Table = std::fs::read_to_string(&manifest)?.parse()?;
    let name = table
      .get("package")
      .and_then(|package| package.get("name"))
      .and_then(toml::Value::as_str);

    let proc_macro = table
      .get("lib")
      .and_then(|lib| lib.get("proc-macro"))
      .and_then(toml::Value::as_bool)
      .unwrap_or(false);

    if let Some(name) = name
      && proc_macro
    {
      found.insert(name.to_owned());
    }
  }

  Ok(found)
}

#[test]
fn a_missing_package_or_lock_stops_the_write() -> TestResult {
  let root = resolved(&[("crates/view", package("view", ""))])?;

  assert!(tree(cargo(), root.path(), "nothing-here").is_err_and(|error| error.contains("nothing-here")));

  std::fs::remove_file(root.path().join("Cargo.lock"))?;
  assert!(fresh(cargo(), root.path()).is_err_and(|error| error.contains("Cargo.lock")));

  Ok(())
}

/// The package names in each closure of the workspace's own `closures.lock`, which must be current.
fn real_closures() -> Fallible<BTreeMap<String, BTreeSet<String>>> {
  let (locked, _) = check(&workspace())?;

  Ok(
    locked
      .closures
      .into_iter()
      .map(|(name, entry)| {
        let names = entry
          .list
          .iter()
          .map(|row| row.split(' ').next().unwrap_or_default().to_owned())
          .collect();

        (name, names)
      })
      .collect(),
  )
}

#[test]
fn every_workspace_package_has_a_closure_and_each_hash_is_its_list() -> TestResult {
  let root = workspace();
  let (locked, watched) = check(&root)?;
  let lock = parse(&std::fs::read_to_string(root.join("Cargo.lock"))?)?;
  let macros = proc_macros(&root)?;

  assert_eq!(watched, manifests(&root)?);
  assert_eq!(
    locked.closures.len() + 1,
    watched.len(),
    "one closure per member; the root manifest is virtual"
  );

  for (name, recorded) in &locked.closures {
    // The list, written back as `cargo tree` lines, hashes to the recorded hash.
    let mut listing = String::new();

    for row in &recorded.list {
      let line = match row.split_once(' ') {
        None => {
          let package = lock
            .iter()
            .find(|package| package.name == *row && package.source.is_none())
            .ok_or_else(|| format!("{name} lists {row}, which is no path package of the lock"))?;

          format!("{row} v{} (/{row})", package.version)
        }
        Some((package, rest)) => format!("{package} v{rest}"),
      };

      listing.push_str(&line);
      listing.push('\n');
    }

    assert_eq!(&entry(&listing, &lock)?, recorded, "{name}");
    assert_eq!(
      recorded.list.contains(name),
      !macros.contains(name),
      "{name} is in its own closure, unless it is a proc-macro"
    );
  }

  Ok(())
}

#[test]
fn the_real_ingest_closure_reaches_what_it_links_but_not_its_test_tools() -> TestResult {
  let real = real_closures()?;

  assert!(real["the-ingest"].contains("blake3") && real["the-ingest"].contains("the-store"));

  // A dataset's artifacts are keyed on its adapter crate's closure, which must not reach the engine's download or
  // progress stack: an upgrade there would otherwise re-parse every source.
  assert!(real["the-data"].contains("the-adapter") && real["the-data"].contains("flate2"));

  for engine_only in ["the-ingest", "ureq", "reqwest", "sha2", "tracing-indicatif", "rustls"] {
    assert!(
      !real["the-data"].contains(engine_only),
      "the-data reaches {engine_only}"
    );
  }

  Ok(())
}

// Views and adapter artifacts are keyed on different closures. Kept disjoint beyond the IR and the store they both
// read, a view-only dependency (DSP, resampling) never re-parses a dataset, and an adapter or engine upgrade never
// recomputes a view. The set check covers dependencies not yet added, without naming them.
#[test]
fn the_real_view_closure_shares_nothing_with_the_adapters_beyond_the_ir_and_the_store() -> TestResult {
  let real = real_closures()?;
  let (view, data) = (&real["the-view"], &real["the-data"]);
  let shared: BTreeSet<&String> = real["the-ir"].union(&real["the-store"]).collect();

  assert!(view.contains("the-ir") && view.contains("the-store"));

  for upstream in [
    "the-data",
    "the-adapter",
    "the-ingest",
    "flate2",
    "ureq",
    "reqwest",
    "rustls",
  ] {
    assert!(!view.contains(upstream), "the-view reaches {upstream}");
  }

  assert!(!data.contains("the-view"), "the-data reaches the-view");

  let overlap: Vec<&String> = view
    .iter()
    .filter(|name| !shared.contains(name) && data.contains(*name))
    .collect();

  assert!(
    overlap.is_empty(),
    "the-view and the-data both reach {overlap:?} beyond the IR and the store"
  );

  Ok(())
}

/// The packages of `closure` whose name starts with one of `prefixes`.
fn reached<'a>(closure: &'a BTreeSet<String>, prefixes: &[&str]) -> Vec<&'a String> {
  closure
    .iter()
    .filter(|name| prefixes.iter().any(|prefix| name.starts_with(prefix)))
    .collect()
}

/// The tensor stack: Burn, CubeCL, wgpu, the tokeniser and the ONNX runtime.
const TENSOR_STACK: [&str; 5] = ["burn", "cubecl", "wgpu", "tokenizers", "tract"];

#[test]
fn no_data_view_or_verdict_closure_reaches_the_tensor_stack() -> TestResult {
  let real = real_closures()?;

  for side in [
    "the-store",
    "the-ir",
    "the-adapter",
    "the-ingest",
    "the-data",
    "the-view",
    "the-verdict",
  ] {
    assert_eq!(reached(&real[side], &TENSOR_STACK), [] as [&String; 0], "{side}");
  }

  assert!(
    !reached(&real["the-nn"], &["burn"]).is_empty(),
    "the stack is in the workspace"
  );

  Ok(())
}

#[test]
fn the_dashboard_side_reaches_no_tensor_library() -> TestResult {
  let real = real_closures()?;

  for side in ["the-dash", "the-runs", "the-hub", "the-formats"] {
    assert_eq!(reached(&real[side], &TENSOR_STACK), [] as [&String; 0], "{side}");
    assert!(
      !real[side].contains("the-compute") && !real[side].contains("the-nn"),
      "{side}"
    );
  }

  Ok(())
}

#[test]
fn the_train_closure_reaches_no_tokeniser_no_network_and_no_probe() -> TestResult {
  let real = real_closures()?;
  let train = &real["the-train"];

  let banned = [
    "tokenizers",
    "the-text",
    "ureq",
    "reqwest",
    "rustls",
    "the-hub",
    "the-ingest",
    "sysinfo",
    "macmon",
    "nvml-wrapper",
    "the-dash",
  ];

  assert_eq!(reached(train, &banned), [] as [&String; 0]);
  assert!(train.contains("burn") && train.contains("the-nn"));

  Ok(())
}

#[test]
fn the_kernels_are_plain_rust_by_default() -> TestResult {
  let real = real_closures()?;
  let kernels = &real["the-kernels"];

  assert_eq!(reached(kernels, &["burn", "cubecl", "the-compute"]), [] as [&String; 0]);
  let beyond_the_store: Vec<&String> = kernels.difference(&real["the-store"]).collect();
  assert_eq!(
    beyond_the_store,
    ["the-kernels"],
    "nothing the store does not already compile"
  );

  Ok(())
}

/// The network crates a producer closure must not reach: the clients, their TLS stack and the HTTP servers.
const NETWORK: [&str; 5] = ["ureq", "reqwest", "hyper", "axum", "rustls"];

// A producer's key hashes its crate's default closure, so a transport change would re-key every dataset, view, floor
// and plan if the engine, the Hub or the text crate compiled the socket stack by default.
#[test]
fn no_default_closure_of_the_engine_the_hub_or_the_text_holds_a_network_stack() -> TestResult {
  let real = real_closures()?;

  for side in ["the-ingest", "the-hub", "the-text"] {
    assert!(
      real[side].contains(side) && real[side].contains("the-store"),
      "{side} has a closure"
    );
    assert_eq!(reached(&real[side], &NETWORK), [] as [&String; 0], "{side}");
  }

  Ok(())
}

#[test]
fn the_dashboard_serves_but_holds_no_client_stack() -> TestResult {
  let real = real_closures()?;
  let dash = &real["the-dash"];

  for server in ["axum", "hyper", "tokio", "the-io"] {
    assert!(dash.contains(server), "the-dash holds {server}");
  }

  assert_eq!(reached(dash, &["ureq", "reqwest", "rustls"]), [] as [&String; 0]);

  Ok(())
}

// Burn brings tokio to the training crates, so tokio is allowed there; the runtime crate and the HTTP stack are not.
#[test]
fn the_data_view_and_verdict_closures_hold_no_runtime_crate_or_server() -> TestResult {
  let real = real_closures()?;

  for side in ["the-data", "the-view", "the-verdict"] {
    assert!(
      real[side].contains(side) && real[side].contains("the-store"),
      "{side} has a closure"
    );
    assert_eq!(
      reached(&real[side], &["the-io", "reqwest", "hyper", "axum"]),
      [] as [&String; 0],
      "{side}"
    );
  }

  Ok(())
}

// A plan waits on the store's tier through the runtime, so the training crate holds the runtime crate; it still
// compiles no HTTP client or server.
#[test]
fn the_train_closure_holds_the_runtime_crate_but_no_server() -> TestResult {
  let real = real_closures()?;
  let train = &real["the-train"];

  assert!(train.contains("the-io"), "the-train waits on the runtime");
  assert_eq!(reached(train, &["reqwest", "hyper", "axum"]), [] as [&String; 0]);

  Ok(())
}

#[test]
fn the_adapter_closure_holds_no_runtime() -> TestResult {
  let real = real_closures()?;
  let adapter = &real["the-adapter"];

  assert!(
    adapter.contains("the-adapter") && adapter.contains("the-ir"),
    "the adapter has a closure"
  );
  assert!(!adapter.contains("tokio") && !adapter.contains("the-io"));

  Ok(())
}

#[test]
fn the_io_reaches_no_tensor_library() -> TestResult {
  let real = real_closures()?;
  let io = &real["the-io"];

  assert!(
    io.contains("tokio") && io.contains("the-store"),
    "the-io holds the runtime"
  );
  assert_eq!(reached(io, &TENSOR_STACK), [] as [&String; 0]);
  assert!(!io.contains("the-compute") && !io.contains("the-nn"));

  Ok(())
}

// Written against either client, so swapping the one HTTP client for another keeps it green.
#[test]
fn the_facade_holds_the_runtime_and_a_network_client() -> TestResult {
  let real = real_closures()?;
  let facade = &real["the"];

  assert!(facade.contains("the-io"), "the facade holds the runtime");
  assert!(
    facade.contains("ureq") || facade.contains("reqwest"),
    "the facade turns the downloads on"
  );

  Ok(())
}

// One HTTP client at any time: the facade's downloads run on reqwest with ring's TLS, and nothing compiles the client
// it replaced or the TLS provider its default features would pull. The one exception is a build script: the CUDA
// backend's LLVM bundler fetches LLVM with ureq (on ring) while it compiles, so a closure that turns CUDA on (the
// Python package's on Linux and Windows) lists ureq beside the bundler. No code of this workspace calls it. ureq
// 3.6 moved its `rustls` feature, which the bundler turns on, to aws-lc-rs: the lock holds ureq at 3.5.2 until the
// bundler stops asking for it, and this test refuses a lock that moves it.
#[test]
fn the_facade_closure_holds_reqwest_and_only_the_llvm_bundler_brings_ureq() -> TestResult {
  let real = real_closures()?;
  let facade = &real["the"];

  for wanted in ["reqwest", "rustls", "ring", "webpki-roots"] {
    assert!(facade.contains(wanted), "the facade holds {wanted}");
  }

  for (name, closure) in &real {
    assert_eq!(reached(closure, &["aws-lc-rs"]), [] as [&String; 0], "{name}");

    if !closure.contains("tracel-llvm-bundler") {
      assert_eq!(reached(closure, &["ureq"]), [] as [&String; 0], "{name}");
    }
  }

  assert!(!facade.contains("ureq"), "the facade's default build compiles no ureq");

  Ok(())
}
