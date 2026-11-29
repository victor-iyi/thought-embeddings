//! Device names parse and the error lists the choices; `auto` never picks a backend that is not compiled in; a missing
//! backend's error is the cargo command; an argument outranks `THE_DEVICE`.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::LazyLock;

use the_compute::{
  BUILT, Backend, Compute, ComputeError, DeviceId, DeviceIdentity, DeviceSpec, FloatKind, Precision, Settings, devices,
};
use the_store::Cancel;

// One folder per test binary, as the binaries of a crate run side by side. Fixed, since a static TempDir is never
// dropped and would leak; a GPU run reuses its warm tuning cache on purpose.
/// One tuning folder for the whole binary: every test resolves under the same settings, as one process must.
static TUNING: LazyLock<PathBuf> = LazyLock::new(|| {
  the_store::scratch_root()
    .expect("a scratch folder in the workspace")
    .join(concat!(
      env!("CARGO_PKG_NAME"),
      "-",
      env!("CARGO_CRATE_NAME"),
      "-tuning"
    ))
});

/// The settings every test of this binary uses.
fn settings() -> Settings {
  Settings::in_dir(TUNING.as_path())
}

#[test]
fn device_names_parse() {
  let named = |backend, index| DeviceSpec::Named(DeviceId::new(backend, index));

  assert_eq!("auto".parse::<DeviceSpec>().expect("auto"), DeviceSpec::Auto);
  assert_eq!("flex".parse::<DeviceSpec>().expect("flex"), named(Backend::Flex, 0));
  assert_eq!("metal".parse::<DeviceSpec>().expect("metal"), named(Backend::Metal, 0));
  assert_eq!("cuda:1".parse::<DeviceSpec>().expect("cuda:1"), named(Backend::Cuda, 1));
  assert_eq!(
    " rocm:3 ".parse::<DeviceSpec>().expect("rocm:3"),
    named(Backend::Rocm, 3)
  );
  assert_eq!(
    "vulkan:0".parse::<DeviceSpec>().expect("vulkan:0"),
    named(Backend::Vulkan, 0)
  );

  for backend in Backend::ALL {
    let spec = named(backend, 2);
    assert_eq!(
      spec.to_string().parse::<DeviceSpec>().expect("a spec's own text"),
      spec,
      "{spec} round-trips"
    );
  }
}

#[test]
fn a_bad_name_lists_every_choice() {
  for text in ["gpu", "cuda:", "cuda:x", "cuda:-1", "metal:1:2", "", "Metal", "auto:0"] {
    let Err(ComputeError::Spec(message)) = text.parse::<DeviceSpec>() else {
      panic!("`{text}` must not parse");
    };

    for choice in ["auto", "flex", "metal", "cuda", "rocm", "vulkan", ":INDEX"] {
      assert!(
        message.contains(choice),
        "the error for `{text}` names `{choice}`: {message}"
      );
    }
  }
}

/// A device identity as a run's first event and every state card write it: the golden the serde form must match.
const IDENTITY_JSON: &str = concat!(
  r#"{"id":"metal:0","backend":"metal","index":0,"name":"Apple M5","memory_bytes":null,"unified_memory":true,"#,
  r#""driver":"msl","floats":["f64","f32","f16","bf16"],"#,
  r#""fingerprint":"00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff"}"#
);

#[test]
fn the_serialised_names_and_identity_are_unchanged() {
  assert_eq!(
    serde_json::to_string(&Backend::ALL).expect("backends"),
    r#"["flex","metal","cuda","rocm","vulkan"]"#
  );
  assert_eq!(
    serde_json::to_string(&Precision::ALL).expect("precisions"),
    r#"["f32","f16","bf16"]"#
  );
  assert_eq!(
    serde_json::to_string(&FloatKind::ALL).expect("floats"),
    r#"["f64","f32","f16","bf16"]"#
  );

  let identity: DeviceIdentity = serde_json::from_str(IDENTITY_JSON).expect("the golden reads");

  assert_eq!(serde_json::to_string(&identity).expect("an identity"), IDENTITY_JSON);
  assert_eq!(identity.id, DeviceId::new(Backend::Metal, 0));

  let disagrees = IDENTITY_JSON.replace(r#""index":0"#, r#""index":1"#);
  assert!(
    serde_json::from_str::<DeviceIdentity>(&disagrees).is_err(),
    "an id and fields that disagree are refused"
  );
}

#[test]
fn flex_is_always_built_and_auto_tries_it_last() {
  assert_eq!(BUILT.last(), Some(&Backend::Flex));
  assert!(Backend::Flex.is_built());
  assert_eq!(Backend::Flex.feature(), None);
}

#[test]
fn auto_picks_a_backend_that_is_compiled_in() {
  let compute = Compute::resolve(Some(DeviceSpec::Auto), &settings()).expect("auto finds a device");
  let identity = compute.identity();

  assert!(
    BUILT.contains(&identity.id.backend),
    "{} is not compiled in",
    identity.id.backend
  );
  assert_eq!(identity.id.index, 0);
  assert_eq!(identity.id.to_string(), format!("{}:0", identity.id.backend));
}

#[test]
fn a_missing_backend_says_how_to_build_it() {
  for backend in Backend::ALL.into_iter().filter(|backend| !backend.is_built()) {
    let feature = backend
      .feature()
      .expect("only Flex has no feature, and it is always built");
    let error = Compute::resolve(Some(DeviceId::new(backend, 0).into()), &settings()).expect_err("not compiled in");

    assert!(
      matches!(error, ComputeError::NotCompiled { backend: b, feature: f } if b == backend && f == feature),
      "{error:?}"
    );

    let message = error.to_string();
    assert!(
      message.contains(&format!("cargo build --release --features the-compute/{feature}")),
      "{message}"
    );
  }
}

/// The variable that marks the child process of the test below.
const CHILD: &str = "THE_COMPUTE_DEVICES_CHILD";

/// The child's test, run by exact name.
const AUTHORITY: &str = "an_argument_outranks_the_variable";

#[test]
fn an_argument_outranks_the_variable() {
  if the_store::env_var(CHILD).is_some() {
    // `flex:1` is a device no machine has, so only a read of the variable can produce this error.
    let from_variable = Compute::resolve(None, &settings()).expect_err("`THE_DEVICE=flex:1` names no device");
    assert!(matches!(from_variable, ComputeError::NoDevice(_)), "{from_variable:?}");

    let from_argument = Compute::resolve(Some(DeviceSpec::FLEX), &settings()).expect("the argument wins");
    assert_eq!(from_argument.identity().id.to_string(), "flex:0");

    return;
  }

  // A variable cannot be set in this process without `unsafe`, so the test runs again in a child that has it.
  let child = Command::new(std::env::current_exe().expect("the test binary"))
    .args(["--exact", AUTHORITY, "--test-threads", "1"])
    .env(CHILD, "1")
    .env("THE_DEVICE", "flex:1")
    .env("THE_NO_DOTENV", "1")
    .output()
    .expect("the child starts");
  let printed = String::from_utf8_lossy(&child.stdout);

  assert!(child.status.success(), "the child failed:\n{printed}");
  assert!(printed.contains("1 passed"), "the child ran the test:\n{printed}");
}

#[test]
fn flex_resolves_and_says_what_it_is() {
  let compute = Compute::resolve(Some(DeviceSpec::FLEX), &settings()).expect("flex is always there");
  let identity = compute.identity();

  assert_eq!(identity.id, DeviceId::new(Backend::Flex, 0));
  assert_eq!(identity.id.to_string(), "flex:0");
  assert!(identity.floats.contains(&FloatKind::F32), "{:?}", identity.floats);
  assert_eq!(identity.fingerprint.to_string().len(), 64);
  assert!(compute.training().is_autodiff());
  assert!(!compute.device().is_autodiff());
}

#[test]
fn flex_has_one_device() {
  let error = Compute::resolve(Some(DeviceId::new(Backend::Flex, 1).into()), &settings())
    .expect_err("there is no second Flex device");

  assert!(matches!(error, ComputeError::NoDevice(_)), "{error:?}");
}

#[test]
fn every_listed_device_names_a_built_backend() {
  let listed = devices(&settings());

  assert!(
    listed.iter().any(|identity| identity.id.to_string() == "flex:0"),
    "{listed:?}"
  );
  assert!(
    listed.iter().all(|identity| BUILT.contains(&identity.id.backend)),
    "{listed:?}"
  );
}

#[test]
fn only_f32_is_planned() {
  let compute = Compute::resolve(Some(DeviceSpec::FLEX), &settings()).expect("flex");
  let plan = compute.plan(Precision::F32).expect("f32 is enabled");

  assert_eq!(plan.compute, FloatKind::F32);
  assert!((plan.loss_scale - 1.0).abs() < f32::EPSILON);

  for (precision, lacks) in [
    (Precision::F16, "dynamic loss scaler"),
    (Precision::Bf16, "precision check"),
  ] {
    let error = compute.plan(precision).expect_err("reduced precisions are refused");

    assert!(
      matches!(error, ComputeError::PrecisionGate { precision: p, .. } if p == precision),
      "{error:?}"
    );
    let message = error.to_string();
    assert!(message.contains(lacks) && message.contains("flex:0"), "{message}");
  }
}

#[test]
fn the_tuning_digest_of_a_flex_build_is_that_of_no_files() {
  let compute = Compute::resolve(Some(DeviceSpec::FLEX), &settings()).expect("flex");

  let first = compute.tuning_digest(&Cancel::new()).expect("a digest");
  let second = compute.tuning_digest(&Cancel::new()).expect("a digest");

  assert_eq!(first, second, "the digest is a function of the files");
}

/// Whether a line of Rust source calls Burn's `Device::default` in code, not in a comment.
fn calls_device_default(line: &str) -> bool {
  let needle = concat!("Device", "::default");
  let code = line.split_once("//").map_or(line, |(code, _)| code);

  code.match_indices(needle).any(|(at, _)| {
    // `CpuDevice::default` is another type: the character before must not continue an identifier.
    !code[..at]
      .chars()
      .next_back()
      .is_some_and(|before| before.is_alphanumeric() || before == '_')
  })
}

/// Every `.rs` file under `dir`, skipping build output, virtual environments and hidden folders.
fn rust_files(dir: &Path, found: &mut Vec<PathBuf>) {
  let Ok(listing) = std::fs::read_dir(dir) else { return };

  for entry in listing.flatten() {
    let path = entry.path();
    let name = entry.file_name();
    let name = name.to_string_lossy();

    if path.is_dir() {
      if !(name.starts_with('.') || name == "target" || name == "node_modules") {
        rust_files(&path, found);
      }
    } else if name.ends_with(".rs") {
      found.push(path);
    }
  }
}

#[test]
fn the_grep_sees_a_call_and_ignores_comments_and_other_types() {
  assert!(calls_device_default(concat!(
    "let d = burn::tensor::Device",
    "::default();"
  )));
  assert!(calls_device_default(concat!(
    "let d = Device",
    "::default(); // explicit"
  )));
  assert!(!calls_device_default(concat!(
    "// Device",
    "::default() reads BURN_DEVICE"
  )));
  assert!(!calls_device_default(concat!("/// never call `Device", "::default()`")));
  assert!(!calls_device_default(concat!("let d = CpuDevice", "::default();")));
}

#[test]
fn no_crate_calls_device_default() {
  let workspace = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
  let mut files = Vec::new();

  for folder in ["crates", "bindings"] {
    rust_files(&workspace.join(folder), &mut files);
  }

  assert!(
    files.len() > 100,
    "the walk found the workspace's sources: {} files",
    files.len()
  );

  let mut calls = Vec::new();

  for file in &files {
    let text = std::fs::read_to_string(file).expect("a readable source file");

    for (number, line) in text.lines().enumerate() {
      if calls_device_default(line) {
        calls.push(format!("{}:{}: {}", file.display(), number + 1, line.trim()));
      }
    }
  }

  assert!(
    calls.is_empty(),
    "{} reads BURN_DEVICE; resolve a `the_compute::Compute` instead:\n{}",
    concat!("`Device", "::default()`"),
    calls.join("\n")
  );
}
