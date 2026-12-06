//! Two processes build byte-identical weights, and the default encoder's initial-weight digest equals the committed
//! one.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

use std::path::Path;
use std::process::Command;

use burn::module::Module;
use burn::store::{BurnpackStore, ModuleSnapshot, bridge};
use burn::tensor::Device;
use the_nn::blocks::{AttentivePool, RotaryStack};
use the_nn::config::{EncoderConfig, ParamShape, StackConfig};
use the_nn::init::{Scheme, by_role, digest, fill, initial, param_id, shapes, values};

// Printed by this test (run with `--nocapture`) when the constant was set. A change to the draw, a scheme, the path
// hash or a path of the default encoder changes it, and so would a maths-library call that differs between machines:
// CI runs it on Linux and macOS.
/// The digest of the default encoder's initial weights at seed 0, `d_e = 768`.
const DEFAULT_ENCODER_DIGEST: &str = "047632106980bdf91d5991bb17394dee1517ab9ab46ef3bde13c542c107bbb72";

/// The variable that turns this binary into the child of the two-process test: the path of the `.bpk` to write.
const CHILD: &str = "NN_INIT_CHILD_BPK";

/// A module with a temporal stack and a pool, the blocks this crate builds now.
#[derive(Module, Debug)]
struct Net {
  /// The temporal stack.
  temporal: RotaryStack,
  /// The pool over it.
  pool: AttentivePool,
}

/// The default temporal stack and a pool over its width, filled with `seed`.
fn net(seed: u64) -> Net {
  let device = Device::flex();
  let config = StackConfig::temporal();
  let net = Net {
    temporal: RotaryStack::new(&config, 0.1, 0, &device).expect("the default stack builds"),
    pool: AttentivePool::new(config.width as usize, &device),
  };

  fill(net, seed, &by_role).expect("the net fills")
}

/// Writes `module` as burnpack to `path`.
fn save<M: Module>(module: &M, path: &Path) {
  module
    .save_into(&mut BurnpackStore::from_file(path).overwrite(true))
    .expect("the burnpack writes");
}

#[test]
fn the_default_encoders_initial_weights_have_the_committed_digest() {
  let shapes = EncoderConfig::default().parameter_shapes(768);
  let weights = initial(0, &shapes, &by_role).expect("every default shape has a scheme");

  let got = digest(&weights).to_hex();
  println!("default encoder initial-weight digest: {got}");

  assert_eq!(got, DEFAULT_ENCODER_DIGEST);
}

#[test]
fn two_processes_build_byte_identical_weights() {
  if let Some(path) = std::env::var_os(CHILD) {
    save(&net(7), Path::new(&path));
    return;
  }

  let scratch = tempfile::tempdir().expect("a scratch folder");
  let mut written = Vec::new();

  for run in 0..2 {
    let path = scratch.path().join(format!("model-{run}.bpk"));
    let status = Command::new(std::env::current_exe().expect("this test binary"))
      .args([
        "--exact",
        "two_processes_build_byte_identical_weights",
        "--test-threads",
        "1",
      ])
      .env(CHILD, &path)
      .env("THE_NO_DOTENV", "1")
      .status()
      .expect("the child runs");

    assert!(status.success(), "child {run}: {status}");
    written.push(std::fs::read(&path).expect("the child wrote its weights"));
  }

  let here = scratch.path().join("model-here.bpk");
  let net = net(7);
  save(&net, &here);

  let weights: usize = shapes(&net)
    .expect("float parameters only")
    .iter()
    .map(ParamShape::len)
    .sum();
  assert!(
    written[0].len() >= 4 * weights,
    "{} bytes hold {weights} f32 weights",
    written[0].len()
  );
  assert_eq!(written[0], written[1], "two processes");
  assert_eq!(
    written[0],
    std::fs::read(&here).expect("written here"),
    "a third build in this process"
  );
}

#[test]
fn fill_gives_each_parameter_its_drawn_values_and_its_path_id() {
  let net = net(3);
  let shapes = shapes(&net).expect("float parameters only");
  let want = initial(3, &shapes, &by_role).expect("schemes apply");

  for (tensor, want) in net.collect(None, None, false).into_iter().zip(&want) {
    assert_eq!(tensor.name, want.path);
    assert_eq!(tensor.param_id, Some(param_id(&want.path).val()), "{}", want.path);

    let values: Vec<f32> = bridge::into_data(tensor)
      .expect("readable")
      .try_to_vec()
      .expect("f32 data");
    assert_eq!(values, want.values, "{}", want.path);
  }
}

#[test]
fn a_reloaded_burnpack_keeps_the_parameter_ids() {
  let scratch = tempfile::tempdir().expect("a scratch folder");
  let path = scratch.path().join("model.bpk");
  save(&net(5), &path);

  let device = Device::flex();
  let config = StackConfig::temporal();
  let mut fresh = Net {
    temporal: RotaryStack::new(&config, 0.1, 0, &device).expect("the default stack builds"),
    pool: AttentivePool::new(config.width as usize, &device),
  };
  let result = fresh
    .load_from(&mut BurnpackStore::from_file(&path))
    .expect("the burnpack reads");

  assert!(
    result.missing.is_empty() && result.unused.is_empty() && result.errors.is_empty(),
    "{result:?}"
  );
  for tensor in fresh.collect(None, None, false) {
    assert_eq!(tensor.param_id, Some(param_id(&tensor.name).val()), "{}", tensor.name);
  }
}

#[test]
fn the_blocks_parameters_are_the_ones_a_config_describes() {
  let net = net(1);
  let config = StackConfig::temporal();
  let mut want = Vec::new();
  config.parameter_shapes("temporal", &mut want);
  want.push(ParamShape::new("pool.score.weight", &[config.width as usize, 1]));
  want.push(ParamShape::new("pool.score.bias", &[1]));

  assert_eq!(shapes(&net).expect("float parameters only"), want);
}

#[test]
fn every_scheme_draws_within_its_bounds() {
  let map = values(9, "a.weight", &[64, 32], Scheme::FanIn).expect("a map has a fan-in");
  let conv = values(9, "b.weight", &[8, 4, 25], Scheme::FanIn).expect("a convolution has a fan-in");
  let wide = values(9, "c", &[1000], Scheme::Uniform { bound: 2.0 }).expect("a bound is enough");

  assert!(map.iter().all(|value| value.abs() < 0.125), "1 / sqrt 64");
  assert!(conv.iter().all(|value| value.abs() < 0.1), "1 / sqrt 100");
  assert!(wide.iter().all(|value| value.abs() < 2.0));
  assert!(
    wide.iter().any(|value| value.abs() > 1.5),
    "the draws spread over the interval"
  );
  assert_eq!(values(9, "d.bias", &[3], Scheme::Zeros).expect("zeros"), [0.0; 3]);
  assert_eq!(values(9, "d.gamma", &[3], Scheme::Ones).expect("ones"), [1.0; 3]);
  assert_ne!(
    map,
    values(10, "a.weight", &[64, 32], Scheme::FanIn).expect("another seed")
  );
  assert_ne!(
    map,
    values(9, "e.weight", &[64, 32], Scheme::FanIn).expect("another path")
  );
  assert!(
    values(9, "f.weight", &[5], Scheme::FanIn).is_err(),
    "a vector has no fan-in"
  );
}
