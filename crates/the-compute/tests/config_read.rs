//! A configuration that was read from files before `init` is reported as such, and no device is listed under it.

use burn::tensor::{Device, Tensor};
use the_compute::{ComputeError, Settings, devices, init};

#[test]
fn a_configuration_read_before_init_lists_no_device() {
  // A backward pass reads Burn's settings from files and variables, which fixes them for the process.
  let x = Tensor::<1>::from_floats([1.0, 2.0], &Device::flex().autodiff()).require_grad();
  let gradients = the_compute::ops::sum_all(x.clone() * x.clone()).backward();
  assert!(x.grad(&gradients).is_some());

  let tuning = tempfile::tempdir().expect("a temporary folder");
  let settings = Settings::in_dir(tuning.path());

  let refused = init(&settings);
  assert!(matches!(refused, Err(ComputeError::ConfigAlreadyRead)), "{refused:?}");

  assert!(
    devices(&settings).is_empty(),
    "no device is opened under a configuration read from files"
  );
}
