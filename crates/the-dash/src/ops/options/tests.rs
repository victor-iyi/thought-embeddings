//! The defaults a machine gets, the devices a form offers and the text encoder a machine is told to use.

use super::*;

/// A text encoder of `bytes`, stored or not.
const fn encoder(name: &str, bytes: u64, stored: bool) -> Encoder<'_> {
  Encoder { name, bytes, stored }
}

#[test]
fn a_build_without_a_gpu_backend_trains_on_the_cpu_and_says_why() {
  let compiled = serde_json::json!([{ "id": "flex:0", "backend": "flex", "name": "aarch64 CPU" }]);
  let sample = SystemSample {
    dev: vec![the_runs::probe::DeviceSample {
      id: "metal:0".to_owned(),
      ..the_runs::probe::DeviceSample::default()
    }],
    ..SystemSample::default()
  };

  let (device, why) = device(&compiled);
  let offered = devices(&compiled, &sample, &device);
  let defaults = defaults(&compiled, &device, why);

  assert_eq!(defaults.device, "flex:0", "named as `/api/meta` and `--device` name it");
  assert_eq!(defaults.devices, ["flex:0"]);
  assert!(defaults.why[0].contains("no GPU it can train on"), "{:?}", defaults.why);
  assert_eq!(
    offered
      .iter()
      .map(|device| (device.id.as_str(), device.compiled, device.recommended))
      .collect::<Vec<_>>(),
    [("flex:0", true, true), ("metal:0", false, false)]
  );
  assert_eq!(trainers(&compiled, None), 1);
}

#[test]
fn a_matrix_takes_every_gpu_this_build_trains_on_and_the_job_limit_follows() {
  let compiled = serde_json::json!([
    { "id": "flex:0", "backend": "flex", "name": "CPU" },
    { "id": "cuda:0", "backend": "cuda", "name": "A100", "memory_bytes": 80_u64 << 30 },
    { "id": "cuda:1", "backend": "cuda", "name": "A100", "memory_bytes": 80_u64 << 30 },
  ]);

  let (device, why) = device(&compiled);
  let defaults = defaults(&compiled, &device, why);

  assert_eq!(defaults.device, "cuda:0");
  assert_eq!(defaults.devices, ["cuda:0", "cuda:1"]);
  assert!(defaults.why[1].contains(": 2 (cuda:0, cuda:1)"), "{:?}", defaults.why);
  assert_eq!(trainers(&compiled, None), 2);
  assert_eq!(trainers(&compiled, Some(0)), 1, "at least one");
  assert_eq!(trainers(&compiled, Some(100)), TRAINERS, "at most the cap");
}

#[test]
fn the_recommended_encoder_and_its_reason_agree() {
  let large = serde_json::json!([{ "id": "cuda:0", "memory_bytes": 80_u64 << 30 }]);
  let laptop = serde_json::json!([{ "id": "metal:0", "memory_bytes": 64_u64 << 30, "unified_memory": true }]);
  let encoders = [
    encoder("tiny", 5, false),
    encoder("small", 10, true),
    encoder("large", 1000, true),
  ];

  let (name, why) = recommended(&large, &encoders).unwrap_or_default();
  assert_eq!(name, "large");
  assert!(why.contains("largest text encoder of the registry"), "{why}");

  let (name, why) = recommended(&laptop, &encoders).unwrap_or_default();
  assert_eq!(name, "small", "a stored model beats a smaller one the store lacks");
  assert!(why.contains("smallest text encoder this store holds"), "{why}");

  let (name, why) = recommended(&laptop, &encoders[..1]).unwrap_or_default();
  assert_eq!(name, "tiny");
  assert!(why.contains("smallest text encoder of the registry"), "{why}");

  assert_eq!(recommended(&laptop, &[]), None);
}
