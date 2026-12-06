//! The open file a test or an example hands [`attempt::begin`](crate::attempt::begin) when it begins attempts itself.

use std::collections::BTreeMap;

use serde_json::json;
use the_store::Key;

use crate::AttemptId;
use crate::event::{Fold, Host, Open, SCHEMA};
use crate::live::host_name;

/// The open file of an attempt of `run` named `name`, on the device `device`, built for the numerics `build`, on this
/// host; [`attempt::begin`](crate::attempt::begin) sets its run, attempt and id.
///
/// # Examples
///
/// ```
/// use the_store::Key;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let run: Key = "ab".repeat(32).parse()?;
/// let open = the_runs::testing::open_file(run, "demo", "test:0", "epoch");
///
/// assert_eq!((open.name.as_str(), open.device["id"].as_str()), ("demo", Some("test:0")));
/// # Ok(())
/// # }
/// ```
#[must_use]
pub fn open_file(run: Key, name: &str, device: &str, build: &str) -> Open {
  Open {
    schema: SCHEMA.to_owned(),
    run,
    attempt: 0,
    id: AttemptId::from_bytes([0; 8]),
    name: name.to_owned(),
    experiment: "demo".to_owned(),
    arm: "base".to_owned(),
    scratch: true,
    dataset: "demo".to_owned(),
    tasks: Vec::new(),
    protocol: "loso".to_owned(),
    seed: 1,
    fold: Fold::default(),
    recipe: json!({ "name": name }),
    exec: json!({}),
    inputs: run,
    unit: super::UNIT.to_owned(),
    total: None,
    build: json!({ "numerics": build }),
    host: Host {
      name: host_name().to_owned(),
      os: std::env::consts::OS.to_owned(),
      cores: 1,
      memory_bytes: 0,
    },
    device: json!({ "id": device }),
    numerics: json!({}),
    text: json!({}),
    refused: BTreeMap::new(),
    pid: std::process::id(),
  }
}
