//! A plan asks the tier a window of runs per call; many runs verify side by side as they verify one by one.

use std::sync::atomic::Ordering;

use the_store::{Key, Store};

use super::{Planned, plan, verify, verify_many};
use crate::error::RunsError;
use crate::segment::chain::tests::counted;
use crate::testing::{self, Synthetic};

/// The planned runs no store knows.
const UNKNOWN_RUNS: usize = 40;

/// The runs verified together.
const VERIFIED_RUNS: u64 = 5;

/// How often the failing set is verified.
const FAILING_ROUNDS: usize = 20;

#[test]
fn a_plan_asks_the_tier_in_windows() -> Result<(), Box<dyn std::error::Error>> {
  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (store, counts) = counted(root.path(), drive.path(), true)?;

  let planned: Vec<Planned> = (0..UNKNOWN_RUNS)
    .map(|index| Planned {
      name: format!("planned/{index}"),
      key: Key::from(blake3::hash(format!("planned run {index}").as_bytes())),
      bill: Key::from(blake3::hash(b"bill")),
      arm: "base".to_owned(),
      seed: index as u64,
      held_out: "S01".to_owned(),
      spec: serde_json::Value::Null,
    })
    .collect();

  let rows = plan(&store, &planned)?;

  assert_eq!(rows.len(), UNKNOWN_RUNS, "a row per planned run, in plan order");
  assert!(rows.iter().zip(&planned).all(|(row, run)| row.key == run.key));
  assert_eq!(counts.manifests.load(Ordering::Relaxed), 3, "40 runs in windows of 16");
  assert_eq!(counts.manifest.load(Ordering::Relaxed), 0);

  Ok(())
}

/// A store holding [`VERIFIED_RUNS`] finished runs, and their keys as typed ids.
fn verified() -> Result<(tempfile::TempDir, Store, Vec<String>), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let mut ids = Vec::new();

  for seed in 0..VERIFIED_RUNS {
    let spec = Synthetic {
      seed: 4_500 + seed,
      ..Synthetic::default()
    };
    ids.push(testing::run(&store, &spec)?.to_hex());
  }

  Ok((root, store, ids))
}

#[test]
fn verify_many_equals_verify_in_order() -> Result<(), Box<dyn std::error::Error>> {
  let (_root, store, ids) = verified()?;

  let one_by_one = ids
    .iter()
    .map(|id| verify(&store, id).map(|report| format!("{report:?}")))
    .collect::<Result<Vec<_>, _>>()?;

  for threads in [1, 8] {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
    let together = pool.install(|| verify_many(&store, &ids))?;
    let together: Vec<String> = together.iter().map(|report| format!("{report:?}")).collect();

    assert_eq!(together, one_by_one, "in input order on {threads} threads");
  }

  Ok(())
}

#[test]
fn verify_many_reports_the_lowest_failing_index() -> Result<(), Box<dyn std::error::Error>> {
  let (_root, store, mut ids) = verified()?;

  ids[1] = "no-such-run-1".to_owned();
  ids[3] = "no-such-run-3".to_owned();

  let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build()?;

  for _ in 0..FAILING_ROUNDS {
    match pool.install(|| verify_many(&store, &ids)) {
      Err(RunsError::UnknownRun { id }) => assert_eq!(id, "no-such-run-1"),
      other => panic!("expected the unknown run at index 1, got {other:?}"),
    }
  }

  Ok(())
}
