//! A state published the way a run's lifecycle publishes one, for a benchmark that needs one without a run, and the
//! row `state/seal` that times that publication.

use the::runs::AttemptId;
use the::runs::artifacts::{StatePart, publish_state};
use the::runs::segment::chain::Attempt;
use the::runs::testing::EPOCH;
use the::store::{Artifact, Key, Store};

use crate::error::{BenchError, check};
use crate::suite::Suite;

/// The files of the state `state/seal` publishes: each a name and its length, sized as a small model's.
const SEAL_FILES: [(&str, usize); 6] = [
  ("model.bpk", 1 << 20),
  ("objective.bpk", 64),
  ("optim.bpk", 2 << 20),
  ("montage.json", 2048),
  ("montage/basis.npy", 16 << 10),
  ("cursor.json", 256),
];

/// Publishes `files` in `store` as the `part` state at `unit` of the first attempt of `run`.
///
/// # Errors
///
/// [`BenchError::Other`] when the store refuses the state.
pub(crate) fn publish(
  store: &Store,
  run: &Key,
  unit: u64,
  part: StatePart,
  files: Vec<(String, Vec<u8>)>,
) -> Result<Artifact, BenchError> {
  let attempt = Attempt {
    number: 1,
    id: AttemptId::from_bytes([0, 0, 0, 0, 0, 0, 0, 1]),
    restored: None,
  };
  let card = serde_json::json!({ "bench": "state" });

  let (state, _) = publish_state(store, run, unit, &attempt, part, EPOCH, files, &card).map_err(BenchError::other)?;

  Ok(state)
}

/// The benchmark `state/seal`: one full state's files through [`publish`], into a fresh store each time.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the state cannot be published, or the files written side by side make another key
/// than the same files written one after another.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  suite.bench("state/seal", |b| {
    let scratch = b.scratch();
    let files = || -> Vec<(String, Vec<u8>)> {
      SEAL_FILES
        .into_iter()
        .map(|(name, len)| (name.to_owned(), vec![7_u8; len]))
        .collect()
    };
    let run = Key::from_bytes([3; 32]);

    // Before the clock: on a pool of one thread the files are written in order, as a serial write would.
    let one = rayon::ThreadPoolBuilder::new()
      .num_threads(1)
      .build()
      .map_err(BenchError::other)?;
    let (one_store, many_store) = (scratch.store()?, scratch.store()?);
    let serial = one.install(|| publish(&one_store, &run, 1, StatePart::Full, files()))?;
    let parallel = publish(&many_store, &run, 1, StatePart::Full, files())?;

    check(
      serial.manifest.key == parallel.manifest.key,
      "the parallel write has the serial write's key",
    )?;

    b.throughput_bytes(parallel.manifest.total_bytes());

    b.try_iter_with_setup(
      || scratch.store(),
      |store| publish(&store, &run, 1, StatePart::Full, files()),
    )
  })?;

  Ok(())
}
