//! A full state published with its files written side by side holds the bytes and the key of one written in order.

use the_store::{Determinism, Store, write_file};

use super::{CARD, StatePart, produce, publish_state, state_recipe};
use crate::AttemptId;
use crate::segment::chain::Attempt;

/// A state's files as a seal hands them over, the basis in its subfolder.
fn files() -> Vec<(String, Vec<u8>)> {
  [
    ("model.bpk", 4096),
    ("objective.bpk", 64),
    ("optim.bpk", 8192),
    ("montage.json", 300),
    ("montage/basis.npy", 900),
    ("cursor.json", 120),
  ]
  .into_iter()
  .enumerate()
  .map(|(index, (name, len))| {
    let bytes = (0..len)
      .map(|at| u8::try_from((at * 7 + index * 13) % 251).unwrap_or(0))
      .collect();

    (name.to_owned(), bytes)
  })
  .collect()
}

#[test]
fn a_state_written_in_parallel_has_the_key_and_bytes_of_one_written_in_series() -> Result<(), Box<dyn std::error::Error>>
{
  let run = the_store::Key::from_bytes([7; 32]);
  let attempt = Attempt {
    number: 1,
    id: AttemptId::from_bytes([0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef]),
    restored: None,
  };
  let card = serde_json::json!({ "run": run, "unit": 3 });
  let card_bytes = serde_json::to_vec_pretty(&card)?;

  // The same state written one file after another, as a reference.
  let root = tempfile::tempdir()?;
  let serial = Store::open(root.path().join("serial"))?;
  let recipe = state_recipe(&run, 3, attempt.id, StatePart::Full, "test")?;
  let (reference, _) = produce(&serial, &recipe, Determinism::Recipe, |dir| {
    let mut entries = Vec::new();

    for (name, bytes) in &files() {
      entries.push(write_file(dir, name, bytes)?);
    }

    entries.push(write_file(dir, CARD, &card_bytes)?);

    Ok(entries)
  })?;

  for threads in [1, 0] {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
    let store = Store::open(root.path().join(format!("parallel-{threads}")))?;
    let (state, _) =
      pool.install(|| publish_state(&store, &run, 3, &attempt, StatePart::Full, "test", files(), &card))?;

    assert_eq!(
      state.manifest.key, reference.manifest.key,
      "{threads} threads: the same key"
    );
    assert_eq!(
      state.manifest.output, reference.manifest.output,
      "{threads} threads: the same output"
    );
    assert_eq!(
      state.manifest.files, reference.manifest.files,
      "{threads} threads: the same entries, in order"
    );

    for file in &reference.manifest.files {
      assert_eq!(
        std::fs::read(state.path(&file.path)?)?,
        std::fs::read(reference.path(&file.path)?)?,
        "{threads} threads: the bytes of {}",
        file.path
      );
    }
  }

  Ok(())
}

#[test]
fn a_state_key_and_its_params_are_unchanged() -> Result<(), Box<dyn std::error::Error>> {
  let run = the_store::Key::from_bytes([7; 32]);
  let recipe = state_recipe(
    &run,
    3,
    AttemptId::from_bytes([0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef]),
    StatePart::Full,
    "test",
  )?;

  assert_eq!(
    recipe.key().to_string(),
    "72397eca000de1d72ba2d7803fa6ff99687455171d15ff8069916670dfc1e1b5"
  );

  let attempt = Attempt {
    number: 3,
    id: AttemptId::from_bytes([0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef]),
    restored: None,
  };
  assert_eq!(
    serde_json::to_string(&attempt)?,
    r#"{"number":3,"id":"0123456789abcdef","restored":null}"#
  );
  assert_eq!(
    serde_json::from_str::<Attempt>(&serde_json::to_string(&attempt)?)?,
    attempt
  );

  Ok(())
}
