//! The Hub rows: three models fetched, a model of eight weight shards pinned, and four files added from a folder.

use the::hub::api::pin;
use the::hub::source::{ModelEntry, SourceFile};
use the::hub::testing::{entry, files, hub, options, write_files};
use the::hub::{ShapeCheck, add, fetch};
use the::ingest::testing::sha256;
use the::store::Cancel;

use super::rig::Last;
use super::{ENTRIES, SHARDS};
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::reads::Reads;

/// A shape check that accepts every header: the row measures the reads of the headers, not the check.
struct Accepts;

impl ShapeCheck for Accepts {
  fn check(&self, _: &ModelEntry, _: &str, _: &the::formats::safetensors::Header) -> Result<(), String> {
    Ok(())
  }
}

/// The fixture entry as model number `index`: its own name and its own folder of files, with bodies of its own.
fn model(index: usize) -> (ModelEntry, Vec<(String, Vec<u8>)>) {
  let bodies: Vec<(String, Vec<u8>)> = files()
    .into_iter()
    .map(|(path, mut bytes)| {
      // The weights are a fixed valid file; the small configs get a trailing space, so each model's files differ.
      if !path.ends_with(".safetensors") {
        bytes.extend(std::iter::repeat_n(b' ', index));
      }

      (format!("m{index}/{path}"), bytes)
    })
    .collect();

  let mut model = entry();

  model.name = format!("tiny-encoder-{index}");

  model.source.files = bodies
    .iter()
    .map(|(path, bytes)| SourceFile {
      path: path.clone(),
      bytes: bytes.len() as u64,
      sha256: sha256(bytes).parse().ok(),
    })
    .collect();

  (model, bodies)
}

/// The Hub benchmarks.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a fetch, a pin or an add fails or a count is not the one a row must measure.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  fetch_three(suite)?;
  pin_shards(suite)?;
  add_four(suite)
}

/// `hub/fetch/3-entries`: three models of four files each, from one replayed repository.
fn fetch_three(suite: &mut Suite) -> Result<(), BenchError> {
  let mut note = None;

  suite.bench("hub/fetch/3-entries", |b| {
    let models: Vec<_> = (0..ENTRIES).map(model).collect();
    let server = hub(models.iter().flat_map(|(_, bodies)| bodies.clone()));
    let options = options(&server);
    let last = Last::default();
    let scratch = b.scratch();

    b.throughput_items(ENTRIES as u64);
    b.ops("connections", last.reader(server.clone(), |counts| counts.connections));

    let measured = b.try_iter_with_setup(
      || scratch.store(),
      |store| {
        let entries: Vec<&ModelEntry> = models.iter().map(|(entry, _)| entry).collect();
        let states = fetch(&store, &entries, &options, &Cancel::new()).map_err(BenchError::other)?;

        check(
          states.iter().all(the::hub::ModelState::complete),
          "every model is in the store",
        )?;

        Ok(store)
      },
    );

    // One work list of twelve files, at most as many at once as the fixture's options ask (two).
    note = Some(format!(
      "{}; at most {} exchanges at once",
      last.line("hub/fetch/3-entries"),
      server.counts().most_in_flight
    ));

    measured
  })?;

  if let Some(line) = note {
    suite.note(line);
  }

  Ok(())
}

/// `hub/pin/8-headers`: a model of eight weight shards, pinned with each shard's header read.
fn pin_shards(suite: &mut Suite) -> Result<(), BenchError> {
  let mut note = None;

  suite.bench("hub/pin/8-headers", |b| {
    let weights = files()
      .into_iter()
      .find(|(path, _)| path.ends_with(".safetensors"))
      .map(|(_, bytes)| bytes)
      .ok_or_else(|| BenchError::Check("the fixture holds weights".to_owned()))?;

    let shards: Vec<(String, Vec<u8>)> = (0..SHARDS)
      .map(|shard| {
        (
          format!("model-{:05}-of-{SHARDS:05}.safetensors", shard + 1),
          weights.clone(),
        )
      })
      .collect();

    let server = hub(shards.clone());
    let options = options(&server);

    let mut model = entry();

    model.source.files = shards
      .iter()
      .map(|(path, bytes)| SourceFile {
        path: path.clone(),
        bytes: bytes.len() as u64,
        sha256: None,
      })
      .collect();

    let last = Last::default();
    let store = b.scratch_store()?;

    b.throughput_items(SHARDS as u64);
    b.ops("connections", last.reader(server.clone(), |counts| counts.connections));

    let measured = b.try_iter(|| {
      let block = pin(&store, &model, "main", &options, Some(&Accepts), &Cancel::new()).map_err(BenchError::other)?;

      check(
        block.contains(the::hub::testing::COMMIT),
        "the revision resolves to the commit",
      )?;

      Ok(block)
    });

    // Two JSON answers and one range request per shard header: 2 + 8 requests.
    note = Some(last.line("hub/pin/8-headers"));

    measured
  })?;

  if let Some(line) = note {
    suite.note(line);
  }

  Ok(())
}

/// `hub/add/4-files`: the four files of a model, from a folder into a fresh store.
fn add_four(suite: &mut Suite) -> Result<(), BenchError> {
  suite.bench("hub/add/4-files", |b| {
    let outer = b.scratch_dir()?;
    let source = b.scratch_dir()?;
    let model = entry();

    write_files(source.path()).map_err(crate::error::io(source.path()))?;

    let reads = Reads::under(outer.path())?;
    let stores = reads.counter();

    // Each source byte is read once: the files' bytes per run.
    b.throughput_items(model.source.files.len() as u64);
    b.ops("source bytes read", the::hub::testing::source_bytes_read);

    let mut turn = 0;

    let measured = b.try_iter_with_setup(
      || {
        turn += 1;

        let root = outer.path().join(format!("store-{turn}"));

        Ok(the::store::Store::open(root)?)
      },
      |store| {
        let state = add(&store, &model, source.path(), &Cancel::new()).map_err(BenchError::other)?;

        check(state.complete(), "every file is in the store")?;

        Ok(store)
      },
    );

    // The copies are published by rename with their BLAKE3: the stores read nothing back.
    check(stores() == 0, "no store read a file the add published")?;

    measured?;

    Reads::room()
  })
}
