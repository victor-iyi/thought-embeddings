//! A dataset index: built from the recordings of several subjects, and opened.
//!
//! Every subject reads the same sentences, so each sentence is a text that subjects share: the join the index is
//! built to make. The recordings are published in a scratch store first, as an ingest publishes them, and stay open
//! while the index is built. Building walks every event and extent row of every recording; it never touches a
//! sample, so these recordings are long in events and short in samples.

use std::path::Path;

use rayon::prelude::*;
use the::ir::{Dataset, DatasetBuilder, DatasetIndex, Recording};
use the::store::{Determinism, Key, Outcome, Recipe};

use super::fixture::{Fixture, Shape, card};
use super::producer;
use crate::error::{BenchError, check};
use crate::scratch::{Scratch, ScratchStore};
use crate::suite::Suite;
use crate::suites::{lazily, synthetic};

/// Subjects in a full run.
const SUBJECTS: usize = 12;

/// Subjects in a quick run: two, so the texts are still shared.
const QUICK_SUBJECTS: usize = 2;

/// Each subject's recording in a full run: about ten thousand events over very few samples.
const FULL: Shape = Shape {
  sentences: 256,
  words: 20,
  fixation_rows: 2,
  channels: 8,
};

/// Each subject's recording in a quick run.
const QUICK: Shape = Shape {
  sentences: 2,
  words: 3,
  fixation_rows: 2,
  channels: 2,
};

/// The recordings of a dataset, published and opened.
struct Published {
  /// The store holding the recordings; they are removed with it.
  _store: ScratchStore,
  /// Each recording with its key in the store, in subject order.
  recordings: Vec<(Key, Recording)>,
}

/// The dataset benchmarks: `dataset/*`.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let shape = suite.sized(FULL, QUICK);
  let subjects = suite.sized(SUBJECTS, QUICK_SUBJECTS);

  // The recordings are published by the first of these benchmarks that runs.
  let mut published = None;

  suite.bench("dataset/build", |b| {
    let scratch = b.scratch();
    let published = lazily(&mut published, || publish(scratch, shape, subjects))?;

    b.throughput_items((subjects * shape.events()) as u64);

    b.try_iter_with_setup(
      || scratch.dir(),
      |dir| {
        let index = build(dir.path(), published)?;

        check(
          index.recordings.len() == subjects && index.shared_texts == shape.sentences as u64,
          "every recording is indexed and every sentence is shared",
        )?;

        // Returned, so the folder is removed after the clock has stopped.
        Ok((dir, index))
      },
    )
  })?;

  suite.bench("dataset/open", |b| {
    let scratch = b.scratch();
    let published = lazily(&mut published, || publish(scratch, shape, subjects))?;

    let dir = scratch.dir()?;
    let index = build(dir.path(), published)?;
    let texts: u64 = index.texts.values().sum();

    b.throughput_items(texts);

    b.try_iter(|| {
      let dataset = Dataset::open(dir.path())?;
      check(dataset.texts().len() as u64 == texts, "every text is read")?;

      Ok(dataset)
    })
  })
}

// Written and published on all cores: each publication waits on the disk, not on a core.
/// Publishes one recording of `shape` per subject into a scratch store and opens each.
fn publish(scratch: &Scratch, shape: Shape, subjects: usize) -> Result<Published, BenchError> {
  let store = scratch.store()?;
  let fixture = Fixture::new(shape);

  let recordings = (0..subjects)
    .into_par_iter()
    .map(|subject| {
      let subject = synthetic::subject_name(subject);
      let recipe = Recipe::new("bench.recording", producer()).params(&serde_json::json!({ "subject": subject }))?;

      let (artifact, outcome) =
        store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| Ok(fixture.write(dir, &subject)?.1))?;

      check(outcome == Outcome::Created, "a fresh store holds nothing yet")?;

      Ok((artifact.key(), Recording::open(&artifact.dir)?))
    })
    .collect::<Result<_, BenchError>>()?;

  Ok(Published {
    _store: store,
    recordings,
  })
}

/// Indexes every published recording and writes the index and its merged texts into `dir`.
fn build(dir: &Path, published: &Published) -> Result<DatasetIndex, BenchError> {
  let mut builder = DatasetBuilder::new(card());

  for (key, recording) in &published.recordings {
    builder.add(*key, recording)?;
  }

  let (index, _) = builder.finish(dir, false, "synthetic recordings: there is no source to verify against")?;

  Ok(index)
}

#[cfg(test)]
mod tests {
  use the::ir::Capability;

  use super::*;
  use crate::testing::TestResult;

  #[test]
  fn the_index_joins_the_subjects_on_the_sentences_they_all_read() -> TestResult {
    let root = crate::testing::scratch()?;
    let scratch = Scratch::under(Some(root.path().to_path_buf()));

    let published = publish(&scratch, QUICK, 3)?;
    let dir = scratch.dir()?;
    let index = build(dir.path(), &published)?;

    assert_eq!(index.subjects, ["S00", "S01", "S02"]);
    assert_eq!(index.shared_texts, QUICK.sentences as u64);

    for capability in [
      Capability::StimuliShared,
      Capability::SubjectsMulti,
      Capability::NeuralSentence,
      Capability::NeuralFixation,
      Capability::GazeStream,
      Capability::GazeFeatures,
      Capability::MontagePositions,
    ] {
      assert!(index.has(capability), "{}", capability.name());
    }

    let events: u64 = index.recordings.iter().flat_map(|entry| entry.events.values()).sum();

    assert_eq!(events, (3 * QUICK.events()) as u64);

    // The index names each recording by the key it was published under.
    for (entry, (key, recording)) in index.recordings.iter().zip(&published.recordings) {
      assert_eq!((&entry.key, &entry.id), (key, &recording.meta().id));
    }

    assert_eq!(Dataset::open(dir.path())?.index(), &index);

    Ok(())
  }
}
