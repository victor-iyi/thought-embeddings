//! Tests of the data suite: each corpus's synthetic file goes through that corpus's own three stages.

use the::ir::{EventKind, Recording, StreamKind};

use super::shape::Census;
use super::*;
use crate::testing::TestResult;

/// Scratch space under a temporary folder; keep the folder as long as the scratch is used.
fn scratch() -> Result<(tempfile::TempDir, Scratch), Box<dyn std::error::Error>> {
  let root = crate::testing::scratch()?;
  let scratch = Scratch::under(Some(root.path().to_path_buf()));

  Ok((root, scratch))
}

// A dataset that gets an adapter should get a synthetic file here too: this test fails until it has one.
#[test]
fn every_dataset_with_an_adapter_has_a_synthetic_file_in_this_suite() {
  let covered: Vec<&str> = CORPORA.iter().map(|corpus| corpus.dataset.as_str()).collect();

  assert_eq!(covered, the::data::IMPLEMENTED);
}

#[test]
fn the_file_is_named_as_a_results_file_of_a_task_both_corpora_recorded() {
  let named = Some((SUBJECT.to_owned(), TASK));

  for corpus in CORPORA {
    assert_eq!(corpus.parse_name(&file_name()), named, "{}", corpus.dataset);
  }
}

#[test]
fn each_corpus_reads_all_of_its_file_and_runs_every_stage_the_same_way_again() -> TestResult {
  let (_root, scratch) = scratch()?;
  let shape = Shape::QUICK;
  let census = shape.census();
  let mut recorded = Vec::new();

  for corpus in CORPORA {
    let id = corpus.dataset;

    // Making the fixture runs each stage once and compares the parse's report with the census.
    let fixture = prepare(&scratch, corpus, shape)?;
    let (parsed, lowered) = (scratch.dir()?, scratch.dir()?);

    assert!(!fixture.parse(parsed.path())?.is_empty(), "{id}");
    assert!(!fixture.lower(lowered.path())?.is_empty(), "{id}");
    assert!(!fixture.digest()?.is_empty(), "{id}");

    let recording = Recording::open(lowered.path())?;
    let meta = recording.meta();
    let kinds: Vec<StreamKind> = meta.streams.iter().map(|stream| stream.kind).collect();
    let events = |kind: EventKind| meta.counts.events.get(kind.name()).copied();

    assert_eq!(&meta.id.dataset, id);
    assert_eq!(meta.id.subject, SUBJECT, "{id}");
    assert_eq!(meta.id.task, TASK.name(), "{id}");
    assert_eq!(kinds, [StreamKind::Neural, StreamKind::Gaze], "{id}");

    assert_eq!(events(EventKind::Sentence), Some(census.sentences), "{id}");
    assert_eq!(events(EventKind::Word), Some(census.words), "{id}");
    assert_eq!(events(EventKind::Fixation), Some(census.fixations()), "{id}");

    assert!(fixture.source_bytes() > 0 && fixture.native_bytes() > 0, "{id}");

    recorded.push(fixture.recorded_bytes());
  }

  // The same samples in either class: as `f32` in a recording they take the same room.
  assert!(recorded[0] > 0);
  assert_eq!(recorded[0], recorded[1]);

  Ok(())
}

// The comparison of the parse's report with the census is what says a benchmark parsed all of its file.
#[test]
fn a_parse_that_reports_other_counts_than_the_census_does_not_pass() -> TestResult {
  let (_root, scratch) = scratch()?;
  let shape = Shape::QUICK;
  let census = shape.census();

  let fixture = prepare(&scratch, CORPORA[0], shape)?;
  let summary: Summary = serde_json::from_value(fixture.summary()?)?;

  assert!(census.agrees(shape, &summary));

  let longer = Shape {
    sentences: shape.sentences + 1,
    ..shape
  };

  let misplaced = Census {
    slices: census.slices - 1,
    own: census.own + 1,
    ..census
  };

  let shorter = Shape {
    fixation_rows: shape.fixation_rows - 1,
    ..shape
  };

  assert!(!longer.census().agrees(longer, &summary), "a sentence is missing");
  assert!(!misplaced.agrees(shape, &summary), "a slice was not found");
  assert!(!census.agrees(shorter, &summary), "rows are missing");

  Ok(())
}
