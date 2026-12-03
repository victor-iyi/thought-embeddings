//! The fit's guard follows the unit a split holds out: under a split over stimuli a query whose sentence trained is
//! refused and a trained subject reading a held-out sentence is scored; under a split over subjects a trained subject
//! is still refused.

use super::*;
use crate::{GallerySpec, ReadingColumns};

/// Word readings of two subjects: A reads sentence 10 (words 1, 2) and sentence 20 (word 3); B reads sentence 10
/// (word 1) and sentence 20 (word 3).
fn words() -> Result<Readings, VerdictError> {
  Readings::new(ReadingColumns {
    subjects: vec!["A".into(), "B".into()],
    tasks: vec!["read".into()],
    subject: vec![0, 0, 0, 1, 1],
    task: vec![0; 5],
    stimulus: vec![1, 2, 3, 1, 3],
    length: vec![0; 5],
    recording: None,
  })?
  .with_unit_stimuli(vec![10, 10, 20, 10, 20])
}

/// The word gallery of `queries` over words 1, 2 and 3.
fn gallery(readings: &Readings, queries: &[usize]) -> Result<Gallery, VerdictError> {
  Gallery::text(GallerySpec::Text, readings, queries, &[1, 2, 3], &[f64::NAN; 3])
}

#[test]
fn a_query_whose_sentence_trained_is_refused_under_a_split_over_stimuli() -> Result<(), VerdictError> {
  let readings = words()?;
  // A's readings of sentence 10 trained; B's reading of word 1 is of the same sentence.
  let fit = Fit::TrainStimuli {
    rows: vec![0, 1],
    validated: Vec::new(),
  };
  let refused = fit.check(&gallery(&readings, &[3])?, &readings, &[3]);

  assert!(matches!(refused, Err(VerdictError::FitSawQueries(_))), "{refused:?}");

  // A sentence selection read is no more held out than a trained one.
  let selected = Fit::TrainStimuli {
    rows: vec![0],
    validated: vec![2],
  };
  let refused = selected.check(&gallery(&readings, &[4])?, &readings, &[4]);

  assert!(matches!(refused, Err(VerdictError::FitSawQueries(_))), "{refused:?}");

  Ok(())
}

#[test]
fn a_trained_subject_reading_a_held_out_sentence_is_scored_under_a_split_over_stimuli() -> Result<(), VerdictError> {
  let readings = words()?;
  let fit = Fit::TrainStimuli {
    rows: vec![0, 1, 3],
    validated: Vec::new(),
  };
  let queries = [2, 4];

  assert!(fit.holds_out_stimuli());
  fit.check(&gallery(&readings, &queries)?, &readings, &[2, 4])?;

  Ok(())
}

#[test]
fn a_trained_subject_is_still_refused_under_a_split_over_subjects() -> Result<(), VerdictError> {
  let readings = words()?;
  // B is held out: a train split holding a reading of B, or a model trained on B, is refused.
  let fit = Fit::TrainSplit { rows: vec![0, 3] };
  let refused = fit.check(&gallery(&readings, &[4])?, &readings, &[4]);

  assert!(!fit.holds_out_stimuli());
  assert!(matches!(refused, Err(VerdictError::FitSawQueries(_))), "{refused:?}");
  assert!(matches!(
    ModelFit::declared(["A", "B"]).check(&readings, &[4]),
    Err(VerdictError::FitSawQueries(_))
  ));

  Ok(())
}
