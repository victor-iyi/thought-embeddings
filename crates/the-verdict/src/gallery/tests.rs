//! Tests of gallery construction: who is a candidate, who is excluded, and what the key covers.

use super::*;
use crate::ReadingColumns;

/// Subjects A and B read texts 1 and 2; B's reading of text 2 is longer; one A reading has no stimulus.
fn readings() -> Readings {
  let readings = Readings::new(ReadingColumns {
    subjects: vec!["A".into(), "B".into()],
    tasks: vec!["read".into()],
    subject: vec![0, 0, 0, 1, 1],
    task: vec![0; 5],
    stimulus: vec![1, 2, 0, 1, 2],
    length: vec![4, 6, 3, 4, 9],
    recording: None,
  });

  readings.unwrap_or_else(|error| panic!("{error}"))
}

/// The candidates of query `query`.
fn candidates_of(gallery: &Gallery, query: usize) -> Vec<u32> {
  let mut out = Vec::new();
  gallery.candidates(query, &mut out);

  out
}

#[test]
fn a_cross_reader_gallery_holds_only_other_subjects_and_drops_unlabelled_queries() -> Result<(), VerdictError> {
  let readings = readings();
  let gallery = Gallery::cross_reader(
    GallerySpec::CrossReader,
    &readings,
    &readings.rows_of(0),
    &readings.all_rows(),
  )?;

  assert_eq!(gallery.query_count(), 2);
  assert_eq!(gallery.unlabelled(), 1);
  assert_eq!(candidates_of(&gallery, 0), vec![3, 4], "B's readings only");
  assert!(gallery.is_positive(0, 3));
  assert!(!gallery.is_positive(0, 4));

  Ok(())
}

#[test]
fn a_length_bin_keeps_the_candidates_of_the_querys_stimulus_bin() -> Result<(), VerdictError> {
  let readings = readings();
  let spec = GallerySpec::CrossReaderLengthBand { tol: 1 };
  let gallery = Gallery::cross_reader(spec, &readings, &readings.rows_of(0), &readings.all_rows())?;

  // Stimulus lengths are medians: text 1 is 4 words (bin 3..=5), text 2 is 7.5 (bin 6..=8).
  assert_eq!(candidates_of(&gallery, 0), vec![3], "text 1 against texts 1 and 2");
  assert_eq!(
    candidates_of(&gallery, 1),
    vec![4],
    "B's longer reading of text 2 is still text 2's length"
  );

  Ok(())
}

#[test]
fn text_queries_take_their_stimulus_gallery_length_and_fall_back_to_their_own() -> Result<(), VerdictError> {
  let readings = readings();
  let texts = [1];
  let lengths = Gallery::text_lengths(&readings, &texts);
  let gallery = Gallery::text(
    GallerySpec::TextLengthBand { tol: 0 },
    &readings,
    &[0, 1, 4],
    &texts,
    &lengths,
  )?;

  assert_eq!(lengths, vec![4.0], "the median of 4 and 4");
  assert_eq!(gallery.query_length(0), Some(4.0), "text 1 is in the gallery");
  assert_eq!(
    gallery.query_length(1),
    Some(6.0),
    "text 2 is not, so the reading's own count"
  );
  assert_eq!(gallery.query_length(2), Some(9.0));

  Ok(())
}

#[test]
fn the_wrong_constructor_and_bad_texts_are_refused() {
  let readings = readings();
  let rows = readings.all_rows();

  assert!(Gallery::cross_reader(GallerySpec::Text, &readings, &rows, &rows).is_err());
  assert!(Gallery::text(GallerySpec::CrossReader, &readings, &rows, &[1], &[1.0]).is_err());
  assert!(
    Gallery::text(GallerySpec::Text, &readings, &rows, &[1, 1], &[1.0, 1.0]).is_err(),
    "repeated text"
  );
  assert!(
    Gallery::text(GallerySpec::Text, &readings, &rows, &[0], &[1.0]).is_err(),
    "text id 0"
  );
  assert!(
    Gallery::text(GallerySpec::Text, &readings, &rows, &[1], &[]).is_err(),
    "lengths do not match"
  );
  assert!(
    Gallery::cross_reader(GallerySpec::CrossReader, &readings, &[9], &rows).is_err(),
    "row past the end"
  );
}

#[test]
fn the_key_covers_the_spec_and_the_rows() -> Result<(), VerdictError> {
  let readings = readings();
  let rows = readings.all_rows();
  let queries = readings.rows_of(0);

  let full = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &queries, &rows)?;
  let again = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &queries, &rows)?;
  let band = Gallery::cross_reader(
    GallerySpec::CrossReaderLengthBand { tol: 1 },
    &readings,
    &queries,
    &rows,
  )?;
  let fewer = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &queries, &rows[..4])?;

  assert_eq!(full.key(), again.key());
  assert_ne!(full.key(), band.key());
  assert_ne!(full.key(), fewer.key());

  Ok(())
}

#[test]
fn every_gallery_label_is_its_serde_kind_and_band_and_reads_back() -> Result<(), Box<dyn std::error::Error>> {
  let labelled = [
    (GallerySpec::CrossReader, "cross_reader"),
    (
      GallerySpec::CrossReaderLengthBand { tol: 1 },
      "cross_reader_length_band:1",
    ),
    (GallerySpec::Text, "text"),
    (GallerySpec::TextLengthBand { tol: 2 }, "text_length_band:2"),
  ];

  for (spec, label) in labelled {
    let kind = serde_json::to_value(spec)?;

    assert_eq!(kind["kind"], spec.kind_name(), "the kind is serde's");
    assert_eq!(spec.label(), label);
    assert_eq!(label.parse(), Ok(spec));
  }

  assert!("text:1".parse::<GallerySpec>().is_err(), "a full gallery takes no band");
  assert!(
    "text_length_band".parse::<GallerySpec>().is_err(),
    "a band needs its tolerance"
  );

  Ok(())
}

#[test]
fn the_names_of_positives_are_their_stored_spellings() -> Result<(), Box<dyn std::error::Error>> {
  assert_eq!(
    serde_json::to_string(&Positives::ALL)?,
    r#"["one_text","other_readers"]"#
  );
  assert_eq!(Positives::NAMES, ["one_text", "other_readers"]);

  Ok(())
}
