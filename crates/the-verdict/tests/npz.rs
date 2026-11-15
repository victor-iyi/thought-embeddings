//! Archives written by numpy itself (`np.savez_compressed` and `np.savez`) read without Python.

use std::error::Error;
use std::path::PathBuf;

use the_verdict::{NpyData, Npz, NpzError, NpzReadings, SignatureKind, VerdictError};

/// A fixture archive under `tests/fixtures/npz`.
fn fixture(name: &str) -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    .join("tests/fixtures/npz")
    .join(name)
}

#[test]
fn a_compressed_archive_reads_every_dtype() -> Result<(), Box<dyn Error>> {
  let npz = Npz::open(fixture("extract.npz"))?;

  let embeddings = npz.array("embeddings")?;
  assert_eq!(embeddings.shape, vec![6, 3]);
  assert!(matches!(&embeddings.data, NpyData::F32(values) if (values[4] - 0.4).abs() < 1e-7));

  assert_eq!(
    npz.array("meta__subject")?.to_strings(),
    Some(vec![
      "ZAB".into(),
      "ZAB".into(),
      "ZDM".into(),
      "ZDM".into(),
      "ZGW".into(),
      "ZGW".into()
    ])
  );
  assert_eq!(npz.array("flags")?.data, NpyData::Bool(vec![true, false, true]));
  assert_eq!(npz.array("weights")?.data, NpyData::F64(vec![0.5, -1.25]));
  assert_eq!(npz.array("small")?.data, NpyData::Uint(vec![1, 65_535]));

  let scalar = npz.array("scalar")?;
  assert_eq!(scalar.shape, Vec::<usize>::new());
  assert_eq!(scalar.data, NpyData::Int(vec![-7]));

  let pieces = npz.array("word_pieces")?;
  assert_eq!(pieces.shape, vec![6, 5]);
  assert_eq!(
    pieces.to_i64().map(|values| values[..5].to_vec()),
    Some(vec![1, 2, 1, 1, 0])
  );

  Ok(())
}

#[test]
fn an_extract_archive_becomes_readings_with_pieces() -> Result<(), Box<dyn Error>> {
  let extract = NpzReadings::open(fixture("extract.npz"))?;
  let readings = &extract.readings;

  assert_eq!(readings.len(), 6);
  assert_eq!(readings.subjects(), ["ZAB", "ZDM", "ZGW"]);
  assert_eq!(readings.tasks(), ["NR", "SR"]);
  assert_eq!(readings.subject_name(3), "ZDM");
  assert_eq!(readings.stimulus(1), 202);
  assert_eq!(readings.length(0), Some(5));
  assert_eq!(readings.length(4), None, "a count of 0 is unknown");
  assert_eq!(extract.embeddings.dim(), 3);

  let pieces = extract.pieces.as_ref().ok_or("piece counts")?;
  assert_eq!(pieces.counts(101), Some(&[1, 2, 1, 1][..]));
  assert_eq!(pieces.signature(202, SignatureKind::Total), Some(vec![3]));

  Ok(())
}

#[test]
fn an_archive_without_content_ids_is_refused_rather_than_guessed() {
  // The archive has `task` and `sentence_idx` but no `content_id`: which readings share a text is unknown.
  let refused = NpzReadings::open(fixture("stored.npz"));

  assert!(
    matches!(
      refused,
      Err(VerdictError::Npz {
        source: NpzError::NoContentId,
        ..
      })
    ),
    "{refused:?}"
  );
}
