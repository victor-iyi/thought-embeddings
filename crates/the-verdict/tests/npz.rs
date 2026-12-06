//! Archives written by numpy itself (`np.savez_compressed` and `np.savez`) read without Python, and archives this
//! crate writes read back by the same reader.
//!
//! The two `npz` fixtures are written by numpy (`savez_compressed`, `savez`) through `tools/verdict-cases`.

use std::error::Error;
use std::path::PathBuf;

use the_store::Bool;
use the_verdict::{
  Embeddings, NpyData, Npz, NpzError, NpzReadings, NpzWriter, PieceCounts, ReadingColumns, Readings, SignatureKind,
  TextVectors, VerdictError,
};

/// A fixture archive under `tests/fixtures/npz`.
fn fixture(name: &str) -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    .join("tests/fixtures/npz")
    .join(name)
}

#[test]
fn a_compressed_archive_reads_every_dtype() -> Result<(), Box<dyn Error>> {
  let npz = Npz::open(fixture("readings.npz"))?;

  let embeddings = npz.array("embeddings")?;
  assert_eq!(embeddings.shape, vec![6, 3]);
  assert!(matches!(&embeddings.data, NpyData::F32(values) if (values[4] - 0.4).abs() < 1e-7));

  assert_eq!(
    npz.array("subject")?.to_strings(),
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
fn a_readings_archive_becomes_readings_with_pieces() -> Result<(), Box<dyn Error>> {
  let archive = NpzReadings::open(fixture("readings.npz"))?;
  let readings = &archive.readings;

  assert_eq!(readings.len(), 6);
  assert_eq!(readings.subjects(), ["ZAB", "ZDM", "ZGW"]);
  assert_eq!(readings.tasks(), ["NR", "SR"]);
  assert_eq!(readings.subject_name(3), "ZDM");
  assert_eq!(readings.stimulus(1), 202);
  assert_eq!(readings.length(0), Some(5));
  assert_eq!(readings.length(4), None, "a count of 0 is unknown");
  assert_eq!(archive.embeddings.dim(), 3);

  let pieces = archive.pieces.as_ref().ok_or("piece counts")?;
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

#[test]
fn every_dtype_the_reader_takes_is_written_and_read_back() -> Result<(), Box<dyn Error>> {
  let dir = tempfile::tempdir()?;
  let path = dir.path().join("dtypes.npz");
  let names = vec!["Zoë".to_owned(), String::new(), "a longer name".to_owned()];

  let mut writer = NpzWriter::new();
  writer
    .array("f32", &[2, 2], &[0.5_f32, -1.0, 2.25, f32::MAX])?
    .array("f64", &[3], &[0.1_f64, -2.5, 1e300])?
    .array("i8", &[2], &[-128_i8, 127])?
    .array("i16", &[2], &[i16::MIN, 7])?
    .array("i32", &[2], &[i32::MIN, 9])?
    .array("i64", &[1, 2], &[i64::MIN, i64::MAX])?
    .array("u8", &[2], &[0_u8, 255])?
    .array("u16", &[2], &[0_u16, u16::MAX])?
    .array("u32", &[2], &[1_u32, u32::MAX])?
    .array("u64", &[2], &[3_u64, u64::MAX])?
    .array("bool", &[3], &[Bool::from(true), Bool::from(false), Bool::from(true)])?
    .strings("text", &names)?;
  writer.write(&path)?;

  assert!(
    !dir.path().join("dtypes.npz.partial").exists(),
    "the staged file is renamed into place"
  );

  let npz = Npz::open(&path)?;
  assert_eq!(npz.names(), writer.names());

  let f32s = npz.array("f32")?;
  assert_eq!(f32s.shape, [2, 2]);
  assert_eq!(f32s.data, NpyData::F32(vec![0.5, -1.0, 2.25, f32::MAX]));
  assert_eq!(npz.array("f64")?.data, NpyData::F64(vec![0.1, -2.5, 1e300]));
  assert_eq!(npz.array("i8")?.data, NpyData::Int(vec![-128, 127]));
  assert_eq!(npz.array("i16")?.data, NpyData::Int(vec![i64::from(i16::MIN), 7]));
  assert_eq!(npz.array("i32")?.data, NpyData::Int(vec![i64::from(i32::MIN), 9]));
  assert_eq!(npz.array("i64")?.shape, [1, 2]);
  assert_eq!(npz.array("i64")?.data, NpyData::Int(vec![i64::MIN, i64::MAX]));
  assert_eq!(npz.array("u8")?.data, NpyData::Uint(vec![0, 255]));
  assert_eq!(npz.array("u16")?.data, NpyData::Uint(vec![0, u64::from(u16::MAX)]));
  assert_eq!(npz.array("u32")?.data, NpyData::Uint(vec![1, u64::from(u32::MAX)]));
  assert_eq!(npz.array("u64")?.data, NpyData::Uint(vec![3, u64::MAX]));
  assert_eq!(npz.array("bool")?.data, NpyData::Bool(vec![true, false, true]));
  assert_eq!(npz.array("text")?.data, NpyData::Str(names));
  assert_eq!(npz.floats("u16")?, (vec![2], vec![0.0, 65_535.0]));

  Ok(())
}

#[test]
fn a_writer_refuses_a_shape_that_does_not_hold_its_values() {
  let mut writer = NpzWriter::new();

  assert!(matches!(
    writer.array("bad", &[2, 2], &[1.0_f64; 3]),
    Err(NpzError::Npy { member, .. }) if member == "bad"
  ));
  assert!(writer.names().is_empty(), "a refused array is not added");
}

#[test]
fn readings_written_are_read_back_equal() -> Result<(), Box<dyn Error>> {
  let readings = Readings::new(ReadingColumns {
    subjects: vec!["S1".into(), "S2".into()],
    tasks: vec!["NR".into(), "SR".into()],
    subject: vec![0, 0, 1, 1],
    task: vec![0, 1, 0, 1],
    stimulus: vec![101, 202, 101, 202],
    length: vec![3, 0, 3, 0],
    recording: None,
  })?;
  let mut pieces = PieceCounts::default();
  pieces.insert(101, &[1, 2, 1]);
  pieces.insert(202, &[4]);
  let written = NpzReadings {
    readings,
    embeddings: Embeddings::new(vec![0.25, -1.0, 0.5, 2.0, 1e-9, 3.0, -0.75, 0.125], 2)?,
    pieces: Some(pieces),
    texts: Some(TextVectors {
      ids: vec![101, 202],
      vectors: Embeddings::new(vec![1.0, 0.0, 0.0, 1.0], 2)?,
    }),
  };

  let dir = tempfile::tempdir()?;
  let path = dir.path().join("readings.npz");
  written.write(&path)?;
  let read = NpzReadings::open(&path)?;

  assert_eq!(read.readings, written.readings);
  assert_eq!(read.embeddings, written.embeddings);

  let pieces = read.pieces.as_ref().ok_or("piece counts")?;
  assert_eq!(pieces.counts(101), Some(&[1, 2, 1][..]));
  assert_eq!(pieces.counts(202), Some(&[4][..]));
  assert_eq!(pieces.len(), 2);

  let texts = read.texts.as_ref().ok_or("text vectors")?;
  assert_eq!(texts.ids, [101, 202]);
  assert_eq!(texts.vectors, written.texts.as_ref().ok_or("texts")?.vectors);

  Ok(())
}

#[test]
fn tables_that_are_not_two_dimensional_are_refused() -> Result<(), Box<dyn Error>> {
  let readings = Readings::new(ReadingColumns {
    subjects: vec!["S1".into(), "S2".into()],
    tasks: vec!["NR".into()],
    subject: vec![0, 1],
    task: vec![0, 0],
    stimulus: vec![101, 101],
    length: vec![3, 3],
    recording: None,
  })?;
  let archive = |embeddings: &[u64], pieces: Option<&[u64]>, texts: Option<&[u64]>| -> Result<Npz, Box<dyn Error>> {
    let mut writer = NpzWriter::new();
    writer.array(NpzReadings::EMBEDDINGS, embeddings, &[1.0_f64, 0.0, 0.0, 1.0])?;
    writer.readings(&readings)?;

    if let Some(shape) = pieces {
      writer.array(NpzReadings::WORD_PIECES, shape, &[1_u16, 2])?;
    }

    if let Some(shape) = texts {
      writer.array(NpzReadings::TEXT_CONTENT_ID, &[2], &[101_u64, 202])?;
      writer.array(NpzReadings::TEXT_VECTORS, shape, &[1.0_f64, 0.0, 0.0, 1.0])?;
    }

    Ok(Npz::from_bytes("memory.npz", writer.to_bytes()?)?)
  };
  let refused = |npz: &Npz, column: &str| {
    let read = NpzReadings::from_npz(npz);

    assert!(
      matches!(&read, Err(VerdictError::Npz { source: NpzError::Npy { member, reason }, .. })
        if member == column && reason == "is not a 2-D table"),
      "{column}: {read:?}"
    );
  };

  assert!(
    NpzReadings::from_npz(&archive(&[2, 2], Some(&[2, 1]), Some(&[2, 2]))?).is_ok(),
    "the 2-D archive reads"
  );

  // (n, 1, d): one row per reading still, but read as one value per row it would be n * d readings of width 1.
  refused(&archive(&[2, 1, 2], None, None)?, NpzReadings::EMBEDDINGS);
  refused(&archive(&[2, 2], Some(&[2]), None)?, NpzReadings::WORD_PIECES);
  refused(&archive(&[2, 2], None, Some(&[2, 1, 2]))?, NpzReadings::TEXT_VECTORS);

  Ok(())
}
