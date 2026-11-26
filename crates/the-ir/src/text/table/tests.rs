//! Tests of the text table.
//!
//! Round trips, collisions, every kind of tampered file, and a table read in place against the table that wrote it.

use proptest::prelude::*;

use the_store::Npy;

use super::*;
use crate::layout::unit;
use crate::tables::PARALLEL_ROWS;

/// The result type of tests that use `?`.
type TestResult = Result<(), Box<dyn std::error::Error>>;

#[test]
fn a_table_round_trips_and_rejects_empty_texts() -> TestResult {
  let dir = tempfile::tempdir()?;
  let mut table = TextTable::new();
  let sentence = table.insert(Level::Sentence, "Ünïcode   reads fine.")?;
  let word = table.insert(Level::Word, "fine.")?;

  assert_eq!(table.insert(Level::Word, "fine.")?, word, "a second insert is free");

  assert!(matches!(
    table.insert(Level::Word, " \n "),
    Err(IrError::Invalid { .. })
  ));

  table.write(dir.path())?;

  let read = TextTable::read(dir.path())?;
  assert_eq!(read, table);
  assert_eq!(read.get(sentence), Some((Level::Sentence, "Ünïcode reads fine.")));
  assert_eq!((read.count(Level::Sentence), read.count(Level::Word)), (1, 1));

  Ok(())
}

#[test]
fn an_empty_table_round_trips() -> TestResult {
  let dir = tempfile::tempdir()?;
  let entries = TextTable::new().write(dir.path())?;

  assert_eq!(entries.len(), 2);
  assert!(TextTable::read(dir.path())?.is_empty());

  Ok(())
}

#[test]
fn merging_detects_an_id_that_names_two_texts() -> TestResult {
  let mut a = TextTable::new();
  a.insert(Level::Word, "x")?;

  let mut forged = TextTable::new();
  forged.insert_normalized(ContentId::of(Level::Word, "x"), Level::Word, Cow::Borrowed("y"))?;

  let Err(IrError::Collision { first, second, .. }) = a.merge(&forged) else {
    return Err("a forged id merged".into());
  };

  assert_eq!((first.as_str(), second.as_str()), ("x", "y"));

  Ok(())
}

#[test]
fn the_same_id_at_another_level_is_a_collision() -> TestResult {
  let mut table = TextTable::new();
  let id = table.insert(Level::Word, "x")?;
  let error = table.insert_normalized(id, Level::Label, Cow::Borrowed("x"));

  assert!(matches!(&error, Err(IrError::Collision { .. })), "{error:?}");

  assert!(
    error.is_err_and(|error| error.to_string().ends_with("names both \"x\" and \"x\" at two levels")),
    "the message names the level as the difference"
  );

  Ok(())
}

/// Writes a units table and a bytes blob by hand, so tests can store what [`TextTable::write`] never would.
fn forge(dir: &Path, rows: &[[u64; unit::WIDTH]], bytes: &[u8]) -> TestResult {
  NpyWriter::write_array(
    dir,
    TEXT_UNITS,
    &[rows.len() as u64, unit::WIDTH as u64],
    rows.as_flattened(),
  )?;

  NpyWriter::write_array(dir, TEXT_BYTES, &[bytes.len() as u64], bytes)?;

  Ok(())
}

/// Reads a forged table and returns its error's message.
fn refusal(rows: &[[u64; unit::WIDTH]], bytes: &[u8]) -> Result<String, Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  forge(dir.path(), rows, bytes)?;

  match TextTable::read(dir.path()) {
    Err(IrError::Invalid { reason, .. }) => Ok(reason),
    other => Err(format!("expected an invalid table, got {other:?}").into()),
  }
}

#[test]
fn reading_refuses_every_kind_of_tampered_unit() -> TestResult {
  let id = ContentId::of(Level::Word, "cat").0;
  let word = u64::from(Level::Word.code());

  assert!(refusal(&[[id, word, 0, 4]], b"cat")?.contains("leaves"));
  assert!(refusal(&[[id, word, u64::MAX, 2]], b"cat")?.contains("leaves"));
  assert!(refusal(&[[id, word, 0, 2]], b"\xff\xfe")?.contains("UTF-8"));
  assert!(refusal(&[[id, 9, 0, 3]], b"cat")?.contains("level 9"));
  assert!(refusal(&[[id, word, 0, 4]], b"cat ")?.contains("unnormalised"));

  // No writer stores an empty text; one filed under the id it really hashes to is still refused.
  let nothing = ContentId::of_normalized(Level::Word, "").0;
  assert!(refusal(&[[nothing, word, 0, 0]], b"")?.contains("is empty"));
  assert!(refusal(&[[nothing, word, 3, 0]], b"cat")?.contains("is empty"));
  assert!(refusal(&[[id ^ 1, word, 0, 3]], b"cat")?.contains("hashes to"));
  assert!(refusal(&[[id, word, 0, 3]], b"dog")?.contains("hashes to"));

  // A repeated row and two rows out of id order: each would read back as a valid table if order were not checked.
  let dog = ContentId::of(Level::Word, "dog").0;
  assert!(refusal(&[[id, word, 0, 3], [id, word, 0, 3]], b"cat")?.contains("does not follow"));

  // "cat" is bytes 0..3 and "dog" bytes 3..6; sorting the rows puts them in id order.
  let mut in_order = [[id, word, 0, 3], [dog, word, 3, 3]];
  in_order.sort_unstable();

  let dir = tempfile::tempdir()?;
  forge(dir.path(), &in_order, b"catdog")?;

  assert_eq!(
    TextTable::read(dir.path())?.len(),
    2,
    "the same rows in id order read back"
  );

  assert!(refusal(&[in_order[1], in_order[0]], b"catdog")?.contains("does not follow"));

  let dir = tempfile::tempdir()?;
  NpyWriter::write_array(dir.path(), TEXT_UNITS, &[1, 3], &[id, word, 0])?;
  NpyWriter::write_array(dir.path(), TEXT_BYTES, &[3], b"cat")?;

  assert!(
    matches!(TextTable::read(dir.path()), Err(IrError::Invalid { .. })),
    "three columns"
  );

  Ok(())
}

#[test]
fn reading_a_table_that_was_never_written_is_a_store_error() -> TestResult {
  let dir = tempfile::tempdir()?;
  assert!(matches!(TextTable::read(dir.path()), Err(IrError::Store(_))));

  Ok(())
}

#[test]
fn a_table_read_from_disk_takes_new_units_by_moving_into_memory() -> TestResult {
  let dir = tempfile::tempdir()?;
  let mut written = TextTable::new();
  let cat = written.insert(Level::Word, "cat")?;
  written.insert(Level::Sentence, "The cat sat.")?;
  written.write(dir.path())?;

  let before = (
    std::fs::read(dir.path().join(TEXT_UNITS))?,
    std::fs::read(dir.path().join(TEXT_BYTES))?,
  );

  let mut read = TextTable::read(dir.path())?;
  let shared = read.clone();

  assert_eq!((read.len(), read.count(Level::Word)), (2, 1));

  // A unit it already holds changes nothing, so the table goes on reading its files. A new unit moves it into
  // memory, where it keeps what it read and counts the new unit.
  assert_eq!(read.insert(Level::Word, " cat ")?, cat);

  read.merge(&shared)?;
  assert!(read.mapped.is_some() && read.units.is_empty());

  let dog = read.insert(Level::Word, "dog")?;
  assert!(read.mapped.is_none() && read.units.len() == 3);

  written.insert(Level::Word, "dog")?;

  assert_eq!(read, written);

  assert_eq!(
    (read.len(), read.count(Level::Word), read.count(Level::Sentence)),
    (3, 2, 1)
  );

  assert_eq!(read.get(cat), Some((Level::Word, "cat")));
  assert_eq!(read.level(dog), Some(Level::Word));

  // The clone made before the insert still reads the files, and the files are as they were written.
  assert_eq!((shared.len(), shared.contains(dog)), (2, false));

  assert_eq!(
    (
      std::fs::read(dir.path().join(TEXT_UNITS))?,
      std::fs::read(dir.path().join(TEXT_BYTES))?
    ),
    before
  );

  // Merging into a table that was read moves it into memory the same way.
  let mut merged = TextTable::read(dir.path())?;
  merged.merge(&written)?;

  assert_eq!(merged, written);

  // An id the files hold under another text or level is a collision, and the table stays as it was read.
  let mut read = TextTable::read(dir.path())?;

  assert!(matches!(
    read.insert_normalized(cat, Level::Word, Cow::Borrowed("dog")),
    Err(IrError::Collision { first, second, .. }) if first == "cat" && second == "dog"
  ));

  assert!(matches!(
    read.insert_normalized(cat, Level::Label, Cow::Borrowed("cat")),
    Err(IrError::Collision { .. })
  ));

  assert!(read.mapped.is_some());
  assert_eq!(read, shared);

  Ok(())
}

#[test]
fn a_table_read_from_disk_holds_its_files_and_no_unit_in_memory() -> TestResult {
  let dir = tempfile::tempdir()?;
  let mut written = TextTable::new();

  for n in 0..100 {
    written.insert(Level::Word, &format!("word{n}"))?;
  }

  written.write(dir.path())?;

  // Nothing is copied on the way in: the units stay in the two mapped files, and a clone shares those maps.
  let read = TextTable::read(dir.path())?;
  assert!(read.units.is_empty() && read.mapped.is_some());
  assert_eq!((read.len(), read.count(Level::Word)), (100, 100));

  let clone = read.clone();

  assert!(
    read
      .mapped
      .as_ref()
      .zip(clone.mapped.as_ref())
      .is_some_and(|(a, b)| Arc::ptr_eq(a, b))
  );

  // A table being built is the other way round.
  assert!(written.mapped.is_none() && written.units.len() == 100);

  Ok(())
}

#[test]
fn an_opened_recording_and_an_opened_dataset_read_their_texts_in_place() -> TestResult {
  let root = tempfile::tempdir()?;
  let (recording_dir, dataset_dir) = (root.path().join("recording"), root.path().join("dataset"));
  std::fs::create_dir_all(&recording_dir)?;
  std::fs::create_dir_all(&dataset_dir)?;

  // One trial labelled "house": opening the recording holds its one text in the mapped files, not in memory.
  let recording = crate::testing::one_trial(&recording_dir)?;
  let texts = recording.texts();

  assert!(texts.mapped.is_some() && texts.units.is_empty());
  assert_eq!((texts.len(), texts.count(Level::Label)), (1, 1));

  // The index builder merges into a table of its own, and the dataset it writes opens in place too.
  let mut builder = crate::DatasetBuilder::new(crate::testing::card());
  builder.add(the_store::Key::from_bytes([1; 32]), &recording)?;
  builder.finish(&dataset_dir, false, "test")?;

  let dataset = crate::Dataset::open(&dataset_dir)?;

  assert!(dataset.texts().mapped.is_some() && dataset.texts().units.is_empty());
  assert_eq!(dataset.texts(), recording.texts());

  // Merging left the recording's own table as it was read.
  assert!(recording.texts().mapped.is_some());

  Ok(())
}

#[test]
fn a_table_of_one_unit_at_each_level_reads_back_in_place() -> TestResult {
  // The smallest table there is, once per level (the first level's code is 0) and with a text of several bytes
  // per character: one row, found by a search over one row.
  for level in Level::ALL {
    let dir = tempfile::tempdir()?;
    let mut written = TextTable::new();
    let id = written.insert(level, "\u{a35}")?;
    written.write(dir.path())?;

    let read = TextTable::read(dir.path())?;

    assert!(read.mapped.is_some(), "{level:?}");
    assert_eq!(read, written, "{level:?}");

    assert_eq!(
      (read.len(), read.is_empty(), read.count(level)),
      (1, false, 1),
      "{level:?}"
    );

    assert_eq!(read.level_counts().iter().sum::<u64>(), 1, "{level:?}");
    assert_eq!(read.get(id), Some((level, "\u{a35}")), "{level:?}");
    assert_eq!((read.level(id), read.contains(id)), (Some(level), true), "{level:?}");
    assert_eq!(read.iter().collect::<Vec<_>>(), [(id, level, "\u{a35}")], "{level:?}");

    // The ids on either side of the one it holds are not found.
    for absent in [ContentId(id.0.wrapping_sub(1)), ContentId(id.0.wrapping_add(1))] {
      assert_eq!((read.get(absent), read.contains(absent)), (None, false), "{level:?}");
    }
  }

  Ok(())
}

#[test]
fn a_table_is_not_written_over_the_files_it_is_read_from() -> TestResult {
  let (dir, elsewhere) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let mut table = TextTable::new();
  table.insert(Level::Word, "cat")?;
  table.write(dir.path())?;

  let mut read = TextTable::read(dir.path())?;

  // Under the path it was read from, and under any other spelling of that directory.
  for spelling in [
    dir.path().to_path_buf(),
    dir.path().join("text").join(".."),
    dir.path().canonicalize()?,
  ] {
    assert!(
      matches!(
        read.write(&spelling),
        Err(IrError::Invalid { reason, .. }) if reason.contains("over the files it is read from")
      ),
      "{}",
      spelling.display()
    );
  }

  // The refusals wrote nothing: the table still reads its unit from the files.
  assert_eq!(read.get(ContentId::of(Level::Word, "cat")), Some((Level::Word, "cat")));

  // Anywhere else it writes the same two files, byte for byte.
  let entries = read.write(elsewhere.path())?;
  assert_eq!(entries, table.write(tempfile::tempdir()?.path())?);

  for name in [TEXT_UNITS, TEXT_BYTES] {
    assert_eq!(
      std::fs::read(elsewhere.path().join(name))?,
      std::fs::read(dir.path().join(name))?,
      "{name}"
    );
  }

  // Once it has moved into memory it no longer reads those files, so it may replace them.
  read.insert(Level::Word, "dog")?;
  read.write(dir.path())?;

  assert_eq!(TextTable::read(dir.path())?.len(), 2);

  Ok(())
}

#[test]
fn a_clone_moved_into_memory_is_not_written_over_files_the_original_still_maps() -> TestResult {
  let dir = tempfile::tempdir()?;
  let mut table = TextTable::new();
  table.insert(Level::Word, "cat")?;
  table.write(dir.path())?;

  let original = TextTable::read(dir.path())?;
  let mut copy = original.clone();
  copy.insert(Level::Word, "dog")?;

  // The copy no longer maps the files, but the original does: rewriting them would change its answers.
  assert!(
    matches!(
      copy.write(&dir.path().join("text").join("..")),
      Err(IrError::Invalid { reason, .. }) if reason.contains("over the files it is read from")
    ),
    "the copy wrote over the original's files"
  );

  assert_eq!(original.len(), 1);
  assert_eq!(
    original.get(ContentId::of(Level::Word, "cat")),
    Some((Level::Word, "cat"))
  );

  // Once the original is gone nothing maps them, and the copy may replace them.
  drop(original);
  copy.write(dir.path())?;

  assert_eq!(TextTable::read(dir.path())?, copy);

  Ok(())
}

/// The rows and the bytes of a stored table, copied out for forging.
type Stored = (Vec<[u64; unit::WIDTH]>, Vec<u8>);

/// A table of `units` distinct words, written to `dir`; returns what was stored.
fn many_words(dir: &Path, units: usize) -> Result<Stored, Box<dyn std::error::Error>> {
  let mut table = TextTable::new();

  for n in 0..units {
    table.insert(Level::Word, &format!("word{n}"))?;
  }

  table.write(dir)?;

  // Copied out, so no map of the files outlives this function.
  let rows = Npy::open(dir.join(TEXT_UNITS))?
    .as_slice::<u64>()?
    .as_chunks()
    .0
    .to_vec();

  let bytes = Npy::open(dir.join(TEXT_BYTES))?.data().to_vec();

  Ok((rows, bytes))
}

#[test]
fn a_large_table_reports_its_lowest_bad_unit_on_one_thread_and_on_many() -> TestResult {
  // Enough units for the check to run on every core, where units are checked out of order.
  let units = 5 * PARALLEL_ROWS;
  let dir = tempfile::tempdir()?;
  let (mut rows, bytes) = many_words(dir.path(), units)?;

  for threads in [1, 4] {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
    let read = pool.install(|| TextTable::read(dir.path()))?;

    assert_eq!(
      (read.len(), read.count(Level::Word)),
      (units, units),
      "{threads} threads"
    );
  }

  // Three units filed under the wrong level: their ids no longer match their texts. The lowest one is reported.
  for row in [4 * PARALLEL_ROWS + 9, PARALLEL_ROWS + 3, 3 * PARALLEL_ROWS] {
    rows[row][unit::LEVEL] = u64::from(Level::Label.code());
  }

  let lowest = rows[PARALLEL_ROWS + 3][unit::ID];
  let forged = tempfile::tempdir()?;
  forge(forged.path(), &rows, &bytes)?;

  for threads in [1, 2, 8] {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;

    let reason = match pool.install(|| TextTable::read(forged.path())) {
      Err(IrError::Invalid { reason, .. }) => reason,
      other => return Err(format!("expected an invalid table, got {other:?}").into()),
    };

    assert!(
      reason.starts_with(&format!("text {lowest:016x} hashes to")),
      "{threads} threads: {reason}"
    );
  }

  Ok(())
}

proptest! {
  /// Whatever is inserted reads back from disk unchanged, with the same ids.
  #[test]
  fn any_table_round_trips_through_its_files(texts in prop::collection::vec(("\\PC{1,12}", 0_u64..6), 0..16)) {
    let dir = tempfile::tempdir().map_err(|e| TestCaseError::fail(e.to_string()))?;
    let mut table = TextTable::new();

    for (text, level) in &texts {
      let level = Level::from_column(*level).ok_or_else(|| TestCaseError::fail("level"))?;

      // A text that is empty once normalised is refused; every other one gets the id of its level and text.
      if let Ok(id) = table.insert(level, text) {
        prop_assert_eq!(id, ContentId::of(level, text));
      }
    }

    table.write(dir.path()).map_err(|e| TestCaseError::fail(e.to_string()))?;

    let read = TextTable::read(dir.path()).map_err(|e| TestCaseError::fail(e.to_string()))?;
    prop_assert_eq!(read, table);
  }

  /// A table read in place answers every question exactly as the in-memory table that wrote it.
  #[test]
  fn a_table_read_in_place_answers_as_the_table_that_wrote_it(
    texts in prop::collection::vec(("\\PC{1,12}", 0_u64..6), 0..24),
    probes in prop::collection::vec(any::<u64>(), 0..8),
  ) {
    let dir = tempfile::tempdir().map_err(|e| TestCaseError::fail(e.to_string()))?;
    let mut table = TextTable::new();

    for (text, level) in &texts {
      let level = Level::from_column(*level).ok_or_else(|| TestCaseError::fail("level"))?;
      // A text that is empty once normalised is refused; the table simply does not hold it.
      let _ = table.insert(level, text);
    }

    table.write(dir.path()).map_err(|e| TestCaseError::fail(e.to_string()))?;
    let read = TextTable::read(dir.path()).map_err(|e| TestCaseError::fail(e.to_string()))?;

    prop_assert_eq!(read.len(), table.len());
    prop_assert_eq!(read.is_empty(), table.is_empty());
    prop_assert_eq!(read.level_counts(), table.level_counts());
    prop_assert_eq!(read.level_counts().iter().sum::<u64>(), table.len() as u64);
    prop_assert_eq!(read.iter().collect::<Vec<_>>(), table.iter().collect::<Vec<_>>());

    for level in Level::ALL {
      prop_assert_eq!(read.count(level), table.count(level));
      prop_assert_eq!(read.count(level), table.iter().filter(|&(_, l, _)| l == level).count());
    }

    // Every id the table holds, and ids it almost surely does not.
    let held = table.iter().map(|(id, _, _)| id);

    for id in held.chain(probes.into_iter().map(ContentId)) {
      prop_assert_eq!(read.get(id), table.get(id));
      prop_assert_eq!(read.level(id), table.level(id));
      prop_assert_eq!(read.contains(id), table.contains(id));
      prop_assert_eq!(read.level(id), table.get(id).map(|(level, _)| level));
    }
  }
}
