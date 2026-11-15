//! A source is read once: the parse's reads fingerprint it, whatever order and amount the parse reads in.

#![expect(clippy::unwrap_used, reason = "a test fails loudly on any error")]

mod common;

use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use common::noisy_trials;
use tempfile::TempDir;
use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_adapter::mat::{ByteOrder, Data, MatError, MatFile, Numeric, Value};
use the_adapter::{IngestError, Source, Unit, ahead};
use the_store::{Store, StoreError};

/// A source folder holding `name` with `bytes`, and a fresh store beside it.
fn setup(name: &str, bytes: &[u8]) -> (TempDir, Store) {
  let dir = tempfile::tempdir().unwrap();
  std::fs::write(dir.path().join(name), bytes).unwrap();

  let store = Store::open(dir.path().join("store")).unwrap();

  (dir, store)
}

/// The fingerprint an independent store computes for `path`, reading the whole file itself.
fn independent_fingerprint(dir: &Path, path: &Path) -> the_store::Key {
  Store::open(dir.join("other-store")).unwrap().fingerprint(path).unwrap()
}

/// The bytes of the test file.
fn body() -> Vec<u8> {
  (0..100_000_u32).flat_map(u32::to_le_bytes).collect()
}

#[test]
fn an_unknown_source_reads_its_bytes_and_returns_the_fingerprint_of_the_whole_file() {
  let bytes = body();
  let (dir, store) = setup("a.bin", &bytes);
  let mut source = Source::open(&store, dir.path(), "a.bin", false).unwrap();

  assert_eq!(source.len(), bytes.len() as u64);
  assert!(!source.is_empty());
  assert_eq!(source.relative(), "a.bin");
  assert_eq!(source.path(), dir.path().join("a.bin"));

  let mut read = Vec::new();
  source.read_to_end(&mut read).unwrap();

  assert_eq!(read, bytes);

  let key = source.finish().unwrap().expect("an unknown source is fingerprinted");

  assert_eq!(key, independent_fingerprint(dir.path(), &dir.path().join("a.bin")));
  assert_eq!(store.cached_fingerprint(dir.path().join("a.bin")).unwrap(), Some(key));
}

#[test]
fn a_parse_that_skips_and_seeks_back_still_yields_the_whole_files_fingerprint() {
  let bytes = body();
  let (dir, store) = setup("a.bin", &bytes);
  let mut source = Source::open(&store, dir.path(), "a.bin", false).unwrap();

  // Read a header, jump ahead past most of the file, come back, and stop before the end.
  let mut head = [0; 16];
  source.read_exact(&mut head).unwrap();

  assert_eq!(source.seek(SeekFrom::Start(300_000)).unwrap(), 300_000);

  let mut middle = [0; 8];
  source.read_exact(&mut middle).unwrap();

  assert_eq!(middle, bytes[300_000..300_008]);

  source.seek(SeekFrom::Start(4)).unwrap();

  let mut again = [0; 4];
  source.read_exact(&mut again).unwrap();

  assert_eq!(again, bytes[4..8]);

  let key = source.finish().unwrap().unwrap();
  assert_eq!(key, independent_fingerprint(dir.path(), &dir.path().join("a.bin")));
}

#[test]
fn a_known_source_is_read_without_hashing_and_finishes_with_no_fingerprint() {
  let bytes = body();
  let (dir, store) = setup("a.bin", &bytes);
  let mut source = Source::open(&store, dir.path(), "a.bin", true).unwrap();

  assert_eq!(source.len(), bytes.len() as u64);

  source.seek(SeekFrom::End(-4)).unwrap();

  let mut tail = [0; 4];
  source.read_exact(&mut tail).unwrap();

  assert_eq!(tail, bytes[bytes.len() - 4..]);

  assert_eq!(source.finish().unwrap(), None);

  assert_eq!(
    store.cached_fingerprint(dir.path().join("a.bin")).unwrap(),
    None,
    "a known source records nothing"
  );
}

#[test]
fn an_empty_source_is_empty_and_still_has_a_fingerprint() {
  let (dir, store) = setup("empty.bin", b"");
  let source = Source::open(&store, dir.path(), "empty.bin", false).unwrap();

  assert!(source.is_empty());
  assert_eq!(source.len(), 0);

  let key = source.finish().unwrap().unwrap();
  assert_eq!(key, independent_fingerprint(dir.path(), &dir.path().join("empty.bin")));
}

#[test]
fn a_missing_source_is_an_error_naming_it_whether_or_not_its_fingerprint_is_known() {
  let (dir, store) = setup("a.bin", b"x");

  let known = Source::open(&store, dir.path(), "gone.bin", true).err().unwrap();

  assert!(
    matches!(&known, IngestError::Io { path, .. } if path.ends_with("gone.bin")),
    "{known}"
  );

  let unknown = Source::open(&store, dir.path(), "gone.bin", false).err().unwrap();

  assert!(
    matches!(unknown, IngestError::Store(StoreError::Io { .. })),
    "{unknown}"
  );

  assert!(unknown.to_string().contains("gone.bin"), "{unknown}");
}

#[test]
fn a_mat_file_listed_found_and_streamed_ahead_through_a_hashing_source_yields_the_whole_files_fingerprint() {
  // Several megabytes, so the file spans many of the reader's buffers; a second variable follows the one streamed
  // and is never read, so finishing the fingerprint has a tail left to hash.
  let streamed = noisy_trials(8, 60_000);
  let skipped = Value::Numeric(Numeric::new([1, 3], Data::F64(vec![1.0, 2.0, 3.0])));

  for compress in [true, false] {
    let options = WriteOptions {
      order: ByteOrder::Little,
      compress,
      small_elements: true,
    };

    let bytes = write_mat(&[("t", &streamed), ("after", &skipped)], options).unwrap();
    let (dir, store) = setup("a.mat", &bytes);
    let mut source = Source::open(&store, dir.path(), "a.mat", false).unwrap();

    assert!(source.is_hashing());

    // The reader decodes on other threads of this pool while the closure below runs on this one.
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();

    let elements = pool.install(|| {
      let mut file = MatFile::buffered(&mut source).unwrap();

      assert_eq!(file.list().unwrap().len(), 2);

      let mut reader = file.find("t").unwrap().unwrap().into_struct_array().unwrap();
      let mut elements = 0;

      ahead(reader.positioned(), |(element, _)| {
        assert_eq!(element.index(), elements);

        elements += 1;

        Ok::<(), MatError>(())
      })
      .unwrap();

      elements
    });

    assert_eq!(elements, 8);

    let key = source.finish().unwrap().unwrap();

    assert_eq!(
      key,
      independent_fingerprint(dir.path(), &dir.path().join("a.mat")),
      "compress {compress}"
    );
  }
}

#[test]
fn a_plain_source_reads_a_file_without_a_store_and_has_no_fingerprint() {
  let dir = tempfile::tempdir().unwrap();
  let path = dir.path().join("a.bin");
  std::fs::write(&path, body()).unwrap();

  let mut source = Source::plain(&path).unwrap();

  assert_eq!(source.path(), path);
  assert_eq!(source.len(), body().len() as u64);
  assert!(!source.is_hashing());

  source.seek(SeekFrom::Start(8)).unwrap();

  let mut word = [0; 4];
  source.read_exact(&mut word).unwrap();

  assert_eq!(word, 2_u32.to_le_bytes());
  assert_eq!(source.finish().unwrap(), None);

  let missing = Source::plain(dir.path().join("gone.bin")).err().unwrap();

  assert!(
    matches!(&missing, IngestError::Io { path, .. } if path.ends_with("gone.bin")),
    "{missing}"
  );
}

#[test]
fn only_a_unit_of_one_file_has_a_single_source() {
  let dir = tempfile::tempdir().unwrap();

  for name in ["a.bin", "b.bin"] {
    std::fs::write(dir.path().join(name), b"x").unwrap();
  }

  let unit = Unit::from_files(dir.path(), "pair", "S1", vec!["a.bin".into(), "b.bin".into()]).unwrap();
  let open = |name: &str| Source::plain(dir.path().join(name)).unwrap();

  let mut one = [open("a.bin")];
  assert!(Source::single(&mut one, &unit).unwrap().path().ends_with("a.bin"));

  let mut two = [open("a.bin"), open("b.bin")];

  for sources in [&mut two[..], &mut []] {
    let count = sources.len();
    let error = Source::single(sources, &unit).err().unwrap();

    assert!(
      matches!(&error, IngestError::Unrecognised { path, reason }
        if path == Path::new("pair") && reason.contains(&format!("{count} source files"))),
      "{error}"
    );
  }
}

#[test]
fn a_source_that_changes_while_open_is_refused_rather_than_fingerprinted() {
  let (dir, store) = setup("a.bin", &body());
  let mut source = Source::open(&store, dir.path(), "a.bin", false).unwrap();
  let mut head = [0; 64];
  source.read_exact(&mut head).unwrap();

  std::fs::write(dir.path().join("a.bin"), b"rewritten").unwrap();

  let error = source.finish().unwrap_err();

  assert!(
    matches!(error, IngestError::Store(StoreError::SourceChanged(_))),
    "{error}"
  );

  assert_eq!(store.cached_fingerprint(dir.path().join("a.bin")).unwrap(), None);
}
