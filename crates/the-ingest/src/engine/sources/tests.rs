//! Tests of the source readers: hashing in place of a parse, piece sizes, what a rehash reports, and a hash beside a
//! parse that reads by address.

use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

use the_adapter::{IngestError, Job, Unit};
use the_store::{Cancel, Determinism, Key, Recipe, Store, producer};

use super::{HASH_PIECE, Seen, hash, rehash_unchanged, seen};
use crate::index::SourceRecord;
use crate::test_support::{TestResult, bytes};

/// A recipe keyed by the sources' fingerprints alone.
fn recipe(sources: &[SourceRecord]) -> Recipe {
  Recipe::new("test.rehash", producer!("the-ingest/test-rehash", 1)).inputs(sources.iter().map(|source| source.blake3))
}

/// A unit of the one file `S1.bin`.
fn unit() -> Unit {
  Unit {
    name: "S1".to_owned(),
    subject: "S1".to_owned(),
    session: None,
    task: None,
    files: vec!["S1.bin".to_owned()],
    bytes: 0,
  }
}

#[test]
fn a_hash_that_stands_in_for_a_parse_stops_at_a_cancellation_and_reports_its_progress() -> TestResult {
  let work = tempfile::tempdir()?;
  let store = Store::open(work.path().join("store"))?;
  let root = work.path().join("source");
  fs::create_dir_all(&root)?;

  // More than one piece, so the hash looks at the flag more than once.
  let bytes = bytes(HASH_PIECE + 10);

  fs::write(root.join("S1.bin"), &bytes)?;

  // As the last build left it: its record, and the artifact that record names. The fingerprint is not cached.
  let previous = [SourceRecord {
    path: "S1.bin".to_owned(),
    blake3: Key::from(blake3::hash(&bytes)),
    bytes: bytes.len() as u64,
  }];

  store.get_or_create(&recipe(&previous), Determinism::Exact, |dir| {
    Ok(fs::write(dir.join("out"), b"made")?)
  })?;

  let lost = [seen(&store, &root.join("S1.bin"), "S1.bin", 0, Some(&previous))?];

  assert!(
    matches!(&lost[0], Seen::Lost { expected: Some(key), bytes: size } if *key == previous[0].blake3 && *size == bytes.len() as u64),
    "a file of the recorded size is expected to hold the recorded bytes"
  );

  let keyed = |sources: &[SourceRecord]| Ok(recipe(sources));
  let reported = AtomicU64::new(0);
  let progress = |total: u64| reported.store(total, Ordering::Relaxed);

  let cancel = Cancel::new();
  cancel.cancel();

  let stopped = rehash_unchanged(&store, &root, &unit(), &lost, &keyed, &Job::new(&cancel, &progress));

  assert!(matches!(stopped, Err(IngestError::Cancelled)), "{stopped:?}");
  assert_eq!(reported.load(Ordering::Relaxed), 0, "nothing was hashed");
  assert_eq!(store.cached_fingerprint(root.join("S1.bin"))?, None);

  let live = Cancel::new();
  let records = rehash_unchanged(&store, &root, &unit(), &lost, &keyed, &Job::new(&live, &progress))?;

  assert_eq!(records.as_deref(), Some(&previous[..]));

  assert_eq!(
    reported.load(Ordering::Relaxed),
    bytes.len() as u64,
    "every byte hashed was reported"
  );

  assert_eq!(store.cached_fingerprint(root.join("S1.bin"))?, Some(previous[0].blake3));

  Ok(())
}

#[test]
fn a_hash_steps_one_piece_at_a_time_and_reports_every_byte_of_a_file_of_any_size() -> TestResult {
  assert_eq!(HASH_PIECE, 1 << 20, "ten units hashing at once hold two of these each");

  // Whatever the buffer, the fingerprint is the file's: empty, shorter than a piece, a piece, and several pieces
  // with a short one last.
  let work = tempfile::tempdir()?;
  let store = Store::open(work.path().join("store"))?;
  let cancel = Cancel::new();
  let job = Job::new(&cancel, &|_| {});

  for len in [0, 13, HASH_PIECE, 3 * HASH_PIECE + 7] {
    let bytes = bytes(len);
    let path = work.path().join(format!("{len}.bin"));
    fs::write(&path, &bytes)?;

    let done = AtomicU64::new(0);
    let (key, size) = hash(&store, &path, &job, &done)?;

    assert_eq!(
      (key, size),
      (Key::from(blake3::hash(&bytes)), len as u64),
      "{len} bytes"
    );
    assert_eq!(done.load(Ordering::Relaxed), len as u64, "{len} bytes");
  }

  Ok(())
}

// The hash reads one piece while it hashes the one before; the store's reader hashes each read as it passes. The two
// must agree on every size: under a piece, at one, a byte either side of it, and several with a short one last.
#[test]
fn a_hash_gives_the_files_digest_whatever_its_size_against_the_stores_own_reader() -> TestResult {
  let work = tempfile::tempdir()?;
  let cancel = Cancel::new();
  let job = Job::new(&cancel, &|_| {});

  for len in [
    0,
    1,
    HASH_PIECE - 1,
    HASH_PIECE,
    HASH_PIECE + 1,
    2 * HASH_PIECE,
    3 * HASH_PIECE + 17,
  ] {
    let bytes = bytes(len);
    let path = work.path().join(format!("{len}.bin"));
    fs::write(&path, &bytes)?;

    // A store each, so neither finds the other's cached fingerprint.
    let ours = Store::open(work.path().join(format!("ours-{len}")))?;
    let theirs = Store::open(work.path().join(format!("theirs-{len}")))?;

    let done = AtomicU64::new(0);
    let (key, size) = hash(&ours, &path, &job, &done)?;
    let read_through = theirs.open_source(&path)?.finish()?;

    assert_eq!((key, size), (read_through, len as u64), "{len} bytes");
    assert_eq!(key, Key::from(blake3::hash(&bytes)), "{len} bytes");
    assert_eq!(
      ours.cached_fingerprint(&path)?,
      Some(key),
      "{len} bytes: the fingerprint is cached"
    );
    assert_eq!(
      done.load(Ordering::Relaxed),
      len as u64,
      "{len} bytes: every byte reported once"
    );
  }

  Ok(())
}

#[test]
fn a_file_is_hashed_in_place_of_a_parse_only_when_the_store_holds_what_its_expected_bytes_give() -> TestResult {
  let work = tempfile::tempdir()?;
  let store = Store::open(work.path().join("store"))?;
  let root = work.path().join("source");
  fs::create_dir_all(&root)?;

  let path = root.join("S1.bin");
  fs::write(&path, b"the recording")?;

  let key = Key::from(blake3::hash(b"the recording"));
  let keyed = |sources: &[SourceRecord]| Ok(recipe(sources));
  let cancel = Cancel::new();
  let job = Job::new(&cancel, &|_| {});

  // Never seen and in no index: nothing says what its bytes are, so nothing is hashed here.
  let unseen = [seen(&store, &path, "S1.bin", 0, None)?];

  assert!(matches!(
    unseen[0],
    Seen::Lost {
      expected: None,
      bytes: 13
    }
  ));
  assert_eq!(rehash_unchanged(&store, &root, &unit(), &unseen, &keyed, &job)?, None);
  assert_eq!(store.cached_fingerprint(&path)?, None, "the file was not read");

  // An index of another size says nothing about this file either.
  let other_size = [SourceRecord {
    path: "S1.bin".to_owned(),
    blake3: key,
    bytes: 14,
  }];

  let mismatched = [seen(&store, &path, "S1.bin", 0, Some(&other_size))?];

  assert!(matches!(mismatched[0], Seen::Lost { expected: None, .. }));

  // Fingerprinted, then put back as a restore leaves it: the same bytes and modification time, another inode.
  assert_eq!(store.fingerprint(&path)?, key);

  let modified = fs::metadata(&path)?.modified()?;
  let copy = root.join("S1.copy");
  fs::write(&copy, b"the recording")?;
  fs::File::options().write(true).open(&copy)?.set_modified(modified)?;
  fs::rename(&copy, &path)?;

  let touched = [seen(&store, &path, "S1.bin", 0, None)?];

  assert!(
    matches!(touched[0], Seen::Lost { expected: Some(expected), bytes: 13 } if expected == key),
    "the cache's own record says what the bytes most likely are, with no index"
  );

  // The store does not hold the artifact those bytes give: a hash would be a second read before the parse.
  assert_eq!(rehash_unchanged(&store, &root, &unit(), &touched, &keyed, &job)?, None);
  assert_eq!(store.cached_fingerprint(&path)?, None, "the file was not read");

  // Once it does, the file is hashed and its record comes back.
  let record = SourceRecord {
    path: "S1.bin".to_owned(),
    blake3: key,
    bytes: 13,
  };

  store.get_or_create(&recipe(std::slice::from_ref(&record)), Determinism::Exact, |dir| {
    Ok(fs::write(dir.join("out"), b"made")?)
  })?;

  assert_eq!(
    rehash_unchanged(&store, &root, &unit(), &touched, &keyed, &job)?,
    Some(vec![record])
  );

  assert_eq!(store.cached_fingerprint(&path)?, Some(key));

  Ok(())
}

/// A dataset of `<subject>.csv` files with a native parse that reads by address: it copies its one source into
/// `text.txt`, and the lowering is the demo's, over that text.
struct ByAddress {
  /// Whether the parse rewrites its source, at the same size, after reading it.
  rewrite: bool,
}

impl the_adapter::Adapter for ByAddress {
  fn id(&self) -> &'static the_ir::DatasetId {
    const { &the_ir::DatasetId::from_static(crate::testing::Demo::ID) }
  }

  fn card(&self) -> the_ir::DatasetCard {
    crate::testing::Demo::default().card()
  }

  fn expected(&self) -> &'static str {
    crate::testing::Demo::default().expected()
  }

  fn discover(&self, root: &std::path::Path) -> Result<Vec<Unit>, IngestError> {
    crate::testing::Demo::default().discover(root)
  }

  fn native(&self) -> Option<&dyn the_adapter::Native> {
    Some(self)
  }

  fn lowering(&self) -> the_store::Producer {
    producer!("the-ingest/test-by-address-lower", 1)
  }

  fn lower(
    &self,
    input: &the_adapter::Lowering<'_>,
    _: &mut [the_adapter::Source],
    dir: &std::path::Path,
    job: &Job<'_>,
  ) -> Result<Vec<the_store::FileEntry>, IngestError> {
    let native = input
      .native
      .ok_or("no native artifact")
      .map_err(|reason| IngestError::Unrecognised {
        path: dir.to_path_buf(),
        reason: reason.to_owned(),
      })?;

    let path = native.dir.join("text.txt");
    let text = fs::read_to_string(&path).map_err(|error| IngestError::io(&path, error))?;

    crate::testing::lower_text(input, &text, dir, job)
  }
}

impl the_adapter::Native for ByAddress {
  fn kind(&self) -> &'static str {
    "demo.text"
  }

  fn producer(&self) -> the_store::Producer {
    producer!("the-ingest/test-by-address-parse", 1)
  }

  fn parse(
    &self,
    unit: &Unit,
    sources: &mut [the_adapter::Source],
    dir: &std::path::Path,
    _: &Job<'_>,
  ) -> Result<Vec<the_store::FileEntry>, IngestError> {
    use std::io::Read as _;

    let source = the_adapter::Source::single(sources, unit)?;
    let path = source.path().to_path_buf();

    let mut text = String::new();
    source
      .read_to_string(&mut text)
      .map_err(|error| IngestError::io(&path, error))?;

    if self.rewrite {
      // Other bytes of the same size, and a modification time of their own.
      fs::write(&path, text.to_uppercase()).map_err(|error| IngestError::io(&path, error))?;

      fs::File::options()
        .write(true)
        .open(&path)
        .and_then(|file| file.set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(1)))
        .map_err(|error| IngestError::io(&path, error))?;
    }

    let out = dir.join("text.txt");
    fs::write(&out, text).map_err(|error| IngestError::io(&out, error))?;

    Ok(Vec::new())
  }

  fn reads_by_address(&self, _: &Unit, _: &std::path::Path) -> Result<bool, IngestError> {
    Ok(true)
  }
}

/// A source folder of two demo files under `work`.
fn by_address_source(work: &std::path::Path) -> Result<std::path::PathBuf, std::io::Error> {
  let root = work.join("source");
  fs::create_dir_all(&root)?;
  fs::write(root.join("S1.csv"), "The cat sat.;1 2 3 4\n")?;
  fs::write(root.join("S2.csv"), "A dog ran.;5 6 7\nThe end.;8 9\n")?;

  Ok(root)
}

#[test]
fn a_hash_beside_finishes_on_a_pool_of_one() -> TestResult {
  let work = tempfile::tempdir()?;
  let root = by_address_source(work.path())?;
  let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
  let adapter = ByAddress { rewrite: false };

  let inside = Store::open(work.path().join("inside"))?;
  let beside = Store::open(work.path().join("beside"))?;

  let options = crate::Options::default();
  let in_pass = pool.install(|| crate::build(&inside, &adapter, &root, &options))?;
  let hashed_beside =
    pool.install(|| crate::build(&beside, &adapter, &root, &options.clone().with_hash_beside_parse(true)))?;

  assert_eq!(hashed_beside.parsed(), 2);
  assert_eq!(
    (hashed_beside.source_key, hashed_beside.key),
    (in_pass.source_key, in_pass.key)
  );

  for file in ["S1.csv", "S2.csv"] {
    let cached = beside.cached_fingerprint(root.join(file))?;

    assert!(cached.is_some(), "{file} was hashed beside its parse");
    assert_eq!(cached, inside.cached_fingerprint(root.join(file))?);
  }

  Ok(())
}

#[test]
fn a_source_that_changes_under_a_hash_beside_fails_the_unit() -> TestResult {
  let work = tempfile::tempdir()?;
  let root = by_address_source(work.path())?;
  let store = Store::open(work.path().join("store"))?;
  let options = crate::Options::default().with_hash_beside_parse(true);

  let failed = crate::build(&store, &ByAddress { rewrite: true }, &root, &options);

  match failed {
    Err(IngestError::Files { total, failures }) => {
      assert_eq!((total, failures.len()), (2, 2), "{failures:?}");
      assert!(failures.iter().all(|(_, why)| why.contains("changed")), "{failures:?}");
    }
    other => panic!("both units fail: {other:?}"),
  }

  assert!(crate::pinned_dataset(&store, crate::testing::Demo::ID)?.is_none());

  Ok(())
}
