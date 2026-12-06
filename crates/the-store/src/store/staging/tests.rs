//! Replacing a file whole: concurrent writers each land whole and share no temporary file, a failed rename leaves
//! nothing beside the target, and a path that names no file is refused.

use std::sync::Barrier;

use super::*;
use crate::testing::TestResult;

/// Writers per path in [`writers_of_one_path_each_land_whole`].
const WRITERS: usize = 8;

/// Writes per writer in [`writers_of_one_path_each_land_whole`].
const ROUNDS: usize = 40;

/// Runs [`WRITERS`] threads that each replace one file [`ROUNDS`] times with bytes of their own, all at once, and
/// checks that every write succeeded, the file holds one writer's bytes whole, and nothing else is left beside it.
fn writers_of_one_path_each_land_whole(write: impl Fn(&Path, &[u8]) -> Result<(), String> + Sync) -> TestResult {
  let dir = tempfile::tempdir()?;
  let path = dir.path().join("status.json");
  let start = Barrier::new(WRITERS);

  // Each writer's bytes are long and its own, so a file two writers wrote into reads as neither.
  let payload = |writer: usize| vec![u8::try_from(writer).unwrap_or(0) + b'a'; 64 << 10];

  let failures: Vec<String> = std::thread::scope(|scope| {
    let handles: Vec<_> = (0..WRITERS)
      .map(|writer| {
        let (write, start, path, bytes) = (&write, &start, &path, payload(writer));

        scope.spawn(move || {
          start.wait();

          (0..ROUNDS)
            .filter_map(|_| write(path, &bytes).err())
            .collect::<Vec<_>>()
        })
      })
      .collect();

    handles
      .into_iter()
      .flat_map(|handle| handle.join().unwrap_or_else(|_| vec!["a writer panicked".to_owned()]))
      .collect()
  });

  assert!(
    failures.is_empty(),
    "{} failed writes, the first: {:?}",
    failures.len(),
    failures.first()
  );

  let held = fs::read(&path)?;

  assert!(
    (0..WRITERS).any(|writer| held == payload(writer)),
    "the file is one writer's bytes, whole"
  );

  assert_eq!(fs::read_dir(dir.path())?.count(), 1, "no temporary file is left");

  Ok(())
}

#[test]
fn two_writers_of_one_path_in_one_process_never_share_a_temporary_file() -> TestResult {
  writers_of_one_path_each_land_whole(|path, bytes| write_replacing(path, bytes, false).map_err(|e| e.to_string()))
}

#[test]
fn a_failed_rename_removes_the_temporary_file_and_names_the_target() -> TestResult {
  let dir = tempfile::tempdir()?;
  let path = dir.path().join("taken");

  // A folder with a file in it cannot be replaced by a file.
  fs::create_dir(&path)?;
  fs::write(path.join("inside"), "x")?;

  let failed = write_replacing(&path, b"bytes", true);

  assert!(
    matches!(&failed, Err(StoreError::Io { path: at, .. }) if *at == path),
    "{failed:?}"
  );
  assert_eq!(fs::read_dir(dir.path())?.count(), 1, "only the folder is left");
  assert!(path.join("inside").is_file());

  Ok(())
}

#[test]
fn a_path_that_names_no_file_is_refused() {
  assert!(matches!(
    write_replacing(Path::new("/"), b"x", false),
    Err(StoreError::InvalidPath(_))
  ));
}
