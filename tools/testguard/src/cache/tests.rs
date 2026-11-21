//! Tests of the cache key: what changes it, what must not, and the bound on entries.

use super::*;

/// A temporary folder, the files of which are named and written by `files`, returned with their names.
fn tree(files: &[(&str, &str)]) -> io::Result<(tempfile::TempDir, Vec<PathBuf>)> {
  let dir = tempfile::tempdir()?;

  for (name, text) in files {
    let path = dir.path().join(name);

    if let Some(parent) = path.parent() {
      std::fs::create_dir_all(parent)?;
    }

    std::fs::write(path, text)?;
  }

  let mut names: Vec<PathBuf> = files.iter().map(|(name, _)| PathBuf::from(name)).collect();

  names.sort();

  Ok((dir, names))
}

/// The digest of a tree.
fn digest(dir: &Path, names: &[PathBuf]) -> blake3::Hash {
  tree_digest(dir, names)
}

#[test]
fn a_changed_non_rust_file_changes_the_tree_digest() -> io::Result<()> {
  let (dir, names) = tree(&[
    ("src/lib.rs", "fn a() {}"),
    ("docs/guide.md", "one"),
    ("data/fixture.toml", "x = 1"),
  ])?;
  let before = digest(dir.path(), &names);

  std::fs::write(dir.path().join("data/fixture.toml"), "x = 2")?;

  assert_ne!(digest(dir.path(), &names), before, "a fixture a test reads changed");

  std::fs::write(dir.path().join("docs/guide.md"), "two")?;

  assert_ne!(digest(dir.path(), &names), before);

  Ok(())
}

#[test]
fn a_changed_rust_file_leaves_the_tree_digest_alone() -> io::Result<()> {
  let (dir, names) = tree(&[("src/lib.rs", "fn a() {}"), ("Cargo.toml", "[package]")])?;
  let before = digest(dir.path(), &names);

  std::fs::write(dir.path().join("src/lib.rs"), "fn b() {}")?;

  assert_eq!(
    digest(dir.path(), &names),
    before,
    ".rs changes reach the key through the executable"
  );

  Ok(())
}

#[test]
fn the_dotenv_file_is_part_of_the_key_and_so_is_its_absence() -> io::Result<()> {
  let (dir, names) = tree(&[("a.toml", "")])?;
  let tree = digest(dir.path(), &names);

  let without = with_dotenv(dir.path(), &tree);

  std::fs::write(dir.path().join(".env"), "THE_DATA=/one")?;

  let one = with_dotenv(dir.path(), &tree);

  std::fs::write(dir.path().join(".env"), "THE_DATA=/two")?;

  let two = with_dotenv(dir.path(), &tree);

  assert_ne!(without, one);
  assert_ne!(one, two);

  Ok(())
}

#[test]
fn only_a_run_of_ignored_tests_reads_data_outside_the_key() {
  let arguments = |list: &[&str]| list.iter().map(|argument| (*argument).to_owned()).collect::<Vec<_>>();

  assert!(reads_untracked_data(&arguments(&["--include-ignored"])));
  assert!(reads_untracked_data(&arguments(&["--quiet", "--ignored"])));
  assert!(!reads_untracked_data(&arguments(&["--quiet", "--test-threads=2"])));
  assert!(!reads_untracked_data(&[]));
}

#[test]
fn a_new_or_renamed_tracked_path_changes_the_tree_digest() -> io::Result<()> {
  let (dir, names) = tree(&[("a.rs", ""), ("b.rs", "")])?;
  let before = digest(dir.path(), &names);

  let renamed = [PathBuf::from("a.rs"), PathBuf::from("c.rs")];

  assert_ne!(digest(dir.path(), &renamed), before);
  assert_ne!(digest(dir.path(), &names[..1]), before);

  Ok(())
}

#[test]
fn a_tracked_file_that_vanished_is_part_of_the_key() -> io::Result<()> {
  let (dir, names) = tree(&[("notes.md", "hello")])?;
  let before = digest(dir.path(), &names);

  std::fs::remove_file(dir.path().join("notes.md"))?;

  assert_ne!(digest(dir.path(), &names), before);

  Ok(())
}

#[test]
fn the_environment_filter_keeps_the_relevant_names_and_drops_thread_counts() {
  let variables = [
    ("THE_STORE", "/s"),
    ("RUST_BACKTRACE", "1"),
    ("RUST_TEST_THREADS", "4"),
    ("PROPTEST_CASES", "9"),
    ("RAYON_NUM_THREADS", "4"),
    ("PATH", "/bin"),
    ("HOME", "/h"),
  ]
  .map(|(name, value)| (name.to_owned(), value.to_owned()));

  let kept = relevant_environment(variables);
  let names: Vec<&str> = kept.iter().map(|(name, _)| name.as_str()).collect();

  assert_eq!(names, ["PROPTEST_CASES", "RUST_BACKTRACE", "THE_STORE"]);
}

#[test]
fn the_key_follows_the_executable_the_arguments_the_environment_and_the_tree() -> io::Result<()> {
  let (dir, _) = tree(&[("exe", "binary one"), ("exe2", "binary two")])?;
  let tree_hash = blake3::hash(b"tree");
  let programs = blake3::hash(b"programs");
  let env = vec![("THE_X".to_owned(), "1".to_owned())];
  let args = vec!["--a".to_owned()];

  let make = |exe: &str, args: &[String], env: &[(String, String)], tree: &blake3::Hash| {
    key(&dir.path().join(exe), &programs, args, env, tree).unwrap_or_default()
  };

  let base = make("exe", &args, &env, &tree_hash);

  assert_eq!(base.len(), 64);
  assert_eq!(
    make("exe", &args, &env, &tree_hash),
    base,
    "the same inputs give the same key"
  );
  assert_ne!(make("exe2", &args, &env, &tree_hash), base);
  assert_ne!(make("exe", &[], &env, &tree_hash), base);
  assert_ne!(make("exe", &args, &[], &tree_hash), base);
  assert_ne!(make("exe", &args, &env, &blake3::hash(b"other")), base);
  assert_ne!(
    key(
      &dir.path().join("exe"),
      &blake3::hash(b"other build"),
      &args,
      &env,
      &tree_hash
    )
    .unwrap_or_default(),
    base,
    "a program the build made changed"
  );

  Ok(())
}

#[test]
fn a_missing_executable_is_an_error() {
  assert!(
    key(
      Path::new("/no/such/exe"),
      &blake3::hash(b""),
      &[],
      &[],
      &blake3::hash(b"")
    )
    .is_err()
  );
}

#[test]
fn a_stored_key_is_found_and_an_unknown_one_is_not() -> Result<(), GuardError> {
  let dir = tempfile::tempdir().map_err(io_at("a temporary folder"))?;
  let cache = Cache::open(&dir.path().join("cache"))?;

  assert!(!cache.contains("abc"));

  cache.store("abc", "the-store:blob")?;

  assert!(cache.contains("abc"));
  assert!(!cache.contains("abd"));

  Ok(())
}

#[test]
fn pruning_keeps_the_newest_entries_within_the_bound() -> Result<(), GuardError> {
  let dir = tempfile::tempdir().map_err(io_at("a temporary folder"))?;
  let cache = Cache::open(dir.path())?;

  for index in 0..MAX_ENTRIES + 3 {
    std::fs::write(dir.path().join(format!("k{index}")), "").map_err(io_at("an entry"))?;
  }

  cache.store("fresh", "x")?;

  let count = std::fs::read_dir(dir.path()).map_err(io_at("the cache"))?.count();

  assert_eq!(count, MAX_ENTRIES);
  assert!(cache.contains("fresh"));

  Ok(())
}

#[test]
fn a_changed_program_changes_the_programs_digest_whatever_the_thread_count() -> io::Result<()> {
  let (dir, names) = tree(&[("bin/a", "one"), ("bin/b", "two")])?;
  let paths: Vec<PathBuf> = names.iter().map(|name| dir.path().join(name)).collect();

  let before = programs_digest(&paths).unwrap_or_else(|_| blake3::hash(b"error"));

  std::fs::write(&paths[1], "three")?;

  let after = programs_digest(&paths).unwrap_or_else(|_| blake3::hash(b"error"));

  assert_ne!(before, after, "a binary a test starts changed, so every key changes");

  let one_thread = rayon::ThreadPoolBuilder::new()
    .num_threads(1)
    .build()
    .map_err(io::Error::other)?;

  assert_eq!(one_thread.install(|| programs_digest(&paths)).ok(), Some(after));
  assert!(programs_digest(&[dir.path().join("none")]).is_err());

  Ok(())
}

#[test]
fn the_tree_digest_is_the_same_at_one_thread_and_at_many() -> io::Result<()> {
  let files: Vec<(String, String)> = (0..64)
    .map(|index| (format!("data/file{index:02}.toml"), format!("value = {index}")))
    .chain([("src/lib.rs".to_owned(), "fn a() {}".to_owned())])
    .collect();
  let listed: Vec<(&str, &str)> = files
    .iter()
    .map(|(name, text)| (name.as_str(), text.as_str()))
    .collect();

  let (dir, mut names) = tree(&listed)?;

  // A name git lists whose file is gone must land in the same place in the order at any thread count.
  names.push(PathBuf::from("z-gone.md"));

  let pool = |threads: usize| {
    rayon::ThreadPoolBuilder::new()
      .num_threads(threads)
      .build()
      .map_err(io::Error::other)
  };

  let one = pool(1)?.install(|| tree_digest(dir.path(), &names));
  let many = pool(8)?.install(|| tree_digest(dir.path(), &names));

  assert_eq!(one, many);
  assert_eq!(one, tree_digest(dir.path(), &names));

  Ok(())
}
