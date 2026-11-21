//! The build half of a run: the tests built once, the examples built once, and the tracked tree hashed meanwhile.

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::thread;

use super::{Options, Run, examples};
use crate::budgets::Budgets;
use crate::cache;
use crate::discover::{TestBinary, discover, split_arguments};
use crate::error::GuardError;
use crate::examples::{Example, build_examples};
use crate::report::Work;

/// The tracked tree's digest, started on its own thread so it overlaps the builds.
type TreeThread = thread::JoinHandle<Result<blake3::Hash, GuardError>>;

/// Lists the tracked files under `root` and hashes them.
fn digest_tracked_tree(root: &Path) -> Result<blake3::Hash, GuardError> {
  let files = cache::tracked_files(root)?;

  Ok(cache::tree_digest(root, &files))
}

/// What the builds gave: every program to run, every executable a test could start, and the tracked tree's digest when
/// a cache is wanted.
pub(super) struct Built {
  /// The test binaries, bench targets and examples to run.
  pub(super) runs: Vec<Run>,
  /// Every executable the builds made that is not a test harness.
  pub(super) programs: Vec<PathBuf>,
  /// The tracked tree's digest, or why there is none; `None` when no cache is wanted.
  pub(super) tree: Option<Result<blake3::Hash, GuardError>>,
}

/// Builds the tests once and the examples once, hashing the tracked tree meanwhile, and checks the budgets exist.
pub(super) fn build(options: &Options, budgets: &Budgets, work: &Cell<Work>) -> Result<Built, GuardError> {
  let (cargo_arguments, binary_arguments) = split_arguments(&options.cargo_arguments);

  let count = |change: fn(&mut Work)| {
    let mut counted = work.get();

    change(&mut counted);
    work.set(counted);
  };

  // Rewriting the budgets needs a fresh measurement of every binary, so a cache hit would leave its entry stale.
  let wants_cache = options.cache.is_some() && !options.update_budgets;

  // The tree is hashed while cargo builds. No build script of the workspace writes into the tracked tree, so what is
  // hashed now is what the tests will read.
  let tree: Option<TreeThread> = wants_cache.then(|| {
    count(|work| work.tracked_listings += 1);

    let root = options.root.clone();

    thread::spawn(move || digest_tracked_tree(&root))
  });

  count(|work| work.test_builds += 1);

  let discovery = discover(cargo_arguments)?;
  let binaries = discovery.binaries;

  if options.require_budgets {
    let mut keys: Vec<String> = binaries.iter().map(TestBinary::key).collect();

    keys.extend(options.examples.iter().map(Example::key));
    keys.sort();
    keys.dedup();

    let missing = budgets.missing(keys.iter().map(String::as_str));

    if !missing.is_empty() {
      return Err(GuardError::MissingBudgets { binaries: missing });
    }
  }

  let mut programs = discovery.programs;
  let mut runs: Vec<Run> = binaries
    .into_iter()
    .map(|binary| Run::of_test(binary, binary_arguments))
    .collect();

  if !options.examples.is_empty() {
    count(|work| work.example_builds += 1);

    let built = build_examples(cargo_arguments)?;

    runs.extend(examples::plan(&options.examples, &built, &options.root)?);

    // A test may start an example as it may start any program, so their bytes are part of every key.
    programs.extend(built.into_iter().map(|binary| binary.executable));
    programs.sort();
    programs.dedup();
  }

  let tree = tree.map(|handle| {
    let digest = handle.join().unwrap_or_else(|_| {
      Err(GuardError::Cargo(
        "the thread hashing the tracked tree stopped".to_owned(),
      ))
    });

    if digest.is_ok() {
      count(|work| work.tree_digests += 1);
    }

    digest
  });

  Ok(Built { runs, programs, tree })
}
