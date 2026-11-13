//! An interrupted build loses nothing: the next build does only what the first did not finish.
//!
//! Run it with `cargo run -p the-ingest --example resume_build`. It needs no data and leaves nothing behind.
//!
//! The dataset is the engine's demo (`the_ingest::testing::Demo`, behind the `testing` feature): a folder of
//! `<subject>.csv` files, one recording each. The `csv_dataset` example writes such an adapter out step by step.
//!
//! The first build is cancelled while it runs, the way Ctrl-C cancels `the ingest build`. Here the adapter fires the
//! flag itself, once its first recording is written (`Interrupted`, below `main`). Then:
//!
//! 1. the first build returns `IngestError::Cancelled` and pins nothing, but its one finished recording is in the
//!    store;
//! 2. the second build finds that recording and lowers only the other two;
//! 3. a third build finds everything and does nothing.
//!
//! Nothing here is special to this adapter. The engine keys each unit's artifact by the content of its source and
//! asks the store before it produces, so "resume" is the same code path as "build".

use std::error::Error;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use the_ingest::testing::Demo;
use the_ingest::{Adapter, IngestError, Job, Lowering, Options, Source, Unit, build, pinned_dataset};
use the_ir::DatasetCard;
use the_store::{Cancel, FileEntry, Outcome, Producer, Store};

fn main() -> Result<(), Box<dyn Error>> {
  // A source folder of three subjects, and a store, in a scratch folder that is removed at the end.
  let work = scratch()?;
  let root = work.path().join(Demo::ID);
  fs::create_dir_all(&root)?;
  fs::write(root.join("S1.csv"), "The cat sat.;1 2 3 4\nA dog ran.;5 6 7\n")?;
  fs::write(root.join("S2.csv"), "The cat sat.;9 8 7 6\n")?;
  fs::write(root.join("S3.csv"), "A dog ran.;2 4 6\n")?;

  let store = Store::open(work.path().join("store"))?;

  // 1. The first build is cancelled once one recording is written. Units run one at a time here, so exactly one is
  //    finished when the flag fires. A host keeps a clone of the flag for its signal handler; here the adapter
  //    holds it.
  let cancel = Cancel::new();
  let options = Options::new(cancel.clone()).with_jobs(Some(1));
  let interrupted = Interrupted::new(cancel);

  let error = build(&store, &interrupted, &root, &options).expect_err("the first build is cancelled");
  assert!(error.is_cancelled(), "{error}");

  println!(
    "first build: {error} after {} of 3 recordings; a dataset is pinned: {}",
    interrupted.lowered.load(Ordering::SeqCst),
    pinned_dataset(&store, Demo::ID)?.is_some()
  );

  // 2. The second build: the same folder, the same store, a fresh flag. The finished recording is a store hit, so
  //    only the other two are lowered.
  let second = build(&store, &Demo::default(), &root, &Options::default())?;
  let found = second.units.iter().filter(|unit| unit.lowered == Outcome::Hit).count();

  println!(
    "second build: {} recordings lowered, {found} found in the store; a dataset is pinned: {}",
    second.lowered(),
    pinned_dataset(&store, Demo::ID)?.is_some()
  );

  assert_eq!((second.lowered(), found), (2, 1));

  // 3. A third build finds every artifact and does nothing.
  let third = build(&store, &Demo::default(), &root, &Options::default())?;

  println!(
    "third build: nothing done = {}, same dataset index = {}",
    third.nothing_done(),
    third.key == second.key
  );

  assert!(third.nothing_done() && third.key == second.key);

  Ok(())
}

/// The demo dataset, whose adapter cancels the build it runs in once its first recording is written.
struct Interrupted {
  /// The adapter that does the work.
  demo: Demo,
  /// The flag of the build this adapter runs in.
  flag: Cancel,
  /// Recordings written so far.
  lowered: AtomicUsize,
}

impl Interrupted {
  /// The demo, set to cancel `flag` after its first recording.
  fn new(flag: Cancel) -> Self {
    Self {
      demo: Demo::default(),
      flag,
      lowered: AtomicUsize::new(0),
    }
  }
}

// Every answer is the demo's own, so the recordings it writes are keyed exactly as the demo's are: the build that
// follows, run with the plain demo, finds them.
impl Adapter for Interrupted {
  fn id(&self) -> &'static str {
    self.demo.id()
  }

  fn card(&self) -> DatasetCard {
    self.demo.card()
  }

  fn expected(&self) -> &'static str {
    self.demo.expected()
  }

  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
    self.demo.discover(root)
  }

  fn lowering(&self) -> Producer {
    self.demo.lowering()
  }

  fn lower(
    &self,
    input: &Lowering<'_>,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    let entries = self.demo.lower(input, sources, dir, job)?;

    // Stands in for Ctrl-C arriving while the build runs. This unit is whole, so the engine publishes it; then it
    // sees the flag and starts no other.
    if self.lowered.fetch_add(1, Ordering::SeqCst) == 0 {
      self.flag.cancel();
    }

    Ok(entries)
  }
}

/// A scratch folder under the workspace's `res/tmp`, removed when the value is dropped.
fn scratch() -> Result<tempfile::TempDir, Box<dyn Error>> {
  let tmp = the_store::workspace_res()?
    .ok_or("run inside the thought-embeddings workspace, whose res/tmp holds the scratch")?
    .join("tmp");

  fs::create_dir_all(&tmp)?;

  Ok(tempfile::tempdir_in(&tmp)?)
}
