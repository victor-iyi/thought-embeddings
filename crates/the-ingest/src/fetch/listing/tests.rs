//! Tests of the listing skip: an OSF project is not listed when the pinned source index covers every file in place.

use std::path::{Path, PathBuf};

use the_adapter::{Adapter, IngestError, Job, Lowering, Remote, Source, Unit};
use the_ir::{DatasetCard, DatasetId};
use the_store::{Cancel, FileEntry, Producer, Store};

use crate::fetch::retry::Retry;
use crate::fetch::run::{fetch_dataset, fetch_with};
use crate::fetch::{FetchSummary, Fetched, Settings};
use crate::index::pinned_source;
use crate::jobs::Options;
use crate::test_support::TestResult;
use crate::testing::{Demo, Reply, Server};
use crate::{build, source_pin};

/// The listing page every test's host serves at the project's root: no file.
const EMPTY: &str = r#"{"data": []}"#;

/// The project's root listing path on the local host.
const LISTING: &str = "/nodes/p/files/osfstorage/";

/// The demo dataset, published as OSF project `p`: `/<name>.csv` goes to `<name>.csv`.
struct OsfDemo;

impl Adapter for OsfDemo {
  fn id(&self) -> &'static DatasetId {
    const { &DatasetId::from_static(Demo::ID) }
  }

  fn card(&self) -> DatasetCard {
    Demo::default().card()
  }

  fn remote(&self) -> Option<Remote> {
    Some(Remote::Osf { project: "p" })
  }

  fn place(&self, remote_path: &str) -> Option<String> {
    let name = remote_path.trim_start_matches('/');

    name.strip_suffix(".csv").map(|_| name.to_owned())
  }

  fn expected(&self) -> &'static str {
    Demo::default().expected()
  }

  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
    Demo::default().discover(root)
  }

  fn lowering(&self) -> Producer {
    Demo::default().lowering()
  }

  fn lower(
    &self,
    input: &Lowering<'_>,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    Demo::default().lower(input, sources, dir, job)
  }
}

/// Two demo files built into a fresh store, so its source index is pinned; the host answers every listing with no
/// file. Returns the folder that holds both, the store, the host and the source folder.
fn built() -> Result<(tempfile::TempDir, Store, Server, PathBuf), Box<dyn std::error::Error>> {
  let work = tempfile::tempdir()?;
  let root = work.path().join("source");
  std::fs::create_dir_all(&root)?;
  std::fs::write(root.join("S1.csv"), "The cat sat.;1 2 3 4\n")?;
  std::fs::write(root.join("S2.csv"), "A dog ran.;5 6 7\n")?;

  let store = Store::open(work.path().join("store"))?;
  build(&store, &OsfDemo, &root, &Options::default())?;

  let server = Server::start(|request, _| {
    if request.path == LISTING {
      Reply::ok(EMPTY)
    } else {
      Reply::status(404)
    }
  })?;

  Ok((work, store, server, root))
}

/// Both drivers' fetches of `OsfDemo` into `root`, listed (if at all) on `server`: the blocking one, then the
/// awaited one.
fn both_drivers(
  store: &Store,
  root: &Path,
  server: &Server,
  options: &Options,
) -> Result<[FetchSummary; 2], IngestError> {
  let blocking = fetch_with(store, &OsfDemo, root, options, &Retry::DEFAULT, server.address())?;

  let settings = Settings {
    osf_api: server.address().to_owned(),
    ..Settings::default()
  };

  let cancel = Cancel::new();

  let work = fetch_dataset(
    store.clone(),
    &OsfDemo,
    root.to_path_buf(),
    options.clone(),
    settings,
    |_, _| {},
  );

  let awaited = the_io::block_on(work, &cancel).map_err(|error| crate::net::from_io(error, root))??;

  Ok([blocking, awaited])
}

/// The paths the host was asked for.
fn asked(server: &Server) -> Vec<String> {
  server.seen().into_iter().map(|seen| seen.path).collect()
}

#[test]
fn nothing_is_requested_when_the_pinned_index_covers_every_file() -> TestResult {
  let (_work, store, server, root) = built()?;

  for fetched in both_drivers(&store, &root, &server, &Options::default())? {
    let files: Vec<_> = fetched
      .files
      .iter()
      .map(|file| (file.path.as_str(), file.outcome))
      .collect();

    assert_eq!(files, [("S1.csv", Fetched::Present), ("S2.csv", Fetched::Present)]);
    assert_eq!(fetched.downloaded, 0);
  }

  assert!(server.seen().is_empty(), "no request: {:?}", asked(&server));

  Ok(())
}

#[test]
fn a_missing_or_resized_file_lists_again() -> TestResult {
  let (_work, store, server, root) = built()?;

  std::fs::write(root.join("S1.csv"), "The cat sat down.;1 2 3 4\n")?;
  both_drivers(&store, &root, &server, &Options::default())?;

  assert_eq!(
    asked(&server),
    [LISTING, LISTING],
    "a resized file: each driver lists once"
  );

  let (_work, store, server, root) = built()?;

  std::fs::remove_file(root.join("S2.csv"))?;
  both_drivers(&store, &root, &server, &Options::default())?;

  assert_eq!(
    asked(&server),
    [LISTING, LISTING],
    "a missing file: each driver lists once"
  );

  Ok(())
}

#[test]
fn refresh_lists_even_when_everything_is_present() -> TestResult {
  let (_work, store, server, root) = built()?;

  both_drivers(&store, &root, &server, &Options::default().with_refresh(true))?;

  assert_eq!(asked(&server), [LISTING, LISTING]);

  Ok(())
}

#[test]
fn no_pinned_index_lists() -> TestResult {
  let (work, _, server, root) = built()?;
  let fresh = Store::open(work.path().join("fresh"))?;

  assert!(pinned_source(&fresh, Demo::ID)?.is_none());

  both_drivers(&fresh, &root, &server, &Options::default())?;

  assert_eq!(asked(&server), [LISTING, LISTING]);

  Ok(())
}

#[test]
fn a_lost_index_lists() -> TestResult {
  let (_work, store, server, root) = built()?;
  let key = store
    .pinned(&source_pin(Demo::ID))?
    .ok_or("the build pinned its source index")?;
  let artifact = store.get(&key)?.ok_or("the index is in the store")?;

  std::fs::remove_dir_all(&artifact.dir)?;

  assert!(matches!(
    pinned_source(&store, Demo::ID),
    Err(IngestError::LostIndex(_))
  ));

  both_drivers(&store, &root, &server, &Options::default())?;

  assert_eq!(asked(&server), [LISTING, LISTING]);

  Ok(())
}
