//! A cut download resumes, a wrong hash publishes nothing, a fetched and an added file have one key, the token is sent
//! only when set, and nothing runs without the replay server.

use the_hub::source::{ModelEntry, SourceFile, file_recipe};
use the_hub::testing::{self, ENDPOINT};
use the_hub::{HubError, HubOptions, Snapshot, add, fetch, file_recipe as recipe_of, status, verify};
use the_ingest::testing::{Reply, Server};
use the_store::Cancel;

mod common;

use common::TestResult;

/// The keys of every file of `entry`, from the registry alone.
fn keys(entry: &ModelEntry) -> Result<Vec<the_store::Key>, the_store::StoreError> {
  entry
    .source
    .files
    .iter()
    .map(|file| Ok(file_recipe(&entry.source, file)?.key()))
    .collect()
}

#[test]
fn a_fetch_publishes_every_file_under_the_key_the_registry_gives() -> TestResult {
  let (_root, store) = common::scratch_store()?;
  let entry = testing::entry();
  let server = testing::hub(testing::files());

  assert!(!status(&store, &entry)?.complete(), "nothing is here before the fetch");

  let states = fetch(&store, &[&entry], &testing::options(&server), &Cancel::new())?;

  assert!(states[0].complete());

  for key in keys(&entry)? {
    assert!(store.contains(&key), "{key}");
  }

  // The bytes are readable in place, through the snapshot.
  let snapshot = Snapshot::open(&store, &entry)?;

  assert_eq!(
    std::fs::read(snapshot.path("1_Pooling/config.json")?)?,
    testing::files()[2].1
  );
  assert_eq!(snapshot.paths().count(), 4);

  // The downloads folder holds no partial file once everything is published.
  let leftovers = std::fs::read_dir(store.local(the_store::Area::Downloads)?)?.count();
  assert_eq!(leftovers, 0);

  Ok(())
}

#[test]
fn files_already_in_the_store_are_not_asked_for_again() -> TestResult {
  let (_root, store) = common::scratch_store()?;
  let entry = testing::entry();
  let server = testing::hub(testing::files());
  let options = testing::options(&server);

  fetch(&store, &[&entry], &options, &Cancel::new())?;
  let asked = server.seen().len();

  assert!(asked > 0);

  fetch(&store, &[&entry], &options, &Cancel::new())?;

  assert_eq!(server.seen().len(), asked, "the second fetch asked nothing");

  Ok(())
}

#[test]
fn only_the_missing_files_are_requested_and_only_at_the_commit() -> TestResult {
  let (_root, store) = common::scratch_store()?;
  let entry = testing::entry();
  let server = testing::hub(testing::files());

  // One file arrives from a folder first.
  let folder = tempfile::tempdir()?;
  testing::write_files(folder.path())?;
  let mut only_config = entry.clone();
  only_config.source.files.retain(|file| file.path == "config.json");
  add(&store, &only_config, folder.path(), &the_store::Cancel::new())?;

  fetch(&store, &[&entry], &testing::options(&server), &Cancel::new())?;

  let asked: Vec<String> = server.seen().into_iter().map(|seen| seen.path).collect();

  assert_eq!(asked.len(), 3, "{asked:?}");
  assert!(
    asked
      .iter()
      .all(|path| path.starts_with(&format!("/{}/resolve/{}/", testing::REPO, testing::COMMIT)))
  );
  assert!(
    !asked
      .iter()
      .any(|path| path.ends_with(&format!("/{}/config.json", testing::COMMIT)))
  );

  Ok(())
}

#[test]
fn a_fetched_and_an_added_file_have_one_key() -> TestResult {
  let entry = testing::entry();

  let (_a, fetched) = common::scratch_store()?;
  let server = testing::hub(testing::files());
  fetch(&fetched, &[&entry], &testing::options(&server), &Cancel::new())?;

  let (_b, added) = common::scratch_store()?;
  let folder = tempfile::tempdir()?;
  testing::write_files(folder.path())?;
  add(&added, &entry, folder.path(), &the_store::Cancel::new())?;

  let (from_fetch, from_add) = (status(&fetched, &entry)?, status(&added, &entry)?);

  assert!(from_fetch.complete() && from_add.complete());
  assert_eq!(from_fetch, from_add, "the same keys, the same state");

  // Each key is the one the registry gives, and the artifacts hold the same bytes.
  for (file, key) in entry.source.files.iter().zip(keys(&entry)?) {
    let (one, other) = (fetched.get(&key)?, added.get(&key)?);
    let (one, other) = (one.ok_or("fetched")?, other.ok_or("added")?);

    assert_eq!(one.manifest.output, other.manifest.output, "{}", file.path);
  }

  Ok(())
}

#[test]
fn a_measured_file_is_accepted_by_add_under_the_key_the_registry_gives() -> TestResult {
  let folder = tempfile::tempdir()?;
  std::fs::create_dir_all(folder.path().join("sub"))?;
  std::fs::write(folder.path().join("sub/vocab.txt"), "never on the Hub\n")?;

  let measured = SourceFile::measure(folder.path(), "sub/vocab.txt", &the_store::Cancel::new())?;

  assert_eq!(measured.bytes, 17);

  let mut entry = testing::entry();
  entry.source.files = vec![measured.clone()];

  let expected = file_recipe(&entry.source, &measured)?.key();

  let (_root, store) = common::scratch_store()?;
  let state = add(&store, &entry, folder.path(), &the_store::Cancel::new())?;

  assert!(state.complete());
  assert_eq!(state.files[0].key, Some(expected));
  assert!(store.contains(&expected));

  Ok(())
}

#[test]
fn a_measured_file_that_is_not_a_plain_regular_file_is_refused() -> TestResult {
  let folder = tempfile::tempdir()?;
  std::fs::write(folder.path().join("real.txt"), "x")?;

  assert!(matches!(
    SourceFile::measure(folder.path(), "../real.txt", &the_store::Cancel::new()),
    Err(HubError::NotRegular { .. })
  ));
  assert!(matches!(
    SourceFile::measure(folder.path(), "/etc/hosts", &the_store::Cancel::new()),
    Err(HubError::NotRegular { .. })
  ));
  assert!(SourceFile::measure(folder.path(), "missing.txt", &the_store::Cancel::new()).is_err());

  #[cfg(unix)]
  {
    std::os::unix::fs::symlink(folder.path().join("real.txt"), folder.path().join("link.txt"))?;

    assert!(matches!(
      SourceFile::measure(folder.path(), "link.txt", &the_store::Cancel::new()),
      Err(HubError::NotRegular { .. })
    ));
  }

  Ok(())
}

#[test]
fn a_wrong_hash_publishes_nothing() -> TestResult {
  let (_root, store) = common::scratch_store()?;
  let entry = testing::entry();

  // The host serves a config of the registry's length with other bytes.
  let mut altered = testing::files();
  let config = altered
    .iter_mut()
    .find(|(path, _)| path == "config.json")
    .ok_or("config")?;
  config.1.fill(b'x');

  let server = testing::hub(altered);
  let error = fetch(&store, &[&entry], &testing::options(&server), &Cancel::new()).expect_err("the call fails");

  assert!(
    matches!(&error, HubError::Ingest(the_ingest::IngestError::Checksum { .. })),
    "{error}"
  );
  assert!(
    !status(&store, &entry)?
      .files
      .iter()
      .any(|file| file.path == "config.json" && file.present)
  );

  // Nothing of the wrong file is anywhere: not as an artifact, not as a partial download.
  let wrong = std::fs::read_dir(store.local(the_store::Area::Downloads)?)?
    .flatten()
    .flat_map(|dir| std::fs::read_dir(dir.path()).into_iter().flatten().flatten())
    .any(|item| item.file_name() == "config.json" || item.file_name() == "config.json.part");

  assert!(!wrong);

  Ok(())
}

#[test]
fn a_file_of_the_wrong_size_publishes_nothing() -> TestResult {
  let (_root, store) = common::scratch_store()?;
  let entry = testing::entry();

  let mut altered = testing::files();
  altered
    .iter_mut()
    .find(|(path, _)| path == "config.json")
    .ok_or("config")?
    .1
    .push(b'!');

  let server = testing::hub(altered);

  assert!(fetch(&store, &[&entry], &testing::options(&server), &Cancel::new()).is_err());
  assert!(
    store
      .keys()?
      .iter()
      .all(|key| !keys(&entry).is_ok_and(|keys| keys[0] == *key))
  );

  Ok(())
}

#[test]
fn a_cut_download_resumes_from_where_it_stopped() -> TestResult {
  let (_root, store) = common::scratch_store()?;

  // One file of 6000 bytes, so the cut falls well inside it.
  let body: Vec<u8> = (0..6000_u32).map(|n| (n % 251) as u8).collect();

  let folder = tempfile::tempdir()?;
  std::fs::write(folder.path().join("blob.bin"), &body)?;

  let mut entry = testing::entry();
  entry.source.files = vec![SourceFile::measure(
    folder.path(),
    "blob.bin",
    &the_store::Cancel::new(),
  )?];

  let cancel = Cancel::new();
  let flag = cancel.clone();
  let content = body.clone();
  let prefix = format!("/{}/resolve/{}/", testing::REPO, testing::COMMIT);

  // The first answer sends 2000 bytes, then fires the cancellation (as a Ctrl-C would); the rest comes much later.
  let server = Server::start(move |request, nth| {
    assert!(request.path.starts_with(&prefix));

    if nth == 0 {
      let (head, tail) = content.split_at(2000);
      let flag = flag.clone();

      // The wait starts once the first bytes are sent: the fetch is given a moment to read them, then it is cancelled.
      let then_cancel = move || {
        std::thread::sleep(std::time::Duration::from_millis(200));
        flag.cancel();
      };

      Reply {
        rest: vec![
          (Box::new(then_cancel), tail[..1000].to_vec()),
          (
            Box::new(|| std::thread::sleep(std::time::Duration::from_secs(1))),
            tail[1000..].to_vec(),
          ),
        ],
        ..Reply::ok(head)
      }
    } else {
      Reply::file(&content, request.range)
    }
  })?;

  let options = testing::options(&server);

  let error = fetch(&store, &[&entry], &options, &cancel).expect_err("the call fails");

  assert!(error.is_cancelled(), "{error}");
  assert!(!status(&store, &entry)?.complete());

  // The partial download waits in the store's local area, not as an artifact.
  let waiting: Vec<_> = std::fs::read_dir(store.local(the_store::Area::Downloads)?)?
    .flatten()
    .flat_map(|dir| std::fs::read_dir(dir.path()).into_iter().flatten().flatten())
    .filter(|item| item.file_name().to_string_lossy().starts_with("blob.bin"))
    .collect();

  assert!(!waiting.is_empty(), "a partial file waits for the next fetch");

  let states = fetch(&store, &[&entry], &options, &Cancel::new())?;

  assert!(states[0].complete());

  let resumed = server.seen().last().and_then(|seen| seen.range);

  assert!(
    resumed.is_some_and(|start| start > 0),
    "the second request asked for the rest: {resumed:?} {:?}",
    server.seen()
  );

  let key = file_recipe(&entry.source, &entry.source.files[0])?.key();
  let artifact = store.get(&key)?.ok_or("published")?;

  assert_eq!(std::fs::read(artifact.path("blob.bin")?)?, body);

  Ok(())
}

#[test]
fn the_token_is_sent_with_a_fetch_only_when_set() -> TestResult {
  let entry = testing::entry();

  let (_a, store) = common::scratch_store()?;
  let open = testing::hub(testing::files());
  fetch(&store, &[&entry], &testing::options(&open), &Cancel::new())?;

  let sent = open.header("authorization");
  assert!(!sent.is_empty() && sent.iter().all(Option::is_none), "{sent:?}");

  let (_b, store) = common::scratch_store()?;
  let closed = testing::hub(testing::files());
  let options = HubOptions {
    token: Some("hf_secret".into()),
    ..testing::options(&closed)
  };

  fetch(&store, &[&entry], &options, &Cancel::new())?;

  let sent = closed.header("authorization");
  assert!(
    sent.iter().all(|value| value.as_deref() == Some("Bearer hf_secret")),
    "{sent:?}"
  );

  // The token is in no artifact.
  for key in keys(&entry)? {
    let artifact = store.get(&key)?.ok_or("published")?;
    let manifest = serde_json::to_string(&artifact.manifest)?;

    assert!(!manifest.contains("hf_secret"));
  }

  Ok(())
}

#[test]
fn nothing_is_requested_unless_a_file_is_missing_and_the_endpoint_is_the_replay_server() -> TestResult {
  let (_root, store) = common::scratch_store()?;
  let entry = testing::entry();

  // The fixture entry's own endpoint never resolves: `status`, `Snapshot` and a cancelled fetch ask nobody.
  assert_eq!(entry.source.endpoint, ENDPOINT);

  let state = status(&store, &entry)?;
  let error = Snapshot::open(&store, &entry).expect_err("the call fails");

  assert!(matches!(&error, HubError::NotFetched { files: 4, .. }), "{error}");
  assert!(error.to_string().contains("the models fetch tiny-encoder"), "{error}");
  assert_eq!(state.missing_bytes(), entry.source.total_bytes());

  let server = testing::hub(testing::files());
  let cancel = Cancel::new();
  cancel.cancel();

  assert!(
    fetch(&store, &[&entry], &testing::options(&server), &cancel)
      .expect_err("the call fails")
      .is_cancelled()
  );
  assert_eq!(server.seen().len(), 0, "a cancelled fetch asked for nothing");

  Ok(())
}

#[test]
fn a_file_with_no_checksum_yet_is_not_fetched_and_asks_nothing() -> TestResult {
  let (_root, store) = common::scratch_store()?;
  let mut entry = testing::entry();
  entry.source.files[0].sha256 = None;

  let server = testing::hub(testing::files());
  let error = fetch(&store, &[&entry], &testing::options(&server), &Cancel::new()).expect_err("the call fails");

  assert!(matches!(&error, HubError::Unpinned { .. }), "{error}");
  assert!(error.to_string().contains("the models pin tiny-encoder"), "{error}");
  assert_eq!(server.seen().len(), 0);
  assert!(
    recipe_of(&entry.source, &entry.source.files[0]).is_err(),
    "an unpinned file has no key"
  );

  Ok(())
}

#[test]
fn add_refuses_a_wrong_file_and_publishes_nothing() -> TestResult {
  let (_root, store) = common::scratch_store()?;
  let entry = testing::entry();

  let folder = tempfile::tempdir()?;
  testing::write_files(folder.path())?;

  // Same length, other bytes.
  let config = folder.path().join("config.json");
  let wrong = vec![b'x'; std::fs::read(&config)?.len()];
  std::fs::write(&config, wrong)?;

  let error = add(&store, &entry, folder.path(), &the_store::Cancel::new()).expect_err("the call fails");

  assert!(matches!(error, HubError::Checksum { .. }), "{error}");
  assert!(store.keys()?.is_empty(), "the good files were not published either");

  // A file of another size is refused before it is hashed twice.
  std::fs::write(&config, "short")?;

  assert!(matches!(
    add(&store, &entry, folder.path(), &the_store::Cancel::new()),
    Err(HubError::Size { .. })
  ));

  // A missing file is an I/O error naming it.
  std::fs::remove_file(&config)?;

  assert!(
    matches!(add(&store, &entry, folder.path(), &the_store::Cancel::new()), Err(HubError::Io { path, .. }) if path.ends_with("config.json"))
  );

  Ok(())
}

#[cfg(unix)]
#[test]
fn add_never_takes_a_link() -> TestResult {
  let (_root, store) = common::scratch_store()?;
  let entry = testing::entry();

  let folder = tempfile::tempdir()?;
  let elsewhere = tempfile::tempdir()?;
  testing::write_files(elsewhere.path())?;
  testing::write_files(folder.path())?;

  std::fs::remove_file(folder.path().join("tokenizer.json"))?;
  std::os::unix::fs::symlink(
    elsewhere.path().join("tokenizer.json"),
    folder.path().join("tokenizer.json"),
  )?;

  assert!(matches!(
    add(&store, &entry, folder.path(), &the_store::Cancel::new()),
    Err(HubError::NotRegular { .. })
  ));
  assert_eq!(store.keys()?.len(), 0);

  Ok(())
}

#[test]
fn verify_passes_stored_files_and_names_one_that_was_changed() -> TestResult {
  let (_root, store) = common::scratch_store()?;
  let entry = testing::entry();

  let folder = tempfile::tempdir()?;
  testing::write_files(folder.path())?;
  add(&store, &entry, folder.path(), &the_store::Cancel::new())?;

  assert!(verify(&store, &entry, &Cancel::new())?.complete());

  // A file that is not stored is reported by the state, not an error.
  let mut more = entry.clone();
  more.source.files.push(SourceFile {
    path: "extra.bin".to_owned(),
    bytes: 1,
    sha256: Some("0".repeat(64).parse()?),
  });

  assert!(!verify(&store, &more, &Cancel::new())?.complete());

  // Change a stored file behind the store's back.
  let key = keys(&entry)?[0];
  let artifact = store.get(&key)?.ok_or("stored")?;
  let path = artifact.path(&entry.source.files[0].path)?;
  make_writable(&path)?;
  std::fs::write(&path, "tampered")?;

  let error = verify(&store, &entry, &Cancel::new()).expect_err("the call fails");

  assert!(
    matches!(
      error,
      HubError::Store(_) | HubError::Size { .. } | HubError::Checksum { .. }
    ),
    "{error}"
  );

  Ok(())
}

#[test]
fn verify_reads_each_stored_file_once_for_both_digests() -> TestResult {
  the_store::testing::reads::record()?;

  let (root, store) = common::scratch_store()?;
  let entry = testing::entry();

  let folder = tempfile::tempdir()?;
  testing::write_files(folder.path())?;
  add(&store, &entry, folder.path(), &the_store::Cancel::new())?;

  let before = the_store::testing::reads::under(root.path()).len();

  assert!(verify(&store, &entry, &Cancel::new())?.complete());

  let read = the_store::testing::reads::under(root.path()).split_off(before);
  let mut files: Vec<String> = read
    .iter()
    .filter_map(|path| path.file_name().map(|name| name.to_string_lossy().into_owned()))
    .collect();
  files.sort();

  let mut expected: Vec<String> = entry
    .source
    .files
    .iter()
    .filter_map(|file| file.path.rsplit('/').next().map(str::to_owned))
    .collect();
  expected.sort();

  assert_eq!(
    files, expected,
    "each file once, BLAKE3 and SHA-256 from the same read: {read:?}"
  );

  Ok(())
}

#[test]
fn a_downloaded_file_is_published_without_being_read_again() -> TestResult {
  the_store::testing::reads::record()?;

  let (root, store) = common::scratch_store()?;
  let entry = testing::entry();
  let server = testing::hub(testing::files());

  assert!(fetch(&store, &[&entry], &testing::options(&server), &Cancel::new())?[0].complete());

  // The engine hashed each file as it arrived; the store took that BLAKE3 and read nothing back.
  let read = the_store::testing::reads::under(root.path());

  assert!(read.is_empty(), "{read:?}");

  // The files were not trusted blindly: a forced check of each still passes.
  for key in keys(&entry)? {
    assert_eq!(store.verify(&key, true)?, the_store::Verification::Hashed);
  }

  Ok(())
}

#[test]
fn a_verify_that_is_cancelled_stops() -> TestResult {
  let (_root, store) = common::scratch_store()?;
  let entry = testing::entry();

  let folder = tempfile::tempdir()?;
  testing::write_files(folder.path())?;
  add(&store, &entry, folder.path(), &the_store::Cancel::new())?;

  let cancel = Cancel::new();
  cancel.cancel();

  assert!(
    verify(&store, &entry, &cancel)
      .expect_err("the call fails")
      .is_cancelled()
  );

  Ok(())
}

#[test]
fn a_snapshot_names_the_file_it_does_not_hold() -> TestResult {
  let (_root, store) = common::scratch_store()?;
  let entry = testing::entry();

  let folder = tempfile::tempdir()?;
  testing::write_files(folder.path())?;
  add(&store, &entry, folder.path(), &the_store::Cancel::new())?;

  let snapshot = Snapshot::open(&store, &entry)?;

  assert!(snapshot.file("config.json").is_ok());
  assert!(matches!(snapshot.file("vocab.txt"), Err(HubError::NoSuchFile { .. })));

  Ok(())
}

#[test]
fn an_entry_with_no_files_is_never_complete() -> TestResult {
  let (_root, store) = common::scratch_store()?;
  let registry = testing::registry();
  let candidate = registry.get("candidate-encoder")?;

  assert!(!status(&store, candidate)?.complete());
  assert!(Snapshot::open(&store, candidate).is_err());

  // Nothing to download, so even a fetch with no server answers without a request.
  assert_eq!(
    fetch(&store, &[candidate], &HubOptions::default(), &Cancel::new())?.len(),
    1
  );

  Ok(())
}

/// Lets the test write to a file of an artifact, which the store makes read-only.
fn make_writable(path: &std::path::Path) -> std::io::Result<()> {
  #[cfg(unix)]
  {
    use std::os::unix::fs::PermissionsExt as _;

    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o644))
  }

  #[cfg(not(unix))]
  {
    let mut permissions = std::fs::metadata(path)?.permissions();
    permissions.set_readonly(false);

    std::fs::set_permissions(path, permissions)
  }
}
