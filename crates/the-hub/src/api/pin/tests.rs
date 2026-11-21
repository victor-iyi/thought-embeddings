//! `pin` reads each safetensors header with a range request beside the first-use files, and prints what it printed
//! before.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::time::Instant;

use the_formats::safetensors::{self, Header};
use the_formats::{Dtype, TensorView};
use the_ingest::IngestError;
use the_ingest::testing::{Reply, Server};
use the_store::io::Lane;
use the_store::{Cancel, Store};

use super::pin;
use crate::HubError;
use crate::api::ShapeCheck;
use crate::fetch::HubOptions;
use crate::source::ModelEntry;
use crate::test_support::{Barrier, PATIENCE, TestResult, serial};
use crate::testing::{self, answer, hub_replying};

/// What `pin` printed for the fixture before its requests were rewritten, with a shape check given.
const PINNED: &str = r#"[[model]]
name = "tiny-encoder"
status = "pinned"
role = "text-encoder"
family = "bert"
endpoint = "https://hub.invalid"
repo = "fixture/tiny-encoder"
revision = "0123456789abcdef0123456789abcdef01234567"
license = "mit"
license_class = "permissive"
gated = false
languages = ["en"]
dim = 2
max_length = 16
use_prefix = "query"

[model.pooling]
kind = "masked_mean"
normalize = true

[model.prefixes]
query = "query: "
passage = "passage: "

[[model.file]]
path = "config.json"
bytes = 22
sha256 = "57b91535f7cc552c96df8e57bb8fba2167e2ce038a6e6b817e12e791d1235d48"
pinned_by = "first-use"

[[model.file]]
path = "tokenizer.json"
bytes = 18
sha256 = "4e3043229142b64d998563bc543ce034e0a2251af5d404995e3afcb8ce8850df"
pinned_by = "first-use"

[[model.file]]
path = "1_Pooling/config.json"
bytes = 34
sha256 = "afc1a5081db17fbcecf2d049356cf6de0c9325e217a298320f2a944496194179"
pinned_by = "first-use"

[[model.file]]
path = "model.safetensors"
bytes = 120
sha256 = "54069fea6f37c0015fbf96bebc09e0aed5938bbb055dee3a0aa3e7f14de1e1f1"
"#;

/// The line `pin` prints first when it is given no shape check.
const UNCHECKED: &str = "# The safetensors headers were not checked: no shape check was given.\n";

/// A shape check that accepts every header and keeps each one it saw, by path.
#[derive(Default)]
struct Seen(Mutex<BTreeMap<String, Header>>);

impl ShapeCheck for Seen {
  fn check(&self, _: &ModelEntry, path: &str, header: &Header) -> Result<(), String> {
    self
      .0
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .insert(path.to_owned(), header.clone());

    Ok(())
  }
}

/// A safetensors file of one `u8` tensor of `bytes` values, its header padded with `metadata` bytes of text.
fn weights(bytes: usize, metadata: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  let values = vec![7_u8; bytes];
  let tensor = TensorView {
    name: testing::TENSOR,
    dtype: Dtype::U8,
    shape: &[bytes as u64],
    bytes: &values,
  };

  let mut text = BTreeMap::new();

  if metadata > 0 {
    text.insert("padding".to_owned(), "x".repeat(metadata));
  }

  let mut out = Vec::new();
  safetensors::write(&mut out, &[tensor], &text)?;

  Ok(out)
}

/// The fixture's files with its weights replaced by `weights`, and the fixture entry.
fn with_weights(weights: Vec<u8>) -> (ModelEntry, Vec<(String, Vec<u8>)>) {
  let mut files = testing::files();
  files.retain(|(path, _)| path != "model.safetensors");
  files.push(("model.safetensors".to_owned(), weights));

  (testing::entry(), files)
}

/// A store in a fresh folder, and the folder.
fn scratch_store() -> Result<(tempfile::TempDir, Store), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path().join("store"))?;

  Ok((root, store))
}

/// The `Range` header of each request for a `.safetensors` file, in order.
fn header_ranges(server: &Server) -> Vec<Option<String>> {
  server
    .seen()
    .into_iter()
    .zip(server.header("range"))
    .filter(|(seen, _)| seen.path.ends_with(".safetensors"))
    .map(|(_, range)| range)
    .collect()
}

#[test]
fn a_header_is_read_with_one_range_request() -> TestResult {
  let mut files = testing::files();
  let shard = files[3].1.clone();
  files.push(("second.safetensors".to_owned(), shard.clone()));

  let mut entry = testing::entry();
  let mut second = entry.source.files[3].clone();
  second.path = "second.safetensors".to_owned();
  entry.source.files.push(second);

  let server = testing::hub(files);
  let (_root, store) = scratch_store()?;
  let seen = Seen::default();

  pin(
    &store,
    &entry,
    "main",
    &testing::options(&server),
    Some(&seen),
    &Cancel::new(),
  )?;

  assert_eq!(
    header_ranges(&server),
    [Some("bytes=0-65535".to_owned()), Some("bytes=0-65535".to_owned())],
    "one range request per file"
  );
  assert_eq!(seen.0.lock().map_err(|error| error.to_string())?.len(), 2);

  Ok(())
}

#[test]
fn a_header_longer_than_the_probe_takes_a_second_range() -> TestResult {
  let body = weights(4096, 100_000)?;
  let needed = 8 + u64::from_le_bytes(body[..8].try_into()?);

  assert!(needed > 65_536, "the header is longer than the probe");

  let (entry, files) = with_weights(body.clone());

  // An honest host for the probe: it stops where the probe's range ends.
  let server = hub_replying(files, Vec::<(String, Vec<u8>)>::new(), |request, _, body| {
    if request.path.ends_with(".safetensors") && request.range == Some(0) {
      Reply::part(&body[..body.len().min(65_536)], 0, 0)
    } else {
      answer(request, body)
    }
  });

  let (_root, store) = scratch_store()?;
  let seen = Seen::default();

  pin(
    &store,
    &entry,
    "main",
    &testing::options(&server),
    Some(&seen),
    &Cancel::new(),
  )?;

  assert_eq!(
    header_ranges(&server),
    [
      Some("bytes=0-65535".to_owned()),
      Some(format!("bytes=65536-{}", needed - 1))
    ]
  );

  let header = seen
    .0
    .lock()
    .map_err(|error| error.to_string())?
    .remove("model.safetensors");

  assert_eq!(header, Some(safetensors::header(&body)?));

  Ok(())
}

#[test]
fn a_host_that_ignores_range_is_read_only_to_the_header() -> TestResult {
  let body = weights(1 << 20, 0)?;
  let (entry, files) = with_weights(body);

  // The host answers `200` with the whole file, and holds back all but its first 128 KiB until `pin` has returned.
  let (release, held) = mpsc::channel::<()>();
  let held = Arc::new(Mutex::new(held));

  let server = hub_replying(files, Vec::<(String, Vec<u8>)>::new(), move |request, _, body| {
    if !request.path.ends_with(".safetensors") {
      return answer(request, body);
    }

    let held = Arc::clone(&held);
    let (first, tail) = body.split_at(128 << 10);
    let wait = move || {
      let _ = held
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .recv_timeout(PATIENCE);
    };

    Reply {
      rest: vec![(Box::new(wait), tail.to_vec())],
      ..Reply::ok(first)
    }
  });

  let (_root, store) = scratch_store()?;
  let seen = Seen::default();
  let started = Instant::now();

  pin(
    &store,
    &entry,
    "main",
    &testing::options(&server),
    Some(&seen),
    &Cancel::new(),
  )?;

  let took = started.elapsed();
  let _ = release.send(());

  assert!(
    took < PATIENCE / 2,
    "pin did not wait for the rest of the file: {took:?}"
  );
  assert_eq!(seen.0.lock().map_err(|error| error.to_string())?.len(), 1);

  Ok(())
}

#[test]
fn headers_are_read_beside_the_first_use_batch() -> TestResult {
  let _serial = serial();

  // Three small files with no recorded checksum and one header: four replies, held until all four are asked.
  let barrier = Arc::new(Barrier::new(4));
  let stuck = Arc::new(AtomicBool::new(false));
  let (waiting, flagged) = (Arc::clone(&barrier), Arc::clone(&stuck));

  let server = hub_replying(
    testing::files(),
    Vec::<(String, Vec<u8>)>::new(),
    move |request, _, body| {
      if !waiting.wait() {
        flagged.store(true, Ordering::Release);
      }

      answer(request, body)
    },
  );

  let (_root, store) = scratch_store()?;
  let options = HubOptions {
    jobs: 6,
    ..testing::options(&server)
  };

  pin(
    &store,
    &testing::entry(),
    "main",
    &options,
    Some(&Seen::default()),
    &Cancel::new(),
  )?;

  assert!(
    !stuck.load(Ordering::Acquire),
    "the header was read beside the first-use files"
  );

  Ok(())
}

#[test]
fn the_header_seen_is_the_header_of_the_file() -> TestResult {
  let body = weights(3000, 0)?;
  let (entry, files) = with_weights(body.clone());
  let server = testing::hub(files);
  let (_root, store) = scratch_store()?;
  let seen = Seen::default();

  pin(
    &store,
    &entry,
    "main",
    &testing::options(&server),
    Some(&seen),
    &Cancel::new(),
  )?;

  let header = seen
    .0
    .lock()
    .map_err(|error| error.to_string())?
    .remove("model.safetensors");

  assert_eq!(header, Some(safetensors::header(&body)?));

  Ok(())
}

#[test]
fn pin_output_is_unchanged() -> TestResult {
  let server = testing::hub(testing::files());
  let (_root, store) = scratch_store()?;
  let options = testing::options(&server);

  let checked = pin(
    &store,
    &testing::entry(),
    "main",
    &options,
    Some(&Seen::default()),
    &Cancel::new(),
  )?;
  let unchecked = pin(&store, &testing::entry(), "main", &options, None, &Cancel::new())?;

  assert_eq!(checked, PINNED);
  assert_eq!(unchecked, format!("{UNCHECKED}{PINNED}"));

  // Nothing is left in the store's downloads area.
  let downloads = store.local(the_store::areas::DOWNLOADS)?;

  assert_eq!(std::fs::read_dir(downloads)?.count(), 0);

  Ok(())
}

#[test]
fn a_pin_on_a_rayon_worker_returns_wrong_thread() -> TestResult {
  let server = testing::hub(testing::files());
  let (_root, store) = scratch_store()?;
  let options = testing::options(&server);

  let refused =
    the_store::io::pool(Lane::Leaf).install(|| pin(&store, &testing::entry(), "main", &options, None, &Cancel::new()));

  assert!(
    matches!(
      &refused,
      Err(HubError::Ingest(IngestError::WrongThread { use_instead })) if use_instead.contains("the_hub::pin")
    ),
    "{refused:?}"
  );
  assert_eq!(server.counts().requests, 0);

  Ok(())
}
