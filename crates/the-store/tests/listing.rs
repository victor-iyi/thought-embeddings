//! Listings read in parallel: the same keys, manifests and counts on any number of threads, and a manifest that lists
//! a path no artifact may hold reported as unreadable instead of failing the listing.

mod common;

use std::collections::HashMap;
use std::fs;

use common::{TestResult, named, on_threads, published_at, recipe, writes};
use serde_json::json;
use the_store::{Determinism, GcOptions, Key, Store, StoreError};

#[test]
fn keys_manifests_and_counts_do_not_depend_on_the_number_of_threads() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let mut order = Vec::new();
  let mut sizes = HashMap::new();

  for n in 0..40_u32 {
    let made = recipe("listed", &json!({ "n": n }))?;

    let (artifact, _) = store.get_or_create(&made, Determinism::Exact, |dir| {
      fs::write(dir.join("value.txt"), vec![b'x'; n as usize + 1])?;
      Ok(())
    })?;

    // Four publication times shared by many artifacts: within one time a listing goes by key.
    let created = 5_000 + u64::from(n % 4);
    published_at(&artifact, created)?;
    order.push((created, artifact.key()));
    sizes.insert(artifact.key(), u64::from(n) + 1);
  }

  order.sort_unstable();

  // One manifest torn by a crash: reported apart, on every listing.
  let (_, torn) = order.remove(7);
  let manifest = store.get(&torn)?.ok_or("published")?.dir.join("manifest.json");
  let text = fs::read(&manifest)?;
  fs::write(&manifest, &text[..40])?;

  let expected: Vec<Key> = order.iter().map(|(_, key)| *key).collect();
  let bytes: u64 = expected.iter().map(|key| sizes[key]).sum();

  let mut sorted = expected.clone();
  sorted.push(torn);
  sorted.sort_unstable();

  for threads in [1, 2, 8] {
    let (manifests, unreadable) = on_threads(threads, || store.scan())??;
    let listed: Vec<Key> = manifests.iter().map(|manifest| manifest.key).collect();

    assert_eq!(listed, expected, "{threads} threads: oldest first, then by key");
    assert_eq!(unreadable, [torn], "{threads} threads");
    assert_eq!(on_threads(threads, || store.keys())??, sorted, "{threads} threads");

    let status = on_threads(threads, || store.status())??;

    assert_eq!(
      (status.artifacts, status.unreadable, status.bytes),
      (39, 1, bytes),
      "{threads} threads"
    );
  }

  Ok(())
}

#[test]
fn a_manifest_listing_a_name_the_os_writes_is_unreadable_not_a_failed_listing() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (good, _) = store.get_or_create(&named("good")?, Determinism::Exact, writes("good"))?;
  let (bad, _) = store.get_or_create(&named("bad")?, Determinism::Exact, writes("bad"))?;

  // A listing skips such a name, so a manifest that lists one can never match what is on disk.
  let mut manifest = bad.manifest.clone();
  manifest.files[0].path = "._value.txt".into();
  manifest.write(&bad.dir)?;

  let (manifests, unreadable) = store.scan()?;

  assert_eq!(manifests.iter().map(|m| m.key).collect::<Vec<_>>(), [good.key()]);
  assert_eq!(unreadable, [bad.key()]);
  assert_eq!(store.status()?.unreadable, 1);

  assert!(matches!(store.gc(GcOptions::default()), Err(StoreError::GcRefused(_))));

  // Verification moves it aside, as it does a manifest that does not parse.
  let verified = store.verify(&bad.key(), false);

  assert!(
    matches!(&verified, Err(StoreError::Corrupt { path, .. }) if path == "manifest.json"),
    "{verified:?}"
  );

  assert!(!store.contains(&bad.key()));
  assert_eq!((store.status()?.unreadable, store.status()?.quarantined), (0, 1));
  assert_eq!(store.gc(GcOptions::default())?.spared, 1, "the listing reads again");

  Ok(())
}

#[test]
fn a_prefix_resolves_to_the_keys_that_start_with_it_from_one_shard_directory() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let mut keys = Vec::new();

  for n in 0..300_u32 {
    let made = recipe("resolved", &json!({ "n": n }))?;
    keys.push(store.get_or_create(&made, Determinism::Exact, writes("x"))?.0.key());
  }

  keys.sort_unstable();

  // 300 keys over 256 shards: some shard holds two or more, so some two-character prefix is ambiguous.
  let shared = keys
    .windows(2)
    .find(|pair| pair[0].shard() == pair[1].shard())
    .ok_or("two keys in one shard")?[0]
    .shard();

  let in_shard: Vec<Key> = keys.iter().copied().filter(|key| key.shard() == shared).collect();

  assert!(in_shard.len() >= 2);
  assert_eq!(store.resolve(&shared)?, in_shard, "every key of the shard, sorted");
  assert_eq!(
    store.resolve(&shared.to_ascii_uppercase())?,
    in_shard,
    "case does not matter"
  );

  for key in &keys {
    let hex = key.to_hex();

    assert_eq!(store.resolve(&hex)?, [*key]);
    assert_eq!(store.resolve(&hex[..40])?, [*key]);
  }

  assert_eq!(store.resolve("")?, keys, "the empty prefix starts every key");
  assert_eq!(
    store.resolve(&shared[..1])?.len(),
    keys.iter().filter(|key| key.to_hex().starts_with(&shared[..1])).count()
  );

  // A key the store does not hold, a prefix that is not hexadecimal, and one longer than a key.
  let absent = Key::from(blake3::hash(b"never published"));

  assert_eq!(store.resolve(&absent.to_hex())?, []);
  assert_eq!(store.resolve("xyz1")?, []);
  assert_eq!(store.resolve(&format!("{}0", keys[0].to_hex()))?, []);

  Ok(())
}

#[cfg(unix)]
#[test]
fn a_prefix_of_two_or_more_characters_reads_only_its_own_shard() -> TestResult {
  use std::os::unix::fs::PermissionsExt as _;

  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let mut keys = Vec::new();

  for n in 0..8_u32 {
    let made = recipe("one-shard", &json!({ "n": n }))?;
    keys.push(store.get_or_create(&made, Determinism::Exact, writes("x"))?.0.key());
  }

  let other = keys
    .iter()
    .find(|key| key.shard() != keys[0].shard())
    .ok_or("eight keys in one shard")?;

  // Another key's shard can no longer be listed, so a walk of the whole store fails.
  let locked = store.root().join("objects").join(other.shard());
  fs::set_permissions(&locked, fs::Permissions::from_mode(0o000))?;

  let whole = store.keys();
  let resolved = store.resolve(&keys[0].to_hex()[..8]);
  let short = store.resolve(&keys[0].to_hex()[..1]);

  fs::set_permissions(&locked, fs::Permissions::from_mode(0o755))?;

  // The superuser lists any directory; then the walk proves nothing and the test has nothing to say.
  if whole.is_ok() {
    return Ok(());
  }

  assert_eq!(resolved?, [keys[0]]);
  assert!(short.is_err(), "one character names no shard, so the store is listed");

  Ok(())
}
