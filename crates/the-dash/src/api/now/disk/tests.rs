//! The disk rule, the words of the warning, and the watch's cadence, checked with made-up listers.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::watch::Watch;
use super::{GIB, MIN_FREE_BYTES, Reading, StoreDisk, disk_of, gib, holding, nearly_full, warning, warnings};

/// Bytes in a TiB.
const TB: u64 = 1 << 40;

/// The cadence the watch tests list at.
const EVERY: Duration = Duration::from_secs(30);

/// [`EVERY`] in milliseconds.
const EVERY_MS: u64 = 30_000;

/// Store roots that exist nowhere, so they are taken as written and sit on the made-up mount `/`.
const ROOTS: [&str; 2] = ["/nowhere-disk-test/store-a", "/nowhere-disk-test/store-b"];

#[test]
fn under_five_percent_of_a_large_disk_is_nearly_full_and_exactly_five_is_not() {
  let total = 20 * TB;
  let five = total / 20;

  assert!(nearly_full(five - 1, total));
  assert!(!nearly_full(five, total));
}

#[test]
fn under_ten_gib_of_a_small_disk_is_nearly_full_and_exactly_ten_is_not() {
  let total = 64 * GIB;

  assert!(nearly_full(MIN_FREE_BYTES - 1, total));
  assert!(!nearly_full(MIN_FREE_BYTES, total));
}

#[test]
fn a_disk_of_no_bytes_and_a_roomy_disk_give_no_warning() {
  assert!(!nearly_full(0, 0));
  assert!(!nearly_full(u64::MAX, u64::MAX));
  assert!(!nearly_full(TB, 2 * TB));
}

#[test]
fn the_disk_holding_the_store_is_the_longest_mount_point_that_is_a_prefix_of_its_root() {
  let mounts = [
    Path::new("/"),
    Path::new("/Volumes/data"),
    Path::new("/Volumes/data-old"),
  ];
  let which = |root: &str| holding(Path::new(root), mounts.iter().copied());

  assert_eq!(which("/srv/work/res/store"), Some(0));
  assert_eq!(which("/Volumes/data/work/res/store"), Some(1));
  assert_eq!(which("/Volumes/data-old/store"), Some(2));
  // A longer name that merely starts with the same letters is not inside the mount.
  assert_eq!(which("/Volumes/data2/store"), Some(0));
  assert_eq!(holding(Path::new("/x"), [Path::new("/Volumes/data")]), None);
}

#[test]
fn the_warning_says_the_numbers_in_plain_words_and_is_sourced() {
  // Over ten GiB but under five percent of 460 GiB (23 GiB).
  let reading = Reading {
    free: 12 * GIB + GIB / 3,
    total: 460 * GIB,
    mount: "/".into(),
  };
  let found = warning(&reading, 1_700_000_000_000).expect("12.3 of 460 GiB is nearly full");
  let json = serde_json::to_value(&found).expect("serialises");

  assert_eq!(json["code"], "disk_full");
  assert_eq!(
    json["text"],
    "the store's disk is nearly full: 12.3 GiB free of 460.0 GiB on /"
  );
  assert_eq!(json["mount"], "/");
  assert_eq!(json["source"]["live"], "store");
  assert_eq!(json["source"]["read_unix_ms"], 1_700_000_000_000_u64);

  let roomy = Reading {
    free: 100 * GIB,
    ..reading
  };

  assert!(warning(&roomy, 0).is_none());
  assert_eq!(gib(GIB - 1), "0.9 GiB");
}

/// One nearly full disk mounted at `mount`.
fn full_disk(mount: &str) -> Vec<Reading> {
  vec![Reading {
    free: GIB,
    total: 100 * GIB,
    mount: mount.into(),
  }]
}

/// A watch whose lister counts its calls and finds `disks`, with the count.
fn counting(disks: Vec<Reading>) -> (Watch, Arc<AtomicUsize>) {
  let calls = Arc::new(AtomicUsize::new(0));
  let counted = Arc::clone(&calls);
  let watch = Watch::new(move || {
    counted.fetch_add(1, Ordering::SeqCst);

    Some(disks.clone())
  });

  (watch, calls)
}

/// Waits until no reader of `watch` is listing.
fn settle(watch: &Watch) {
  let deadline = Instant::now() + Duration::from_secs(10);

  while watch.reading() {
    assert!(Instant::now() < deadline, "the listing finishes");
    std::thread::sleep(Duration::from_millis(2));
  }
}

#[test]
fn two_store_roots_and_many_scans_inside_the_cadence_make_one_listing() {
  let (watch, calls) = counting(full_disk("/"));

  assert!(
    watch.scan(Path::new(ROOTS[0]), EVERY, 0).is_empty(),
    "nothing before the first listing"
  );
  settle(&watch);

  for now in 1..200 {
    for root in ROOTS {
      let found = watch.scan(Path::new(root), EVERY, now);

      assert_eq!(found.len(), 1, "both stores are on the full disk");
    }
  }

  assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn a_listing_older_than_the_cadence_makes_exactly_one_more() {
  let (watch, calls) = counting(full_disk("/"));

  watch.scan(Path::new(ROOTS[0]), EVERY, 0);
  settle(&watch);
  watch.scan(Path::new(ROOTS[0]), EVERY, EVERY_MS - 1);
  settle(&watch);

  assert_eq!(
    calls.load(Ordering::SeqCst),
    1,
    "a listing just inside the cadence is kept"
  );

  for now in EVERY_MS..EVERY_MS + 100 {
    for root in ROOTS {
      watch.scan(Path::new(root), EVERY, now);
    }
  }

  settle(&watch);

  for root in ROOTS {
    watch.scan(Path::new(root), EVERY, EVERY_MS + 100);
  }

  assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[test]
fn no_cadence_lists_nothing_and_warns_of_nothing() {
  let (watch, calls) = counting(full_disk("/"));

  for now in [0, EVERY_MS, 10 * EVERY_MS] {
    for root in ROOTS {
      let disk = StoreDisk::new(Path::new(root), None);

      assert!(disk.is_none(), "no cadence, no disk to watch");
      assert!(warnings(&watch, disk.as_ref(), now).is_empty());
    }
  }

  assert!(!watch.reading(), "no reader started");
  assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[test]
fn a_slow_lister_never_blocks_a_scan_and_never_runs_twice_at_once() {
  let (go, wait) = channel::<()>();
  let wait: Mutex<Receiver<()>> = Mutex::new(wait);
  let calls = Arc::new(AtomicUsize::new(0));
  let counted = Arc::clone(&calls);
  let watch = Watch::new(move || {
    counted.fetch_add(1, Ordering::SeqCst);
    wait.lock().ok()?.recv().ok()?;

    Some(full_disk("/"))
  });

  // The lister waits on the channel, so every one of these scans returns while it waits.
  for now in [0, EVERY_MS, 2 * EVERY_MS] {
    assert!(watch.scan(Path::new(ROOTS[0]), EVERY, now).is_empty());
  }

  assert!(watch.reading(), "the one reader still waits");

  go.send(()).expect("the reader waits on the channel");
  settle(&watch);

  assert_eq!(watch.scan(Path::new(ROOTS[0]), EVERY, 1).len(), 1);
  assert_eq!(calls.load(Ordering::SeqCst), 1, "one reader at a time");
}

#[test]
fn a_root_on_no_listed_mount_gives_no_item() {
  let (watch, _) = counting(full_disk("/Volumes/elsewhere"));

  watch.scan(Path::new(ROOTS[0]), EVERY, 0);
  settle(&watch);

  assert!(watch.scan(Path::new(ROOTS[0]), EVERY, 1).is_empty());
  assert_eq!(
    watch.scan(Path::new("/Volumes/elsewhere/store"), EVERY, 1).len(),
    1,
    "a root on the listed mount does"
  );
}

#[test]
fn a_listing_that_fails_is_tried_again_only_after_the_cadence() {
  let calls = Arc::new(AtomicUsize::new(0));
  let counted = Arc::clone(&calls);
  let watch = Watch::new(move || {
    counted.fetch_add(1, Ordering::SeqCst);

    None
  });

  watch.scan(Path::new(ROOTS[0]), EVERY, 0);
  settle(&watch);

  for now in 1..100 {
    assert!(watch.scan(Path::new(ROOTS[0]), EVERY, now).is_empty());
  }

  assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn a_watched_store_disk_reads_through_the_shared_listing_at_its_cadence() {
  let (watch, calls) = counting(full_disk("/"));
  let disk = StoreDisk::new(Path::new(ROOTS[0]), Some(EVERY)).expect("a cadence watches the disk");

  assert!(
    warnings(&watch, Some(&disk), 0).is_empty(),
    "nothing before the first listing"
  );
  settle(&watch);

  let found = warnings(&watch, Some(&disk), 1);

  assert_eq!(found.len(), 1, "the store is on the full disk");
  assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn the_now_answer_carries_a_full_disk_as_a_store_warning_with_its_words_and_live_source() {
  let (watch, _) = counting(full_disk("/"));
  let disk = StoreDisk::new(Path::new(ROOTS[0]), Some(EVERY)).expect("a cadence watches the disk");

  warnings(&watch, Some(&disk), 0);
  settle(&watch);

  // The `now` answer of `/api/now` and of the stream's `now` message, with nothing in it but the store warning.
  let now = super::super::Now {
    counts: std::collections::BTreeMap::new(),
    heartbeat_unix_ms: None,
    live: Vec::new(),
    matrices: Vec::new(),
    attention: Vec::new(),
    store_attention: warnings(&watch, Some(&disk), 1),
    just_finished: Vec::new(),
    trails: None,
  };
  let json = serde_json::to_value(&now).expect("serialises");
  let items = json["store_attention"]
    .as_array()
    .expect("the store warnings are a list");

  assert_eq!(items.len(), 1);
  assert_eq!(items[0]["code"], "disk_full");
  assert_eq!(
    items[0]["text"],
    "the store's disk is nearly full: 1.0 GiB free of 100.0 GiB on /"
  );
  assert_eq!(items[0]["source"]["live"], "store");
  assert_eq!(items[0]["source"]["read_unix_ms"], 0, "read when the listing started");
}

#[test]
fn the_disk_of_a_root_is_the_longest_mount_that_holds_it_and_its_free_bytes_are_that_disks() {
  let reading = |free: u64, mount: &str| Reading {
    free,
    total: TB,
    mount: mount.into(),
  };
  let disks = [reading(1, "/"), reading(2, "/Volumes/data")];

  assert_eq!(
    disk_of(Path::new("/Volumes/data/store"), &disks).map(|disk| disk.free),
    Some(2)
  );
  assert_eq!(
    disk_of(Path::new("/Users/store"), &disks).map(|disk| disk.free),
    Some(1)
  );
  assert_eq!(disk_of(Path::new("/x"), &disks[1..]), None);
}

#[cfg(unix)]
#[test]
fn a_real_disk_reads_with_its_mount_above_the_root_and_no_more_free_than_total_bytes() {
  let root = std::env::temp_dir()
    .canonicalize()
    .expect("the temporary folder exists");
  let disk = super::read_disk(&root).expect("the temporary folder's file system says what it holds");

  assert!(root.starts_with(&disk.mount), "{disk:?} holds {}", root.display());
  assert!(disk.total > 0 && disk.free <= disk.total, "{disk:?}");
  assert!(
    super::read_disk(Path::new("/nowhere-disk-test/store")).is_none(),
    "a root that does not exist reads nothing"
  );

  // `free_bytes` is the same reading's free bytes: some for the real folder, none for a root that does not exist.
  assert!(super::free_bytes(&root).is_some_and(|free| free <= disk.total));
  assert_eq!(super::free_bytes(Path::new("/nowhere-disk-test/store")), None);

  // A watched store resolves its mount once, and its readings name that mount.
  let watched = StoreDisk::new(&root, Some(EVERY)).expect("a cadence watches the disk");

  watched.watch.scan(&watched.root, EVERY, 0);
  settle(&watched.watch);

  assert!(watched.watch.last_mount().is_some_and(|mount| mount == disk.mount));
}
