//! Tests of the global heap reader.

use super::*;

/// A global heap collection body.
///
/// For each (index, bytes), the object's 16-byte header, its bytes, and padding to 8 bytes; then the free-space
/// object that ends it.
fn body(objects: &[(u16, &[u8])]) -> Vec<u8> {
  let mut out = Vec::new();

  for &(index, bytes) in objects {
    out.extend_from_slice(&index.to_le_bytes());
    out.extend_from_slice(&[1, 0, 0, 0, 0, 0]);
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
    out.resize(out.len().next_multiple_of(8), 0);
  }

  out.extend_from_slice(&[0; 16]);

  out
}

/// A collection of one object, `size` bytes of body in all.
fn collection(size: usize) -> Collection {
  let payload = vec![7; size - 32];

  Collection::decode(&body(&[(1, &payload)]), 0, 8).unwrap_or_else(|e| panic!("{e}"))
}

#[test]
fn a_collection_keeps_its_bytes_once_and_finds_each_object_by_its_index() {
  let bytes = body(&[(3, b"gamma"), (1, b"alpha"), (2, b"")]);
  let collection = Collection::decode(&bytes, 0, 8).unwrap_or_else(|e| panic!("{e}"));

  assert_eq!(
    collection.body.len(),
    bytes.len(),
    "one copy of the body, no copy per object"
  );

  assert_eq!(collection.object(1), Some(&b"alpha"[..]));
  assert_eq!(collection.object(2), Some(&b""[..]));
  assert_eq!(collection.object(3), Some(&b"gamma"[..]));
  assert_eq!(collection.object(4), None, "no such object");
  assert_eq!(collection.object(0), None, "object 0 is the free space");

  let twice = Collection::decode(&body(&[(1, b"first"), (1, b"second")]), 0, 8).unwrap_or_else(|e| panic!("{e}"));

  assert_eq!(twice.object(1), Some(&b"second"[..]), "the later of two with one index");
  assert_eq!(collection.object(70_000), None, "an index a collection cannot hold");
}

#[test]
fn an_object_that_runs_past_its_collection_is_malformed() {
  let mut bytes = body(&[(1, b"alpha")]);
  bytes[8..16].copy_from_slice(&1000_u64.to_le_bytes());

  assert!(matches!(
    Collection::decode(&bytes, 0, 8),
    Err(Hdf5Error::Malformed { .. })
  ));
}

#[test]
fn the_least_recently_used_collection_is_the_one_dropped_when_the_cache_is_full() {
  let mut heaps = Heaps::default();

  for address in 0..MAX_HEAPS as u64 {
    heaps.insert(address, collection(64));
  }

  // Collection 0 is used again, so collection 1 is now the one used longest ago.
  assert!(heaps.get(0).is_some());

  heaps.insert(1000, collection(64));

  assert_eq!(heaps.collections.len(), MAX_HEAPS);
  assert!(heaps.get(0).is_some(), "used just before the cache overflowed");
  assert!(heaps.get(1).is_none(), "the least recently used one went");
  assert!(heaps.get(2).is_some(), "and only that one");
  assert!(heaps.get(1000).is_some());
}

#[test]
fn the_kept_collections_stay_under_the_byte_bound_but_the_newest_is_always_kept() {
  let mut heaps = Heaps::default();
  let third = (MAX_HEAP_BYTES / 3).next_multiple_of(8) - 8;

  for address in 0..5 {
    heaps.insert(address, collection(third));

    assert!(heaps.bytes <= MAX_HEAP_BYTES, "{} bytes kept", heaps.bytes);
  }

  assert_eq!(heaps.collections.len(), 3);
  assert!(
    heaps.get(0).is_none() && heaps.get(1).is_none(),
    "the oldest went first"
  );

  // One collection larger than the whole bound replaces everything, and is kept: its reader borrows from it.
  heaps.insert(9, collection(2 * MAX_HEAP_BYTES));

  assert_eq!(heaps.collections.len(), 1);
  assert_eq!(heaps.bytes, 2 * MAX_HEAP_BYTES);
  assert!(heaps.get(9).is_some());
}
