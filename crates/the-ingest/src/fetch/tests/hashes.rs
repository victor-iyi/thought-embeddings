//! The two hashes of a download: every byte is covered however the stream is cut into pieces, and hashes saved at a
//! whole block pick up to the hashes of the whole stream.

use super::{direct, stream};
use crate::fetch::hashes::{BLOCK, Hashes, Saved};

/// The smallest block BLAKE3 can hash as a subtree: with it a few kibibytes cross many block boundaries.
const SMALL: u64 = 1024;

/// Feeds `data` to `hashes` in pieces of `sizes`, taken in turn for as long as bytes are left.
fn feed(hashes: &mut Hashes, data: &[u8], sizes: &[usize]) {
  let mut rest = data;

  for size in sizes.iter().cycle() {
    if rest.is_empty() {
      break;
    }

    let (piece, after) = rest.split_at(rest.len().min(*size));
    hashes.update(piece);
    rest = after;
  }
}

#[test]
fn both_hashes_cover_every_byte_for_any_split_into_pieces() {
  /// A piece of a quarter block: the sizes below fall below, at and above it.
  const PIECE: usize = 256 << 10;

  let data = stream(3 * PIECE + 17);

  // One small piece, one exactly at the threshold, one above it, and the small tail.
  let pieces = [10, PIECE, 2 * PIECE - 3, 10];
  let mut hashes = Hashes::new();

  feed(&mut hashes, &data, &pieces);

  assert_eq!(hashes.bytes, data.len() as u64);
  assert_eq!(hashes.finish(), Some(direct(&data)));
}

#[test]
fn a_stream_of_several_blocks_hashes_to_blake3_itself_at_every_length_around_a_block_boundary() {
  let data = stream(18 * 1024);

  // Up to 17 blocks: the stack of closed subtrees then merges at every depth up to sixteen blocks.
  for blocks in 0..=17_usize {
    for near in -3..=3_isize {
      let Some(length) = (blocks * 1024).checked_add_signed(near) else {
        continue;
      };

      let data = &data[..length];

      for pieces in [&[usize::MAX][..], &[1, 7, 1023, 1024, 1025, 4096], &[2048, 333]] {
        let mut hashes = Hashes::sized(SMALL);
        feed(&mut hashes, data, pieces);

        assert_eq!(hashes.bytes, length as u64);

        assert_eq!(
          hashes.finish(),
          Some(direct(data)),
          "{length} bytes in pieces of {pieces:?}"
        );
      }
    }
  }

  // The same at another block size, and at the size a download uses.
  for (block, length) in [(2048, 5 * 2048 + 1), (4096, 4096), (4096, 2 * 4096)] {
    let mut hashes = Hashes::sized(block);
    feed(&mut hashes, &data[..length], &[1000]);

    assert_eq!(
      hashes.finish(),
      Some(direct(&data[..length])),
      "{length} bytes in blocks of {block}"
    );
  }

  let large = stream(2 * usize::try_from(BLOCK).unwrap_or(0) + 5);
  let mut hashes = Hashes::new();
  feed(&mut hashes, &large, &[usize::try_from(BLOCK).unwrap_or(0)]);

  assert_eq!(hashes.finish(), Some(direct(&large)));
}

#[test]
fn hashes_saved_at_a_whole_block_and_resumed_give_the_hashes_of_the_whole_stream() -> Result<(), serde_json::Error> {
  let data = stream(11 * 1024 + 100);

  for blocks in 0..=11_usize {
    for near in -1..=1_isize {
      let Some(cut) = (blocks * 1024).checked_add_signed(near) else {
        continue;
      };

      let mut hashes = Hashes::sized(SMALL);
      feed(&mut hashes, &data[..cut], &[700]);

      // A block is closed once a byte follows it: the state covers every whole block but one the stream ends on.
      let covered = cut.saturating_sub(1) / 1024 * 1024;
      let saved = hashes.saved();

      assert_eq!(hashes.aligned(), covered as u64, "after {cut} bytes");

      assert_eq!(
        saved.as_ref().map(|saved| saved.bytes),
        (covered > 0).then_some(covered as u64)
      );

      if let Some(saved) = saved {
        // As it is written to disk and read back.
        let read: Saved = serde_json::from_slice(&serde_json::to_vec(&saved)?)?;
        assert_eq!(read, saved);

        let mut resumed = Hashes::resume(&read, SMALL).expect("a state just saved");
        assert_eq!(resumed.bytes, covered as u64);

        feed(&mut resumed, &data[covered..], &[4096]);

        assert_eq!(
          resumed.finish(),
          Some(direct(&data)),
          "resumed from {covered} of {cut} bytes"
        );
      }

      // Saving changes nothing: the hashes that were saved go on to the same end.
      feed(&mut hashes, &data[cut..], &[4096]);
      assert_eq!(hashes.finish(), Some(direct(&data)));
    }
  }

  Ok(())
}

#[test]
fn a_saved_state_holds_one_subtree_per_set_bit_of_its_block_count_whatever_the_length() -> Result<(), serde_json::Error>
{
  let data = stream(15 * 1024 + 1);

  for blocks in 1..=15_usize {
    let mut hashes = Hashes::sized(SMALL);
    hashes.update(&data[..=blocks * 1024]);

    let saved = serde_json::to_value(hashes.saved())?;

    assert_eq!(
      saved["blake3"].as_array().map(Vec::len),
      Some(blocks.count_ones() as usize),
      "{blocks} blocks"
    );
  }

  Ok(())
}

#[test]
fn a_state_that_does_not_hold_together_is_refused_and_one_nothing_follows_is_never_finished_wrongly()
-> Result<(), serde_json::Error> {
  let data = stream(4 * 1024 + 1);

  let saved_after = |blocks: usize| {
    let mut hashes = Hashes::sized(SMALL);
    hashes.update(&data[..=blocks * 1024]);

    hashes.saved().expect("a block was closed")
  };

  // One closed subtree and nothing after it would be the whole input, which was not hashed as one: no hash is given
  // rather than a wrong one. Several subtrees are a whole input and hash to it.
  for (blocks, whole) in [(1, false), (2, false), (3, true), (4, false)] {
    let resumed = Hashes::resume(&saved_after(blocks), SMALL).expect("a state just saved");
    let expected = whole.then(|| direct(&data[..blocks * 1024]));

    assert_eq!(resumed.finish(), expected, "{blocks} blocks and nothing after");
  }

  let good = serde_json::to_value(saved_after(3))?;
  assert!(Hashes::resume(&serde_json::from_value(good.clone())?, SMALL).is_some());

  // Another block size than the reader hashes in, another format, a length that is no whole number of blocks, no
  // bytes at all, a subtree too few, and a SHA-256 state cut short.
  let mut broken = Vec::new();

  for (field, value) in [
    ("version", serde_json::json!(99)),
    ("bytes", serde_json::json!(3 * 1024 + 1)),
    ("bytes", serde_json::json!(0)),
    (
      "blake3",
      serde_json::json!(good["blake3"].as_array().map(|hashes| &hashes[1..])),
    ),
    (
      "sha256",
      serde_json::json!(good["sha256"].as_array().map(|state| &state[1..])),
    ),
  ] {
    let mut state = good.clone();
    state[field] = value;
    broken.push((field, state));
  }

  for (field, state) in broken {
    assert!(
      Hashes::resume(&serde_json::from_value(state)?, SMALL).is_none(),
      "a state with another {field}"
    );
  }

  assert!(Hashes::resume(&serde_json::from_value(good)?, 2 * SMALL).is_none());

  Ok(())
}
