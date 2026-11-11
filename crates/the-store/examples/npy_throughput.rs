//! Times streaming an f32 array through `NpyWriter` (write and hash in one pass) against hashing the finished file
//! again, the work a prehashed entry saves.
//!
//! `cargo run --release -p the-store --example npy_throughput -- <scratch directory> [MiB]`

use std::time::Instant;

use the_store::{Key, NpyWriter};

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let mut args = std::env::args().skip(1);
  let dir = args.next().ok_or("usage: npy_throughput <scratch directory> [MiB]")?;
  let mib: usize = args.next().map_or(Ok(1024), |text| text.parse())?;
  let dir = std::path::Path::new(&dir);

  // One 105-channel row is 420 bytes; pieces of 2,500 rows (about 1 MiB) are a long sentence's samples.
  let piece: Vec<f32> = (0_u32..105 * 2500)
    .map(|i| f32::from(u16::try_from(i % 65_536).unwrap_or(0)) * 0.25)
    .collect();

  let pieces = mib * (1 << 20) / (piece.len() * 4);

  let started = Instant::now();
  let mut writer = NpyWriter::<f32>::create(dir, "throughput.npy", &[105])?;

  for _ in 0..pieces {
    writer.write(&piece)?;
  }

  let entry = writer.finish()?;
  let write_s = started.elapsed().as_secs_f64();

  let started = Instant::now();
  let mut hasher = blake3::Hasher::new();
  hasher.update_mmap_rayon(dir.join("throughput.npy"))?;

  let again = Key::from(hasher.finalize());
  let rehash_s = started.elapsed().as_secs_f64();

  assert_eq!(again, entry.blake3, "the streamed hash must equal the file's hash");

  #[expect(clippy::cast_precision_loss, reason = "a throughput figure for display")]
  let gb = entry.bytes as f64 / 1e9;

  println!(
    "{} bytes: write+hash {write_s:.3} s ({:.2} GB/s); rehash after write {rehash_s:.3} s ({:.2} GB/s)",
    entry.bytes,
    gb / write_s,
    gb / rehash_s
  );

  std::fs::remove_file(dir.join("throughput.npy"))?;

  Ok(())
}
