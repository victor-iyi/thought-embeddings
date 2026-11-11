//! Times `Store::fingerprint` over every file in a directory, twice: the first pass hashes, the second hits the cache.
//!
//! `cargo run --release -p the-store --example fingerprint -- <store root> <directory>`

use std::time::Instant;

use the_store::Store;

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let mut args = std::env::args().skip(1);

  let (Some(root), Some(dir)) = (args.next(), args.next()) else {
    return Err("usage: fingerprint <store root> <directory>".into());
  };

  let store = Store::open(root)?;

  let mut files: Vec<_> = std::fs::read_dir(&dir)?
    .map(|entry| entry.map(|e| e.path()))
    .collect::<Result<_, _>>()?;

  files.retain(|path| path.is_file());
  files.sort();

  let bytes: u64 = files
    .iter()
    .map(|path| std::fs::metadata(path).map(|m| m.len()))
    .sum::<Result<_, _>>()?;

  for pass in ["first", "second"] {
    let started = Instant::now();

    for path in &files {
      store.fingerprint(path)?;
    }

    let seconds = started.elapsed().as_secs_f64();

    #[expect(clippy::cast_precision_loss, reason = "a throughput figure for display")]
    let gb_per_s = bytes as f64 / 1e9 / seconds;

    println!(
      "{pass} pass: {} files, {bytes} bytes, {seconds:.3} s ({gb_per_s:.2} GB/s)",
      files.len()
    );
  }

  Ok(())
}
