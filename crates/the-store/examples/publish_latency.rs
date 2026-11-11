//! Times [`Store::get_or_create`] end to end (write, hash, sync, manifest, install, stamp) for artifacts shaped like
//! the store's real ones, so a change to the publish path is judged by the latency a producer sees.
//!
//! `cargo run --release -p the-store --example publish_latency -- <scratch directory> [repetitions]`
//!
//! The shapes: one small file (an ingest digest is about 17.6 KB), a dozen 1 MiB and 16 MiB files (an L2 artifact
//! is twelve files), and 64 files of 64 KiB. Each repetition publishes a fresh key into a store opened under the
//! scratch directory, which is removed afterwards. The median and the range are printed per shape.

use std::time::Instant;

use the_store::{Determinism, Producer, Recipe, Store};

/// Artifact shapes timed: (files, bytes per file).
const SHAPES: [(usize, usize); 4] = [(1, 17_600), (12, 1 << 20), (64, 64 << 10), (12, 16 << 20)];

/// Publishes every shape `repetitions` times into a scratch store and prints the median latency of each.
fn main() -> Result<(), Box<dyn std::error::Error>> {
  let mut args = std::env::args().skip(1);

  let dir = args
    .next()
    .ok_or("usage: publish_latency <scratch directory> [repetitions]")?;

  let repetitions = args.next().map_or(Ok(15), |text| text.parse::<usize>())?.max(1);
  let root = std::path::Path::new(&dir).join("publish-latency-store");
  let store = Store::open(&root)?;

  for (files, bytes) in SHAPES {
    let mut times = Vec::with_capacity(repetitions);

    for repetition in 0..repetitions {
      // Distinct bytes per repetition, so no file is a page-cache twin of the one before.
      let seed = u8::try_from(repetition % 251).unwrap_or(0);
      let data: Vec<u8> = (0..bytes).map(|i| u8::try_from(i % 241).unwrap_or(0) ^ seed).collect();

      let recipe = Recipe::new("bench.publish", Producer::built_in("publish-latency", "1"))
        .params(&serde_json::json!({ "files": files, "bytes": bytes, "repetition": repetition }))?;

      let started = Instant::now();

      store.get_or_create(&recipe, Determinism::Exact, |dir| {
        for file in 0..files {
          std::fs::write(dir.join(format!("part-{file:03}.bin")), &data)?;
        }

        Ok(())
      })?;

      times.push(started.elapsed().as_secs_f64() * 1e3);
    }

    times.sort_by(f64::total_cmp);

    println!(
      "{files:>3} x {bytes:>9} B  publish median {:8.2} ms  [{:.2} .. {:.2}]  over {repetitions}",
      times[repetitions / 2],
      times[0],
      times[repetitions - 1]
    );
  }

  std::fs::remove_dir_all(&root)?;

  Ok(())
}
