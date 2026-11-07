//! Digests L2 artifact directories one after another and prints each digest's pattern count and time; used to measure
//! the digest stage alone.
//!
//! `cargo run --release -p zte-ingest --example l2_digest -- <artifact dir>...`

use std::time::Instant;

use zte_ingest::zuco::{L2File, digest};
use zte_store::Cancel;

fn main() -> anyhow::Result<()> {
  for dir in std::env::args().skip(1) {
    let started = Instant::now();
    let patterns = digest(&L2File::open(&dir)?, &Cancel::new())?.len();
    println!("{dir}: {patterns} patterns in {:.2} s", started.elapsed().as_secs_f64());
  }

  Ok(())
}
