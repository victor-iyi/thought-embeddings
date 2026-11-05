//! `zte-rs bench`: measures this machine and the store, and records the result as a store artifact.
//!
//! Phase 0 measures what exists: hashing throughput on one core and on all cores, and the store's publish and
//! verify paths. Later phases add the encoder and data-path benchmarks against the profiled Python baseline
//! (`tools/baseline/profile_python.py`). A benchmark is a measurement, so each run is a new artifact (its recipe
//! carries the measurement time); every report names the machine it ran on.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use zte::store::{Determinism, LOCK_HASH, Producer, Recipe, Store};

#[derive(Debug, clap::Args)]
pub struct Args {
  /// Size of the in-memory buffer hashed, in MiB.
  #[arg(long, default_value_t = 256)]
  mib: usize,
  /// Size of the artifact published and verified, in MiB.
  #[arg(long, default_value_t = 64)]
  artifact_mib: usize,
}

#[derive(Debug, Serialize)]
struct Machine {
  os: &'static str,
  arch: &'static str,
  logical_cores: usize,
  zte_rs: &'static str,
  lock: &'static str,
}

#[derive(Debug, Serialize)]
struct Report {
  machine: Machine,
  measured_unix_ms: u64,
  buffer_mib: usize,
  blake3_one_core_gib_s: f64,
  blake3_all_cores_gib_s: f64,
  artifact_mib: usize,
  publish_ms: f64,
  verify_hashed_ms: f64,
  verify_stamped_ms: f64,
  crates: Vec<zte::CrateStatus>,
}

/// Deterministic pseudo-random bytes (xorshift64), so the input is identical on every machine and run.
fn buffer(len: usize) -> Vec<u8> {
  let mut state = 0x9E37_79B9_7F4A_7C15_u64;
  let mut out = Vec::with_capacity(len + 8);
  while out.len() < len {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    out.extend_from_slice(&state.to_le_bytes());
  }
  out.truncate(len);
  out
}

#[expect(
  clippy::cast_precision_loss,
  reason = "a throughput figure needs no more than f64's 53 bits"
)]
fn gib_per_s(bytes: usize, seconds: f64) -> f64 {
  bytes as f64 / f64::from(1_u32 << 30) / seconds
}

fn ms(start: Instant) -> f64 {
  start.elapsed().as_secs_f64() * 1e3
}

pub fn run(store: &Store, args: &Args, json: bool) -> anyhow::Result<()> {
  anyhow::ensure!(args.artifact_mib <= args.mib, "--artifact-mib must not exceed --mib");
  let data = buffer(args.mib << 20);

  let start = Instant::now();
  let one = blake3::hash(&data);
  let one_s = start.elapsed().as_secs_f64();
  let start = Instant::now();
  let all = blake3::Hasher::new().update_rayon(&data).finalize();
  let all_s = start.elapsed().as_secs_f64();
  anyhow::ensure!(one == all, "single-core and multi-core hashes disagree");

  // Publish and verify in a scratch store on the same disk as the real store (its `tmp/`), so the timings are that
  // disk's, without polluting the real store.
  let scratch = tempfile::tempdir_in(store.root().join("tmp"))?;
  let scratch_store = Store::open(scratch.path())?;
  let payload = &data[..args.artifact_mib << 20];
  let recipe = Recipe::new("bench.payload", Producer::built_in("zte-cli/bench", "1"));
  let start = Instant::now();
  let (artifact, _) = scratch_store.get_or_create(&recipe, Determinism::Exact, |dir| {
    std::fs::write(dir.join("payload.bin"), payload)?;
    Ok(())
  })?;
  let publish_ms = ms(start);
  let start = Instant::now();
  scratch_store.verify(&artifact.key(), true)?;
  let verify_hashed_ms = ms(start);
  let start = Instant::now();
  scratch_store.verify(&artifact.key(), false)?;
  let verify_stamped_ms = ms(start);

  let measured_unix_ms = u64::try_from(SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis()).unwrap_or(u64::MAX);
  let report = Report {
    machine: Machine {
      os: std::env::consts::OS,
      arch: std::env::consts::ARCH,
      logical_cores: std::thread::available_parallelism().map_or(1, std::num::NonZero::get),
      zte_rs: env!("CARGO_PKG_VERSION"),
      lock: LOCK_HASH,
    },
    measured_unix_ms,
    buffer_mib: args.mib,
    blake3_one_core_gib_s: gib_per_s(data.len(), one_s),
    blake3_all_cores_gib_s: gib_per_s(data.len(), all_s),
    artifact_mib: args.artifact_mib,
    publish_ms,
    verify_hashed_ms,
    verify_stamped_ms,
    crates: zte::CRATES.to_vec(),
  };

  let text = serde_json::to_string_pretty(&report)?;
  let recipe = Recipe::new("bench.report", Producer::built_in("zte-cli/bench", "1")).params(
    &serde_json::json!({ "measured_unix_ms": measured_unix_ms, "mib": args.mib, "artifact_mib": args.artifact_mib }),
  )?;
  let (saved, _) = store.get_or_create(&recipe, Determinism::Recipe, |dir| {
    std::fs::write(dir.join("report.json"), &text)?;
    Ok(())
  })?;
  // The latest report is kept through garbage collection; earlier ones are not.
  store.pin("bench-latest", &saved.key())?;

  if json {
    println!("{text}");
    return Ok(());
  }
  let m = &report.machine;
  println!(
    "machine        {} {} · {} logical cores · zte-rs {}",
    m.os, m.arch, m.logical_cores, m.zte_rs
  );
  println!(
    "blake3         {:.2} GiB/s one core · {:.2} GiB/s all cores ({} MiB)",
    report.blake3_one_core_gib_s, report.blake3_all_cores_gib_s, args.mib
  );
  println!(
    "store          publish {:.1} ms · verify (hashed) {:.1} ms · verify (stamped) {:.2} ms ({} MiB artifact)",
    report.publish_ms, report.verify_hashed_ms, report.verify_stamped_ms, args.artifact_mib
  );
  println!(
    "report         {} (pinned as bench-latest)",
    saved.path("report.json")?.display()
  );
  println!();
  println!("{:<13}  {:>5}  {:<9}  summary", "crate", "phase", "status");
  for c in &report.crates {
    println!(
      "{:<13}  {:>5}  {:<9}  {}",
      c.name,
      c.phase,
      if c.built { "built" } else { "not built" },
      c.summary
    );
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::buffer;

  #[test]
  fn buffer_is_deterministic_and_sized() {
    assert_eq!(buffer(1000), buffer(1000));
    assert_eq!(buffer(1001).len(), 1001);
    assert_ne!(buffer(64)[..8], buffer(64)[8..16]);
  }
}
