//! `zte-rs bench`: measures this machine and the store, and records the result as a store artifact.
//!
//! Phase 0 measures what exists: hashing throughput on one core and on all cores, and the store's publish and
//! verify paths. Later phases add the encoder and data-path benchmarks against the profiled Python baseline
//! (`tools/baseline/profile_python.py`). A benchmark is a measurement, so each run is a new artifact (its recipe
//! carries the measurement time); every report names the machine it ran on.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anstyle::{AnsiColor, Style};
use color_eyre::eyre::{Result, ensure};
use serde::Serialize;
use zte::store::{Determinism, LOCK_HASH, Recipe, Store};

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

// Same disk as the real store, so the timings are that disk's. The name is not a key, so a concurrent sweep (an ingest
// starting up) leaves it for a day, and a bench killed before its drop runs is still collected after that.
/// A fresh scratch directory under `<root>/tmp/`, removed when dropped.
fn scratch_dir(store: &Store) -> Result<tempfile::TempDir> {
  Ok(
    tempfile::Builder::new()
      .prefix("bench-scratch-")
      .tempdir_in(store.root().join("tmp"))?,
  )
}

pub fn run(store: &Store, args: &Args, json: bool) -> Result<()> {
  let _span = tracing::info_span!("bench", mib = args.mib, artifact_mib = args.artifact_mib).entered();
  ensure!(args.artifact_mib <= args.mib, "--artifact-mib must not exceed --mib");
  let data = buffer(args.mib << 20);

  let start = Instant::now();
  let one = blake3::hash(&data);
  let one_s = start.elapsed().as_secs_f64();
  let start = Instant::now();
  let all = blake3::Hasher::new().update_rayon(&data).finalize();
  let all_s = start.elapsed().as_secs_f64();
  ensure!(one == all, "single-core and multi-core hashes disagree");

  // Publish and verify in a scratch store, without polluting the real one.
  let scratch = scratch_dir(store)?;
  let scratch_store = Store::open(scratch.path())?;
  let payload = &data[..args.artifact_mib << 20];
  let recipe = Recipe::new("bench.payload", zte::store::producer!("zte-cli/bench", 1));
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
  let recipe = Recipe::new("bench.report", zte::store::producer!("zte-cli/bench", 1)).params(
    &serde_json::json!({ "measured_unix_ms": measured_unix_ms, "mib": args.mib, "artifact_mib": args.artifact_mib }),
  )?;
  let (saved, _) = store.get_or_create(&recipe, Determinism::Recipe, |dir| {
    std::fs::write(dir.join("report.json"), &text)?;
    Ok(())
  })?;
  // The latest report is kept through garbage collection; earlier ones are not.
  store.pin("bench-latest", &saved.key())?;
  tracing::debug!(key = %saved.key(), "bench report saved");

  if json {
    println!("{text}");
    return Ok(());
  }
  print_report(&report, &saved.path("report.json")?);
  Ok(())
}

const LABEL: Style = Style::new().bold();
const HEADER: Style = Style::new().bold().underline();
const BUILT: Style = AnsiColor::Green.on_default();
const NOT_BUILT: Style = AnsiColor::Yellow.on_default();

// `anstream` strips the styles when stdout is not a terminal, under NO_COLOR, or with `--color never`.
fn print_report(report: &Report, saved: &std::path::Path) {
  let m = &report.machine;
  anstream::println!(
    "{LABEL}machine{LABEL:#}        {} {} · {} logical cores · zte-rs {}",
    m.os,
    m.arch,
    m.logical_cores,
    m.zte_rs
  );
  anstream::println!(
    "{LABEL}blake3{LABEL:#}         {:.2} GiB/s one core · {:.2} GiB/s all cores ({} MiB)",
    report.blake3_one_core_gib_s,
    report.blake3_all_cores_gib_s,
    report.buffer_mib
  );
  anstream::println!(
    "{LABEL}store{LABEL:#}          publish {:.1} ms · verify (hashed) {:.1} ms · verify (stamped) {:.2} ms ({} MiB \
     artifact)",
    report.publish_ms,
    report.verify_hashed_ms,
    report.verify_stamped_ms,
    report.artifact_mib
  );
  anstream::println!(
    "{LABEL}report{LABEL:#}         {} (pinned as bench-latest)",
    saved.display()
  );
  anstream::println!();
  anstream::println!(
    "{HEADER}{:<13}  {:>5}  {:<9}  summary{HEADER:#}",
    "crate",
    "phase",
    "status"
  );
  for c in &report.crates {
    let (style, status) = if c.built {
      (BUILT, "built")
    } else {
      (NOT_BUILT, "not built")
    };
    anstream::println!(
      "{:<13}  {:>5}  {style}{status:<9}{style:#}  {}",
      c.name,
      c.phase,
      c.summary
    );
  }
}

#[cfg(test)]
mod tests {
  use super::{buffer, scratch_dir};
  use zte::store::Store;

  #[test]
  fn a_fresh_scratch_store_survives_a_sweep_and_an_abandoned_one_is_collected() -> Result<(), Box<dyn std::error::Error>>
  {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let scratch = scratch_dir(&store)?;
    assert_eq!(scratch.path().parent(), Some(root.path().join("tmp").as_path()));
    store.sweep_staging()?;
    assert!(scratch.path().is_dir(), "a running bench keeps its scratch store");

    let abandoned = scratch.keep();
    let day_ago = std::time::SystemTime::now() - std::time::Duration::from_hours(25);
    std::fs::File::open(&abandoned)?.set_modified(day_ago)?;
    assert_eq!(store.status()?.stale_staging, 1);
    assert_eq!(store.sweep_staging()?, 1);
    assert!(
      !abandoned.exists(),
      "a bench killed before its drop is collected once old"
    );
    Ok(())
  }

  #[test]
  fn buffer_is_deterministic_and_sized() {
    assert_eq!(buffer(1000), buffer(1000));
    assert_eq!(buffer(1001).len(), 1001);
    assert_ne!(buffer(64)[..8], buffer(64)[8..16]);
  }
}
