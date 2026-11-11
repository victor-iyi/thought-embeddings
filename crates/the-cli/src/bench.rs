//! `the bench`: measures this machine and the store, and records the result as a store artifact.
//!
//! Phase 0 measures what exists: hashing throughput on one core and on all cores, and the store's publish and
//! verify paths. Later phases add the encoder and data-path benchmarks against the profiled Python baseline
//! (`tools/baseline/profile_python.py`). A benchmark is a measurement, so each run is a new artifact (its recipe
//! carries the measurement time); every report names the machine it ran on.
//!
//! The publish and verify timings run in a scratch store under the real store's `tmp/`, so they measure the same disk
//! without adding artifacts; the report itself is saved to the real store and pinned as `bench-latest`.
//!
//! ```sh
//! the bench                                   # 256 MiB hashed, a 64 MiB artifact published and verified
//! the --json bench --mib 1024 --artifact-mib 256
//! ```

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anstyle::{AnsiColor, Style};
use color_eyre::eyre::{OptionExt as _, Result, WrapErr as _, ensure};
use serde::Serialize;
use the::store::{Determinism, LOCK_HASH, Recipe, Store};

/// One MiB, in bytes.
const MIB: usize = 1 << 20;

// A zero size would time nothing and pin a meaningless 0 GiB/s report as the latest; the upper bound is a size whose
// byte count still fits in `usize`, so `<< 20` can never wrap.
/// The largest `--mib` or `--artifact-mib` accepted: the most MiB whose byte count fits in a `usize`.
const MAX_MIB: u64 = (usize::MAX >> 20) as u64;

/// The options of `the bench`.
#[derive(Debug, clap::Args)]
pub struct Args {
  /// Size of the in-memory buffer hashed, in MiB (at least 1).
  #[arg(long, default_value_t = 256, value_parser = clap::value_parser!(u64).range(1..=MAX_MIB))]
  mib: u64,
  /// Size of the artifact published and verified, in MiB (at least 1, at most --mib).
  #[arg(long, default_value_t = 64, value_parser = clap::value_parser!(u64).range(1..=MAX_MIB))]
  artifact_mib: u64,
}

/// The machine and build a report was measured on.
#[derive(Debug, Serialize)]
struct Machine {
  /// The operating system, as [`std::env::consts::OS`] names it (`macos`, `linux`, ...).
  os: &'static str,
  /// The CPU architecture, as [`std::env::consts::ARCH`] names it (`aarch64`, `x86_64`, ...).
  arch: &'static str,
  /// The threads this process may run at once (1 when that cannot be read).
  logical_cores: usize,
  /// This binary's version.
  thought_embeddings: &'static str,
  /// The BLAKE3 hash of the `Cargo.lock` this binary was built from.
  lock: &'static str,
}

/// One benchmark run: what was measured, on what, and when; saved as `report.json` and printed.
#[derive(Debug, Serialize)]
struct Report {
  /// Where it ran.
  machine: Machine,
  /// When it ran, in milliseconds since the Unix epoch; part of the report's recipe, so every run is new.
  measured_unix_ms: u64,
  /// The size of the hashed buffer, in MiB.
  buffer_mib: u64,
  /// BLAKE3 throughput on one core, in GiB/s.
  blake3_one_core_gib_s: f64,
  /// BLAKE3 throughput on every core (rayon), in GiB/s.
  blake3_all_cores_gib_s: f64,
  /// The size of the published artifact, in MiB.
  artifact_mib: u64,
  /// Wall time to publish the artifact (write, hash, sync, rename), in milliseconds.
  publish_ms: f64,
  /// Wall time to verify it hashing every file, in milliseconds.
  verify_hashed_ms: f64,
  /// Wall time to verify it trusting its stamps, in milliseconds.
  verify_stamped_ms: f64,
  /// Where every crate stands, as [`the::CRATES`] says.
  crates: Vec<the::CrateStatus>,
}

// Random-looking, so no layer below (a compressing file system, say) can make the timings flatter than real data.
/// `len` deterministic pseudo-random bytes (xorshift64), so the input is identical on every machine and run.
///
/// # Errors
///
/// An error naming the size if the memory cannot be reserved, rather than the allocator aborting the process.
fn buffer(len: usize) -> Result<Vec<u8>> {
  let mut state = 0x9E37_79B9_7F4A_7C15_u64;
  let mut out = Vec::new();

  out
    .try_reserve_exact(len.saturating_add(8))
    .wrap_err_with(|| format!("cannot reserve a {len}-byte buffer for --mib"))?;

  while out.len() < len {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    out.extend_from_slice(&state.to_le_bytes());
  }

  out.truncate(len);

  Ok(out)
}

#[expect(
  clippy::cast_precision_loss,
  reason = "a throughput figure needs no more than f64's 53 bits"
)]
/// Throughput in GiB/s of `bytes` processed in `seconds`.
fn gib_per_s(bytes: usize, seconds: f64) -> f64 {
  bytes as f64 / f64::from(1_u32 << 30) / seconds
}

/// `mib` MiB in bytes.
///
/// # Errors
///
/// An error if the count does not fit in a `usize`; [`MAX_MIB`] bounds the flags so this cannot happen from the
/// command line.
fn bytes(mib: u64) -> Result<usize> {
  usize::try_from(mib)
    .ok()
    .and_then(|mib| mib.checked_mul(MIB))
    .ok_or_eyre("the size in MiB overflows this machine's address space")
}

/// Milliseconds elapsed since `start`.
fn ms(start: Instant) -> f64 {
  start.elapsed().as_secs_f64() * 1e3
}

// Same disk as the real store, so the timings are that disk's. The name is not a key, so a concurrent sweep (an ingest
// starting up) leaves it for a day, and a bench killed before its drop runs is still collected after that.
/// A fresh scratch directory under `<root>/tmp/`, removed when dropped.
///
/// # Errors
///
/// An I/O error if the directory cannot be created.
fn scratch_dir(store: &Store) -> Result<tempfile::TempDir> {
  Ok(
    tempfile::Builder::new()
      .prefix("bench-scratch-")
      .tempdir_in(store.root().join("tmp"))?,
  )
}

/// Measures hashing and the store, saves the report to `store` pinned as `bench-latest`, and prints it.
///
/// # Arguments
///
/// * `store` - the real store: its disk is measured through a scratch store under its `tmp/`, and the report is
///   saved in it.
/// * `args` - the buffer and artifact sizes, in MiB.
/// * `json` - print the report as JSON instead of text.
///
/// # Errors
///
/// An error if `--artifact-mib` exceeds `--mib`, the single-core and multi-core hashes disagree, the scratch store
/// cannot be created or written, the clock reads before 1970, or the report cannot be saved or pinned.
pub fn run(store: &Store, args: &Args, json: bool) -> Result<()> {
  let _span = tracing::info_span!("bench", mib = args.mib, artifact_mib = args.artifact_mib).entered();
  ensure!(args.artifact_mib <= args.mib, "--artifact-mib must not exceed --mib");

  let data = buffer(bytes(args.mib)?)?;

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
  let payload = &data[..bytes(args.artifact_mib)?];
  let recipe = Recipe::new("bench.payload", the::store::producer!("the-cli/bench", 1));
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
      thought_embeddings: env!("CARGO_PKG_VERSION"),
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
    crates: the::CRATES.to_vec(),
  };

  let text = serde_json::to_string_pretty(&report)?;

  let recipe = Recipe::new("bench.report", the::store::producer!("the-cli/bench", 1)).params(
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

/// The style of each line's label.
const LABEL: Style = Style::new().bold();

/// The style of the crate table's header.
const HEADER: Style = Style::new().bold().underline();

/// The style of a built crate's status.
const BUILT: Style = AnsiColor::Green.on_default();

/// The style of a crate not built yet.
const NOT_BUILT: Style = AnsiColor::Yellow.on_default();

// `anstream` strips the styles when stdout is not a terminal, under NO_COLOR, or with `--color never`.
/// Prints a report as text: the machine, hashing, store timings, where it was saved, and the crate table.
///
/// # Arguments
///
/// * `report` - the measurements.
/// * `saved` - the saved `report.json`, printed so the reader can find it.
fn print_report(report: &Report, saved: &std::path::Path) {
  let m = &report.machine;

  anstream::println!(
    "{LABEL}machine{LABEL:#}        {} {} · {} logical cores · thought-embeddings {}",
    m.os,
    m.arch,
    m.logical_cores,
    m.thought_embeddings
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
  use super::{MAX_MIB, MIB, buffer, bytes, scratch_dir};
  use the::store::Store;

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
  fn buffer_is_deterministic_and_sized() -> color_eyre::Result<()> {
    assert_eq!(buffer(1000)?, buffer(1000)?);
    assert_eq!(buffer(1001)?.len(), 1001);
    assert_eq!(buffer(0)?.len(), 0);

    let sample = buffer(64)?;
    assert_ne!(sample[..8], sample[8..16]);

    Ok(())
  }

  #[test]
  fn a_buffer_too_large_to_reserve_is_an_error_not_an_abort() {
    let error = buffer(usize::MAX).err().map(|e| e.to_string());

    assert!(error.is_some_and(|e| e.contains("cannot reserve")));
  }

  #[test]
  fn sizes_convert_exactly_up_to_the_largest_flag_value() -> color_eyre::Result<()> {
    assert_eq!(bytes(1)?, MIB);
    assert_eq!(bytes(MAX_MIB)?, usize::try_from(MAX_MIB)? * MIB);
    assert!(bytes(MAX_MIB + 1).is_err(), "one past the bound would wrap");

    Ok(())
  }
}
