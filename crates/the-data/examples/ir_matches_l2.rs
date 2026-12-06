//! Checks a pinned ZuCo build end to end: every sample of every THE-IR recording equals the value L2 holds for it, and
//! every L2 sample block has its extent. This is the gate on real data.
//!
//! ```text
//! cargo run --release -p the-data --example ir_matches_l2
//! cargo run --release -p the-data --example ir_matches_l2 -- zuco2
//! ```
//!
//! It needs a pinned build of real data: run `the ingest build --dataset zuco1` (or `zuco2`) first. The same check
//! runs on a synthetic file, with no data, as the last step of the `zuco_walkthrough` example.
//!
//! A single-precision sample must equal L2's bit for bit. A double (ZuCo 2.0) must equal L2's value rounded to the
//! nearest single, as the IR's `f32` streams hold it.
//!
//! The comparison is [`the_data::zuco::check_recording`]. It reads the expected samples from L2's value nodes. Those
//! are the values `the ingest verify` digests against the independent reader, so the two checks together tie THE-IR
//! to the source files. It shares nothing with the lowering.
//!
//! Each recording's verdict is kept in the store, keyed by the recording and its L2 artifact
//! ([`the_data::zuco::checked`]). A second run reads no sample and prints the stored verdicts. A run that was
//! interrupted compares only the recordings it had not finished. It exits non-zero when a recording fails.

use std::process::ExitCode;

use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use the_data::zuco::{Tally, checked};
use the_data::{zuco1, zuco2};
use the_ingest::{SourceIndex, pinned_dataset, pinned_source};
use the_ir::RecordingEntry;
use the_store::{Cancel, Outcome, Store};

/// What `--help` prints.
const USAGE: &str = "usage: ir_matches_l2 [zuco1|zuco2]  (default zuco1; needs `the ingest build --dataset <id>`)";

/// Checks every recording of the pinned build of the dataset the first argument names.
fn main() -> Result<ExitCode> {
  let id = std::env::args().nth(1).unwrap_or_else(|| zuco1::DATASET.to_owned());

  if id == "-h" || id == "--help" {
    println!("{USAGE}");

    return Ok(ExitCode::SUCCESS);
  }

  if ![zuco1::DATASET, zuco2::DATASET].contains(&id.as_str()) {
    bail!("{id} is not a ZuCo dataset\n{USAGE}");
  }

  // 1. Open the store and find the pinned build: the dataset index lists the recordings, the source index the L2
  //    artifact each one was lowered from.
  let store = Store::open(the_store::default_root()?)?;

  let (_, dataset) =
    pinned_dataset(&store, &id)?.with_context(|| format!("no pinned {id}: run `the ingest build --dataset {id}`"))?;

  let (_, source) = pinned_source(&store, &id)?.with_context(|| format!("no pinned {id} source index"))?;
  let recordings = &dataset.index().recordings;

  println!("1. {id}: {} recordings in {}", recordings.len(), store.root().display());

  // 2. Check every recording against its L2 artifact, side by side. A verdict the store already holds is read, not
  //    computed again.
  let cancel = Cancel::new();

  let verdicts: Vec<(String, Result<(Tally, Outcome)>)> = recordings
    .par_iter()
    .map(|entry| {
      let name = format!("{} {}", entry.id.subject, entry.id.task);
      let verdict = verdict(&store, &source, entry, &cancel).with_context(|| format!("checking {name}"));

      (name, verdict)
    })
    .collect();

  println!("2. checked {} recordings:", verdicts.len());

  // One line per recording; the counts are for the total below.
  let (mut blocks, mut values, mut failed, mut stored) = (0, 0, 0, 0);

  for (name, verdict) in verdicts {
    let (tally, outcome) = match verdict {
      Ok(verdict) => verdict,
      Err(error) => {
        failed += 1;
        println!("   {name:<10} ERROR {error:#}");

        continue;
      }
    };

    let from = if outcome == Outcome::Created {
      "compared"
    } else {
      "stored"
    };

    stored += usize::from(outcome != Outcome::Created);

    if tally.passed() {
      println!(
        "   {name:<10} pass ({} blocks, {} values; {from})",
        tally.blocks, tally.values
      );

      blocks += tally.blocks;
      values += tally.values;

      continue;
    }

    failed += 1;

    println!(
      "   {name:<10} FAIL ({} equal, {} problems, {} extents not covered; {from})",
      tally.blocks,
      tally.problems.len(),
      tally.uncovered
    );

    for problem in tally.problems.iter().take(5) {
      println!("       {problem}");
    }
  }

  // 3. The total. The gate passes only when every recording does.
  println!(
    "3. {} of {} recordings pass; {blocks} blocks, {values} values equal ({stored} verdicts from the store)",
    recordings.len() - failed,
    recordings.len()
  );

  Ok(if failed == 0 {
    ExitCode::SUCCESS
  } else {
    ExitCode::FAILURE
  })
}

/// The verdict on the recording `entry` lists, against the L2 artifact of the unit of `source` it was lowered from:
/// the stored one when `store` holds it, else computed and stored.
fn verdict(store: &Store, source: &SourceIndex, entry: &RecordingEntry, cancel: &Cancel) -> Result<(Tally, Outcome)> {
  let id = &entry.id;

  let unit = source
    .units
    .iter()
    .find(|unit| unit.subject == id.subject.as_str() && unit.task.as_deref() == Some(id.task.as_str()))
    .context("no source unit")?;

  let native = unit.native.as_ref().context("a unit with no native parse")?;
  let l2 = store.get(native)?.context("the native parse is not in the store")?;
  let recording = store.get(&entry.key)?.context("the recording is not in the store")?;

  Ok(checked(store, &recording, &l2, cancel)?)
}
