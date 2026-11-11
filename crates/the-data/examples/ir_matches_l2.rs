//! Checks a pinned ZuCo build (ZuCo 1.0 by default, or ZuCo 2.0) end to end: every sample of every THE-IR extent
//! equals, bit for bit, the value L2 holds at the node it came from (for ZuCo 2.0's doubles, that value rounded to the
//! nearest single, as the IR's f32 streams hold it), and every L2 sample block has its extent. This is phase 1's gate
//! on real data.
//!
//! The expected samples are read from L2's value nodes (`sentenceData.rawData`, `sentenceData.word.rawEEG{}`,
//! `sentenceData.word.rawET{}`) through [`L2File::value_bytes`], the same values `the ingest verify` digests against
//! the independent reader (scipy for v5, h5py for v7.3), so the two checks together tie THE-IR to the source files.
//! It does not reuse the lowering's placement logic: a fixation is matched to its node by (sentence, word, cell), not
//! by segment row. Nothing is copied: each IR extent is compared in place with the L2 bytes its node borrows, a block
//! of several extents (a prefix slice's head, then its tail) stretch by stretch.
//!
//! `cargo run --release -p the-data --example ir_matches_l2 [zuco1|zuco2]`

use std::collections::BTreeMap;
use std::process::ExitCode;

use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use the_adapter::mat::{ArrayClass, NumericClass};
use the_adapter::samples::Precision;
use the_data::zuco::L2File;
use the_data::zuco::layout::{EEG_CHANNELS, ET_CHANNELS, kind, node};
use the_ingest::{pinned_dataset, pinned_source};
use the_ir::layout::{event, extent};
use the_ir::{Dataset, EventKind};
use the_store::Store;

/// Which sample block: a sentence's EEG, or one fixation cell of a word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Block {
  /// `sentenceData(s).rawData`.
  Sentence(usize),
  /// `sentenceData(s).word(w).rawEEG{c}` or `rawET{c}`: (s, w, c).
  Fixation(usize, usize, usize),
}

/// The stream a block belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
  /// The 105-channel EEG.
  Eeg,
  /// The 4-channel eye tracking.
  Gaze,
}

/// One recording's tally.
#[derive(Debug, Default)]
struct Tally {
  /// Blocks found in both and equal bit for bit.
  equal: usize,
  /// Samples (values) in those blocks.
  values: usize,
  /// Human-readable disagreements, capped by the printer.
  problems: Vec<String>,
  /// Extents of events other than sentences and fixations, which this check does not cover.
  uncovered: usize,
}

/// Whether the IR samples `ours` are what THE-IR must hold for L2 sample bytes `theirs` of `class`: a single's bit
/// for bit, a double's rounded to nearest; compared in place, value by value.
fn same_samples(ours: &[f32], theirs: &[u8], class: NumericClass) -> bool {
  match class {
    #[expect(clippy::cast_possible_truncation, reason = "the rounding the lowering does")]
    NumericClass::Double => {
      let (doubles, rest) = theirs.as_chunks::<8>();

      rest.is_empty()
        && doubles.len() == ours.len()
        && doubles
          .iter()
          .zip(ours)
          .all(|(&b, v)| (f64::from_le_bytes(b) as f32).to_bits() == v.to_bits())
    }
    _ => bytemuck::cast_slice::<f32, u8>(ours) == theirs,
  }
}

/// The fields-index row of each sample block of one file, keyed as the IR keys them.
type Blocks = BTreeMap<(Block, Kind), usize>;

/// The [`Blocks`] of one file and the class of its samples.
fn l2_blocks(l2: &L2File) -> Result<(Blocks, NumericClass)> {
  let nodes = l2.nodes()?;
  let kinds = l2.kinds()?;
  let patterns = l2.patterns();

  let class = match l2.precision()? {
    Precision::Single => NumericClass::Single,
    Precision::Double => NumericClass::Double,
  };

  let mut blocks = BTreeMap::new();

  for (index, (row, &kinds)) in nodes.iter().zip(kinds).enumerate() {
    let pattern = patterns.get(row[node::PATH] as usize).map(String::as_str);

    let (block, stream, channels) = match pattern {
      Some("sentenceData.rawData") => (Block::Sentence(row[node::SENTENCE] as usize), Kind::Eeg, EEG_CHANNELS),
      Some(cell @ ("sentenceData.word.rawEEG{}" | "sentenceData.word.rawET{}")) => {
        // The cell item's parent is the `rawEEG`/`rawET` cell, a field value of word element `w`.
        let cell_row = nodes
          .get(row[node::PARENT] as usize)
          .context("a cell item whose parent is missing")?;

        let fixation = Block::Fixation(
          row[node::SENTENCE] as usize,
          cell_row[node::ELEMENT] as usize,
          row[node::ELEMENT] as usize,
        );

        let (stream, channels) = if cell.ends_with("rawEEG{}") {
          (Kind::Eeg, EEG_CHANNELS)
        } else {
          (Kind::Gaze, ET_CHANNELS)
        };

        (fixation, stream, channels)
      }
      _ => continue,
    };

    // Only a non-empty `channels x T` matrix of the file's precision is a sample block; a `1 x 1` NaN placeholder or
    // `[]` is not.
    let dims = l2.dims_of(row)?;

    let samples = kinds[kind::CLASS] == ArrayClass::Numeric(class).code()
      && kinds[kind::FLAGS] & kind::COMPLEX == 0
      && dims.len() == 2
      && dims[0] as usize == channels
      && dims[1] > 0;

    if samples && blocks.insert((block, stream), index).is_some() {
      bail!("two L2 nodes for {block:?} {stream:?}");
    }
  }

  Ok((blocks, class))
}

/// Compares one recording with its L2 file.
fn check(store: &Store, dataset: &Dataset, entry: &the_ir::RecordingEntry, l2: &L2File) -> Result<Tally> {
  let recording = dataset.recording(store, entry)?;
  let events = recording.events()?;

  let streams = [
    (recording.stream_index("eeg"), Kind::Eeg),
    (recording.stream_index("gaze"), Kind::Gaze),
  ];

  let sentence_of = |mut row: usize| -> Result<usize> {
    for _ in 0..events.len() {
      let e = events.get(row).context("an event parent out of range")?;

      if e[event::KIND] == EventKind::Sentence.code() {
        return Ok(usize::try_from(e[event::ORDINAL])?);
      }

      row = usize::try_from(e[event::PARENT])?;
    }

    bail!("an event with no sentence above it")
  };

  let mut tally = Tally::default();
  let (mut expected, class) = l2_blocks(l2)?;
  let (nodes, kinds) = (l2.nodes()?, l2.kinds()?);
  // An event's extents in one stream, in table order: a block may be several (a prefix slice's head, then its tail),
  // each compared in place with the next stretch of the block's L2 bytes.
  let mut grouped: BTreeMap<(usize, usize), Vec<&[i64; extent::WIDTH]>> = BTreeMap::new();

  for row in recording.extents()? {
    grouped
      .entry((
        usize::try_from(row[extent::EVENT])?,
        usize::try_from(row[extent::STREAM])?,
      ))
      .or_default()
      .push(row);
  }

  let width = if class == NumericClass::Double { 8 } else { 4 };

  for ((e, stream), rows) in grouped {
    let event_row = events.get(e).context("an extent's event out of range")?;

    let block = match EventKind::from_code(event_row[event::KIND]) {
      Some(EventKind::Sentence) => Block::Sentence(sentence_of(e)?),
      Some(EventKind::Fixation) => Block::Fixation(
        sentence_of(e)?,
        usize::try_from(event_row[event::WORD_INDEX])?,
        usize::try_from(event_row[event::ORDINAL])?,
      ),
      _ => {
        tally.uncovered += rows.len();
        continue;
      }
    };

    let Some(&(_, kind)) = streams.iter().find(|(index, _)| *index == Some(stream)) else {
      tally.uncovered += rows.len();
      continue;
    };

    let Some(node) = expected.remove(&(block, kind)) else {
      tally
        .problems
        .push(format!("{block:?} {kind:?}: an IR extent L2 has no samples for"));

      continue;
    };

    let theirs = l2.value_bytes(&nodes[node], kinds[node])?;
    let (mut offset, mut same, mut values) = (0, true, 0);

    for row in &rows {
      let ours = recording.extent_samples(row)?;
      let end = offset + ours.len() * width;

      same &= theirs
        .get(offset..end)
        .is_some_and(|stretch| same_samples(ours, stretch, class));

      (offset, values) = (end, values + ours.len());
    }

    if same && offset == theirs.len() {
      tally.equal += 1;
      tally.values += values;
    } else {
      tally.problems.push(format!(
        "{block:?} {kind:?}: IR {values} values in {} extents differ from L2's {}",
        rows.len(),
        theirs.len() / width
      ));
    }
  }

  tally.problems.extend(
    expected
      .keys()
      .map(|(block, kind)| format!("{block:?} {kind:?}: L2 samples with no IR extent")),
  );

  Ok(tally)
}

fn main() -> Result<ExitCode> {
  let zuco = [the_data::zuco1::DATASET, the_data::zuco2::DATASET];

  let id = std::env::args()
    .nth(1)
    .unwrap_or_else(|| the_data::zuco1::DATASET.to_owned());

  if !zuco.contains(&id.as_str()) {
    bail!("{id} is not a ZuCo dataset (zuco1, zuco2)");
  }

  let store = Store::open(the_store::default_root()?)?;

  let (_, dataset) =
    pinned_dataset(&store, &id)?.with_context(|| format!("no pinned {id}: run `the ingest build --dataset {id}`"))?;

  let (_, source) = pinned_source(&store, &id)?.with_context(|| format!("no pinned {id} source index"))?;

  let recordings = &dataset.index().recordings;

  let results: Vec<(String, Result<Tally>)> = recordings
    .par_iter()
    .map(|entry| {
      let id = &entry.id;
      let name = format!("{} {}", id.subject, id.task);

      let tally = (|| {
        let unit = source
          .units
          .iter()
          .find(|u| u.subject == id.subject && u.task.as_deref() == Some(id.task.as_str()))
          .with_context(|| format!("no source unit for {name}"))?;

        let native = unit.native.as_ref().context("a unit with no native parse")?;
        let artifact = store.get(native)?.context("the native parse is not in the store")?;

        check(&store, &dataset, entry, &L2File::open(&artifact.dir)?)
      })();

      (name, tally)
    })
    .collect();

  let (mut blocks, mut values, mut failed) = (0, 0, 0);

  for (name, tally) in results {
    match tally {
      Ok(tally) if tally.problems.is_empty() && tally.uncovered == 0 => {
        println!("{name:<10} pass ({} blocks, {} values)", tally.equal, tally.values);
        blocks += tally.equal;
        values += tally.values;
      }
      Ok(tally) => {
        failed += 1;

        println!(
          "{name:<10} FAIL ({} equal, {} problems, {} extents not covered)",
          tally.equal,
          tally.problems.len(),
          tally.uncovered
        );

        for problem in tally.problems.iter().take(5) {
          println!("    {problem}");
        }
      }
      Err(error) => {
        failed += 1;
        println!("{name:<10} ERROR {error:#}");
      }
    }
  }

  println!(
    "{} of {} recordings pass; {blocks} blocks, {values} values equal bit for bit",
    recordings.len() - failed,
    recordings.len()
  );

  Ok(if failed == 0 {
    ExitCode::SUCCESS
  } else {
    ExitCode::FAILURE
  })
}
