//! Checks a ZuCo recording against the L2 artifact it was lowered from, sample for sample.
//!
//! [`check_recording`] takes the expected samples from L2's value nodes (`sentenceData.rawData`,
//! `sentenceData.word.rawEEG{}`, `sentenceData.word.rawET{}`) through [`L2File::value_bytes`]. These are the values
//! the digest hashes for the parity check, so the two checks together tie THE-IR to the source files. It compares them
//! with what the extents of every sentence and fixation event hold: a single's bits as they are, a double rounded to
//! the nearest single.
//!
//! The check is independent of the lowering. It matches a fixation to its node by (sentence, word, cell), never by
//! segment row, and calls none of the lowering's code.
//!
//! The check reads every sample of both artifacts, so its result is worth keeping. [`check_recipe`] names it in the
//! store. [`checked`] returns the stored [`Tally`], or computes it and stores it. A second run then reads no sample,
//! and an interrupted run over many recordings resumes with the first one it had not finished.
//!
//! # Examples
//!
//! Parse a one-sentence file, lower it, and check the recording against its L2:
//!
//!
//! ```
//! use the_data::zuco::testing::{one_sentence, parsed, unit};
//! use the_data::zuco::{check_recording, lower_file};
//! use the_data::zuco1::ZUCO1;
//! use the_ir::Recording;
//!
//! let work = tempfile::tempdir()?;
//! let l2 = parsed(&ZUCO1, &one_sentence("Hello there", 2), work.path())?;
//! let cancel = the_store::Cancel::new();
//! lower_file(&ZUCO1, &l2, &unit("resultsZAB_NR.mat"), &work.path().join("ir"), &cancel)?;
//!
//! let tally = check_recording(&Recording::open(work.path().join("ir"))?, &l2, &cancel)?;
//! assert!(tally.passed());
//! assert_eq!((tally.blocks, tally.values), (1, 210), "the sentence's 105 x 2 EEG");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::collections::BTreeMap;
use std::fs;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use the_adapter::IngestError;
use the_adapter::mat::{ArrayClass, NumericClass};
use the_adapter::samples::Precision;
use the_ir::layout::{event, extent};
use the_ir::{EventKind, IrError, Recording};
use the_store::{Artifact, BoxError, Cancel, Determinism, Key, Outcome, Recipe, Store, StoreError, producer};

use super::l2::L2File;
use super::layout::{EEG_CHANNELS, ET_CHANNELS, RAW_DATA, RAW_EEG, RAW_ET, kind, node};

// Bump whenever the same recording and L2 artifact would be judged differently, or the stored file would change.
/// Version of the check; part of every check recipe.
pub const CHECK_VERSION: u32 = 1;

/// The kind of a stored check.
pub const CHECK_KIND: &str = "zuco.ir-check";

/// The file a stored check holds: its [`Tally`] as JSON.
pub const CHECK_FILE: &str = "check.json";

/// What comparing one recording with its L2 artifact found.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tally {
  /// Sample blocks (a sentence's EEG, a fixation's EEG or eye tracking) found in both and equal.
  pub blocks: u64,
  /// The sample values in those blocks.
  pub values: u64,
  /// Each disagreement, in the order the recording's extents meet it, then every L2 block no extent covers.
  pub problems: Vec<String>,
  /// Extents this check does not cover: those of events that are neither sentences nor fixations, or of streams
  /// other than `eeg` and `gaze`.
  pub uncovered: u64,
}

impl Tally {
  /// Whether the recording holds exactly L2's samples: no disagreement, and no extent left unchecked.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco::Tally;
  ///
  /// assert!(Tally::default().passed());
  /// assert!(!Tally { uncovered: 1, ..Tally::default() }.passed());
  /// ```
  #[must_use]
  pub fn passed(&self) -> bool {
    self.problems.is_empty() && self.uncovered == 0
  }
}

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
enum Stream {
  /// The 105-channel EEG.
  Eeg,
  /// The 4-channel eye tracking.
  Gaze,
}

/// The fields-index row of each sample block of one file, keyed as the recording's events key them.
type Blocks = BTreeMap<(Block, Stream), usize>;

/// One block to compare: an event's extents in one stream, and the L2 node that must hold the same samples.
struct Pair<'a> {
  /// The block.
  block: Block,
  /// Its stream.
  stream: Stream,
  /// The block's row in the fields index.
  node: usize,
  /// The event's extents in that stream, in table order.
  extents: Vec<&'a [i64; extent::WIDTH]>,
}

/// Compares every sample `recording` holds with the samples of `l2`, the artifact it was lowered from, polling
/// `cancel` once per block.
///
/// Every extent of a sentence or fixation event must equal, value for value, the L2 node it stands for (a prefix
/// slice's head and tail, laid end to end, its whole node), and every sample block of L2 must have its extents. What
/// does not is listed in the [`Tally`]; the call fails only when an artifact cannot be read.
///
/// The blocks are compared side by side on the pool, in place, and tallied in the recording's order, so the tally is
/// the same for any number of threads.
///
/// # Errors
///
/// [`IngestError::Layout`] if L2 names a value that does not exist, [`IngestError::Ir`] if the recording's tables do
/// not hold together (an event without a sentence above it, an extent outside its part), and a cancellation error if
/// `cancel` fires.
pub fn check_recording(recording: &Recording, l2: &L2File, cancel: &Cancel) -> Result<Tally, IngestError> {
  let events = recording.events()?;
  let invalid = |reason: &str| IngestError::Ir(IrError::invalid(recording.dir(), reason));
  let at = |value: i64, what: &str| usize::try_from(value).map_err(|_| invalid(what));

  let streams = [
    (recording.stream_index("eeg"), Stream::Eeg),
    (recording.stream_index("gaze"), Stream::Gaze),
  ];

  // The sentence an event belongs to: its own ordinal, or that of the sentence above it.
  let sentence_of = |mut row: usize| -> Result<usize, IngestError> {
    for _ in 0..events.len() {
      let e = events
        .get(row)
        .ok_or_else(|| invalid("an event's parent is out of range"))?;

      if e[event::KIND] == EventKind::Sentence.code() {
        return at(e[event::ORDINAL], "a sentence with a negative ordinal");
      }

      row = at(e[event::PARENT], "an event with no sentence above it")?;
    }

    Err(invalid("an event with no sentence above it"))
  };

  let (mut expected, class) = l2_blocks(l2)?;
  let mut tally = Tally::default();

  // An event's extents in one stream, in table order: a block may be several (a prefix slice's head, then its tail).
  let mut grouped: BTreeMap<(usize, usize), Vec<&[i64; extent::WIDTH]>> = BTreeMap::new();

  for row in recording.extents()? {
    let key = (
      at(row[extent::EVENT], "an extent of a negative event")?,
      at(row[extent::STREAM], "an extent of a negative stream")?,
    );

    grouped.entry(key).or_default().push(row);
  }

  let mut pairs = Vec::with_capacity(grouped.len());

  for ((e, stream), extents) in grouped {
    let event_row = events
      .get(e)
      .ok_or_else(|| invalid("an extent's event is out of range"))?;

    let block = match EventKind::from_code(event_row[event::KIND]) {
      Some(EventKind::Sentence) => Block::Sentence(sentence_of(e)?),
      Some(EventKind::Fixation) => Block::Fixation(
        sentence_of(e)?,
        at(event_row[event::WORD_INDEX], "a fixation without a word index")?,
        at(event_row[event::ORDINAL], "a fixation with a negative ordinal")?,
      ),
      _ => {
        tally.uncovered += extents.len() as u64;
        continue;
      }
    };

    let Some(&(_, stream)) = streams.iter().find(|(index, _)| *index == Some(stream)) else {
      tally.uncovered += extents.len() as u64;
      continue;
    };

    match expected.remove(&(block, stream)) {
      Some(node) => pairs.push(Pair {
        block,
        stream,
        node,
        extents,
      }),
      None => tally
        .problems
        .push(format!("{block:?} {stream:?}: an IR extent L2 has no samples for")),
    }
  }

  // Each block is compared on its own. The verdicts come back in the pairs' order, errors included, so the first
  // error in that order is the one returned, whichever thread met its error first.
  let verdicts: Vec<_> = pairs
    .par_iter()
    .map(|pair| compare(recording, l2, class, pair, cancel))
    .collect();

  // A fired flag wins over whatever error a block met meanwhile.
  cancel.check()?;

  for verdict in verdicts {
    match verdict? {
      Ok(values) => {
        tally.blocks += 1;
        tally.values += values;
      }
      Err(problem) => tally.problems.push(problem),
    }
  }

  tally.problems.extend(
    expected
      .keys()
      .map(|(block, stream)| format!("{block:?} {stream:?}: L2 samples with no IR extent")),
  );

  Ok(tally)
}

/// Compares one block: the extents of `pair`, laid end to end, with the bytes of its L2 node, in place. Returns the
/// values compared when they are equal, else what differs.
fn compare(
  recording: &Recording,
  l2: &L2File,
  class: NumericClass,
  pair: &Pair<'_>,
  cancel: &Cancel,
) -> Result<Result<u64, String>, IngestError> {
  cancel.check()?;

  let (nodes, kinds) = (l2.nodes(), l2.kinds());

  let (Some(row), Some(kinds)) = (nodes.get(pair.node), kinds.get(pair.node)) else {
    return Err(l2.layout(format!("row {} out of range", pair.node)));
  };

  let theirs = l2.value_bytes(row, *kinds)?;
  let width = if class == NumericClass::Double { 8 } else { 4 };
  let (mut offset, mut same, mut values) = (0_usize, true, 0_u64);

  for extent in &pair.extents {
    let ours = recording.extent_samples(extent)?;
    let end = offset.saturating_add(ours.len().saturating_mul(width));

    same &= theirs
      .get(offset..end)
      .is_some_and(|stretch| same_samples(ours, stretch, class));

    (offset, values) = (end, values + ours.len() as u64);
  }

  if same && offset == theirs.len() {
    return Ok(Ok(values));
  }

  Ok(Err(format!(
    "{:?} {:?}: IR {values} values in {} extents differ from L2's {}",
    pair.block,
    pair.stream,
    pair.extents.len(),
    theirs.len() / width
  )))
}

/// Whether the IR samples `ours` are what THE-IR must hold for L2 sample bytes `theirs` of `class`: a single's bit
/// for bit, a double's rounded to nearest; compared in place, value by value.
fn same_samples(ours: &[f32], theirs: &[u8], class: NumericClass) -> bool {
  match class {
    #[expect(
      clippy::cast_possible_truncation,
      reason = "the rounding THE-IR's f32 streams hold a double with"
    )]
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

/// The [`Blocks`] of one file and the class of its samples.
///
/// # Errors
///
/// [`IngestError::Layout`] if a cell item's parent row is missing, a row's dims lie outside the dims column, or two
/// nodes claim the same block.
fn l2_blocks(l2: &L2File) -> Result<(Blocks, NumericClass), IngestError> {
  let nodes = l2.nodes();
  let patterns = l2.patterns();

  let class = match l2.precision() {
    Precision::Single => NumericClass::Single,
    Precision::Double => NumericClass::Double,
  };

  let mut blocks = Blocks::new();

  for (index, (row, &kinds)) in nodes.iter().zip(l2.kinds()).enumerate() {
    let pattern = patterns.get(row[node::PATH] as usize).map(String::as_str);

    let (block, stream, channels) = match pattern {
      Some(RAW_DATA) => (Block::Sentence(row[node::SENTENCE] as usize), Stream::Eeg, EEG_CHANNELS),
      Some(cell @ (RAW_EEG | RAW_ET)) => {
        // The cell item's parent is the `rawEEG`/`rawET` cell, a field value of word element `w`.
        let cell_row = nodes
          .get(row[node::PARENT] as usize)
          .ok_or_else(|| l2.layout(format!("the cell item at row {index} has no parent row")))?;

        let fixation = Block::Fixation(
          row[node::SENTENCE] as usize,
          cell_row[node::ELEMENT] as usize,
          row[node::ELEMENT] as usize,
        );

        if cell == RAW_EEG {
          (fixation, Stream::Eeg, EEG_CHANNELS)
        } else {
          (fixation, Stream::Gaze, ET_CHANNELS)
        }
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
      return Err(l2.layout(format!("two L2 nodes for {block:?} {stream:?}")));
    }
  }

  Ok((blocks, class))
}

/// The recipe of the stored check of a recording against the L2 artifact it was lowered from.
///
/// Both arguments are the artifacts' keys in the store. Which is which is part of the recipe's key.
///
/// # Examples
///
/// ```
/// use the_data::zuco::{CHECK_KIND, check_recipe};
/// use the_store::Key;
///
/// let (recording, l2) = (Key::from(blake3::hash(b"a recording")), Key::from(blake3::hash(b"its L2")));
/// let recipe = check_recipe(recording, l2);
/// assert_eq!((recipe.kind.as_str(), recipe.inputs.as_slice()), (CHECK_KIND, &[recording, l2][..]));
/// assert_ne!(recipe.key(), check_recipe(l2, recording).key(), "which input is which is part of the key");
/// ```
#[must_use]
pub fn check_recipe(recording: Key, l2: Key) -> Recipe {
  Recipe::new(CHECK_KIND, producer!("the-data/zuco-ir-check", CHECK_VERSION))
    .input(recording)
    .input(l2)
}

/// The [`Tally`] of `recording` against `l2`, two artifacts of `store`: from the store when it holds one, else
/// computed with [`check_recording`] and stored.
///
/// The [`Outcome`] says which: [`Outcome::Created`] for a tally computed now, anything else for a stored one. A
/// cancelled check stores nothing.
///
/// # Errors
///
/// As [`check_recording`], [`L2File::open`] and [`Recording::open`]; [`IngestError::Store`] if the store cannot keep
/// or return the check, and [`IngestError::Io`] or [`IngestError::Json`] if the stored tally cannot be read.
///
/// # Examples
///
/// The first call compares and stores; the second reads the stored verdict:
///
/// ```
/// use the_data::zuco::checked;
/// use the_data::zuco::testing::{one_sentence, results_file};
/// use the_data::zuco1::ZUCO1;
/// use the_ingest::Options;
/// use the_store::{Cancel, Outcome, Store};
///
/// let work = tempfile::tempdir()?;
/// let source = work.path().join("source");
/// std::fs::create_dir_all(&source)?;
/// std::fs::write(source.join("resultsZAB_NR.mat"), results_file(&ZUCO1, &one_sentence("Hello there", 2))?)?;
///
/// // The engine parses the file into L2 and lowers it into a recording, both kept in the store.
/// let store = Store::open(work.path().join("store"))?;
/// let built = the_ingest::build(&store, &ZUCO1, &source, &Options::default())?;
/// let l2 = store.get(&built.source.units[0].native.ok_or("no L2")?)?.ok_or("L2 is gone")?;
/// let recording = store.get(&built.units[0].recording)?.ok_or("the recording is gone")?;
///
/// let (tally, outcome) = checked(&store, &recording, &l2, &Cancel::new())?;
/// assert!(tally.passed() && outcome == Outcome::Created);
///
/// let (again, outcome) = checked(&store, &recording, &l2, &Cancel::new())?;
/// assert_eq!((again, outcome), (tally, Outcome::Hit));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn checked(
  store: &Store,
  recording: &Artifact,
  l2: &Artifact,
  cancel: &Cancel,
) -> Result<(Tally, Outcome), IngestError> {
  let recipe = check_recipe(recording.key(), l2.key());

  let (artifact, outcome) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
    let compared = Recording::open(&recording.dir)
      .map_err(IngestError::from)
      .and_then(|recording| check_recording(&recording, &L2File::open(&l2.dir)?, cancel));

    // The store tells a cancelled producer from a failed one by this error.
    let tally = compared.map_err(|error| -> BoxError {
      if error.is_cancelled() {
        Box::new(StoreError::Cancelled)
      } else {
        Box::new(error)
      }
    })?;

    let mut text = serde_json::to_vec_pretty(&tally)?;
    text.push(b'\n');
    fs::write(dir.join(CHECK_FILE), text)?;

    Ok(())
  })?;

  let path = artifact.dir.join(CHECK_FILE);
  let text = fs::read(&path).map_err(|source| IngestError::io(&path, source))?;
  let tally = serde_json::from_slice(&text).map_err(|source| IngestError::Json { path, source })?;

  Ok((tally, outcome))
}
