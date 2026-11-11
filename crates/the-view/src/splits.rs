//! Splits: which reading units (sentences, trials) train, validate, test or calibrate in each fold, for the
//! within-dataset protocols, with their promises checked from the data.
//!
//! Every protocol holds a subject out per fold, and two named training subjects validate (never the held-out one):
//!
//! - `Loso`: a fold per subject; it tests on the held-out subject's units and trains on the other subjects'.
//! - `LosoStimulus`: as `Loso`, testing only on a seeded share of the held-out subject's stimuli and training only on
//!   the others' units of the other stimuli, near-duplicates of a held-out stimulus left out too.
//! - `TransferTask`: a fold per (subject, training task); it tests on the held-out subject's units of every task and
//!   trains on the others' units of the training task. Its validators did the training task.
//! - `Enrollment`: as `Loso`, with a seeded share of the held-out subject's stimuli calibrating, never scored; the
//!   held-out subject's near-duplicates of a calibration stimulus are not scored either.
//!
//! What each fold promises, checked as it is built: no subject in two of train, validation and test (the held-out
//! subject only in test and calibration); validators drawn among subjects that keep units, both with validation
//! units, and train, validation and test (and calibration under `Enrollment`) non-empty, else the fold is skipped and
//! the reason kept; under `LosoStimulus`, no test stimulus in train or validation, nor one with an equal canonical
//! text or a near-duplicate there; under `Enrollment`, the same between calibration and test. Under `Loso`,
//! `TransferTask` and `Enrollment` a test stimulus is also read by training subjects, by design: those protocols hold
//! out a subject, not a stimulus.
//!
//! A unit qualifies when it has an extent in a neural stream; the rest are excluded and counted. Whether those
//! samples are finite is the masks' business, not the split's. Units are placed by subject and by their text's
//! content id, so held-out stimuli work for sentences and class labels alike. Content ids miss texts that differ only
//! slightly; such near-duplicates (see [`NEAR_DUPLICATE`]), and ids whose texts are equal once normalised, are held
//! out with their twin where a protocol holds stimuli out (one hop: a twin's own twins are not), and counted in each
//! transfer cell's [`Overlap`]. A subject without a qualifying unit has no fold; it is listed with the skipped ones.
//!
//! Two artifacts. The units of a (dataset, unit kind), built once and shared by every protocol, seed and share,
//! keyed by the tables they read (each recording's events, event texts and extents, and its subject, task and neural
//! streams):
//!
//! | File | Shape, dtype | What |
//! | --- | --- | --- |
//! | [`UNIT_ROWS`] | `(units, 2)` i64 | every unit, qualifying or not: recording, event; sorted |
//! | [`UNIT_COLUMNS`] | `(units, 4)` u32 | its subject, task, stimulus and whether it has neural samples |
//! | [`STIMULI`] | `(stimuli,)` u64 | the units' content ids, sorted: a stimulus is its row here |
//! | [`CLASSES`] | `(stimuli,)` u32 | each stimulus's canonical text, as a class: equal texts share one |
//! | [`NEAR_OFFSETS`], [`NEAR`] | `(stimuli + 1,)` i64, `(edges,)` u32 | each stimulus's near-duplicates |
//! | [`NAMES`] | JSON | subject and task names, by index |
//!
//! And one per (spec, units), keyed by the spec and the units' content, so a re-lowering that changes no unit leaves
//! it a hit. It holds each fold's plan, not its members, which are derived on first use in one pass on all cores:
//!
//! | File | Shape, dtype | What |
//! | --- | --- | --- |
//! | [`PLANS`] | `(folds, 4)` i64 | held-out subject, training task (-1 for none), the two validators |
//! | [`CHOSEN_OFFSETS`], [`CHOSEN`] | `(folds + 1,)` i64, `(chosen,)` u32 | each fold's held-out or calibration ids |
//! | [`FOLDS`] | JSON | one [`Fold`] per fold: who is held out and validates, counts, exclusions, overlaps |
//! | [`SKIPPED`] | JSON | one [`Skipped`] per fold that could not be built, with why |
//!
//! [`Fold`] counts cover every recording of the dataset; [`Splits::units`] reads the view's selected recordings only.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use the_ir::layout::{EVENT_TEXTS, EVENTS, EXTENTS, NO_TEXT, event, event_text, extent};
use the_ir::{ContentId, EventKind, IrError, Recording, StreamKind, TextTable, normalize};
use the_store::{Determinism, FileEntry, Key, Npy, NpyWriter, Outcome, Recipe, producer};
use unicode_normalization::UnicodeNormalization;

use crate::epochs::{at, code};
use crate::error::ViewError;
use crate::view::View;

/// The units table's file name.
pub const UNIT_ROWS: &str = "units.npy";

/// The unit columns' file name.
pub const UNIT_COLUMNS: &str = "unit_columns.npy";

/// The stimuli's file name.
pub const STIMULI: &str = "stimuli.npy";

/// The canonical classes' file name.
pub const CLASSES: &str = "classes.npy";

/// The near-duplicate neighbours' file name.
pub const NEAR: &str = "near.npy";

/// The near-duplicate offsets' file name.
pub const NEAR_OFFSETS: &str = "near_offsets.npy";

/// The subject and task names' file name.
pub const NAMES: &str = "names.json";

/// The fold plans' file name.
pub const PLANS: &str = "plans.npy";

/// The chosen stimuli's file name.
pub const CHOSEN: &str = "chosen.npy";

/// The chosen stimuli's offsets' file name.
pub const CHOSEN_OFFSETS: &str = "chosen_offsets.npy";

/// The folds' file name.
pub const FOLDS: &str = "folds.json";

/// The skipped folds' file name.
pub const SKIPPED: &str = "skipped.json";

// Closures hash no source code, so a change to what these write must bump them; `tests/splits.rs` pins output.
/// The split units producer's version.
pub const SPLIT_UNITS_VERSION: u32 = 1;

/// The splits producer's version.
pub const SPLITS_VERSION: u32 = 5;

// Sources hold sentences that differ only by a quote mark, a dash or an encoding artefact: disjoint by content id,
// yet the same stimulus. Four fifths of the words is a stated choice, not one fitted to any dataset.
/// The word-set Jaccard similarity, as (numerator, denominator), at which two stimuli are near-duplicates.
pub const NEAR_DUPLICATE: (usize, usize) = (4, 5);

// Templated stimuli (one carrier sentence, one slot) make every pair a near-duplicate: 20k such stimuli are 200M
// pairs. Past this the rule says nothing useful, so the build stops; at the bound the graph takes 12 B per pair.
/// The most near-duplicate pairs a units build keeps; beyond it the build fails, naming the count.
pub const MAX_NEAR_PAIRS: usize = 1 << 24;

// Natural texts give a few candidates per text; texts that all share their rarest words give quadratically many,
// most rejected. Memory stays flat (a list keeps only its pairs); time does not, so this bounds the time. On 10 cores,
// 300,000 texts over a 1,000-word vocabulary join in 18 s; a million are refused after 36 s.
/// The most candidate pairs a units build compares; beyond it the build fails, naming the count.
pub const MAX_NEAR_CANDIDATES: usize = 1 << 30;

/// Columns of the units table.
pub mod unit_row {
  /// The recording's position in the dataset index.
  pub const RECORDING: usize = 0;
  /// The unit event's row in that recording.
  pub const EVENT: usize = 1;
  /// The number of columns.
  pub const WIDTH: usize = 2;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["recording", "event"];
}

/// Columns of the unit columns table.
pub mod unit_column {
  /// The subject's index into the subject names, or [`NONE`] for an aggregate recording.
  pub const SUBJECT: usize = 0;
  /// The task's index into the task names.
  pub const TASK: usize = 1;
  /// The stimulus's row in the stimuli, or [`NONE`] for a unit without text.
  pub const STIMULUS: usize = 2;
  /// 1 if the unit has an extent in a neural stream, else 0.
  pub const NEURAL: usize = 3;
  /// The number of columns.
  pub const WIDTH: usize = 4;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["subject", "task", "stimulus", "neural"];
  /// No subject, or no stimulus.
  pub const NONE: u32 = u32::MAX;
}

use unit_column::NONE;

/// What a unit does in a fold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum Role {
  /// Trains the model.
  Train = 0,
  /// Selects the model: a named training subject's units.
  Validation = 1,
  /// Is scored: the held-out subject's units.
  Test = 2,
  /// Fits a label-free calibration: the held-out subject's units that are never scored.
  Calibration = 3,
}

impl Role {
  /// Every role, in order.
  pub const ALL: [Self; 4] = [Self::Train, Self::Validation, Self::Test, Self::Calibration];

  /// The role's slot in a fold's per-role counts.
  #[must_use]
  pub const fn index(self) -> usize {
    self as usize
  }

  /// The role's bit in a per-fold mask.
  const fn bit(self) -> u8 {
    1 << (self as u8)
  }
}

/// Why a unit has no role in a fold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Exclusion {
  /// Its recording is an aggregate, with no subject.
  Aggregate,
  /// It has no samples in a neural stream.
  NoNeural,
  /// It has no text, so it cannot be placed by stimulus.
  NoText,
  /// It is the held-out subject's, on a stimulus not held out.
  HeldOutOtherStimulus,
  /// It is the held-out subject's, on a near-duplicate of a calibration stimulus.
  NearCalibration,
  /// It is a training subject's, on another task than the training task.
  OtherTask,
  /// It is a training subject's, on a held-out stimulus.
  HeldOutStimulus,
  /// It is a training subject's, on a near-duplicate of a held-out stimulus.
  NearHeldOut,
}

impl Exclusion {
  /// Every reason, in order.
  const ALL: [Self; 8] = [
    Self::Aggregate,
    Self::NoNeural,
    Self::NoText,
    Self::HeldOutOtherStimulus,
    Self::NearCalibration,
    Self::OtherTask,
    Self::HeldOutStimulus,
    Self::NearHeldOut,
  ];

  /// The reason, as [`Fold::excluded`] names it.
  const fn name(self) -> &'static str {
    match self {
      Self::Aggregate => "aggregate recording: no subject",
      Self::NoNeural => "no neural samples",
      Self::NoText => "no text to place by stimulus",
      Self::HeldOutOtherStimulus => "held-out subject, stimulus not held out",
      Self::NearCalibration => "held-out subject, near-duplicate or equal text of a calibration stimulus",
      Self::OtherTask => "training subject, another task",
      Self::HeldOutStimulus => "training subject, held-out stimulus",
      Self::NearHeldOut => "training subject, near-duplicate or equal text of a held-out stimulus",
    }
  }

  /// Whether excluding by this reason counts a stimulus in [`Fold::near_duplicates`].
  const fn near(self) -> bool {
    matches!(self, Self::NearCalibration | Self::NearHeldOut)
  }
}

/// A within-dataset protocol.
///
/// ```
/// use the_view::Protocol;
///
/// let json = serde_json::to_string(&Protocol::LosoStimulus { percent: 20 })?;
/// assert_eq!(json, r#"{"loso_stimulus":{"percent":20}}"#);
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Protocol {
  /// Leave one subject out.
  Loso,
  /// Leave one subject out on held-out stimuli: `percent` of its stimuli, seeded, never seen in training by content
  /// id, nor as a near-duplicate.
  LosoStimulus {
    /// The share of the held-out subject's stimuli held out, in percent (1 to 99).
    percent: u8,
  },
  /// One model per task, scored on a held-out subject's units of every task.
  TransferTask,
  /// Leave one subject out, with `percent` of its stimuli, seeded, for a label-free calibration never scored.
  Enrollment {
    /// The share of the held-out subject's stimuli for calibration, in percent (1 to 99).
    percent: u8,
  },
}

impl Protocol {
  /// Whether units are placed by stimulus, so a unit without text has no place.
  const fn by_stimulus(self) -> bool {
    matches!(self, Self::LosoStimulus { .. } | Self::Enrollment { .. })
  }
}

/// A split view's spec. It is the view's parameters, so equal specs share their artifact.
///
/// ```
/// use the_ir::EventKind;
/// use the_view::{Protocol, Split};
///
/// let split = Split::new(Protocol::Loso, EventKind::Sentence).seed(7);
/// assert_eq!((split.protocol, split.unit, split.seed), (Protocol::Loso, EventKind::Sentence, 7));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Split {
  /// The protocol.
  pub protocol: Protocol,
  /// The reading unit's event kind: what a fold assigns a role to.
  pub unit: EventKind,
  /// The seed of every choice the protocol makes (validation subjects, held-out and calibration stimuli).
  pub seed: u64,
}

impl Split {
  /// A split of `unit` events under `protocol`, seed 0.
  ///
  /// # Arguments
  ///
  /// * `protocol` - the protocol.
  /// * `unit` - the reading unit's event kind.
  ///
  /// # Examples
  ///
  /// See [`Split`].
  #[must_use]
  pub fn new(protocol: Protocol, unit: EventKind) -> Self {
    Self {
      protocol,
      unit,
      seed: 0,
    }
  }

  /// The same split with another seed.
  ///
  /// # Arguments
  ///
  /// * `seed` - the seed.
  ///
  /// # Examples
  ///
  /// See [`Split`].
  #[must_use]
  pub fn seed(self, seed: u64) -> Self {
    Self { seed, ..self }
  }
}

// Python's parallax reported the same cell differently: exact matches by raw text (here by content id: NFC,
// whitespace collapsed, and the level); canonical texts by NFKC and full case folding (here NFKC and lower-casing, so
// `ß` stays `ß`); every subject's evaluated-task texts against every training-task text (here the held-out subject's
// qualifying test stimuli against the training and validation subjects'); and novelty from the exact and normalised
// counts alone (here near-duplicates also make a cell not novel).
/// How one evaluated task's test stimuli relate to what trained and validated, for [`Protocol::TransferTask`]: the
/// held-out subject's qualifying test stimuli against the qualifying stimuli of the training and validation subjects.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Overlap {
  /// Distinct test stimuli, by content id, also among the training and validation stimuli.
  pub exact: u64,
  /// Distinct canonical texts (NFKC, lower-cased) of test stimuli also among the training and validation stimuli'
  /// canonical texts. It counts texts where `exact` counts content ids, so two seen ids with one canonical text count
  /// twice there and once here.
  pub normalized: u64,
  /// Test stimuli whose canonical text is not among those, with a near-duplicate among the training and validation
  /// stimuli.
  pub near: u64,
  /// Whether this cell's test stimuli are never-seen: another task than the training one, and all three counts 0.
  pub novel: bool,
}

/// One fold: who is held out and who validates, what each role holds, and what was left out and why. Counts cover
/// every recording of the dataset.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fold {
  /// The held-out subject.
  pub held_out: String,
  /// The training task, for [`Protocol::TransferTask`].
  pub task: Option<String>,
  /// The two named training subjects that validate.
  pub validation: Vec<String>,
  /// The subjects that train.
  pub train: Vec<String>,
  /// Units per role, in [`Role`] order.
  pub units: [u64; 4],
  /// Distinct stimuli per role, in [`Role`] order; units without text are in `units` only.
  pub stimuli: [u64; 4],
  /// Units in no role, by reason.
  pub excluded: BTreeMap<String, u64>,
  /// Distinct stimuli whose units were left out as twins of the fold's chosen stimuli (near-duplicates, or other ids
  /// with an equal canonical text): training stimuli twinned with a held-out one ([`Protocol::LosoStimulus`]), the
  /// held-out subject's stimuli twinned with a calibration one ([`Protocol::Enrollment`]); 0 for the others.
  pub near_duplicates: u64,
  /// For [`Protocol::TransferTask`], per task the test units come from.
  pub overlap: BTreeMap<String, Overlap>,
}

/// A fold the protocol asks for that could not be built, and why: one per (subject, training task) cell, in subject
/// order, as the folds are.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Skipped {
  /// The held-out subject.
  pub held_out: String,
  /// The training task, for [`Protocol::TransferTask`].
  pub task: Option<String>,
  /// Why it could not be built.
  pub reason: String,
}

/// Subject and task names, by the indexes the unit columns hold.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Names {
  /// Subjects of the non-aggregate recordings, sorted.
  subjects: Vec<String>,
  /// Tasks of every recording, sorted.
  tasks: Vec<String>,
}

/// A seeded stream of 64-bit values (splitmix64): tiny, deterministic across platforms, and enough for shuffles.
#[derive(Debug, Clone)]
struct Seeded(u64);

impl Seeded {
  /// A stream for `seed`, mixed with `salt` so each fold and purpose draws its own.
  ///
  /// # Arguments
  ///
  /// * `seed` - the split's seed.
  /// * `salt` - what the draws are for (a subject, a purpose).
  fn new(seed: u64, salt: &str) -> Self {
    // FNV-1a of the salt: stable everywhere, and no hashing crate in this crate's closure.
    let salted = salt.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
      (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });

    Self(seed ^ salted)
  }

  /// The next value.
  fn next(&mut self) -> u64 {
    self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);

    let mut z = self.0;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);

    z ^ (z >> 31)
  }

  /// `items` shuffled (Fisher-Yates).
  ///
  /// # Arguments
  ///
  /// * `items` - what to shuffle.
  fn shuffled<T>(&mut self, mut items: Vec<T>) -> Vec<T> {
    for i in (1..items.len()).rev() {
      let j = usize::try_from(self.next() % (i as u64 + 1)).unwrap_or(0);
      items.swap(i, j);
    }

    items
  }
}

/// `percent` of `stimuli` (at least one, at most all but one; all of a single stimulus), chosen with a stream salted
/// by `salt`, sorted.
///
/// # Arguments
///
/// * `stimuli` - the subject's distinct stimuli, sorted.
/// * `percent` - the share to choose.
/// * `seed` - the split's seed.
/// * `salt` - what the choice is for, and whose.
fn share(stimuli: &[u32], percent: u8, seed: u64, salt: &str) -> Vec<u32> {
  let total = stimuli.len();

  let wanted = (total * usize::from(percent))
    .div_ceil(100)
    .clamp(1, total.saturating_sub(1).max(1));

  let mut chosen: Vec<u32> = Seeded::new(seed, salt)
    .shuffled(stimuli.to_vec())
    .into_iter()
    .take(wanted)
    .collect();

  chosen.sort_unstable();

  chosen
}

/// A text as compared across stimuli: normalised (NFC, whitespace collapsed), then NFKC, lower-cased.
///
/// # Arguments
///
/// * `text` - the text.
fn canonical(text: &str) -> String {
  normalize(text).nfkc().collect::<String>().to_lowercase()
}

/// The words of a canonical text (its alphanumeric runs), each once, sorted.
///
/// # Arguments
///
/// * `text` - a canonical text.
fn words(text: &str) -> Vec<&str> {
  let mut set: Vec<&str> = text
    .split(|c: char| !c.is_alphanumeric())
    .filter(|word| !word.is_empty())
    .collect();

  set.sort_unstable();
  set.dedup();

  set
}

/// Whether two word sets, as sorted ids, reach [`NEAR_DUPLICATE`] Jaccard similarity.
///
/// # Arguments
///
/// * `x`, `y` - sorted word ids.
fn near(x: &[u32], y: &[u32]) -> bool {
  let (mut i, mut j, mut shared) = (0, 0, 0);

  while i < x.len() && j < y.len() {
    match x[i].cmp(&y[j]) {
      std::cmp::Ordering::Less => i += 1,
      std::cmp::Ordering::Greater => j += 1,
      std::cmp::Ordering::Equal => (shared, i, j) = (shared + 1, i + 1, j + 1),
    }
  }

  let union = x.len() + y.len() - shared;
  let (numerator, denominator) = NEAR_DUPLICATE;

  union > 0 && denominator * shared >= numerator * union
}

// With threshold t = a/b, a set of n words is near only sets of ceil(t n) to floor(n / t) words, and shares a word
// with each among its first n - ceil(t n) + 1 (words ranked rarest first).
/// The fewest words a set needs to reach [`NEAR_DUPLICATE`] with a set of `n`.
///
/// # Arguments
///
/// * `n` - the other set's size.
fn least(n: usize) -> usize {
  (NEAR_DUPLICATE.0 * n).div_ceil(NEAR_DUPLICATE.1)
}

/// The most words a set may have to reach [`NEAR_DUPLICATE`] with a set of `n`.
///
/// # Arguments
///
/// * `n` - the other set's size.
fn most(n: usize) -> usize {
  n * NEAR_DUPLICATE.1 / NEAR_DUPLICATE.0
}

/// The prefix of a ranked word set that a near-duplicate must share a word with.
///
/// # Arguments
///
/// * `set` - word ids, sorted by rank.
fn prefix(set: &[u32]) -> &[u32] {
  &set[..(set.len() - least(set.len()) + 1).min(set.len())]
}

/// Each text's word set as sorted ids, words ranked rarest first (ties by the word), on all cores.
///
/// # Arguments
///
/// * `texts` - canonical texts.
fn ranked_sets(texts: &[String]) -> (Vec<Vec<u32>>, usize) {
  let words: Vec<Vec<&str>> = texts.par_iter().map(|text| words(text)).collect();

  let frequency: HashMap<&str, u32> = words
    .par_iter()
    .fold(HashMap::new, |mut counts: HashMap<&str, u32>, set| {
      for &word in set {
        *counts.entry(word).or_default() += 1;
      }

      counts
    })
    .reduce(HashMap::new, |mut a, b| {
      for (word, n) in b {
        *a.entry(word).or_default() += n;
      }

      a
    });

  let mut ranked: Vec<(&str, u32)> = frequency.into_iter().collect();
  ranked.par_sort_unstable_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(b.0)));

  let rank: HashMap<&str, u32> = ranked
    .iter()
    .enumerate()
    .map(|(r, &(word, _))| (word, u32::try_from(r).unwrap_or(u32::MAX)))
    .collect();

  let vocabulary = ranked.len();
  drop(ranked);

  let sets = words
    .into_par_iter()
    .map(|set| {
      let mut ids: Vec<u32> = set.iter().map(|word| rank[word]).collect();
      ids.sort_unstable();

      ids
    })
    .collect();

  (sets, vocabulary)
}

// An all-pairs similarity join: words ranked rarest first, so two sets reaching the threshold share a word among
// their short prefixes; candidates also pass a size filter. Each set is joined only against the sets after it (a
// posting list is read from past it), on all cores, so a pair is found once.
/// The near-duplicate graph among `texts`, as offsets and neighbours (CSR, each list sorted).
///
/// # Arguments
///
/// * `texts` - canonical texts, one per stimulus.
///
/// # Errors
///
/// [`ViewError::Request`] if more than [`MAX_NEAR_CANDIDATES`] pairs are compared or [`MAX_NEAR_PAIRS`] are
/// near-duplicates.
fn near_graph(texts: &[String]) -> Result<(Vec<i64>, Vec<u32>), ViewError> {
  let (sets, vocabulary) = ranked_sets(texts);
  // Postings flat, one run per word (a vector per word costs more than its contents in a large vocabulary).
  let mut starts = vec![0_usize; vocabulary + 1];

  for set in &sets {
    for &word in prefix(set) {
      starts[word as usize + 1] += 1;
    }
  }

  for i in 1..starts.len() {
    starts[i] += starts[i - 1];
  }

  let mut next = starts.clone();
  let mut posted = vec![0_u32; starts[vocabulary]];

  for (index, set) in sets.iter().enumerate() {
    let index = u32::try_from(index).unwrap_or(u32::MAX);

    for &word in prefix(set) {
      posted[next[word as usize]] = index;
      next[word as usize] += 1;
    }
  }

  drop(next);

  let postings = |word: u32| &posted[starts[word as usize]..starts[word as usize + 1]];

  let (found, compared) = (AtomicUsize::new(0), AtomicUsize::new(0));
  let sets = &sets;

  let lists = (0..sets.len())
    .into_par_iter()
    .map(|a| {
      let n = sets[a].len();
      let mut candidates: Vec<u32> = Vec::new();

      for &word in prefix(&sets[a]) {
        let list = postings(word);
        let after = list.partition_point(|&b| b as usize <= a);

        candidates.extend(
          list[after..]
            .iter()
            .copied()
            .filter(|&b| (least(n)..=most(n)).contains(&sets[b as usize].len())),
        );
      }

      candidates.sort_unstable();
      candidates.dedup();

      if compared.fetch_add(candidates.len(), Ordering::Relaxed) + candidates.len() > MAX_NEAR_CANDIDATES {
        return Err(format!(
          "more than {MAX_NEAR_CANDIDATES} near-duplicate candidates among {} stimuli: too many texts share their \
           rarest words for the join to finish in bounded time",
          texts.len()
        ));
      }

      candidates.retain(|&b| near(&sets[a], &sets[b as usize]));
      // A list keeps its capacity: without this, the lists hold every candidate rather than every pair.
      candidates.shrink_to_fit();

      if found.fetch_add(candidates.len(), Ordering::Relaxed) + candidates.len() > MAX_NEAR_PAIRS {
        return Err(format!(
          "more than {MAX_NEAR_PAIRS} near-duplicate pairs among {} stimuli: texts this alike (templated stimuli) \
           make the word-set rule meaningless",
          texts.len()
        ));
      }

      Ok(candidates)
    })
    .collect::<Result<Vec<Vec<u32>>, String>>()
    .map_err(ViewError::Request)?;

  // Each pair is (a, b) with a < b, found in a's list, b ascending: filling a's slots in order of a puts every
  // stimulus's earlier neighbours (from their lists) before its later ones (its own), so each list comes out sorted.
  let mut offsets = vec![0_i64; texts.len() + 1];

  for (a, bs) in lists.iter().enumerate() {
    offsets[a + 1] += code(bs.len());

    for &b in bs {
      offsets[b as usize + 1] += 1;
    }
  }

  for i in 1..offsets.len() {
    offsets[i] += offsets[i - 1];
  }

  let mut next: Vec<usize> = offsets.iter().map(|&o| at(o)).collect();
  let mut neighbours = vec![0_u32; next[texts.len()]];

  for (a, bs) in lists.into_iter().enumerate() {
    let from = u32::try_from(a).unwrap_or(NONE);

    for b in bs {
      neighbours[next[b as usize]] = from;
      next[b as usize] += 1;
      neighbours[next[a]] = b;
      next[a] += 1;
    }
  }

  Ok((offsets, neighbours))
}

/// One unit while the units are gathered: its row, subject, task, content id and whether it has neural samples.
type Gathered = ([i64; unit_row::WIDTH], u32, u32, u64, bool);

/// Every unit of kind `unit` in `recordings`, per recording in (recording, event) order, with the subject and task
/// names; on all cores.
///
/// # Arguments
///
/// * `recordings` - every recording of the dataset index, opened, in index order.
/// * `unit` - the unit kind.
///
/// # Errors
///
/// [`ViewError::Ir`] if a table does not read.
fn gather(recordings: &[Arc<Recording>], unit: EventKind) -> Result<(Vec<Vec<Gathered>>, Names), ViewError> {
  let sorted = |names: BTreeSet<String>| names.into_iter().collect::<Vec<_>>();

  let names = Names {
    subjects: sorted(
      recordings
        .iter()
        .filter(|r| !r.meta().id.aggregate)
        .map(|r| r.meta().id.subject.clone())
        .collect(),
    ),
    tasks: sorted(recordings.iter().map(|r| r.meta().id.task.clone()).collect()),
  };

  let index_of = |list: &[String], name: &String| {
    list
      .binary_search(name)
      .ok()
      .and_then(|i| u32::try_from(i).ok())
      .unwrap_or(NONE)
  };

  let per_recording = recordings
    .par_iter()
    .enumerate()
    .map(|(position, recording)| -> Result<Vec<Gathered>, ViewError> {
      let id = &recording.meta().id;

      let subject = if id.aggregate {
        NONE
      } else {
        index_of(&names.subjects, &id.subject)
      };

      let task = index_of(&names.tasks, &id.task);

      let neural_streams: Vec<i64> = recording
        .streams()
        .iter()
        .enumerate()
        .filter(|(_, stream)| stream.meta.kind == StreamKind::Neural)
        .map(|(index, _)| code(index))
        .collect();

      let (events, texts) = (recording.events()?, recording.event_texts()?);
      let mut neural = vec![false; events.len()];

      for row in recording.extents()? {
        if neural_streams.contains(&row[extent::STREAM]) {
          neural[at(row[extent::EVENT])] = true;
        }
      }

      Ok(
        events
          .iter()
          .zip(texts)
          .enumerate()
          .filter(|(_, (columns, _))| columns[event::KIND] == unit.code())
          .map(|(row, (_, text))| {
            (
              [code(position), code(row)],
              subject,
              task,
              text[event_text::TEXT],
              neural[row],
            )
          })
          .collect(),
      )
    })
    .collect::<Result<Vec<_>, _>>()?;

  Ok((per_recording, names))
}

/// Writes the units of kind `unit` over every recording into `dir`: rows, columns, stimuli, their canonical classes
/// and near-duplicate graph, and the names.
///
/// # Arguments
///
/// * `recordings` - every recording of the dataset index, opened, in index order.
/// * `unit` - the unit kind.
/// * `texts` - the dataset's texts.
/// * `dir` - an empty directory (a store producer's staging directory).
///
/// # Errors
///
/// [`ViewError::Ir`] if a table does not read or a unit's text is not in the dataset's texts, [`near_graph`]'s, and
/// [`ViewError::Store`] if a file cannot be written.
fn write_units(
  recordings: &[Arc<Recording>],
  unit: EventKind,
  texts: &TextTable,
  dir: &Path,
) -> Result<Vec<FileEntry>, ViewError> {
  let (gathered, names) = gather(recordings, unit)?;

  let mut stimuli: Vec<u64> = gathered
    .par_iter()
    .flat_map_iter(|recording| recording.iter().map(|g| g.3))
    .filter(|&text| text != NO_TEXT)
    .collect();

  stimuli.par_sort_unstable();
  stimuli.dedup();

  let canonical = stimuli
    .par_iter()
    .map(|&id| {
      texts
        .get(ContentId(id))
        .map(|(_, text)| canonical(text))
        .ok_or_else(|| {
          ViewError::Ir(IrError::invalid(
            dir,
            format!("content id {id:016x} is not in the dataset's texts"),
          ))
        })
    })
    .collect::<Result<Vec<String>, _>>()?;

  let mut by_text: Vec<u32> = (0..u32::try_from(stimuli.len()).unwrap_or(u32::MAX)).collect();
  by_text.par_sort_unstable_by(|&a, &b| canonical[a as usize].cmp(&canonical[b as usize]));

  let mut classes = vec![0_u32; stimuli.len()];
  let mut class = 0_u32;

  for pair in by_text.windows(2) {
    if canonical[pair[0] as usize] != canonical[pair[1] as usize] {
      class += 1;
    }

    classes[pair[1] as usize] = class;
  }

  let (near_offsets, near) = near_graph(&canonical)?;

  let rows: Vec<[i64; unit_row::WIDTH]> = gathered
    .par_iter()
    .flat_map_iter(|recording| recording.iter().map(|g| g.0))
    .collect();

  let columns: Vec<[u32; unit_column::WIDTH]> = gathered
    .par_iter()
    .flat_map_iter(|recording| recording.iter())
    .map(|&(_, subject, task, text, neural)| {
      let stimulus = if text == NO_TEXT {
        NONE
      } else {
        stimuli
          .binary_search(&text)
          .ok()
          .and_then(|s| u32::try_from(s).ok())
          .unwrap_or(NONE)
      };

      [subject, task, stimulus, u32::from(neural)]
    })
    .collect();

  let shape = |n: usize, width: usize| [n as u64, width as u64];

  let entries = vec![
    NpyWriter::write_array(dir, UNIT_ROWS, &shape(rows.len(), unit_row::WIDTH), rows.as_flattened())?,
    NpyWriter::write_array(
      dir,
      UNIT_COLUMNS,
      &shape(columns.len(), unit_column::WIDTH),
      columns.as_flattened(),
    )?,
    NpyWriter::write_array(dir, STIMULI, &[stimuli.len() as u64], &stimuli)?,
    NpyWriter::write_array(dir, CLASSES, &[classes.len() as u64], &classes)?,
    NpyWriter::write_array(dir, NEAR_OFFSETS, &[near_offsets.len() as u64], &near_offsets)?,
    NpyWriter::write_array(dir, NEAR, &[near.len() as u64], &near)?,
  ];

  write_json(dir, NAMES, &names)?;

  Ok(entries)
}

/// Writes `value` as pretty JSON to `dir/name`.
///
/// # Arguments
///
/// * `dir` - the directory.
/// * `name` - the file name.
/// * `value` - what to write.
///
/// # Errors
///
/// [`ViewError::Ir`] if it cannot be serialised or written.
fn write_json<T: Serialize>(dir: &Path, name: &str, value: &T) -> Result<(), ViewError> {
  let path = dir.join(name);

  let json = serde_json::to_vec_pretty(value).map_err(|source| IrError::Json {
    path: path.clone(),
    source,
  })?;

  std::fs::write(&path, json).map_err(|source| IrError::io(&path, source))?;

  Ok(())
}

/// Reads `dir/name` as JSON.
///
/// # Arguments
///
/// * `dir` - the directory.
/// * `name` - the file name.
///
/// # Errors
///
/// [`ViewError::Ir`] if it cannot be read or parsed.
fn read_json<T: for<'de> Deserialize<'de>>(dir: &Path, name: &str) -> Result<T, ViewError> {
  let path = dir.join(name);
  let text = std::fs::read(&path).map_err(|source| IrError::io(&path, source))?;

  Ok(serde_json::from_slice(&text).map_err(|source| IrError::Json { path, source })?)
}

/// The units of a (dataset, unit kind), mapped from their artifact.
#[derive(Debug)]
pub(crate) struct UnitTable {
  /// The artifact's content hash: what a split is keyed on.
  output: Key,
  /// The units table.
  rows: Npy,
  /// The unit columns.
  columns: Npy,
  /// The stimuli's canonical classes.
  classes: Npy,
  /// The near-duplicate offsets.
  near_offsets: Npy,
  /// The near-duplicate neighbours.
  near: Npy,
  /// How many stimuli there are.
  stimuli: usize,
  /// Subject and task names.
  names: Names,
  /// The qualifying units and other units' exclusions, once computed, for protocols that place by stimulus (1) or
  /// not (0).
  qualified: Mutex<[Option<Arc<Qualified>>; 2]>,
}

/// The units a protocol can place, in order, and how many of the rest each reason excludes.
type Qualified = (Vec<u32>, [u64; Exclusion::ALL.len()]);

impl UnitTable {
  /// Maps the units artifact in `dir` and checks, on all cores, what the folds rely on: shapes; rows sorted, naming
  /// recordings that exist; every column within its names, stimuli or flag; stimuli sorted; the graph's offsets
  /// rising to its length and naming stimuli.
  ///
  /// # Arguments
  ///
  /// * `dir` - the artifact's directory.
  /// * `output` - its content hash.
  /// * `recordings` - how many recordings the dataset index has.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] naming the broken invariant, [`ViewError::Store`] if a table has the wrong dtype.
  fn open(dir: &Path, output: Key, recordings: usize) -> Result<Self, ViewError> {
    let stimuli_ids = Npy::open(dir.join(STIMULI))?;

    let table = Self {
      output,
      rows: Npy::open(dir.join(UNIT_ROWS))?,
      columns: Npy::open(dir.join(UNIT_COLUMNS))?,
      classes: Npy::open(dir.join(CLASSES))?,
      near_offsets: Npy::open(dir.join(NEAR_OFFSETS))?,
      near: Npy::open(dir.join(NEAR))?,
      stimuli: stimuli_ids.as_slice::<u64>()?.len(),
      names: read_json(dir, NAMES)?,
      qualified: Mutex::new([None, None]),
    };

    let invalid = |reason: String| ViewError::Ir(IrError::invalid(dir, reason));
    table.rows.as_slice::<i64>()?;
    table.columns.as_slice::<u32>()?;

    let (classes, offsets, near) = (
      table.classes.as_slice::<u32>()?,
      table.near_offsets.as_slice::<i64>()?,
      table.near.as_slice::<u32>()?,
    );

    let shaped = |npy: &Npy, width: usize| npy.shape().len() == 2 && npy.shape()[1] == width as u64;

    if !(shaped(&table.rows, unit_row::WIDTH)
      && shaped(&table.columns, unit_column::WIDTH)
      && table.rows.shape()[0] == table.columns.shape()[0]
      && classes.len() == table.stimuli
      && offsets.len() == table.stimuli + 1)
    {
      return Err(invalid("the units' tables disagree in shape".into()));
    }

    let (rows, columns, ids) = (table.rows(), table.columns(), stimuli_ids.as_slice::<u64>()?);
    let (subjects, tasks, stimuli) = (table.names.subjects.len(), table.names.tasks.len(), table.stimuli);

    let rows_ok = rows.par_windows(2).all(|pair| pair[0] < pair[1])
      && rows.par_iter().all(|row| at(row[unit_row::RECORDING]) < recordings);

    let columns_ok = columns.par_iter().all(|c| {
      (c[unit_column::SUBJECT] == NONE || (c[unit_column::SUBJECT] as usize) < subjects)
        && (c[unit_column::TASK] as usize) < tasks
        && (c[unit_column::STIMULUS] == NONE || (c[unit_column::STIMULUS] as usize) < stimuli)
        && c[unit_column::NEURAL] <= 1
    });

    let stimuli_ok =
      ids.par_windows(2).all(|pair| pair[0] < pair[1]) && classes.par_iter().all(|&c| (c as usize) < stimuli.max(1));

    let graph_ok = offsets.first() == Some(&0)
      && offsets.last().is_some_and(|&end| at(end) == near.len())
      && offsets.par_windows(2).all(|pair| pair[0] <= pair[1])
      && near.par_iter().all(|&s| (s as usize) < stimuli);

    if !(rows_ok && columns_ok && stimuli_ok && graph_ok) {
      return Err(invalid(format!(
        "units sorted and named {rows_ok}, columns in range {columns_ok}, stimuli sorted {stimuli_ok}, near-duplicate \
         graph sound {graph_ok}"
      )));
    }

    Ok(table)
  }

  /// Every unit's row.
  fn rows(&self) -> &[[i64; unit_row::WIDTH]] {
    self.rows.as_slice::<i64>().map_or(&[], |values| values.as_chunks().0)
  }

  /// Every unit's columns.
  fn columns(&self) -> &[[u32; unit_column::WIDTH]] {
    self
      .columns
      .as_slice::<u32>()
      .map_or(&[], |values| values.as_chunks().0)
  }

  /// Each stimulus's canonical class.
  fn classes(&self) -> &[u32] {
    self.classes.as_slice::<u32>().unwrap_or(&[])
  }

  /// Stimulus `s`'s near-duplicates.
  ///
  /// # Arguments
  ///
  /// * `s` - a stimulus.
  fn neighbours(&self, s: u32) -> &[u32] {
    let (Ok(offsets), Ok(near)) = (self.near_offsets.as_slice::<i64>(), self.near.as_slice::<u32>()) else {
      return &[];
    };

    let s = s as usize;

    match (offsets.get(s), offsets.get(s + 1)) {
      (Some(&start), Some(&end)) => near.get(at(start)..at(end)).unwrap_or(&[]),
      _ => &[],
    }
  }

  /// The units `protocol` can place at all (a subject, neural samples, and a text where it places by stimulus), in
  /// order, and how many of the rest each reason excludes: computed once per table for each kind of protocol.
  ///
  /// # Arguments
  ///
  /// * `protocol` - the protocol.
  fn qualifying(&self, protocol: Protocol) -> Arc<Qualified> {
    let slot = usize::from(protocol.by_stimulus());

    if let Some(kept) = &self.qualified.lock().unwrap_or_else(PoisonError::into_inner)[slot] {
      return Arc::clone(kept);
    }

    // Computed without the lock (it is parallel); the first kept wins.
    let computed = Arc::new(self.qualify(protocol));
    let mut held = self.qualified.lock().unwrap_or_else(PoisonError::into_inner);

    Arc::clone(held[slot].get_or_insert(computed))
  }

  /// [`UnitTable::qualifying`], computed on all cores.
  ///
  /// # Arguments
  ///
  /// * `protocol` - the protocol.
  fn qualify(&self, protocol: Protocol) -> Qualified {
    let reason = |c: &[u32; unit_column::WIDTH]| {
      if c[unit_column::SUBJECT] == NONE {
        Some(Exclusion::Aggregate)
      } else if c[unit_column::NEURAL] == 0 {
        Some(Exclusion::NoNeural)
      } else if protocol.by_stimulus() && c[unit_column::STIMULUS] == NONE {
        Some(Exclusion::NoText)
      } else {
        None
      }
    };

    let columns = self.columns();

    let units = (0..columns.len())
      .into_par_iter()
      .filter(|&u| reason(&columns[u]).is_none())
      .filter_map(|u| u32::try_from(u).ok())
      .collect();

    let excluded = columns
      .par_iter()
      .filter_map(reason)
      .fold(
        || [0_u64; Exclusion::ALL.len()],
        |mut counts, why| {
          counts[why as usize] += 1;
          counts
        },
      )
      .reduce(
        || [0_u64; Exclusion::ALL.len()],
        |mut a, b| {
          for (x, y) in a.iter_mut().zip(b) {
            *x += y;
          }

          a
        },
      );

    (units, excluded)
  }
}

/// What one fold's roles come from.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Plan {
  /// The held-out subject's index.
  held_out: u32,
  /// The training task's index, or [`NONE`].
  task: u32,
  /// The two validation subjects' indexes.
  validation: [u32; 2],
  /// The held-out ([`Protocol::LosoStimulus`]) or calibration ([`Protocol::Enrollment`]) stimuli, sorted.
  chosen: Vec<u32>,
}

// One hop, not transitive: a stimulus near a near-duplicate of a chosen one is not marked. That is what the promise
// needs (no stimulus on the other side is near a chosen one), and a chain would grow with the threshold's noise.
/// A fold's stimuli as flags: chosen, and the others that share a chosen one's canonical text or are its
/// near-duplicates.
struct Marks {
  /// Whether each stimulus is chosen.
  chosen: Vec<bool>,
  /// Whether each stimulus shares a chosen one's canonical text or is its near-duplicate, and is not chosen.
  near: Vec<bool>,
}

impl Marks {
  /// The marks of `chosen` over `table`'s stimuli; empty when none is chosen.
  ///
  /// # Arguments
  ///
  /// * `chosen` - the chosen stimuli.
  /// * `table` - the units.
  fn new(chosen: &[u32], table: &UnitTable) -> Self {
    if chosen.is_empty() {
      return Self {
        chosen: Vec::new(),
        near: Vec::new(),
      };
    }

    let classes = table.classes();
    let (mut flags, mut chosen_class) = (vec![false; table.stimuli], vec![false; table.stimuli]);

    for &s in chosen {
      flags[s as usize] = true;
      chosen_class[classes[s as usize] as usize] = true;
    }

    let mut near: Vec<bool> = (0..table.stimuli)
      .into_par_iter()
      .map(|s| !flags[s] && chosen_class[classes[s] as usize])
      .collect();

    for &s in chosen {
      for &n in table.neighbours(s) {
        near[n as usize] |= !flags[n as usize];
      }
    }

    Self { chosen: flags, near }
  }

  /// Whether stimulus `s` is chosen.
  ///
  /// # Arguments
  ///
  /// * `s` - a stimulus, or [`NONE`].
  fn chosen(&self, s: u32) -> bool {
    self.chosen.get(s as usize).copied().unwrap_or(false)
  }

  /// Whether stimulus `s` is a near-duplicate of a chosen one.
  ///
  /// # Arguments
  ///
  /// * `s` - a stimulus, or [`NONE`].
  fn near(&self, s: u32) -> bool {
    self.near.get(s as usize).copied().unwrap_or(false)
  }
}

/// A qualifying unit's role in a fold, or why it has none.
///
/// # Arguments
///
/// * `columns` - the unit's columns.
/// * `plan` - the fold.
/// * `marks` - the fold's stimuli.
/// * `protocol` - the protocol.
fn role(
  columns: &[u32; unit_column::WIDTH],
  plan: &Plan,
  marks: &Marks,
  protocol: Protocol,
) -> Result<Role, Exclusion> {
  let (subject, stimulus) = (columns[unit_column::SUBJECT], columns[unit_column::STIMULUS]);

  if subject == plan.held_out {
    return match protocol {
      Protocol::LosoStimulus { .. } if !marks.chosen(stimulus) => Err(Exclusion::HeldOutOtherStimulus),
      Protocol::Enrollment { .. } if marks.chosen(stimulus) => Ok(Role::Calibration),
      Protocol::Enrollment { .. } if marks.near(stimulus) => Err(Exclusion::NearCalibration),
      _ => Ok(Role::Test),
    };
  }

  if plan.task != NONE && plan.task != columns[unit_column::TASK] {
    return Err(Exclusion::OtherTask);
  }

  if matches!(protocol, Protocol::LosoStimulus { .. }) {
    if marks.chosen(stimulus) {
      return Err(Exclusion::HeldOutStimulus);
    }

    if marks.near(stimulus) {
      return Err(Exclusion::NearHeldOut);
    }
  }

  Ok(if plan.validation.contains(&subject) {
    Role::Validation
  } else {
    Role::Train
  })
}

/// The fold `plan` describes: its [`Fold`], or a [`Skipped`] when a role it needs is empty; on one core (folds run
/// in parallel), reading only qualifying units and flags per subject and stimulus.
///
/// # Arguments
///
/// * `plan` - what the fold holds out.
/// * `split` - the spec.
/// * `table` - the units.
/// * `qualifying` - the units the protocol can place, and the other units' exclusions.
///
/// # Errors
///
/// [`ViewError::Request`] naming a broken promise; [`role`] keeps them, so this guards it against a change.
fn fold(
  plan: &Plan,
  split: &Split,
  table: &UnitTable,
  qualifying: &(Vec<u32>, [u64; Exclusion::ALL.len()]),
) -> Result<Result<Fold, Skipped>, ViewError> {
  let (columns, names, classes) = (table.columns(), &table.names, table.classes());
  let marks = Marks::new(&plan.chosen, table);
  let mut units = [0_u64; 4];
  let mut excluded = qualifying.1;
  let mut subject_roles = vec![0_u8; names.subjects.len()];
  let mut stimulus_roles = vec![0_u8; table.stimuli];
  let mut near_left = vec![false; if plan.chosen.is_empty() { 0 } else { table.stimuli }];
  let transfer = split.protocol == Protocol::TransferTask;
  let mut test_by_task = vec![vec![false; table.stimuli]; if transfer { names.tasks.len() } else { 0 }];

  for &u in &qualifying.0 {
    let c = &columns[u as usize];
    let (subject, stimulus) = (c[unit_column::SUBJECT] as usize, c[unit_column::STIMULUS]);

    match role(c, plan, &marks, split.protocol) {
      Ok(role) => {
        units[role.index()] += 1;
        subject_roles[subject] |= role.bit();

        if stimulus != NONE {
          stimulus_roles[stimulus as usize] |= role.bit();

          if transfer && role == Role::Test {
            test_by_task[c[unit_column::TASK] as usize][stimulus as usize] = true;
          }
        }
      }
      Err(reason) => {
        excluded[reason as usize] += 1;

        if reason.near() {
          near_left[stimulus as usize] = true;
        }
      }
    }
  }

  let name = |s: u32| names.subjects[s as usize].clone();
  let task = (plan.task != NONE).then(|| names.tasks[plan.task as usize].clone());

  if let Some(reason) = unusable(split.protocol, plan, &units, &subject_roles, names) {
    return Ok(Err(Skipped {
      held_out: name(plan.held_out),
      task,
      reason,
    }));
  }

  let (train, validation, test, calibration) = (
    Role::Train.bit(),
    Role::Validation.bit(),
    Role::Test.bit(),
    Role::Calibration.bit(),
  );

  let crossed = subject_roles.iter().enumerate().any(|(s, &roles)| {
    let held_out = s == plan.held_out as usize;

    (roles & (train | validation | test)).count_ones() > 1
      || (held_out && roles & (train | validation) != 0)
      || (!held_out && roles & (test | calibration) != 0)
  });

  let leaked = matches!(split.protocol, Protocol::LosoStimulus { .. })
    && stimulus_roles
      .par_iter()
      .any(|&r| r & test != 0 && r & (train | validation) != 0);

  let mixed = stimulus_roles.iter().any(|&r| r & test != 0 && r & calibration != 0);

  let near = match split.protocol {
    Protocol::LosoStimulus { .. } => near_across(table, &stimulus_roles, test, train | validation),
    Protocol::Enrollment { .. } => near_across(table, &stimulus_roles, calibration, test),
    Protocol::Loso | Protocol::TransferTask => false,
  };

  if crossed || leaked || mixed || near {
    return Err(ViewError::Request(format!(
      "fold of {} breaks its protocol: subjects crossed {crossed}, test stimuli seen in training {leaked}, calibration \
       and test share stimuli {mixed}, a near-duplicate or an equal text across the divide {near}",
      name(plan.held_out)
    )));
  }

  let overlap = if transfer {
    overlaps(&test_by_task, &stimulus_roles, classes, table, plan.task)
  } else {
    BTreeMap::new()
  };

  Ok(Ok(Fold {
    held_out: name(plan.held_out),
    task,
    validation: plan.validation.iter().map(|&s| name(s)).collect(),
    train: (0..names.subjects.len())
      .filter(|&s| subject_roles[s] & train != 0)
      .map(|s| names.subjects[s].clone())
      .collect(),
    units,
    stimuli: Role::ALL.map(|role| stimulus_roles.iter().filter(|&&r| r & role.bit() != 0).count() as u64),
    excluded: Exclusion::ALL
      .iter()
      .zip(excluded)
      .filter(|&(_, n)| n > 0)
      .map(|(reason, n)| (reason.name().to_owned(), n))
      .collect(),
    near_duplicates: near_left.iter().filter(|&&n| n).count() as u64,
    overlap,
  }))
}

/// Whether a stimulus in a `side` role shares its canonical text with, or is a near-duplicate of, a stimulus in an
/// `other` role; on all cores.
///
/// # Arguments
///
/// * `table` - the units.
/// * `stimulus_roles` - per stimulus, its roles' bits.
/// * `side`, `other` - role bits that must stay apart.
fn near_across(table: &UnitTable, stimulus_roles: &[u8], side: u8, other: u8) -> bool {
  let classes = table.classes();
  let mut class_roles = vec![0_u8; stimulus_roles.len()];

  for (s, &roles) in stimulus_roles.iter().enumerate() {
    class_roles[classes[s] as usize] |= roles;
  }

  (0..stimulus_roles.len()).into_par_iter().any(|s| {
    stimulus_roles[s] & side != 0
      && (class_roles[classes[s] as usize] & other != 0
        || table
          .neighbours(u32::try_from(s).unwrap_or(NONE))
          .iter()
          .any(|&n| stimulus_roles[n as usize] & other != 0))
  })
}

/// Why a fold cannot be used: a role it needs holds no unit, or a validator validates nothing; `None` when it can.
///
/// # Arguments
///
/// * `protocol` - the protocol.
/// * `plan` - the fold.
/// * `units` - its units per role.
/// * `subject_roles` - per subject, its roles' bits.
/// * `names` - subject names.
fn unusable(protocol: Protocol, plan: &Plan, units: &[u64; 4], subject_roles: &[u8], names: &Names) -> Option<String> {
  let needed: &[Role] = if matches!(protocol, Protocol::Enrollment { .. }) {
    &Role::ALL
  } else {
    &[Role::Train, Role::Validation, Role::Test]
  };

  let empty: Vec<&str> = needed
    .iter()
    .filter(|role| units[role.index()] == 0)
    .map(|role| match role {
      Role::Train => "train",
      Role::Validation => "validate",
      Role::Test => "test",
      Role::Calibration => "calibrate",
    })
    .collect();

  if !empty.is_empty() {
    return Some(format!("no units to {}", empty.join(", ")));
  }

  let silent: Vec<&str> = plan
    .validation
    .iter()
    .filter(|&&s| subject_roles[s as usize] & Role::Validation.bit() == 0)
    .map(|&s| names.subjects[s as usize].as_str())
    .collect();

  (!silent.is_empty()).then(|| format!("validators without validation units: {}", silent.join(", ")))
}

/// Each evaluated task's [`Overlap`] with what trained and validated.
///
/// # Arguments
///
/// * `test_by_task` - per task, whether each stimulus is tested.
/// * `stimulus_roles` - per stimulus, its roles' bits.
/// * `classes` - each stimulus's canonical class.
/// * `table` - the units, for names and the near-duplicate graph.
/// * `training` - the training task's index.
fn overlaps(
  test_by_task: &[Vec<bool>],
  stimulus_roles: &[u8],
  classes: &[u32],
  table: &UnitTable,
  training: u32,
) -> BTreeMap<String, Overlap> {
  let seen_bits = Role::Train.bit() | Role::Validation.bit();
  let seen = |s: usize| stimulus_roles[s] & seen_bits != 0;
  let mut seen_class = vec![false; classes.len()];

  for s in (0..stimulus_roles.len()).filter(|&s| seen(s)) {
    seen_class[classes[s] as usize] = true;
  }

  test_by_task
    .iter()
    .enumerate()
    .filter(|(_, tested)| tested.contains(&true))
    .map(|(task, tested)| {
      let tested: Vec<usize> = (0..tested.len()).filter(|&s| tested[s]).collect();
      let exact = tested.iter().filter(|&&s| seen(s)).count() as u64;

      let mut equal: Vec<u32> = tested
        .iter()
        .map(|&s| classes[s])
        .filter(|&c| seen_class[c as usize])
        .collect();

      equal.sort_unstable();
      equal.dedup();

      let near = tested
        .iter()
        .filter(|&&s| !seen_class[classes[s] as usize])
        .filter(|&&s| {
          table
            .neighbours(u32::try_from(s).unwrap_or(NONE))
            .iter()
            .any(|&n| seen(n as usize))
        })
        .count() as u64;

      let normalized = equal.len() as u64;
      let novel = training as usize != task && exact == 0 && normalized == 0 && near == 0;

      (
        table.names.tasks[task].clone(),
        Overlap {
          exact,
          normalized,
          near,
          novel,
        },
      )
    })
    .collect()
}

/// What each subject has among `qualifying`, gathered per recording on all cores.
#[derive(Debug)]
struct Holdings {
  /// Whether each subject has units of each task, subject-major (`subjects x tasks`).
  has_task: Vec<bool>,
  /// Each subject's distinct stimuli, sorted.
  stimuli: Vec<Vec<u32>>,
  /// Offsets into `holders` per stimulus (`stimuli + 1`).
  held_by: Vec<usize>,
  /// The subjects holding each stimulus, sorted, as runs `held_by` delimits.
  holders: Vec<u32>,
}

impl Holdings {
  /// What each subject has among `qualifying`.
  ///
  /// # Arguments
  ///
  /// * `table` - the units.
  /// * `qualifying` - the units a protocol can place, in order.
  fn of(table: &UnitTable, qualifying: &[u32]) -> Self {
    let (rows, columns, names) = (table.rows(), table.columns(), &table.names);
    let (subjects, tasks) = (names.subjects.len(), names.tasks.len());

    // Units are sorted by recording, and a recording has one subject and one task.
    let per_recording: Vec<(u32, u32, Vec<u32>)> = qualifying
      .par_chunk_by(|&a, &b| rows[a as usize][unit_row::RECORDING] == rows[b as usize][unit_row::RECORDING])
      .map(|chunk| {
        let first = &columns[chunk[0] as usize];

        let mut stimuli: Vec<u32> = chunk
          .iter()
          .map(|&u| columns[u as usize][unit_column::STIMULUS])
          .filter(|&s| s != NONE)
          .collect();

        stimuli.sort_unstable();
        stimuli.dedup();

        (first[unit_column::SUBJECT], first[unit_column::TASK], stimuli)
      })
      .collect();

    let mut has_task = vec![false; subjects * tasks];
    let mut stimuli: Vec<Vec<u32>> = vec![Vec::new(); subjects];

    for (subject, task, own) in per_recording {
      has_task[subject as usize * tasks + task as usize] = true;
      stimuli[subject as usize].extend(own);
    }

    stimuli.par_iter_mut().for_each(|own| {
      own.sort_unstable();
      own.dedup();
    });

    // (stimulus, subject) pairs sorted on all cores: the holders by stimulus, each run in subject order.
    let mut pairs: Vec<(u32, u32)> = stimuli
      .par_iter()
      .enumerate()
      .flat_map_iter(|(subject, own)| {
        let subject = u32::try_from(subject).unwrap_or(NONE);
        own.iter().map(move |&s| (s, subject))
      })
      .collect();

    pairs.par_sort_unstable();

    let held_by: Vec<usize> = (0..=table.stimuli)
      .into_par_iter()
      .map(|s| pairs.partition_point(|&(x, _)| (x as usize) < s))
      .collect();

    let holders = pairs.into_par_iter().map(|(_, subject)| subject).collect();

    Self {
      has_task,
      stimuli,
      held_by,
      holders,
    }
  }

  /// Whether subject `s` has qualifying units of `task`, or of any task for [`NONE`].
  ///
  /// # Arguments
  ///
  /// * `s` - a subject.
  /// * `task` - a task, or [`NONE`].
  /// * `tasks` - how many tasks there are.
  fn has(&self, s: usize, task: u32, tasks: usize) -> bool {
    if task == NONE {
      self.has_task[s * tasks..(s + 1) * tasks].contains(&true)
    } else {
      self.has_task[s * tasks + task as usize]
    }
  }

  /// Per subject, whether a stimulus of its own is neither chosen nor marked near one: whether it keeps a unit to
  /// train or validate on. Counted from the marked stimuli's holders, so it costs what is marked, not every subject's
  /// stimuli.
  ///
  /// # Arguments
  ///
  /// * `marks` - the fold's marks.
  fn keeping(&self, marks: &Marks) -> Vec<bool> {
    let mut marked = vec![0_usize; self.stimuli.len()];

    let flagged = marks
      .chosen
      .iter()
      .zip(&marks.near)
      .enumerate()
      .filter(|(_, (c, n))| **c || **n);

    for (s, _) in flagged {
      for &subject in &self.holders[self.held_by[s]..self.held_by[s + 1]] {
        marked[subject as usize] += 1;
      }
    }

    self.stimuli.iter().zip(marked).map(|(own, n)| n < own.len()).collect()
  }
}

/// The folds `split` asks for, in subject order (and, for transfer, task order): each subject with qualifying units
/// held out in turn, validators and held-out or calibration stimuli seeded; a cell with fewer than three other
/// subjects that keep units to validate and train, or a subject without a qualifying unit, is skipped.
///
/// # Arguments
///
/// * `split` - the spec.
/// * `table` - the units.
/// * `qualifying` - the units the protocol can place, in order.
///
/// # Errors
///
/// [`ViewError::Request`] if fewer than four subjects have qualifying units.
fn plans(split: &Split, table: &UnitTable, qualifying: &[u32]) -> Result<Vec<Result<Plan, Skipped>>, ViewError> {
  let names = &table.names;
  let (subjects, tasks) = (names.subjects.len(), names.tasks.len());
  let holdings = Holdings::of(table, qualifying);

  let candidates: Vec<u32> = (0..subjects)
    .filter(|&s| holdings.has(s, NONE, tasks))
    .filter_map(|s| u32::try_from(s).ok())
    .collect();

  if candidates.len() < 4 {
    return Err(ViewError::Request(format!(
      "{} subjects have {} units with neural samples: a fold needs one held out, two validating and one training",
      candidates.len(),
      split.unit.name()
    )));
  }

  let cells: Vec<u32> = if split.protocol == Protocol::TransferTask {
    (0..tasks).filter_map(|t| u32::try_from(t).ok()).collect()
  } else {
    vec![NONE]
  };

  let absent = if split.protocol.by_stimulus() {
    format!("no {} units with neural samples and text", split.unit.name())
  } else {
    format!("no {} units with neural samples", split.unit.name())
  };

  let (candidates, holdings, cells, absent) = (&candidates, &holdings, &cells, &absent);

  Ok(
    (0..subjects)
      .into_par_iter()
      .flat_map_iter(|s| {
        let name = &names.subjects[s];
        let held_out = u32::try_from(s).unwrap_or(NONE);
        let present = holdings.has(s, NONE, tasks);
        let own = &holdings.stimuli[s];

        let chosen = match split.protocol {
          _ if !present => Vec::new(),
          Protocol::LosoStimulus { percent } => share(own, percent, split.seed, &format!("stimuli/{name}")),
          Protocol::Enrollment { percent } => share(own, percent, split.seed, &format!("calibration/{name}")),
          Protocol::Loso | Protocol::TransferTask => Vec::new(),
        };

        // Under `LosoStimulus` a validator must keep a unit once the chosen stimuli and their twins are left out.
        let keeping = (present && matches!(split.protocol, Protocol::LosoStimulus { .. }))
          .then(|| holdings.keeping(&Marks::new(&chosen, table)));

        cells.iter().map(move |&task| {
          let task_name = (task != NONE).then(|| names.tasks[task as usize].clone());

          if !present {
            return Err(Skipped {
              held_out: name.clone(),
              task: task_name,
              reason: absent.clone(),
            });
          }

          // Validators did the training task; without one, every other subject with qualifying units.
          let others: Vec<u32> = candidates
            .iter()
            .copied()
            .filter(|&o| o != held_out && holdings.has(o as usize, task, tasks))
            .filter(|&o| keeping.as_ref().is_none_or(|keeps| keeps[o as usize]))
            .collect();

          if others.len() < 3 {
            return Err(Skipped {
              held_out: name.clone(),
              task: task_name,
              reason: format!(
                "{} other subjects keep units to validate and train: at least three are needed",
                others.len()
              ),
            });
          }

          let salt = task_name.map_or_else(|| format!("validation/{name}"), |t| format!("validation/{name}/{t}"));
          let picked = Seeded::new(split.seed, &salt).shuffled(others);

          Ok(Plan {
            held_out,
            task,
            validation: [picked[0], picked[1]],
            chosen: chosen.clone(),
          })
        })
      })
      .collect(),
  )
}

/// Writes `split` over `table` into `dir`: each fold built and checked on all cores, then the plans, chosen stimuli,
/// folds and skipped folds.
///
/// # Arguments
///
/// * `table` - the units.
/// * `split` - the spec.
/// * `dir` - an empty directory (a store producer's staging directory).
///
/// # Errors
///
/// As [`plans`] and [`fold`]; [`ViewError::Request`] if no fold could be built; [`ViewError::Store`] or
/// [`ViewError::Ir`] if a file cannot be written.
fn write_split(table: &UnitTable, split: &Split, dir: &Path) -> Result<Vec<FileEntry>, ViewError> {
  let qualifying = table.qualifying(split.protocol);
  let cells = plans(split, table, &qualifying.0)?;

  let built = cells
    .into_par_iter()
    .map(|cell| match cell {
      Ok(plan) => Ok(fold(&plan, split, table, &qualifying)?.map(|fold| (plan, fold))),
      Err(skipped) => Ok(Err(skipped)),
    })
    .collect::<Result<Vec<_>, ViewError>>()?;

  let (mut plans, mut folds, mut skipped) = (Vec::new(), Vec::new(), Vec::new());

  for cell in built {
    match cell {
      Ok((plan, fold)) => {
        plans.push(plan);
        folds.push(fold);
      }
      Err(why) => skipped.push(why),
    }
  }

  if folds.is_empty() {
    let reasons: BTreeSet<&str> = skipped.iter().map(|s| s.reason.as_str()).collect();

    return Err(ViewError::Request(format!(
      "no fold could be built: {}",
      reasons.into_iter().collect::<Vec<_>>().join("; ")
    )));
  }

  let rows: Vec<[i64; 4]> = plans
    .iter()
    .map(|p| {
      let task = if p.task == NONE { -1 } else { i64::from(p.task) };

      [
        i64::from(p.held_out),
        task,
        i64::from(p.validation[0]),
        i64::from(p.validation[1]),
      ]
    })
    .collect();

  let mut offsets = vec![0_i64];

  for plan in &plans {
    offsets.push(offsets[offsets.len() - 1] + code(plan.chosen.len()));
  }

  let chosen: Vec<u32> = plans.iter().flat_map(|p| p.chosen.iter().copied()).collect();

  let entries = vec![
    NpyWriter::write_array(dir, PLANS, &[rows.len() as u64, 4], rows.as_flattened())?,
    NpyWriter::write_array(dir, CHOSEN_OFFSETS, &[offsets.len() as u64], &offsets)?,
    NpyWriter::write_array(dir, CHOSEN, &[chosen.len() as u64], &chosen)?,
  ];

  write_json(dir, FOLDS, &folds)?;
  write_json(dir, SKIPPED, &skipped)?;

  Ok(entries)
}

/// Fold plans read back from their tables, checked against the units' names and stimuli.
///
/// # Arguments
///
/// * `dir` - the split artifact's directory.
/// * `table` - the units.
/// * `folds` - how many folds the split has.
///
/// # Errors
///
/// [`ViewError::Ir`] naming the broken invariant, [`ViewError::Store`] if a table has the wrong dtype.
fn read_plans(dir: &Path, table: &UnitTable, folds: usize) -> Result<Vec<Plan>, ViewError> {
  let invalid = |reason: &str| ViewError::Ir(IrError::invalid(dir, reason.to_owned()));

  let (rows, offsets, chosen) = (
    Npy::open(dir.join(PLANS))?,
    Npy::open(dir.join(CHOSEN_OFFSETS))?,
    Npy::open(dir.join(CHOSEN))?,
  );

  let (rows, offsets, chosen) = (
    rows.as_slice::<i64>()?.as_chunks::<4>().0.to_vec(),
    offsets.as_slice::<i64>()?.to_vec(),
    chosen.as_slice::<u32>()?.to_vec(),
  );

  let spans = rows.len() == folds
    && offsets.len() == folds + 1
    && offsets.first() == Some(&0)
    && offsets.last().is_some_and(|&end| at(end) == chosen.len())
    && offsets.windows(2).all(|pair| pair[0] <= pair[1]);

  if !spans || chosen.iter().any(|&s| s as usize >= table.stimuli) {
    return Err(invalid("plans, chosen stimuli and folds disagree"));
  }

  let (subjects, tasks) = (table.names.subjects.len(), table.names.tasks.len());
  let subject = |v: i64| u32::try_from(v).ok().filter(|&s| (s as usize) < subjects);

  rows
    .iter()
    .enumerate()
    .map(|(f, row)| {
      let task = match row[1] {
        -1 => Some(NONE),
        t => u32::try_from(t).ok().filter(|&t| (t as usize) < tasks),
      };

      match (subject(row[0]), task, subject(row[2]), subject(row[3])) {
        (Some(held_out), Some(task), Some(a), Some(b)) => Ok(Plan {
          held_out,
          task,
          validation: [a, b],
          chosen: chosen[at(offsets[f])..at(offsets[f + 1])].to_vec(),
        }),
        _ => Err(invalid("a plan names a subject or task that does not exist")),
      }
    })
    .collect()
}

/// One fold's members per role, as rows of [`Splits::unit_rows`], sorted.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Members {
  /// Units per role, in [`Role`] order.
  runs: [Vec<u32>; 4],
}

impl Members {
  /// The units in `role`.
  ///
  /// # Arguments
  ///
  /// * `role` - the role.
  #[must_use]
  pub fn role(&self, role: Role) -> &[u32] {
    &self.runs[role.index()]
  }
}

/// A dataset's split: its folds, and each fold's members derived when asked for, read for the view's selected
/// recordings.
#[derive(Debug)]
pub struct Splits {
  /// The spec.
  split: Split,
  /// The artifact's key.
  key: Key,
  /// Whether the artifact was built now or found.
  outcome: Outcome,
  /// The folds.
  folds: Vec<Fold>,
  /// The folds that could not be built.
  skipped: Vec<Skipped>,
  /// The units, shared with the view's other splits of the unit kind.
  table: Arc<UnitTable>,
  /// Each fold's plan.
  plans: Vec<Plan>,
  /// The units the protocol can place, in order, and the others' exclusions; shared with the units table.
  qualifying: Arc<Qualified>,
  // One fold's members can be most of the units (a training role), so only the last fold asked for is kept: the
  // cache stays one fold however many are visited, and a fold costs one parallel pass to derive again.
  /// The last fold whose members were asked for, and its members.
  last: Mutex<Option<(usize, Arc<Members>)>>,
  /// Whether each recording of the index is selected.
  selected: Vec<bool>,
  /// Whether every recording is selected.
  everything: bool,
}

impl Splits {
  /// The spec.
  #[must_use]
  pub fn spec(&self) -> &Split {
    &self.split
  }

  /// The artifact's key.
  #[must_use]
  pub fn key(&self) -> Key {
    self.key
  }

  /// Whether the artifact was built by this call or reused.
  #[must_use]
  pub fn outcome(&self) -> Outcome {
    self.outcome
  }

  /// The folds, in order. Their counts cover every recording of the dataset.
  #[must_use]
  pub fn folds(&self) -> &[Fold] {
    &self.folds
  }

  /// The folds the protocol asks for that could not be built, with why.
  #[must_use]
  pub fn skipped(&self) -> &[Skipped] {
    &self.skipped
  }

  /// Every unit (see [`unit_row`]), whatever its role, in (recording, event) order.
  #[must_use]
  pub fn unit_rows(&self) -> &[[i64; unit_row::WIDTH]] {
    self.table.rows()
  }

  /// Fold `fold`'s members over every recording, derived in one pass on all cores; the last fold asked for is kept,
  /// so asking again for it, or holding the result through a training loop, costs nothing. Empty for a fold that does
  /// not exist.
  ///
  /// # Arguments
  ///
  /// * `fold` - the fold.
  #[must_use]
  pub fn members(&self, fold: usize) -> Arc<Members> {
    let Some(plan) = self.plans.get(fold) else {
      return Arc::default();
    };

    if let Some((cached, members)) = self.last.lock().unwrap_or_else(PoisonError::into_inner).as_ref()
      && *cached == fold
    {
      return Arc::clone(members);
    }

    // Derived without the lock: the work is parallel, and a thread waiting on it may take another job asking for a
    // fold. Two threads may then derive one fold; the first kept is returned to both.
    let members = Arc::new(self.derive(plan));
    let mut last = self.last.lock().unwrap_or_else(PoisonError::into_inner);

    if let Some((cached, kept)) = last.as_ref()
      && *cached == fold
    {
      return Arc::clone(kept);
    }

    *last = Some((fold, Arc::clone(&members)));

    members
  }

  /// The members of the fold `plan` describes, on all cores: each unit's role, then each role's run filled at its
  /// exact length, every chunk of units writing its own slice.
  ///
  /// # Arguments
  ///
  /// * `plan` - the fold.
  fn derive(&self, plan: &Plan) -> Members {
    const CHUNK: usize = 1 << 16;

    let (columns, marks) = (self.table.columns(), Marks::new(&plan.chosen, &self.table));
    let qualifying = &self.qualifying.0;

    let roles: Vec<u8> = qualifying
      .par_iter()
      .map(|&u| self::role(&columns[u as usize], plan, &marks, self.split.protocol).map_or(u8::MAX, |r| r as u8))
      .collect();

    let counts: Vec<[usize; 4]> = roles
      .par_chunks(CHUNK)
      .map(|chunk| {
        let mut counts = [0_usize; 4];

        for &r in chunk.iter().filter(|&&r| r != u8::MAX) {
          counts[r as usize] += 1;
        }

        counts
      })
      .collect();

    let mut runs: [Vec<u32>; 4] = Role::ALL.map(|role| vec![0; counts.iter().map(|c| c[role.index()]).sum()]);
    let mut rest: [&mut [u32]; 4] = runs.each_mut().map(Vec::as_mut_slice);
    let mut slices: Vec<[&mut [u32]; 4]> = Vec::with_capacity(counts.len());

    for chunk in &counts {
      let mut heads: [&mut [u32]; 4] = Default::default();

      for (r, head) in heads.iter_mut().enumerate() {
        let (taken, left) = std::mem::take(&mut rest[r]).split_at_mut(chunk[r]);
        (*head, rest[r]) = (taken, left);
      }

      slices.push(heads);
    }

    qualifying
      .par_chunks(CHUNK)
      .zip(roles.par_chunks(CHUNK))
      .zip(slices)
      .for_each(|((units, roles), out)| {
        let mut filled = [0_usize; 4];

        for (&u, &r) in units.iter().zip(roles).filter(|&(_, &r)| r != u8::MAX) {
          out[r as usize][filled[r as usize]] = u;
          filled[r as usize] += 1;
        }
      });

    Members { runs }
  }

  /// Fold `fold`'s units in `role` from the selected recordings, as (recording position, event row), in order: a new
  /// vector each call, so a loop that reads a fold every step holds [`members`](Self::members) instead.
  ///
  /// # Arguments
  ///
  /// * `fold` - the fold.
  /// * `role` - the role.
  #[must_use]
  pub fn units(&self, fold: usize, role: Role) -> Vec<(usize, i64)> {
    let (rows, members) = (self.unit_rows(), self.members(fold));

    members
      .role(role)
      .iter()
      .map(|&u| rows[u as usize])
      .filter(|row| {
        self.everything
          || self
            .selected
            .get(at(row[unit_row::RECORDING]))
            .copied()
            .unwrap_or(false)
      })
      .map(|row| (at(row[unit_row::RECORDING]), row[unit_row::EVENT]))
      .collect()
  }
}

impl View<'_> {
  /// The units of kind `unit` over every recording: one store artifact per (dataset, unit kind), shared by every
  /// split, keyed by what it reads, its key read from the recordings' manifests without hashing their files.
  ///
  /// # Arguments
  ///
  /// * `unit` - the unit kind.
  ///
  /// # Errors
  ///
  /// [`ViewError::Ir`] if a recording is not in the store or its manifest lacks a table; then as [`write_units`] and
  /// the store fail.
  fn split_units(&self, unit: EventKind) -> Result<Arc<UnitTable>, ViewError> {
    let opened = |kind: EventKind| {
      let held = self.split_units.lock().unwrap_or_else(PoisonError::into_inner);

      held
        .iter()
        .find(|(k, _)| *k == kind)
        .map(|(_, table)| Arc::clone(table))
    };

    if let Some(table) = opened(unit) {
      return Ok(table);
    }

    let index = self.dataset().index();
    let invalid = |reason: String| ViewError::Ir(IrError::invalid(self.dataset().dir(), reason));
    let read = [EVENTS, EVENT_TEXTS, EXTENTS];

    let described = index
      .recordings
      .par_iter()
      .map(|entry| {
        let manifest = self
          .store()
          .manifest(&entry.key)?
          .ok_or_else(|| invalid(format!("recording {} is not in the store", entry.key)))?;

        let hashes = read
          .iter()
          .map(|name| {
            manifest
              .files
              .iter()
              .find(|file| file.path == *name)
              .map(|file| file.blake3.to_hex())
              .ok_or_else(|| invalid(format!("recording {} has no {name}", entry.key)))
          })
          .collect::<Result<Vec<String>, ViewError>>()?;

        let neural: Vec<usize> = entry
          .streams
          .iter()
          .enumerate()
          .filter(|(_, stream)| stream.kind == StreamKind::Neural)
          .map(|(i, _)| i)
          .collect();

        Ok((&entry.id.subject, &entry.id.task, entry.id.aggregate, neural, hashes))
      })
      .collect::<Result<Vec<_>, ViewError>>()?;

    let recipe = Recipe::new(
      "view.split_units",
      producer!("the-view/split-units", SPLIT_UNITS_VERSION),
    )
    .params(&(unit, &described))?;

    let (artifact, _) = self
      .store()
      .get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
        write_units(&self.every_recording()?, unit, self.dataset().texts(), dir).map_err(Into::into)
      })?;

    let table = Arc::new(UnitTable::open(
      &artifact.dir,
      artifact.manifest.output,
      index.recordings.len(),
    )?);

    // Opened without the lock (its checks are parallel); if another thread kept one meanwhile, that one stays.
    let mut held = self.split_units.lock().unwrap_or_else(PoisonError::into_inner);

    if let Some((_, kept)) = held.iter().find(|(k, _)| *k == unit) {
      return Ok(Arc::clone(kept));
    }

    held.push((unit, Arc::clone(&table)));

    Ok(table)
  }

  /// The split `split` describes: one store artifact per (spec, units), built on all cores the first time and
  /// mapped after; its units are another, shared by every split of the unit kind. Each fold's promises are checked
  /// as it is built; see the module.
  ///
  /// # Arguments
  ///
  /// * `split` - the spec.
  ///
  /// # Errors
  ///
  /// Before any work: [`ViewError::Unmet`] if the dataset lacks `subjects.multi` (or `tasks.multi` for transfer), and
  /// [`ViewError::Request`] for no event of the unit kind, fewer than four subjects, or a percent outside 1 to 99. In
  /// the build: fewer than four subjects with qualifying units, no fold that could be built, or more than
  /// [`MAX_NEAR_CANDIDATES`] candidates or [`MAX_NEAR_PAIRS`] near-duplicates. Then as the store and the IR fail.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_view::{Protocol, Role, Split, View, testing};
  ///
  /// let root = tempfile::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::readers(&store, "readers")?;
  ///
  /// let view = View::open(&store, "readers")?;
  /// let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;
  /// assert_eq!(splits.folds().len(), 6);
  /// assert_eq!(splits.members(0).role(Role::Test).len(), 9, "S1's 9 sentences with EEG");
  /// # Ok(())
  /// # }
  /// ```
  pub fn splits(&self, split: &Split) -> Result<Splits, ViewError> {
    let index = self.dataset().index();
    let mut needed = vec![the_ir::Capability::SubjectsMulti];

    if split.protocol == Protocol::TransferTask {
      needed.push(the_ir::Capability::TasksMulti);
    }

    let missing = index.missing(&needed);

    if !missing.is_empty() {
      return Err(ViewError::Unmet {
        dataset: index.card.id.clone(),
        missing,
      });
    }

    let unit = split.unit.name();

    if !index
      .recordings
      .iter()
      .any(|entry| entry.events.get(unit).is_some_and(|&n| n > 0))
    {
      return Err(ViewError::Request(format!(
        "dataset {} has no {unit} events",
        index.card.id
      )));
    }

    if index.subjects.len() < 4 {
      return Err(ViewError::Request(format!(
        "{} subjects: a fold needs one held out, two validating and at least one training",
        index.subjects.len()
      )));
    }

    if let Protocol::LosoStimulus { percent } | Protocol::Enrollment { percent } = split.protocol
      && !(1..=99).contains(&percent)
    {
      return Err(ViewError::Request(format!("a share of {percent}%: it must be 1 to 99")));
    }

    let table = self.split_units(split.unit)?;

    let recipe = Recipe::new("view.splits", producer!("the-view/splits", SPLITS_VERSION))
      .params(&(split, table.output.to_hex()))?;

    let (artifact, outcome) = self
      .store()
      .get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
        write_split(&table, split, dir).map_err(Into::into)
      })?;

    let folds: Vec<Fold> = read_json(&artifact.dir, FOLDS)?;
    let plans = read_plans(&artifact.dir, &table, folds.len())?;
    let qualifying = table.qualifying(split.protocol);
    let mut selected = vec![false; index.recordings.len()];

    for &position in self.selected() {
      selected[position] = true;
    }

    Ok(Splits {
      split: *split,
      key: artifact.key(),
      outcome,
      skipped: read_json(&artifact.dir, SKIPPED)?,
      last: Mutex::new(None),
      folds,
      table,
      plans,
      qualifying,
      everything: selected.iter().all(|&s| s),
      selected,
    })
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn the_seeded_stream_is_splitmix64_and_shares_stay_proper() {
    // splitmix64's published first output for state 0.
    assert_eq!(Seeded(0).next(), 0xe220_a839_7b1d_cdaf);
    assert_eq!(Seeded::new(5, "x").shuffled(vec![1, 2, 3, 4]).len(), 4);

    let stimuli: Vec<u32> = (1..=10).collect();
    assert_eq!(share(&stimuli, 20, 0, "s/a").len(), 2);
    assert_eq!(share(&stimuli, 1, 0, "s/a").len(), 1, "at least one");
    assert_eq!(share(&stimuli, 99, 0, "s/a").len(), 9, "never all");

    assert_eq!(
      share(&stimuli, 50, 3, "s/a"),
      share(&stimuli, 50, 3, "s/a"),
      "deterministic"
    );

    assert!(share(&stimuli, 50, 3, "s/a").is_sorted());
  }

  #[test]
  fn near_duplicates_ignore_case_compatibility_forms_and_punctuation_and_need_four_fifths_of_the_words()
  -> Result<(), ViewError> {
    let texts: Vec<String> = [
      "He said, \"Jose\" was here today.",
      "he said 'Jose' was here today",
      "he said jose was there today",
      "a completely different sentence",
      "ｈｅ ｓａｉｄ jose was here today",
    ]
    .iter()
    .map(|text| canonical(text))
    .collect();

    let (offsets, near) = near_graph(&texts)?;
    let neighbours = |s: usize| near[at(offsets[s])..at(offsets[s + 1])].to_vec();

    // 0, 1 and 4 differ only by punctuation, case and full-width forms: the same six words. 2 shares 5 of 7 with them:
    // 5/7, below 4/5.
    assert_eq!(neighbours(0), vec![1, 4]);
    assert_eq!(neighbours(1), vec![0, 4]);
    assert!(neighbours(2).is_empty() && neighbours(3).is_empty());

    Ok(())
  }

  #[test]
  fn a_fold_with_an_empty_role_or_a_silent_validator_is_unusable_and_says_why() {
    let names = Names {
      subjects: ["A", "B", "C", "D"].map(str::to_owned).to_vec(),
      tasks: vec!["t".to_owned()],
    };

    let plan = Plan {
      held_out: 0,
      task: NONE,
      validation: [1, 2],
      chosen: Vec::new(),
    };

    let (validates, trains, tests) = (Role::Validation.bit(), Role::Train.bit(), Role::Test.bit());
    let roles = [tests, validates, validates, trains];

    assert_eq!(unusable(Protocol::Loso, &plan, &[5, 4, 3, 0], &roles, &names), None);

    assert_eq!(
      unusable(Protocol::Loso, &plan, &[0, 4, 3, 0], &roles, &names).as_deref(),
      Some("no units to train")
    );

    assert_eq!(
      unusable(
        Protocol::Enrollment { percent: 20 },
        &plan,
        &[5, 4, 3, 0],
        &roles,
        &names
      )
      .as_deref(),
      Some("no units to calibrate"),
      "enrollment needs a calibration"
    );

    let silent = [tests, validates, 0, trains];

    assert_eq!(
      unusable(Protocol::Loso, &plan, &[5, 4, 3, 0], &silent, &names).as_deref(),
      Some("validators without validation units: C")
    );
  }

  #[test]
  fn the_join_finds_exactly_the_pairs_a_brute_force_finds() -> Result<(), ViewError> {
    // Small vocabularies and mutated copies, where prefix filtering has the least to prune.
    let mut seeded = Seeded(11);
    let vocabulary: Vec<String> = (0..40).map(|w| format!("w{w}")).collect();

    let texts: Vec<String> = (0..600)
      .map(|_| {
        let n = 3 + usize::try_from(seeded.next() % 9).unwrap_or(0);

        (0..n)
          .map(|_| vocabulary[usize::try_from(seeded.next() % 40).unwrap_or(0)].as_str())
          .collect::<Vec<_>>()
          .join(" ")
      })
      .collect();

    let (offsets, near_ids) = near_graph(&texts)?;
    let (sets, _) = ranked_sets(&texts);

    for a in 0..texts.len() {
      let brute: Vec<u32> = (0..texts.len())
        .filter(|&b| b != a && near(&sets[a], &sets[b]))
        .filter_map(|b| u32::try_from(b).ok())
        .collect();

      assert_eq!(near_ids[at(offsets[a])..at(offsets[a + 1])], brute, "text {a}");
    }

    Ok(())
  }
}
