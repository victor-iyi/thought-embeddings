//! Synthetic datasets that name no real one, built straight into a store with THE-IR's writer, for tests and
//! examples (feature `testing`).
//!
//! - [`trials`]: cued trials with class labels, one continuous 64-channel EEG stream at 1 kHz, no gaze, three subjects
//!   sharing the labels (the shape of an imagined-speech dataset). [`trial_cohort`] is the same with five subjects,
//!   enough for a split, [`long_trials`] one subject's trials over a span long enough to be cut into blocks, and
//!   [`tones`] two subjects' trials over known sines and an EOG channel, what conditioning is measured on.
//! - [`reading`]: sentences of words, each word fixated zero to three times, segmented EEG (8 channels) and gaze at
//!   500 Hz, a per-word feature, two subjects reading the same sentences, and one fixation whose EEG lies in the
//!   previous sentence's buffer. [`reading_cohort`] is the same with four subjects, enough for a fold, and one
//!   regression: a word read after the word that follows it, its event written in reading order.
//! - [`readers`]: six subjects in two tasks with shared and near-duplicate stimuli, one aggregate recording and a
//!   sentence without text: what splits are tested on. Its variants each change one thing: [`partial_readers`],
//!   [`shifted_readers`], [`odd_readers`] and [`sparse_readers`].
//! - [`blocks`]: trials nested in block trials that have samples of their own, each level with its own value of one
//!   trial feature, and one trial with two extents.
//! - [`dropouts`]: three subjects in two tasks, with NaN samples in the second and third recordings: what NaN masks
//!   are tested on beyond a first recording.
//! - [`listening`]: four subjects hearing [`SENTENCES`] word by word: one word onset per word (its own text and
//!   word index, under its sentence) over continuous EEG at 250 Hz with one EOG channel; no words, fixations or gaze.
//! - [`cohort`]: a reading dataset of any size ([`CohortSize`]): subjects, sentences, words and channels are the
//!   caller's to choose. Every count in it follows from the size, so a benchmark or a test of scale needs no dataset
//!   of its own.
//!
//! - [`cap_reading`], [`cap_readers`] and [`cap_trial_cohort`]: the positioned twins of [`reading`], [`readers`] and
//!   [`trial_cohort`], the same recordings sample for sample, with every EEG channel on a golden-angle spiral over the
//!   upper half of a 9 cm sphere (a template, in head coordinates). The plain fixtures have no positions.
//! - [`bad_channel`]: [`cap_reading`] with one EEG channel marked bad in its second recording.
//! - [`cap_reading_cohort`]: the positioned twin of [`reading_cohort`]; [`cap_reading_cohort_of`] reads given sentences.
//!
//! [`tempdir`] gives a scratch folder under the workspace's `res/tmp` to build them in.
//!
//! Every sample is a distinct function of (recording, row, channel), exact in f32, so a view that reads the wrong
//! rows or the wrong channel stride is caught.

mod build;
mod fixtures;

pub use fixtures::{
  CohortSize, LONG_GAP, LONG_ROWS, ONSET_ROWS, TONES_HZ, TONES_OFFSET, bad_channel, blocks, cap_readers, cap_reading,
  cap_reading_cohort, cap_reading_cohort_of, cap_trial_cohort, cohort, dropouts, listening, long_trials, odd_readers,
  partial_readers, readers, reading, reading_cohort, shifted_readers, sparse_readers, tones, trial_cohort, trials,
};

/// The labels [`trials`] cycles through.
pub const LABELS: [&str; 4] = ["alpha", "beta", "gamma", "delta"];

/// The sentences [`reading`] presents, each word on its own.
pub const SENTENCES: [&str; 3] = ["the cat sat", "a dog ran far away", "birds sing"];

/// The stimuli [`readers`] presents: task `read` the first four, task `listen` the last four (two shared); the first
/// two are near-duplicates (word-set Jaccard 5/6).
pub const STIMULI: [&str; 6] = [
  "the cat sat on the mat",
  "the cat sat on a mat",
  "rain fell all night",
  "she sold sea shells",
  "green ideas sleep",
  "time flies like an arrow",
];

/// Two stimuli with distinct content ids and one canonical text, and no word: twins only by text.
pub const TWINS: [&str; 2] = ["!!!", "\u{ff01}\u{ff01}\u{ff01}"];

/// A sample value that differs for every (recording, row, channel) a fixture writes.
///
/// `recording` is the recording's ordinal in its fixture (gaze streams add 5). The value is distinct and exact in f32
/// for `recording` below 12, `row` below 20,000 and `channel` below 64: the bounds every fixture keeps.
#[must_use]
#[expect(
  clippy::cast_precision_loss,
  reason = "every value is below 2^24, so it is an exact f32"
)]
pub fn sample(recording: usize, row: usize, channel: usize) -> f32 {
  // At most (11 * 20,000 + 19,999) * 64 + 63 < 2^24, so every value is an exact, distinct f32.
  ((recording * 20_000 + row) * 64 + channel) as f32
}

// The size that decides is 64 MiB, far above any fixture here, so a test of the per-recording artifacts sets its own.
/// [`View::nan`](crate::View::nan), with the size from which a recording's runs are an artifact of their own.
///
/// With `own_bytes` 0 every recording gets one. The dataset's table is the same bytes under the same key whatever
/// `own_bytes` is.
///
/// # Errors
///
/// As [`View::nan`](crate::View::nan).
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_view::{View, testing};
///
/// let root = testing::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
/// testing::blocks(&store, "blocks")?;
///
/// let before = store.keys()?.len();
/// let apart = testing::nan_with_own_scans(&View::open(&store, "blocks")?, "eeg", 0)?;
/// assert_eq!(store.keys()?.len(), before + 2, "the recording's runs, and the dataset's table");
///
/// // A view that scans the small recording straight into the table asks for the same artifact.
/// let together = View::open(&store, "blocks")?.nan("eeg")?;
/// assert_eq!(together.key(), apart.key());
/// # Ok(())
/// # }
/// ```
pub fn nan_with_own_scans(view: &crate::View, stream: &str, own_bytes: u64) -> Result<crate::Nan, crate::ViewError> {
  view.nan_scanned(stream, own_bytes)
}

/// A fresh folder under the workspace's `res/tmp`, removed when dropped: where tests and examples build their stores.
///
/// # Errors
///
/// [`std::io::Error`] if no thought-embeddings workspace encloses the working directory or the executable, or the
/// folder cannot be made.
///
/// # Examples
///
/// ```
/// let root = the_view::testing::tempdir()?;
/// assert!(root.path().parent().is_some_and(|tmp| tmp.ends_with("res/tmp")));
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn tempdir() -> std::io::Result<tempfile::TempDir> {
  tempfile::tempdir_in(the_store::scratch_root().map_err(std::io::Error::other)?)
}
