//! Per-subject fits over every leave-one-subject-out fold of a synthetic ZuCo 1.0 corpus and a synthetic ZuCo 2.0
//! corpus built by the engine: each subject's sums are stored once and shared by the folds, and change no value
//! (needs the `the` crate's `testing` feature and `the-data`'s `testing` feature).

use std::collections::BTreeSet;
use std::path::Path;

use the::data::zuco::Corpus;
use the::data::zuco::layout::EEG_CHANNELS;
use the::data::zuco::testing::{nan, results_file, single, structure, text};
use the::data::{zuco1, zuco2};
use the::ingest::Options;
use the::ir::EventKind;
use the::store::Store;
use the::view::{
  Epoch, Epochs, Fit, Fitted, Frame, Masks, Per, Protocol, Role, Signal, Split, Splits, Transform, View,
};

/// Any error, sendable between threads.
type Failure = Box<dyn std::error::Error + Send + Sync>;

/// What a test returns: any error fails it.
type TestResult = Result<(), Failure>;

/// The fields of a results file's `sentenceData`, in file order.
const SENTENCE: [&str; 4] = ["content", "rawData", "word", "omissionRate"];

/// The sentences every subject reads, in order; the last two only by every other subject.
const TEXTS: [&str; 5] = [
  "The cat sat down",
  "A dog ran far away",
  "Birds sing at dawn",
  "Rain fell all night",
  "She sold sea shells",
];

/// Subjects of each corpus: one fold each, and at least two subject groups in every fold's training epochs.
const SUBJECTS: usize = 6;

/// EEG rows of each sentence's buffer.
const ROWS: usize = 24;

/// The kind a partial's recipe names, and what a z-score and an alignment sum.
const PARTIAL: &str = "view.fit_partial";

/// A distinct, finite sample for every (subject, sentence, value), varying within each channel.
#[expect(
  clippy::cast_precision_loss,
  reason = "every value is below 2^24, so it is an exact f32"
)]
fn sample(subject: usize, sentence: usize, at: usize) -> f32 {
  1.0 + ((subject * TEXTS.len() + sentence) * ROWS * EEG_CHANNELS + at) as f32 / 1_048_576.0
}

/// Writes the subjects' results files of task NR into `dir`, named with `prefix` (`Z` for ZuCo 1.0, `Y` for 2.0).
fn corpus(corpus: &Corpus, prefix: char, dir: &Path) -> Result<(), Failure> {
  for subject in 0..SUBJECTS {
    let read = if subject % 2 == 0 { TEXTS.len() } else { 3 };

    let sentences = (0..read)
      .map(|sentence| {
        let buffer = (0..ROWS * EEG_CHANNELS)
          .map(|at| sample(subject, sentence, at))
          .collect();

        vec![text(TEXTS[sentence]), single(EEG_CHANNELS, buffer), nan(), nan()]
      })
      .collect();

    let name = format!("results{prefix}A{}_NR.mat", char::from(b'A' + u8::try_from(subject)?));
    std::fs::write(dir.join(name), results_file(corpus, &structure(&SENTENCE, sentences))?)?;
  }

  Ok(())
}

/// A ZuCo corpus to build and the id it is pinned under.
struct Zuco {
  /// The adapter the engine runs.
  corpus: &'static Corpus,
  /// The first letter of its subjects.
  prefix: char,
  /// The dataset id.
  id: &'static str,
}

/// Both ZuCo corpora.
fn both() -> [Zuco; 2] {
  [
    Zuco {
      corpus: &zuco1::ZUCO1,
      prefix: 'Z',
      id: "zuco1",
    },
    Zuco {
      corpus: &zuco2::ZUCO2,
      prefix: 'Y',
      id: "zuco2",
    },
  ]
}

/// A corpus built by the engine into a store of its own, and its sentence epochs, masks, split and native frame.
struct Built {
  /// The scratch folder, removed when dropped.
  _root: tempfile::TempDir,
  /// The store.
  store: Store,
  /// The sentence epochs.
  epochs: Epochs,
  /// The masks the folds are cut with.
  masks: Masks,
  /// The leave-one-subject-out split.
  splits: Splits,
  /// The frame outside any fold, at the corpus's own rate.
  frame: Frame,
}

impl Built {
  /// `zuco` built by the engine into a fresh store.
  fn new(zuco: &Zuco) -> Result<Self, Failure> {
    let root = the::view::testing::tempdir()?;
    let source = root.path().join("source");
    std::fs::create_dir_all(&source)?;
    corpus(zuco.corpus, zuco.prefix, &source)?;

    let store = Store::open(root.path().join("store"))?;
    the::ingest::build(&store, zuco.corpus, &source, &Options::default())?;

    let view = View::open(&store, zuco.id)?;
    let epochs = view.epochs(&Epoch::new(EventKind::Sentence, "eeg"))?;
    let masks = view.masks(&epochs, EventKind::Sentence)?;
    let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;
    let frame = view.frame(&epochs, &Signal::default())?;

    Ok(Self {
      _root: root,
      store,
      epochs,
      masks,
      splits,
      frame,
    })
  }

  /// The frame inside fold `fold`.
  fn fold(&self, fold: usize) -> Result<Frame, Failure> {
    Ok(self.frame.clone().fold(&self.masks, &self.splits, fold)?)
  }

  /// How many partials the store holds.
  fn partials(&self) -> Result<usize, Failure> {
    Ok(
      self
        .store
        .list()?
        .iter()
        .filter(|manifest| manifest.recipe.kind == PARTIAL)
        .count(),
    )
  }
}

/// The two per-subject fits: a z-score on the training epochs, an alignment on training and validation.
fn fits() -> [(&'static str, Fit); 2] {
  [
    ("channel", Fit::zscore().per_of(Per::Subject)),
    (
      "covariance",
      Fit::new(
        Transform::Euclidean { shrinkage: 0.0 },
        &[Role::Train, Role::Validation],
        Per::Subject,
      ),
    ),
  ]
}

/// The epochs `fit` sees in `frame`, rising.
fn seen(frame: &Frame, fit: &Fit) -> Vec<u32> {
  let mut rows: Vec<u32> = fit
    .roles()
    .iter()
    .flat_map(|&role| frame.role(role).iter().copied())
    .collect();
  rows.sort_unstable();

  rows
}

/// The epochs of `subject` among `rows`.
fn of_subject(frame: &Frame, rows: &[u32], subject: u32) -> Vec<u32> {
  rows
    .iter()
    .copied()
    .filter(|&row| frame.subject(row) == Some(subject))
    .collect()
}

/// Asserts that group `group` of `fitted` holds the per-channel mean and scale of `rows` as two passes in f64 give
/// them over the raw samples.
#[expect(clippy::cast_precision_loss, reason = "counts of samples, far below 2^53")]
fn assert_zscore(epochs: &Epochs, fitted: &Fitted, group: usize, rows: &[u32], what: &str) -> TestResult {
  let mut values: Vec<f32> = Vec::new();
  let mut width = 0;

  for &row in rows {
    let (recording, epoch) = epochs.at_row(row as usize).ok_or("a selected epoch")?;
    width = recording.channels();

    for segment in recording.segments_of(epoch) {
      values.extend_from_slice(recording.samples(segment)?);
    }
  }

  assert_eq!(width, fitted.shift(group).len(), "{what}: every channel kept");

  let n = (values.len() / width) as f64;

  for c in 0..width {
    let column = || values.iter().skip(c).step_by(width).map(|&v| f64::from(v));
    let mean = column().sum::<f64>() / n;
    let variance = column().map(|v| (v - mean).powi(2)).sum::<f64>() / n;

    let (shift, scale) = (f64::from(fitted.shift(group)[c]), f64::from(fitted.matrix(group)[c]));

    assert!(
      (shift - mean).abs() <= 1e-6 * mean.abs(),
      "{what}: channel {c} mean {shift} against {mean}"
    );
    assert!(
      (scale - 1.0 / variance.sqrt()).abs() <= 1e-6 / variance.sqrt(),
      "{what}: channel {c} scale {scale} against {}",
      1.0 / variance.sqrt()
    );
  }

  Ok(())
}

#[test]
fn per_subject_fits_from_partials_are_bit_equal_on_both_zuco_fixtures() -> TestResult {
  for zuco in both() {
    let swept = Built::new(&zuco)?;
    let folds = swept.splits.folds().len();

    assert_eq!(folds, SUBJECTS, "{}: one fold per subject", zuco.id);

    // Each (subject, kind, rows) a fit's group sums, and how many groups the folds' fits have in all.
    let (mut distinct, mut groups) = (BTreeSet::new(), 0);

    for fold in 0..folds {
      let frame = swept.fold(fold)?;

      // The same fold alone, in a store where no other fold was ever fitted.
      let alone = Built::new(&zuco)?;
      let alone_frame = alone.fold(fold)?;

      for (kind, fit) in fits() {
        let what = format!("{} fold {fold} {kind}", zuco.id);
        let (fitted, fresh) = (frame.fit(&fit)?, alone_frame.fit(&fit)?);

        assert!(fitted.groups().len() >= 2, "{what}: two subject groups or more");
        assert_eq!(fitted.key(), fresh.key(), "{what}");
        assert_eq!(fitted.groups(), fresh.groups(), "{what}");

        let rows = seen(&frame, &fit);

        for (group, &subject) in fitted.groups().iter().enumerate() {
          assert_eq!(
            fitted.shift(group),
            fresh.shift(group),
            "{what}: subject {subject}'s shift"
          );
          assert_eq!(
            fitted.matrix(group),
            fresh.matrix(group),
            "{what}: subject {subject}'s matrix"
          );

          let mine = of_subject(&frame, &rows, subject);

          if kind == "channel" {
            assert_zscore(
              &swept.epochs,
              &fitted,
              group,
              &mine,
              &format!("{what}: subject {subject}"),
            )?;
          }

          distinct.insert((subject, kind, mine));
          groups += 1;
        }
      }
    }

    // One partial per distinct (subject, kind, rows), never one per fold.
    assert_eq!(swept.partials()?, distinct.len(), "{}", zuco.id);
    assert!(
      distinct.len() < groups,
      "{}: {} partials for {groups} groups",
      zuco.id,
      distinct.len()
    );
  }

  Ok(())
}
