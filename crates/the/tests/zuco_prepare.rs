//! `View::prepare` against the same legs asked one by one, on a synthetic ZuCo 1.0 corpus and a synthetic ZuCo 2.0
//! corpus built by the engine (needs the `the` crate's `testing` feature and `the-data`'s `testing` feature).

use std::collections::BTreeMap;
use std::path::Path;

use the::data::zuco::Corpus;
use the::data::zuco::layout::EEG_CHANNELS;
use the::data::zuco::testing::{nan, results_file, single, structure, text};
use the::data::{zuco1, zuco2};
use the::ingest::Options;
use the::ir::EventKind;
use the::store::{Key, Store};
use the::view::{Epoch, Fit, Frame, Per, Prepared, Protocol, Role, Signal, Split, Transform, View, ViewError};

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

/// EEG rows of each sentence's buffer.
const ROWS: usize = 24;

/// Runs `work` inside a pool of one thread and inside the default pool, and returns both results.
fn in_both_pools<R: Send>(work: impl Fn() -> R + Sync) -> Result<[R; 2], rayon::ThreadPoolBuildError> {
  let one = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;

  Ok([one.install(&work), work()])
}

/// A distinct, finite sample for every (subject, sentence, value).
#[expect(
  clippy::cast_precision_loss,
  reason = "every value is below 2^24, so it is an exact f32"
)]
fn sample(subject: usize, sentence: usize, at: usize) -> f32 {
  1.0 + ((subject * TEXTS.len() + sentence) * ROWS * EEG_CHANNELS + at) as f32 / 1_048_576.0
}

/// Writes four subjects' results files of task NR into `dir`, named with `prefix` (`Z` for ZuCo 1.0, `Y` for 2.0).
fn corpus(corpus: &Corpus, prefix: char, dir: &Path) -> Result<(), Failure> {
  for subject in 0..4 {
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

/// A fresh store holding `zuco` built by the engine, and a view of it.
fn fresh(zuco: &Zuco) -> Result<(tempfile::TempDir, Store, View), Failure> {
  let root = the::view::testing::tempdir()?;
  let source = root.path().join("source");
  std::fs::create_dir_all(&source)?;
  corpus(zuco.corpus, zuco.prefix, &source)?;

  let store = Store::open(root.path().join("store"))?;
  the::ingest::build(&store, zuco.corpus, &source, &Options::default())?;
  let view = View::open(&store, zuco.id)?;

  Ok((root, store, view))
}

/// The legs every case asks for: sentence epochs and masks, a leave-one-subject-out split, 250 Hz.
fn legs() -> (Epoch, EventKind, Split, Signal) {
  (
    Epoch::new(EventKind::Sentence, "eeg"),
    EventKind::Sentence,
    Split::new(Protocol::Loso, EventKind::Sentence),
    Signal::default().rate(250.0),
  )
}

/// One fold's legs asked one after another, as a caller without `View::prepare` asks them.
fn serial(view: &View, fold: usize, fit: &Fit) -> Result<Prepared, ViewError> {
  let (epoch, unit, split, signal) = legs();
  let stream = view.stream(the::ir::StreamKind::Neural)?.to_owned();
  let epochs = view.epochs(&epoch)?;
  let nan = view.nan(&stream)?;
  let masks = view.masks(&epochs, unit)?;
  let splits = view.splits(&split)?;
  let frame = view.frame(&epochs, &signal)?.fold(&masks, &splits, fold)?;
  let fitted = Some(frame.fit(fit)?);

  Ok(Prepared {
    epochs,
    nan,
    masks,
    splits,
    frame,
    fitted,
  })
}

/// Every artifact of `store` by key, with the content hash its manifest records.
fn outputs(store: &Store) -> Result<BTreeMap<String, Key>, Failure> {
  store
    .keys()?
    .into_iter()
    .map(|key| {
      let manifest = store.manifest(&key)?.ok_or("listed, so published")?;

      Ok((key.to_string(), manifest.output))
    })
    .collect()
}

/// The keys a frame reads, by role.
fn reads(frame: &Frame) -> Vec<(the::view::ReadRole, Key)> {
  frame.reads().into_iter().map(|read| (read.role, read.key)).collect()
}

#[test]
fn prepare_equals_serial_legs_on_both_zuco_fixtures() -> TestResult {
  let fits = [
    Fit::zscore(),
    Fit::new(Transform::ZScore, &[Role::Train, Role::Validation], Per::Subject),
  ];

  for zuco in both() {
    for fit in &fits {
      for compared in in_both_pools(|| -> TestResult {
        let (epoch, unit, split, signal) = legs();

        let (_root, store, view) = fresh(&zuco)?;
        let prepared = view.prepare(&epoch, unit, &split, &signal, Some(0), Some(fit))?;

        let (_twin_root, twin, twin_view) = fresh(&zuco)?;
        let one_by_one = serial(&twin_view, 0, fit)?;

        assert_eq!(prepared.epochs.key(), one_by_one.epochs.key(), "{}", zuco.id);
        assert_eq!(prepared.nan.key(), one_by_one.nan.key(), "{}", zuco.id);
        assert_eq!(prepared.masks.key(), one_by_one.masks.key(), "{}", zuco.id);
        assert_eq!(prepared.splits.key(), one_by_one.splits.key(), "{}", zuco.id);
        assert_eq!(prepared.frame.id(), one_by_one.frame.id(), "{}", zuco.id);
        assert_eq!(reads(&prepared.frame), reads(&one_by_one.frame), "{}", zuco.id);

        assert!(
          reads(&prepared.frame)
            .iter()
            .any(|(role, _)| *role == the::view::ReadRole::Resampled),
          "{}: 500 Hz read at 250 Hz, so resampled",
          zuco.id
        );

        let (fitted, twin_fitted) = (
          prepared.fitted.ok_or("a fit was asked for")?,
          one_by_one.fitted.ok_or("a fit was asked for")?,
        );

        assert_eq!(fitted.key(), twin_fitted.key(), "{}", zuco.id);

        // Every artifact, the split units and each resampled recording among them, by key and content.
        assert_eq!(outputs(&store)?, outputs(&twin)?, "{}", zuco.id);

        Ok(())
      })? {
        compared?;
      }
    }
  }

  Ok(())
}
