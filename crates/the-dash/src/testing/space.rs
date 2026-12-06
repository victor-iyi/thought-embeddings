//! [`space`]: a run's embedding space as `the lens` leaves it: `train.embeddings`, `lens.labels`, a PCA projection of
//! one role's rows and, when asked, the role's report, each pinned where the dash finds it.

use the_lens::labels::{COLUMNS, Dicts, LABELS_SCHEMA, Labels, LabelsHead, publish_labels};
use the_lens::pins::{pin_outputs, projection_pin};
use the_lens::projection::{Method, project, projection_recipe};
use the_lens::report::{RunFacts, report, report_recipe};
use the_lens::space::Space;
use the_runs::artifacts::publish_embeddings;
use the_store::{Cancel, Key, Store};
use the_verdict::Stream;

use super::{noise, small};
use crate::error::DashError;

/// The words the rows read, in content-code order; the groups of six share a theme, so the space has structure.
const WORDS: [&str; 36] = [
  "cat", "dog", "horse", "bird", "fish", "mouse", "red", "green", "blue", "yellow", "white", "black", "run", "walk",
  "jump", "swim", "climb", "fly", "house", "boat", "bridge", "tower", "road", "garden", "happy", "sad", "angry",
  "calm", "proud", "afraid", "one", "two", "three", "four", "five", "six",
];

/// Words that share a theme.
const THEME: usize = 6;

/// The role names, by role code, as the runs write them.
const ROLES: [&str; 3] = ["train", "validation", "test"];

/// The test role's code.
const TEST: u8 = 2;

/// The size and shape of a [`space`].
///
/// # Examples
///
/// ```
/// use the_dash::testing::SpaceSpec;
///
/// let spec = SpaceSpec::default();
/// assert_eq!((spec.rows, spec.dim, spec.subjects), (3000, 64, 6));
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpaceSpec {
  /// Embedded rows.
  pub rows: usize,
  /// Values per row.
  pub dim: usize,
  /// Subjects, each with a small offset of its own.
  pub subjects: usize,
  /// The numerics epoch the run was recorded under: its embeddings are keyed by it.
  pub epoch: String,
  /// Whether the test role's report is computed and pinned too.
  pub report: bool,
  /// Whether every row is a test row, for a benchmark that wants many test rows and no others.
  pub test_only: bool,
  /// The run's protocol, as its report names it.
  pub protocol: String,
  /// The seed of the noise and of the readers' offsets, so two runs' spaces differ.
  pub seed: u64,
}

impl Default for SpaceSpec {
  fn default() -> Self {
    Self {
      rows: 3000,
      dim: 64,
      subjects: 6,
      epoch: String::new(),
      report: true,
      test_only: false,
      protocol: "hold_out_stimuli".to_owned(),
      seed: 0,
    }
  }
}

/// Publishes run `run`'s space as `spec` describes it and pins its test rows' PCA (and report, when asked) as
/// `the lens` does.
///
/// Row `i` reads word `i % 36`; a word's vector is its theme's direction, its own and its reader's, plus noise.
/// A word is held out (test) or used to select (validation) by its content code, so no word sits in two roles.
///
/// # Errors
///
/// The errors of publishing the embeddings and labels, and of the lens's projection and report.
///
/// # Examples
///
/// ```
/// use the_dash::testing::{SpaceSpec, space};
/// use the_runs::testing::{EPOCH, Synthetic, run};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
/// let key = run(&store, &Synthetic::default())?;
/// let spec = SpaceSpec { rows: 240, dim: 8, epoch: EPOCH.to_owned(), report: false, ..SpaceSpec::default() };
///
/// space(&store, &key, &spec)?;
/// assert!(!store.pins_with_prefix("lens.")?.is_empty());
/// # Ok(())
/// # }
/// ```
pub fn space(store: &Store, run: &Key, spec: &SpaceSpec) -> Result<(), DashError> {
  let subjects = spec.subjects.max(1);
  let units: Vec<u32> = (0..spec.rows)
    .map(|row| u32::try_from(row).unwrap_or(u32::MAX))
    .collect();
  let contents: Vec<usize> = (0..spec.rows).map(|row| row % WORDS.len()).collect();
  let roles: Vec<u8> = contents
    .iter()
    .map(|&content| if spec.test_only { TEST } else { role_of(content) })
    .collect();
  let vectors = vectors(spec, subjects, &contents);
  let (embeddings, _) = publish_embeddings(store, run, &spec.epoch, &units, &roles, &vectors, spec.dim)?;

  let labels = Labels {
    first_fixation: None,
    sentence: None,
    head: LabelsHead {
      schema: LABELS_SCHEMA.to_owned(),
      embeddings: embeddings.key(),
      readings: Key::from_bytes([0x5e; 32]),
      dataset: vec!["synthetic".to_owned()],
      columns: COLUMNS.iter().map(|&name| name.to_owned()).collect(),
      gaze: None,
    },
    rows: (0..spec.rows)
      .map(|row| {
        let code = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);

        [
          units[row],
          u32::from(roles[row]),
          code(row % subjects),
          0,
          code(contents[row]),
          0,
        ]
      })
      .collect(),
    n_words: vec![1; spec.rows],
    dicts: Dicts {
      subject: (1..=subjects).map(|subject| format!("S{subject:02}")).collect(),
      task: vec!["read".to_owned()],
      content: WORDS
        .iter()
        .enumerate()
        .map(|(code, &word)| (format!("{:016x}", code + 1), word.to_owned()))
        .collect(),
      role: ROLES.iter().map(|&role| role.to_owned()).collect(),
    },
  };
  let (labels_artifact, _) = publish_labels(store, &labels)?;
  let space = Space::new(labels_artifact.key(), labels, vectors, spec.dim)?;
  let cancel = Cancel::new();
  let role = Some("test");

  let (projection, _) = project(store, &space, Method::Pca, role, &cancel)?;
  let projection_key = projection_recipe(
    space.embeddings,
    space.labels_key,
    Method::Pca,
    role,
    &projection.head.params,
  )?
  .key();

  if !spec.report {
    store.pin(&projection_pin(run, role, Method::Pca), &projection_key)?;

    return Ok(());
  }

  let facts = RunFacts {
    protocol: spec.protocol.clone(),
    montages: vec!["synthetic".to_owned()],
    ..RunFacts::default()
  };
  report(store, &space, role, &facts, &cancel)?;
  let report_key = report_recipe(space.embeddings, space.labels_key, role, &facts)?.key();

  pin_outputs(store, run, role, Method::Pca, &projection_key, &report_key)?;

  Ok(())
}

/// The role code of a word: one in five held out for test, one in ten for validation, the rest train.
fn role_of(content: usize) -> u8 {
  match content % 10 {
    0 | 5 => TEST,
    3 => 1,
    _ => 0,
  }
}

/// A unit-length direction of `dim` values, drawn from `seed`.
fn direction(seed: u64, dim: usize) -> Vec<f32> {
  let mut stream = Stream::new(seed, 1);
  let values: Vec<f32> = (0..dim).map(|_| noise(&mut stream)).collect();
  let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt().max(f32::MIN_POSITIVE);

  values.into_iter().map(|v| v / norm).collect()
}

/// Every row's vector, row-major: theme, word and subject directions, plus noise.
fn vectors(spec: &SpaceSpec, subjects: usize, contents: &[usize]) -> Vec<f32> {
  let dim = spec.dim;
  let seed = |kind: u64, index: usize| kind << 32 | u64::try_from(index).unwrap_or(u64::MAX);
  let themes: Vec<Vec<f32>> = (0..WORDS.len().div_ceil(THEME))
    .map(|t| direction(seed(1, t), dim))
    .collect();
  let words: Vec<Vec<f32>> = (0..WORDS.len()).map(|w| direction(seed(2, w), dim)).collect();
  let readers: Vec<Vec<f32>> = (0..subjects)
    .map(|s| direction(seed(3, s) ^ (spec.seed << 48), dim))
    .collect();
  let mut stream = Stream::new(0x5bace ^ spec.seed, 2);
  let mut out = Vec::with_capacity(contents.len() * dim);

  for (row, &content) in contents.iter().enumerate() {
    let (theme, word, reader) = (&themes[content / THEME], &words[content], &readers[row % subjects]);

    out.extend(
      (0..dim)
        .map(|i| 1.6 * theme[i] + 0.9 * word[i] + 0.35 * reader[i] + 0.5 * noise(&mut stream) / small(dim).sqrt()),
    );
  }

  out
}
