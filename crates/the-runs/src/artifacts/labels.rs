//! `lens.labels`: who read what, for every row of a run's `train.embeddings`, written once when the rows are embedded
//! so a reader of the space joins by row with one store lookup and rebuilds no frame. Written by the trainer and read
//! by the lens and the dashboard, so it lives with the run's other artifacts.
//!
//! ```text
//! labels.json         { schema, embeddings, readings, dataset: [ids], columns: [names], gaze?: key }
//! rows.npy            u32 [n, 6]: unit, role, subject, task, content, word index (u32::MAX where there is none)
//! n_words.npy         u16 [n]: each row's word count, 0 where unknown
//! first_fixation.npy  f32 [n]: each row's first fixation in seconds, NaN where none; only with gaze features
//! sentence.npy        u64 [n]: the content id of each row's sentence; only when the units are words
//! dicts.json          { subject: [..], task: [..], content: [[id_hex, text], ..], role: [..] }
//! ```

use std::ops::Deref;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use the_store::{Artifact, Determinism, Key, NpyTable, NpyWriter, Outcome, Recipe, Store, producer, write_file};

use crate::error::{RunsError, json};

/// The labels' kind.
pub const LABELS_KIND: &str = "lens.labels";

/// The schema `labels.json` names.
pub const LABELS_SCHEMA: &str = "the.lens.labels/1";

/// The version of the labels' producer.
pub const LABELS_VERSION: u32 = 1;

/// The code of a row whose reading has no role in the fold.
pub const NO_ROLE: u32 = u8::MAX as u32;

/// The word index of a row that is not one word of a sentence.
pub const NO_WORD: u32 = u32::MAX;

/// The columns of `rows.npy`, by index.
pub mod column {
  /// The reading's unit: its unit row, or for a word reading its epoch row.
  pub const UNIT: usize = 0;
  /// The role code: an index into the role names, or [`NO_ROLE`](super::NO_ROLE).
  pub const ROLE: usize = 1;
  /// The subject code: an index into the subject names.
  pub const SUBJECT: usize = 2;
  /// The task code: an index into the task names.
  pub const TASK: usize = 3;
  /// The content code: the stimulus, numbered in rising content id.
  pub const CONTENT: usize = 4;
  /// The word's index in its sentence, or [`NO_WORD`](super::NO_WORD).
  pub const WORD_INDEX: usize = 5;
  /// The number of columns.
  pub const WIDTH: usize = 6;
}

/// The columns of `rows.npy`, in order.
pub const COLUMNS: [&str; column::WIDTH] = ["unit", "role", "subject", "task", "content", "word_index"];

/// `labels.json`.
const LABELS: &str = "labels.json";

/// `rows.npy`.
const ROWS: &str = "rows.npy";

/// `n_words.npy`.
const N_WORDS: &str = "n_words.npy";

/// `first_fixation.npy`.
const FIRST_FIXATION: &str = "first_fixation.npy";

/// `sentence.npy`.
const SENTENCE: &str = "sentence.npy";

/// `dicts.json`.
const DICTS: &str = "dicts.json";

/// The head of the labels: what they label and with which columns.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LabelsHead {
  /// [`LABELS_SCHEMA`].
  pub schema: String,
  /// The `train.embeddings` artifact the rows are rows of.
  pub embeddings: Key,
  /// The `verdict.readings` artifact the rows were joined from.
  pub readings: Key,
  /// The datasets the rows were read from.
  pub dataset: Vec<String>,
  /// [`COLUMNS`].
  pub columns: Vec<String>,
  /// The `verdict.gaze` artifact whose rows are these rows, where the frame has a gaze route.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub gaze: Option<Key>,
}

/// The names the codes of `rows.npy` stand for.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dicts {
  /// Subject names, by subject code.
  pub subject: Vec<String>,
  /// Task names, by task code.
  pub task: Vec<String>,
  /// `[content id in hex, text]`, by content code; the ids rise.
  pub content: Vec<(String, String)>,
  /// Role names, by role code.
  pub role: Vec<String>,
}

/// The rows of `rows.npy`: joined in memory, or mapped from a stored artifact without a copy. Either reads as a slice
/// of rows of [`column::WIDTH`].
///
/// # Examples
///
/// ```
/// use the_runs::artifacts::labels::{LabelRows, column};
///
/// let rows: LabelRows = vec![[4, 2, 0, 0, 1, 3]].into();
/// assert_eq!(rows[0][column::WORD_INDEX], 3);
/// assert_eq!(rows.len(), 1);
/// ```
#[derive(Clone)]
pub enum LabelRows {
  /// Rows held in memory.
  Owned(Vec<[u32; column::WIDTH]>),
  /// Rows mapped from the store.
  Mapped(Arc<NpyTable<u32, { column::WIDTH }>>),
}

impl Deref for LabelRows {
  type Target = [[u32; column::WIDTH]];

  fn deref(&self) -> &Self::Target {
    match self {
      Self::Owned(rows) => rows,
      Self::Mapped(table) => table.rows(),
    }
  }
}

impl From<Vec<[u32; column::WIDTH]>> for LabelRows {
  fn from(rows: Vec<[u32; column::WIDTH]>) -> Self {
    Self::Owned(rows)
  }
}

impl FromIterator<[u32; column::WIDTH]> for LabelRows {
  fn from_iter<I: IntoIterator<Item = [u32; column::WIDTH]>>(rows: I) -> Self {
    Self::Owned(rows.into_iter().collect())
  }
}

impl PartialEq for LabelRows {
  fn eq(&self, other: &Self) -> bool {
    **self == **other
  }
}

impl Eq for LabelRows {}

impl std::fmt::Debug for LabelRows {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_list().entries(self.iter()).finish()
  }
}

/// The labels of every row of a run's embeddings.
///
/// # Examples
///
/// ```
/// use the_runs::artifacts::labels::{LabelSource, Labels};
/// use the_store::Key;
///
/// let text = |id: u64| (id == 9).then(|| "a cat sat".to_owned());
///
/// let labels = Labels::join(&LabelSource {
///   embeddings: Key::from_bytes([1; 32]),
///   readings_key: Key::from_bytes([2; 32]),
///   dataset: vec!["demo".into()],
///   units: &[4, 7],
///   roles: &[2, 2],
///   role_names: &["train", "validation", "test"],
///   subjects: &["A".into(), "B".into()],
///   tasks: &["read".into()],
///   subject: &[0, 1],
///   task: &[0, 0],
///   stimulus: &[9, 9],
///   length: &[3, 3],
///   text: &text,
///   word_index: None,
///   first_fixation: None,
///   sentence: None,
///   gaze: None,
/// })?;
///
/// assert_eq!(labels.len(), 2);
/// assert_eq!((labels.subject(1), labels.role(0), labels.text(0)), ("B", Some("test"), "a cat sat"));
/// assert_eq!((labels.word_index(0), labels.n_words[0], labels.first_fixation(0)), (None, 3, None));
/// assert_eq!(labels.sentence(1), 9, "a sentence reading is its own sentence");
/// # Ok::<(), the_runs::RunsError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Labels {
  /// The head.
  pub head: LabelsHead,
  /// One row per embedding, in [`COLUMNS`] order.
  pub rows: LabelRows,
  /// Each row's word count, 0 where unknown.
  pub n_words: Vec<u16>,
  /// Each row's first fixation in seconds, `NaN` where none; `None` when the dataset has no gaze features.
  pub first_fixation: Option<Vec<f32>>,
  /// Each row's sentence content id; `None` when the units are not words, and each row is its own stimulus.
  pub sentence: Option<Vec<u64>>,
  /// The names behind the codes.
  pub dicts: Dicts,
}

/// What labels are joined from: the embeddings' rows, the readings they are (as columns, one entry per row), and the
/// texts of the stimuli.
pub struct LabelSource<'a> {
  /// The `train.embeddings` artifact.
  pub embeddings: Key,
  /// The `verdict.readings` artifact the readings were read from.
  pub readings_key: Key,
  /// The datasets read.
  pub dataset: Vec<String>,
  /// Each row's unit.
  pub units: &'a [u32],
  /// Each row's role code: an index into `role_names`, or `u8::MAX` for none.
  pub roles: &'a [u8],
  /// The role names, by code.
  pub role_names: &'a [&'a str],
  /// The subject names, by subject code.
  pub subjects: &'a [String],
  /// The task names, by task code.
  pub tasks: &'a [String],
  /// Each row's subject code.
  pub subject: &'a [u32],
  /// Each row's task code.
  pub task: &'a [u32],
  /// Each row's stimulus content id.
  pub stimulus: &'a [u64],
  /// Each row's word count, 0 where unknown.
  pub length: &'a [u32],
  /// The text of a stimulus's content id, where the dataset has one.
  pub text: &'a (dyn Fn(u64) -> Option<String> + Sync),
  /// Each row's word index in its sentence, where the units are words.
  pub word_index: Option<&'a [u32]>,
  /// Each row's first fixation in seconds, where the dataset has gaze features.
  pub first_fixation: Option<&'a [f32]>,
  /// Each row's sentence content id, where the units are words.
  pub sentence: Option<&'a [u64]>,
  /// The `verdict.gaze` artifact of the rows, where the frame has a gaze route.
  pub gaze: Option<Key>,
}

impl Labels {
  /// Joins `source` into labels: content codes number the distinct stimuli in rising id order.
  ///
  /// # Errors
  ///
  /// [`RunsError::Labels`] when the columns are not one entry per row.
  ///
  /// # Examples
  ///
  /// See [`Labels`].
  pub fn join(source: &LabelSource<'_>) -> Result<Self, RunsError> {
    let rows = source.units.len();
    let per_row = [
      source.roles.len(),
      source.subject.len(),
      source.task.len(),
      source.stimulus.len(),
      source.length.len(),
      source.word_index.map_or(rows, <[u32]>::len),
      source.first_fixation.map_or(rows, <[f32]>::len),
      source.sentence.map_or(rows, <[u64]>::len),
    ];

    if per_row.iter().any(|&len| len != rows) {
      return Err(RunsError::Labels(format!(
        "{rows} units and columns of {per_row:?} entries are not one per row"
      )));
    }

    let mut ids: Vec<u64> = source.stimulus.to_vec();
    ids.sort_unstable();
    ids.dedup();

    let code = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
    let table: Vec<[u32; column::WIDTH]> = (0..rows)
      .map(|row| {
        let content = ids.binary_search(&source.stimulus[row]).unwrap_or(0);

        [
          source.units[row],
          u32::from(source.roles[row]),
          source.subject[row],
          source.task[row],
          code(content),
          source.word_index.map_or(NO_WORD, |index| index[row]),
        ]
      })
      .collect();
    let n_words = source
      .length
      .iter()
      .map(|&words| u16::try_from(words).unwrap_or(u16::MAX))
      .collect();

    Ok(Self {
      head: LabelsHead {
        schema: LABELS_SCHEMA.to_owned(),
        embeddings: source.embeddings,
        readings: source.readings_key,
        dataset: source.dataset.clone(),
        columns: COLUMNS.iter().map(|&name| name.to_owned()).collect(),
        gaze: source.gaze,
      },
      rows: table.into(),
      n_words,
      first_fixation: source.first_fixation.map(<[f32]>::to_vec),
      sentence: source.sentence.map(<[u64]>::to_vec),
      dicts: Dicts {
        subject: source.subjects.to_vec(),
        task: source.tasks.to_vec(),
        content: ids
          .iter()
          .map(|&id| (format!("{id:016x}"), (source.text)(id).unwrap_or_default()))
          .collect(),
        role: source.role_names.iter().map(|&name| name.to_owned()).collect(),
      },
    })
  }

  /// The number of rows.
  #[must_use]
  pub fn len(&self) -> usize {
    self.rows.len()
  }

  /// Whether there are no rows.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.rows.is_empty()
  }

  /// The rows whose role is `role` (all rows for `None`), in order.
  ///
  /// # Examples
  ///
  /// See [`Labels`]; a role no row has gives no rows.
  #[must_use]
  pub fn rows_of(&self, role: Option<&str>) -> Vec<usize> {
    let Some(role) = role else {
      return (0..self.len()).collect();
    };
    let Some(code) = self.dicts.role.iter().position(|name| name == role) else {
      return Vec::new();
    };

    (0..self.len())
      .filter(|&row| self.rows[row][column::ROLE] as usize == code)
      .collect()
  }

  /// Row `row`'s unit.
  #[must_use]
  pub fn unit(&self, row: usize) -> u32 {
    self.rows[row][column::UNIT]
  }

  /// Row `row`'s role name, `None` when it has no role.
  #[must_use]
  pub fn role(&self, row: usize) -> Option<&str> {
    self
      .dicts
      .role
      .get(self.rows[row][column::ROLE] as usize)
      .map(String::as_str)
  }

  /// Row `row`'s subject code.
  #[must_use]
  pub fn subject_code(&self, row: usize) -> u32 {
    self.rows[row][column::SUBJECT]
  }

  /// Row `row`'s subject name.
  #[must_use]
  pub fn subject(&self, row: usize) -> &str {
    self
      .dicts
      .subject
      .get(self.subject_code(row) as usize)
      .map_or("", String::as_str)
  }

  /// Row `row`'s task code.
  #[must_use]
  pub fn task_code(&self, row: usize) -> u32 {
    self.rows[row][column::TASK]
  }

  /// Row `row`'s content code: the stimulus, numbered.
  #[must_use]
  pub fn content(&self, row: usize) -> u32 {
    self.rows[row][column::CONTENT]
  }

  /// Row `row`'s content id, as THE-IR names it.
  #[must_use]
  pub fn content_id(&self, row: usize) -> u64 {
    self
      .dicts
      .content
      .get(self.content(row) as usize)
      .and_then(|(hex, _)| u64::from_str_radix(hex, 16).ok())
      .unwrap_or(0)
  }

  /// Row `row`'s text, empty where the dataset has none.
  #[must_use]
  pub fn text(&self, row: usize) -> &str {
    self
      .dicts
      .content
      .get(self.content(row) as usize)
      .map_or("", |(_, text)| text.as_str())
  }

  /// Row `row`'s word index in its sentence, where the units are words.
  #[must_use]
  pub fn word_index(&self, row: usize) -> Option<u32> {
    Some(self.rows[row][column::WORD_INDEX]).filter(|&index| index != NO_WORD)
  }

  /// Row `row`'s first fixation in seconds, where the dataset has gaze features and the row has one.
  #[must_use]
  pub fn first_fixation(&self, row: usize) -> Option<f32> {
    self
      .first_fixation
      .as_ref()
      .and_then(|seconds| seconds.get(row).copied())
      .filter(|seconds| seconds.is_finite())
  }

  /// Row `row`'s sentence content id: the sentence a word was read in, else the row's own stimulus.
  #[must_use]
  pub fn sentence(&self, row: usize) -> u64 {
    self
      .sentence
      .as_ref()
      .and_then(|sentences| sentences.get(row).copied())
      .unwrap_or_else(|| self.content_id(row))
  }
}

/// The recipe of the labels of `embeddings`: keyed on the embeddings alone, since a run's rows determine the readings
/// they are joined from; the version of how readings are made (`readings_version`) is a parameter, so a change of it
/// re-keys them.
///
/// # Errors
///
/// [`RunsError::Store`] when the parameters do not serialise.
///
/// # Examples
///
/// ```
/// use the_runs::artifacts::labels::{LABELS_KIND, labels_recipe};
/// use the_store::Key;
///
/// let recipe = labels_recipe(Key::from_bytes([1; 32]), 3)?;
/// assert_eq!((recipe.kind.as_str(), recipe.inputs.len()), (LABELS_KIND, 1));
/// assert_ne!(recipe.key(), labels_recipe(Key::from_bytes([1; 32]), 4)?.key());
/// # Ok::<(), the_runs::RunsError>(())
/// ```
pub fn labels_recipe(embeddings: Key, readings_version: u32) -> Result<Recipe, RunsError> {
  Ok(
    Recipe::new(LABELS_KIND, producer!("the-lens/labels", LABELS_VERSION))
      .params(&serde_json::json!({ "readings_version": readings_version }))?
      .input(embeddings),
  )
}

/// Publishes `labels` as `lens.labels` (or finds them), and returns the artifact and whether it was made.
///
/// # Errors
///
/// The store's errors, and [`RunsError::Json`] when a file does not serialise.
///
/// # Examples
///
/// ```
/// use the_runs::artifacts::labels::{COLUMNS, Dicts, Labels, LabelsHead, find_labels, publish_labels};
/// use the_store::{Key, Outcome, Store};
///
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let embeddings = Key::from_bytes([1; 32]);
/// let labels = Labels {
///   head: LabelsHead {
///     schema: "the.lens.labels/1".into(),
///     embeddings,
///     readings: Key::from_bytes([2; 32]),
///     dataset: vec!["demo".into()],
///     columns: COLUMNS.iter().map(|&name| name.to_owned()).collect(),
///     gaze: None,
///   },
///   rows: vec![[0, 2, 0, 0, 0, u32::MAX]].into(),
///   n_words: vec![3],
///   first_fixation: Some(vec![0.21]),
///   sentence: Some(vec![9]),
///   dicts: Dicts::default(),
/// };
///
/// let (_, outcome) = publish_labels(&store, &labels, 3)?;
/// assert_eq!(outcome, Outcome::Created);
/// assert_eq!(find_labels(&store, embeddings, 3)?, Some(labels));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn publish_labels(store: &Store, labels: &Labels, readings_version: u32) -> Result<(Artifact, Outcome), RunsError> {
  let recipe = labels_recipe(labels.head.embeddings, readings_version)?;
  let rows = labels.len() as u64;
  let flat: Vec<u32> = labels.rows.iter().flatten().copied().collect();
  let head = pretty(LABELS, &labels.head)?;
  let dicts = pretty(DICTS, &labels.dicts)?;

  let published = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    let mut entries = vec![
      write_file(dir, LABELS, &head)?,
      NpyWriter::write_array(dir, ROWS, &[rows, COLUMNS.len() as u64], &flat)?,
      NpyWriter::write_array(dir, N_WORDS, &[rows], &labels.n_words)?,
      write_file(dir, DICTS, &dicts)?,
    ];

    if let Some(seconds) = &labels.first_fixation {
      entries.push(NpyWriter::write_array(dir, FIRST_FIXATION, &[rows], seconds)?);
    }

    if let Some(sentences) = &labels.sentence {
      entries.push(NpyWriter::write_array(dir, SENTENCE, &[rows], sentences)?);
    }

    Ok(entries)
  })?;

  Ok(published)
}

/// `value` as pretty JSON bytes, the error naming the file `name`.
///
/// # Errors
///
/// [`RunsError::Json`] when it does not serialise.
fn pretty(name: &str, value: &impl Serialize) -> Result<Vec<u8>, RunsError> {
  serde_json::to_vec_pretty(value).map_err(json(name))
}

/// The labels of `embeddings`, when the store holds them.
///
/// # Errors
///
/// As [`read_labels`], and the store's errors.
///
/// # Examples
///
/// See [`publish_labels`].
pub fn find_labels(store: &Store, embeddings: Key, readings_version: u32) -> Result<Option<Labels>, RunsError> {
  store
    .get(&labels_recipe(embeddings, readings_version)?.key())?
    .map(|artifact| read_labels(&artifact))
    .transpose()
}

/// The labels a stored `lens.labels` holds; `rows.npy` is mapped, not copied.
///
/// # Errors
///
/// [`RunsError::Malformed`] for a file of another schema, type or shape, and the store's errors for a missing file.
///
/// # Examples
///
/// See [`publish_labels`].
pub fn read_labels(artifact: &Artifact) -> Result<Labels, RunsError> {
  let malformed = |reason: String| RunsError::Malformed {
    key: artifact.key(),
    kind: LABELS_KIND,
    reason,
  };
  let read_json = |name: &str| -> Result<Vec<u8>, RunsError> {
    let path = artifact.path(name)?;

    std::fs::read(&path).map_err(|source| RunsError::Io { path, source })
  };

  let head: LabelsHead = serde_json::from_slice(&read_json(LABELS)?).map_err(json(LABELS))?;

  if head.schema != LABELS_SCHEMA {
    return Err(malformed(format!("schema {} is not {LABELS_SCHEMA}", head.schema)));
  }

  let rows: NpyTable<u32, { column::WIDTH }> = artifact
    .npy(ROWS)?
    .into_table()
    .map_err(|error| malformed(format!("{ROWS}: {error}")))?;
  let n_words = artifact
    .npy(N_WORDS)?
    .as_slice::<u16>()
    .map_err(|error| malformed(error.to_string()))?
    .to_vec();
  let first_fixation = optional::<f32>(artifact, FIRST_FIXATION)?;
  let sentence = optional::<u64>(artifact, SENTENCE)?;

  if n_words.len() != rows.len()
    || first_fixation
      .as_ref()
      .is_some_and(|seconds| seconds.len() != rows.len())
    || sentence.as_ref().is_some_and(|sentences| sentences.len() != rows.len())
  {
    return Err(malformed(format!(
      "{} rows, {} word counts, {:?} first fixations and {:?} sentences",
      rows.len(),
      n_words.len(),
      first_fixation.as_ref().map(Vec::len),
      sentence.as_ref().map(Vec::len)
    )));
  }

  Ok(Labels {
    head,
    rows: LabelRows::Mapped(Arc::new(rows)),
    n_words,
    first_fixation,
    sentence,
    dicts: serde_json::from_slice(&read_json(DICTS)?).map_err(json(DICTS))?,
  })
}

/// The values of the optional column `name` of `artifact`, `None` when it was not written.
///
/// # Errors
///
/// [`RunsError::Malformed`] for a file of another type, and the store's errors.
fn optional<T: the_store::NpyDtype + Copy>(artifact: &Artifact, name: &str) -> Result<Option<Vec<T>>, RunsError> {
  if !artifact.dir.join(name).exists() {
    return Ok(None);
  }

  let values = artifact
    .npy(name)?
    .as_slice::<T>()
    .map_err(|error| RunsError::Malformed {
      key: artifact.key(),
      kind: LABELS_KIND,
      reason: format!("{name}: {error}"),
    })?
    .to_vec();

  Ok(Some(values))
}
