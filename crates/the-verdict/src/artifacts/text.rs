//! The two text artifacts a text encoder makes for a view, written and read here only, so the producer and every
//! consumer (training, a text gallery, the signature floors) read one layout: the text vectors (`ids.npy`,
//! `vectors/vectors.npy`) and the sub-word piece counts (`ids.npy`, `pieces/pieces.npy`).

use std::path::Path;

use serde::{Deserialize, Serialize};
use the_store::{Artifact, BoxError, Cancel, FileEntry, Key, Npy, NpyWriter, Store};
use the_view::View;

use crate::{Embeddings, PieceCounts, TextVectors, VerdictError};

/// The content ids of the texts, u64, strictly rising.
pub const TEXT_IDS: &str = "ids.npy";

/// The text vectors, f32 `[n, dim]`, one unit-length row per id.
pub const TEXT_VECTORS: &str = "vectors/vectors.npy";

/// The sub-word piece counts, u16 `[n, width]`, one row per id, each word's count in order and zero padded.
pub const PIECES: &str = "pieces/pieces.npy";

/// Which text of a unit is embedded; its name (`sentence`, `label`, `word`) is the one recipes key on and THE-IR gives
/// the level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, the_store::Closed)]
#[serde(rename_all = "snake_case")]
pub enum TextLevel {
  /// The sentence a reader read.
  Sentence,
  /// A trial's class label.
  Label,
  /// One word of a sentence, read alone.
  Word,
}

impl TextLevel {
  /// The level THE-IR files these texts under.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::artifacts::text::TextLevel;
  ///
  /// for level in TextLevel::ALL {
  ///   assert_eq!(level.ir_level().name(), level.name());
  /// }
  /// assert_eq!(TextLevel::NAMES, ["sentence", "label", "word"]);
  /// ```
  #[must_use]
  pub const fn ir_level(self) -> the_ir::Level {
    match self {
      Self::Sentence => the_ir::Level::Sentence,
      Self::Label => the_ir::Level::Label,
      Self::Word => the_ir::Level::Word,
    }
  }
}

/// What a consumer knows of a text encoder for one dataset view: its two artifacts, its card and its keyed spec.
#[derive(Clone, Debug)]
pub struct TextHandle {
  /// The text vectors artifact: what a run keys on.
  pub targets: Key,
  /// The group hash of the artifact's `vectors/` files: recorded in a run's bill, checked by a worker.
  pub vectors: Key,
  /// The vectors' width.
  pub dim: usize,
  /// The piece counts artifact, when the encoder's tokeniser is at hand.
  pub pieces: Option<Key>,
  /// The encoder's card: name, revision, licence, parity.
  pub card: serde_json::Value,
  /// The encoder's keyed spec: family, pooling, prefix, max length.
  pub spec: serde_json::Value,
}

/// Resolves a registry model name for a view: the one way text reaches a consumer that depends on no encoder.
pub trait TextProvider: Sync {
  /// The keyed spec of a model, with no work and no file: enough to compute a run key's recipe part.
  ///
  /// # Errors
  ///
  /// The provider's own, boxed: an unknown model name, say.
  fn spec(&self, model: &str) -> Result<serde_json::Value, BoxError>;

  /// Builds (or finds) the text vectors and piece counts of a view's texts at `level`.
  ///
  /// # Errors
  ///
  /// The provider's own, boxed: an unknown model, missing weights, a cancelled build.
  fn resolve(
    &self,
    store: &Store,
    view: &View,
    model: &str,
    level: TextLevel,
    cancel: &Cancel,
  ) -> Result<TextHandle, BoxError>;

  /// Builds (or finds) the word targets of a view's words: each word encoded alone, read at hidden layer `layer`.
  ///
  /// A provider that has no hidden layers to read refuses, as the default does.
  ///
  /// # Errors
  ///
  /// The provider's own, boxed; by default a refusal naming the model.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{BoxError, Cancel, Store};
  /// use the_verdict::artifacts::text::{TextHandle, TextLevel, TextProvider};
  /// use the_view::View;
  ///
  /// /// A provider of sentence vectors only.
  /// struct Sentences;
  ///
  /// impl TextProvider for Sentences {
  ///   fn spec(&self, model: &str) -> Result<serde_json::Value, BoxError> {
  ///     Ok(serde_json::json!({ "model": model }))
  ///   }
  ///
  ///   fn resolve(&self, _: &Store, _: &View, _: &str, _: TextLevel, _: &Cancel) -> Result<TextHandle, BoxError> {
  ///     Err("not in this example".into())
  ///   }
  /// }
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = the_view::testing::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// the_view::testing::readers(&store, "readers")?;
  /// let view = View::open(&store, "readers")?;
  /// let refused = Sentences.resolve_words(&store, &view, "tiny-bert", 6, &Cancel::new());
  ///
  /// assert!(refused.is_err_and(|error| error.to_string().contains("word targets")));
  /// # Ok(())
  /// # }
  /// ```
  fn resolve_words(
    &self,
    store: &Store,
    view: &View,
    model: &str,
    layer: usize,
    cancel: &Cancel,
  ) -> Result<TextHandle, BoxError> {
    let _ = (store, view, layer, cancel);

    Err(format!("this text provider makes no word targets, so `{model}` cannot be read at a hidden layer").into())
  }
}

/// Writes `ids` and their `vectors` (`ids.len()` rows of `dim`, row-major) into `dir` as [`TEXT_IDS`] and
/// [`TEXT_VECTORS`], and returns the entries of both files.
///
/// # Errors
///
/// [`VerdictError::Shape`] when `dim` is 0, the vectors are not one row per id, or the ids are 0 or not strictly
/// rising; [`VerdictError::Store`] when a file cannot be written.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_store::{Determinism, Recipe, Store, producer};
/// use the_verdict::artifacts::text::{read_text_vectors, write_text_vectors};
///
/// let root = the_view::testing::tempdir()?;
/// let store = Store::open(root.path())?;
/// let recipe = Recipe::new("text.vectors", producer!("example", 1));
///
/// let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
///   Ok(write_text_vectors(dir, &[3, 8], &[1.0, 0.0, 0.0, 1.0], 2)?)
/// })?;
/// let texts = read_text_vectors(&artifact)?;
///
/// assert_eq!(texts.ids, [3, 8]);
/// assert_eq!(texts.vectors.row(1), [0.0, 1.0]);
/// # Ok(())
/// # }
/// ```
pub fn write_text_vectors(
  dir: &Path,
  ids: &[u64],
  vectors: &[f32],
  dim: usize,
) -> Result<Vec<FileEntry>, VerdictError> {
  check_rows(ids, vectors.len(), dim, "vectors")?;

  Ok(vec![
    NpyWriter::write_vec(dir, TEXT_IDS, ids)?,
    NpyWriter::write_array(dir, TEXT_VECTORS, &[ids.len() as u64, dim as u64], vectors)?,
  ])
}

/// Reads the text vectors [`write_text_vectors`] wrote into `artifact`, widened to f64.
///
/// # Errors
///
/// [`VerdictError::Store`] when a file is missing or of another dtype, and [`VerdictError::Shape`] when the vectors
/// are not one row per id or the ids are not strictly rising.
pub fn read_text_vectors(artifact: &Artifact) -> Result<TextVectors, VerdictError> {
  let ids = Npy::open(artifact.path(TEXT_IDS)?)?;
  let ids = ids.as_slice::<u64>()?.to_vec();
  let vectors = Npy::open(artifact.path(TEXT_VECTORS)?)?;
  let dim = table_width(&vectors, "vectors")?;
  let values = vectors.as_slice::<f32>()?;

  check_rows(&ids, values.len(), dim, "vectors")?;

  Ok(TextVectors {
    ids,
    vectors: Embeddings::from_f32(values, dim)?,
  })
}

/// Writes `ids` and their piece counts (`ids.len()` rows of `width`, row-major, zero padded) into `dir` as
/// [`TEXT_IDS`] and [`PIECES`], and returns the entries of both files.
///
/// # Errors
///
/// As [`write_text_vectors`].
pub fn write_pieces(dir: &Path, ids: &[u64], pieces: &[u16], width: usize) -> Result<Vec<FileEntry>, VerdictError> {
  check_rows(ids, pieces.len(), width, "pieces")?;

  Ok(vec![
    NpyWriter::write_vec(dir, TEXT_IDS, ids)?,
    NpyWriter::write_array(dir, PIECES, &[ids.len() as u64, width as u64], pieces)?,
  ])
}

/// Reads the piece counts [`write_pieces`] wrote into `artifact`.
///
/// # Errors
///
/// As [`read_text_vectors`].
pub fn read_pieces(artifact: &Artifact) -> Result<PieceCounts, VerdictError> {
  let files = open_pieces(artifact)?;

  Ok(PieceCounts::from_rows(
    files.ids.as_slice::<u64>()?,
    files.table.as_slice::<u16>()?,
    files.width,
  ))
}

/// The two files of a piece counts artifact, opened and checked: one row of `width` counts per id.
#[derive(Debug)]
pub struct PieceFiles {
  /// The content ids, u64, non-zero and strictly rising.
  pub ids: Npy,
  /// The counts, u16, row-major: one row of `width` per id, each word's count in order and zero padded.
  pub table: Npy,
  /// The counts in a row, above 0.
  pub width: usize,
}

/// Opens the two files [`write_pieces`] wrote into `artifact` and checks them, copying no value: for a reader that
/// lays the counts out its own way, where [`read_pieces`] builds the [`PieceCounts`].
///
/// # Errors
///
/// As [`read_text_vectors`].
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_store::{Determinism, Recipe, Store, producer};
/// use the_verdict::artifacts::text::{open_pieces, write_pieces};
///
/// let root = the_view::testing::tempdir()?;
/// let store = Store::open(root.path())?;
/// let recipe = Recipe::new("text.pieces", producer!("example", 1));
///
/// let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
///   Ok(write_pieces(dir, &[3, 8], &[2, 1, 0, 4, 0, 0], 3)?)
/// })?;
/// let files = open_pieces(&artifact)?;
///
/// assert_eq!(files.width, 3);
/// assert_eq!(files.ids.as_slice::<u64>()?, [3, 8]);
/// assert_eq!(files.table.as_slice::<u16>()?, [2, 1, 0, 4, 0, 0]);
/// # Ok(())
/// # }
/// ```
pub fn open_pieces(artifact: &Artifact) -> Result<PieceFiles, VerdictError> {
  let ids = Npy::open(artifact.path(TEXT_IDS)?)?;
  let table = Npy::open(artifact.path(PIECES)?)?;
  let width = table_width(&table, "pieces")?;

  check_rows(ids.as_slice::<u64>()?, table.as_slice::<u16>()?.len(), width, "pieces")?;

  Ok(PieceFiles { ids, table, width })
}

/// The row width of a two-dimensional table `name`.
fn table_width(table: &Npy, name: &str) -> Result<usize, VerdictError> {
  match table.shape() {
    &[_, width] => usize::try_from(width)
      .map_err(|_| VerdictError::Shape(format!("{name}: a row of {width} values does not fit memory"))),
    shape => Err(VerdictError::Shape(format!(
      "{name}: shape {shape:?} is not a table of rows"
    ))),
  }
}

/// Refuses a table of `values` that is not one row of `width` per id, or ids that are 0 or not strictly rising.
fn check_rows(ids: &[u64], values: usize, width: usize, name: &str) -> Result<(), VerdictError> {
  if width == 0 || ids.len().checked_mul(width) != Some(values) {
    return Err(VerdictError::Shape(format!(
      "{name}: {values} values are not {} rows of {width}",
      ids.len()
    )));
  }

  if ids.first() == Some(&0) || ids.windows(2).any(|pair| pair[0] >= pair[1]) {
    return Err(VerdictError::Shape(format!(
      "{name}: content ids must be non-zero and strictly rising"
    )));
  }

  Ok(())
}
