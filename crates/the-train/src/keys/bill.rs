//! The bill of inputs: every artifact a run reads, each with its content hash and how the run's key names it, read
//! from the store's manifests. Nothing is hashed again.

use rayon::prelude::*;
use the_runs::artifacts::Naming;
use the_store::{Determinism, Key, Store};
use the_verdict::artifacts::text::{TEXT_VECTORS, TextHandle};
use the_view::{Fitted, Frame};

use super::{InputLine, InputsBill, KeysError};
use crate::error::TrainError;

/// The bill of a run that reads `frame`, packed with `fitted`, towards the text vectors of `text`, starting from
/// `imported` weights when a recipe names them: the frame's reads in its order, then the fit, the text targets, the
/// piece counts and the imported weights.
///
/// # Errors
///
/// [`KeysError::Missing`] for an input the store does not hold, and the store's errors.
pub fn bill(
  store: &Store,
  frame: &Frame,
  fitted: Option<&Fitted>,
  text: &TextHandle,
  imported: Option<Key>,
) -> Result<InputsBill, TrainError> {
  // (role, key, group, content when the caller already knows it)
  let mut wanted: Vec<(String, Key, Option<String>, Option<Key>)> = frame
    .reads()
    .into_iter()
    .map(|read| (read.role.name().to_owned(), read.key, read.group, None))
    .collect();

  wanted.extend(fitted.map(|fitted| ("fit".to_owned(), fitted.key(), None, None)));
  // The handle already carries the vectors' group hash; the manifest is still read for its determinism.
  wanted.push((
    "text".to_owned(),
    text.targets,
    Some(vectors_group()),
    Some(text.vectors),
  ));
  wanted.extend(text.pieces.map(|pieces| ("pieces".to_owned(), pieces, None, None)));
  wanted.extend(imported.map(|weights| ("weights".to_owned(), weights, None, None)));

  // One small manifest read per input, collected in order, so the bill is the same at any thread count.
  let reads = wanted
    .into_par_iter()
    .map(|(role, key, group, content)| read_line(store, &role, key, group, content))
    .collect::<Result<Vec<_>, _>>()?;

  Ok(InputsBill {
    reads,
    text: text.spec.clone(),
  })
}

/// One line of a bill: the artifact `key`, read for `role`, all of it or the files under `group`; named by content
/// when its manifest says `Exact`, by key when it says `Recipe`.
///
/// # Errors
///
/// [`KeysError::Missing`] if the store holds no such artifact, and the store's errors.
pub fn line(store: &Store, role: &str, key: Key, group: Option<String>) -> Result<InputLine, TrainError> {
  read_line(store, role, key, group, None)
}

/// The group of the text targets a run reads: the folder of the vectors file, not the ids.
pub(crate) fn vectors_group() -> String {
  TEXT_VECTORS
    .rsplit_once('/')
    .map_or_else(String::new, |(folder, _)| format!("{folder}/"))
}

/// [`line`], its content taken from `known` when the caller already holds it rather than hashed from the manifest.
///
/// # Errors
///
/// As [`line`].
fn read_line(
  store: &Store,
  role: &str,
  key: Key,
  group: Option<String>,
  known: Option<Key>,
) -> Result<InputLine, TrainError> {
  let manifest = store.manifest(&key)?.ok_or_else(|| KeysError::Missing {
    role: role.to_owned(),
    key,
  })?;

  let content = known.unwrap_or_else(|| {
    group
      .as_deref()
      .map_or(manifest.output, |prefix| manifest.group_hash(prefix))
  });

  let named = match manifest.determinism {
    Determinism::Exact => Naming::Content,
    Determinism::Recipe => Naming::Key,
  };

  Ok(InputLine {
    role: role.to_owned(),
    key,
    group,
    content,
    named,
  })
}
