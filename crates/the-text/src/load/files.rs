//! The files of a registry entry as the store holds them, and the checks of what they claim against the entry.

use std::path::{Path, PathBuf};

use serde_json::Value;
use the_hub::fetch::Snapshot;
use the_hub::source::{ModelSpec, Pooling, PoolingKind};
use the_hub::{ModelEntry, file_recipe};
use the_store::{Key, Store};

use crate::TextError;

/// The sentence-transformers file that names the pooling mode.
const POOLING_CONFIG: &str = "1_Pooling/config.json";

/// The sentence-transformers file that lists the pipeline's modules, a `Normalize` among them or not.
const MODULES: &str = "modules.json";

/// An entry's files in the store: where each is, and its `hub.file` key.
#[derive(Debug)]
pub struct ModelFiles {
  /// The entry's name.
  name: String,
  /// The artifacts.
  snapshot: Snapshot,
  /// Each file's key, by path, sorted.
  keys: Vec<(String, Key)>,
}

impl ModelFiles {
  /// The files of `entry`, all of which must be in the store.
  ///
  /// # Errors
  ///
  /// [`TextError::NotFetched`] when a file is missing (its message is the fetch command), and [`TextError::Hub`]
  /// when a file has no checksum yet or an artifact cannot be read.
  pub fn open(store: &Store, entry: &ModelEntry) -> Result<Self, TextError> {
    Ok(Self {
      name: entry.name.clone(),
      snapshot: Snapshot::open(store, entry)?,
      keys: Self::keys_of(entry)?,
    })
  }

  /// The `hub.file` keys of the entry's files, sorted by path, computed from the registry alone.
  ///
  /// # Errors
  ///
  /// [`TextError::Store`] when a file has no checksum yet.
  pub fn keys_of(entry: &ModelEntry) -> Result<Vec<(String, Key)>, TextError> {
    let mut keys = entry
      .source
      .files
      .iter()
      .map(|file| Ok((file.path.clone(), file_recipe(&entry.source, file)?.key())))
      .collect::<Result<Vec<_>, TextError>>()?;

    keys.sort();

    Ok(keys)
  }

  /// The `hub.file` key of `entry`'s file `path` and where its bytes are, without opening the entry's other files;
  /// `need` says what reads it, for the error.
  ///
  /// # Errors
  ///
  /// [`TextError::Spec`] when the registry lists no such file, [`TextError::NotFetched`] when the store lacks it
  /// (its message is the fetch command), and the store's errors.
  pub fn one(store: &Store, entry: &ModelEntry, path: &str, need: &str) -> Result<(Key, PathBuf), TextError> {
    let (key, bytes) = Self::listed(entry, path, need)?;
    let artifact = store.get(&key)?.ok_or_else(|| TextError::NotFetched {
      name: entry.name.clone(),
      bytes,
    })?;

    Ok((key, artifact.path(path)?))
  }

  /// The `hub.file` key of `entry`'s file `path`, from the registry alone: nothing is looked up in a store; `need`
  /// says what reads it, for the error.
  ///
  /// # Errors
  ///
  /// [`TextError::Spec`] when the registry lists no such file, and [`TextError::Store`] when it has no checksum yet.
  pub fn key_of(entry: &ModelEntry, path: &str, need: &str) -> Result<Key, TextError> {
    Ok(Self::listed(entry, path, need)?.0)
  }

  /// The key and the size of `entry`'s file `path`, as the registry lists it.
  fn listed(entry: &ModelEntry, path: &str, need: &str) -> Result<(Key, u64), TextError> {
    let file = entry.source.file(path).ok_or_else(|| TextError::Spec {
      name: entry.name.clone(),
      reason: format!("the registry lists no {path}, which {need}"),
    })?;

    Ok((file_recipe(&entry.source, file)?.key(), file.bytes))
  }

  /// The entry's name.
  #[must_use]
  pub fn name(&self) -> &str {
    &self.name
  }

  /// Each file's key, by path, sorted.
  #[must_use]
  pub fn keys(&self) -> &[(String, Key)] {
    &self.keys
  }

  /// The key of the file at `path`.
  ///
  /// # Errors
  ///
  /// [`TextError::Spec`] when the entry lists no such file.
  pub fn key(&self, path: &str) -> Result<Key, TextError> {
    self
      .keys
      .iter()
      .find(|(file, _)| file == path)
      .map(|(_, key)| *key)
      .ok_or_else(|| self.missing(path))
  }

  /// Whether the entry lists `path`.
  #[must_use]
  pub fn has(&self, path: &str) -> bool {
    self.keys.iter().any(|(file, _)| file == path)
  }

  /// Where the bytes of `path` are, inside its artifact.
  ///
  /// # Errors
  ///
  /// [`TextError::Spec`] when the entry lists no such file.
  pub fn path(&self, path: &str) -> Result<PathBuf, TextError> {
    if !self.has(path) {
      return Err(self.missing(path));
    }

    Ok(self.snapshot.path(path)?)
  }

  /// The error for a file the entry does not list.
  fn missing(&self, path: &str) -> TextError {
    TextError::Spec {
      name: self.name.clone(),
      reason: format!("the registry lists no file {path:?}, which this encoder reads"),
    }
  }

  /// Checks that the pooling the files name, when they name one, is the entry's.
  ///
  /// `1_Pooling/config.json` names the mode and `modules.json` whether a `Normalize` follows; a file the entry does not
  /// list is not consulted, and the entry's own pooling stands.
  ///
  /// # Errors
  ///
  /// [`TextError::Spec`] when a file names another pooling than the entry, and the errors of reading them.
  pub fn check_pooling(&self, entry: &ModelEntry) -> Result<(), TextError> {
    let ModelSpec::TextEncoder { pooling, .. } = &entry.spec else {
      return Ok(());
    };

    if self.has(POOLING_CONFIG) {
      let found = pooling_mode(&self.path(POOLING_CONFIG)?)?;

      if found != Some(pooling.kind) {
        return Err(self.disagree(format!(
          "{POOLING_CONFIG} names {found:?}, the registry {:?}",
          pooling.kind
        )));
      }
    }

    if self.has(MODULES) {
      let normalize = has_normalize(&self.path(MODULES)?)?;

      if normalize != pooling.normalize {
        return Err(self.disagree(format!(
          "{MODULES} {} a Normalize module, the registry says normalize = {}",
          if normalize { "lists" } else { "does not list" },
          pooling.normalize
        )));
      }
    }

    Ok(())
  }

  /// The error for files that disagree with the entry.
  fn disagree(&self, reason: String) -> TextError {
    TextError::Spec {
      name: self.name.clone(),
      reason,
    }
  }
}

/// Reads a JSON file.
fn read_json(path: &Path) -> Result<Value, TextError> {
  let bytes = std::fs::read(path).map_err(|source| TextError::io(path, source))?;

  serde_json::from_slice(&bytes).map_err(|source| TextError::Json {
    path: path.to_owned(),
    source,
  })
}

/// The one pooling mode `1_Pooling/config.json` turns on, or `None` when it turns on none or several.
fn pooling_mode(path: &Path) -> Result<Option<PoolingKind>, TextError> {
  let config = read_json(path)?;
  let on = |key: &str| config[key].as_bool().unwrap_or(false);
  let modes = [
    ("pooling_mode_mean_tokens", PoolingKind::MaskedMean),
    ("pooling_mode_cls_token", PoolingKind::Cls),
    ("pooling_mode_max_tokens", PoolingKind::Max),
  ];
  let found: Vec<PoolingKind> = modes.iter().filter(|(key, _)| on(key)).map(|&(_, kind)| kind).collect();

  // Modes the encoder does not implement (weighted means, the square-root length mean) count as "several".
  let others = [
    "pooling_mode_mean_sqrt_len_tokens",
    "pooling_mode_weightedmean_tokens",
    "pooling_mode_lasttoken",
  ];

  if others.iter().any(|key| on(key)) {
    return Ok(None);
  }

  Ok(match found.as_slice() {
    [kind] => Some(*kind),
    _ => None,
  })
}

/// Whether `modules.json` lists a module whose type is sentence-transformers' `Normalize`.
fn has_normalize(path: &Path) -> Result<bool, TextError> {
  let modules = read_json(path)?;

  Ok(modules.as_array().is_some_and(|modules| {
    modules
      .iter()
      .any(|module| module["type"].as_str().is_some_and(|kind| kind.ends_with("Normalize")))
  }))
}

/// The pooling a [`ModelSpec`] names: a text encoder's own, a static table's masked mean.
#[must_use]
pub(crate) const fn pooling_of(spec: &ModelSpec) -> Option<Pooling> {
  match spec {
    ModelSpec::TextEncoder { pooling, .. } => Some(*pooling),
    ModelSpec::StaticEmbedding { normalize, .. } => Some(Pooling {
      kind: PoolingKind::MaskedMean,
      normalize: *normalize,
    }),
    ModelSpec::Tokenizer | ModelSpec::LanguageModel => None,
  }
}
