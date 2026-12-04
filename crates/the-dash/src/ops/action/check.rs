//! The checks an action's fields pass before a command is built: each name against the workspace that should know it,
//! a push's folder against the store and the workspace it could swallow, and an override against reaching past one
//! argument.

use std::path::{Path, PathBuf};

use the_store::Key;

use super::Context;
use crate::ops::host::Experiment;
use crate::ops::{NAME_BYTES, Name, PATH_BYTES};

/// The folder git keeps a repository in: nothing inside one is ever a tier.
const GIT_DIR: &str = ".git";

/// The folder a tier keeps its artifacts in: what a tier made before markers shows of itself.
const TIER_OBJECTS: &str = "objects";

/// What a sync job does with its tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Use {
  /// Writes to it: only an empty folder or a marked tier.
  Push,
  /// Reads it: a tier made before markers too, known by its `objects/`.
  Status,
}

impl Context<'_> {
  /// Checks that `experiment` exists and is planned on `dataset`; the catalogue's entry when there is a catalogue.
  pub(super) fn experiment(&self, experiment: &Name, dataset: &Name) -> Result<Option<&Experiment>, String> {
    self.dataset(dataset)?;

    let Some(catalogue) = self.catalogue else {
      return Ok(None);
    };

    let known = catalogue
      .experiment(experiment)
      .ok_or_else(|| format!("the catalogue has no experiment `{experiment}`"))?;

    if !known.datasets.contains(dataset) {
      let planned: Vec<&str> = known.datasets.iter().map(Name::as_str).collect();

      return Err(format!(
        "the experiment `{experiment}` is planned on {}, not on `{dataset}`",
        planned.join(", ")
      ));
    }

    Ok(Some(known))
  }

  /// Checks that `dataset` is one the workspace knows.
  pub(super) fn dataset(&self, dataset: &Name) -> Result<(), String> {
    match self.catalogue {
      Some(catalogue) if catalogue.dataset(dataset).is_none() => {
        Err(format!("the workspace knows no dataset `{dataset}`"))
      }
      _ => Ok(()),
    }
  }

  /// The subjects of `dataset` when the store holds its index; `None` when they are not known here.
  pub(super) fn subjects(&self, dataset: &Name) -> Option<&[Name]> {
    let known = self.catalogue?.dataset(dataset)?;

    (known.built && !known.subjects.is_empty()).then_some(known.subjects.as_slice())
  }

  /// Checks that `subject` is a subject of `dataset`, when the store holds its index.
  pub(super) fn subject(&self, dataset: &Name, subject: &Name) -> Result<(), String> {
    match self.subjects(dataset) {
      Some(subjects) if !subjects.contains(subject) => {
        let names: Vec<&str> = subjects.iter().map(Name::as_str).collect();

        Err(format!(
          "`{dataset}` has no subject `{subject}`; its subjects are {}",
          names.join(", ")
        ))
      }
      _ => Ok(()),
    }
  }

  /// Checks that `fold` is one of the leave-one-subject-out folds of `dataset`, when the store holds its index.
  pub(super) fn fold(&self, dataset: &Name, fold: u32) -> Result<(), String> {
    match self.subjects(dataset) {
      Some(subjects) if usize::try_from(fold).ok().is_none_or(|fold| fold >= subjects.len()) => Err(format!(
        "`{dataset}` has {} folds, from 0; there is no fold {fold}",
        subjects.len()
      )),
      _ => Ok(()),
    }
  }

  /// Checks that `device` is `auto` or names a compiled backend, as `BACKEND` or `BACKEND:N`.
  pub(super) fn device(&self, device: &Name) -> Result<(), String> {
    if device == "auto" || self.backends.is_empty() {
      return Ok(());
    }

    let (backend, index) = device.split_once(':').unwrap_or((device, "0"));

    if index.is_empty() || !index.bytes().all(|byte| byte.is_ascii_digit()) {
      return Err(format!("the device `{device}` is not BACKEND or BACKEND:N"));
    }

    if !self.backends.iter().any(|built| built == backend) {
      return Err(format!(
        "the backend `{backend}` is not compiled into this build; it has {}",
        self.backends.join(", ")
      ));
    }

    Ok(())
  }

  /// Checks that `model` is in the registry.
  pub(super) fn model(&self, model: &Name) -> Result<(), String> {
    match self.registry {
      Some(registry) if !registry.entries().iter().any(|entry| entry.name == model.as_str()) => {
        Err(format!("the registry has no model `{model}`"))
      }
      _ => Ok(()),
    }
  }

  /// The run `id` names in the store: a key, a unique prefix, a name, `PLAN#index` or a `keep.` pin.
  pub(super) fn run(&self, id: &Name) -> Result<Key, String> {
    the_runs::list::resolve(self.store, id).map_err(|error| the_store::WithCauses(&error).to_string())
  }

  /// The remote tier a sync job uses: the configured one, or `given`, an existing folder by absolute path that is the
  /// configured tier, empty, or a tier already (it holds [`the_store::TIER_MARKER`]; for a status, an `objects/` will
  /// do); never the store, the workspace, a folder inside the store, a folder that holds either, a folder inside a git
  /// folder, or one inside the workspace but outside its `res/`.
  pub(super) fn tier(&self, given: Option<&str>, using: Use) -> Result<PathBuf, String> {
    let Some(given) = given else {
      return self
        .remote
        .map(Path::to_path_buf)
        .ok_or_else(|| "no remote tier is configured: name one by absolute path in `remote`".to_owned());
    };

    let path = Path::new(given);

    if given.is_empty() || given.len() > PATH_BYTES || given.chars().any(char::is_control) {
      return Err("`remote` is not a folder's path".to_owned());
    }

    if !path.is_absolute() {
      return Err(format!("`remote` must be an absolute path, not `{given}`"));
    }

    let real = std::fs::canonicalize(path)
      .ok()
      .filter(|real| real.is_dir())
      .ok_or_else(|| format!("`remote` names no existing folder: `{given}`"))?;

    if self
      .remote
      .and_then(|remote| std::fs::canonicalize(remote).ok())
      .is_some_and(|remote| remote == real)
    {
      return Ok(path.to_path_buf());
    }

    let store = std::fs::canonicalize(self.store.root()).unwrap_or_else(|_| self.store.root().to_path_buf());

    if real.starts_with(&store) || store.starts_with(&real) {
      return Err(format!(
        "`remote` is the store, a folder inside it, or a folder that holds it: `{given}`"
      ));
    }

    if real.components().any(|part| part.as_os_str() == GIT_DIR) {
      return Err(format!("`remote` is inside a git folder: `{given}`"));
    }

    // The workspace holds code and the catalogue; only its `res/` holds what thought-embeddings makes.
    if let Some(workspace) = the_store::find_workspace(&store) {
      if workspace.starts_with(&real) {
        return Err(format!(
          "`remote` is the workspace or a folder that holds it: `{given}`"
        ));
      }

      if real.starts_with(workspace) && !real.starts_with(workspace.join(the_store::RES_DIR)) {
        return Err(format!(
          "`remote` is inside the workspace but outside its `{}/`: `{given}`",
          the_store::RES_DIR
        ));
      }
    }

    let empty = std::fs::read_dir(&real).is_ok_and(|mut entries| entries.next().is_none());

    let marked = real.join(the_store::TIER_MARKER).is_file();
    let old = using == Use::Status && real.join(TIER_OBJECTS).is_dir();

    if !empty && !marked && !old {
      return Err(format!(
        "`remote` holds other files and no `{}` marker: name an empty folder or a tier a push made. A tier made \
         before markers is adopted by configuring it as the remote, or by one push from a shell: \
         `the --remote DIR store push`: `{given}`",
        the_store::TIER_MARKER
      ));
    }

    Ok(path.to_path_buf())
  }
}

/// Checks that `field` reads as `PATH=VALUE` with a dotted path and no control character, at most [`NAME_BYTES`].
pub(super) fn setting(field: &str) -> Result<(), String> {
  let Some((path, _)) = field.split_once('=') else {
    return Err(format!("a `set` field is PATH=VALUE, not {field:?}"));
  };

  let fits = field.len() <= NAME_BYTES
    && !path.is_empty()
    && path
      .bytes()
      .all(|byte| byte.is_ascii_alphanumeric() || byte == b'.' || byte == b'_')
    && !field.chars().any(char::is_control);

  if fits {
    Ok(())
  } else {
    Err(format!("a `set` field is PATH=VALUE with a dotted path, not {field:?}"))
  }
}
