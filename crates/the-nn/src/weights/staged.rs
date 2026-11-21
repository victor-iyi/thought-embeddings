//! [`save_staged`]: a save written into a folder of its own beside the weight file, then put in place whole.

use std::io::ErrorKind;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use super::{Saved, WeightsError};
use crate::error::NnError;

/// Counts the stages made in this process, so two made in the same nanosecond still differ.
static STAGES: AtomicU64 = AtomicU64::new(0);

/// The folder inside a stage that the save writes its files into.
const NEW: &str = "new";

/// The folder inside a stage that holds the files the save replaces, until the new ones are all in place.
const OLD: &str = "old";

/// Runs `write` on a path inside a folder of this call's own beside `path`, then puts every file it wrote in place in
/// `path`'s folder, the weight file last. Either every file is the new one, or every name holds what it held before.
///
/// `write` is a save of [`save`](super::save) or [`onnx::export`](crate::onnx::export), which write in place; the
/// [`Saved`] it returns lists the files to move, the weight file first. What stood at each name is set aside in the
/// stage before the first new file moves, and put back if a later move fails. Two saves to one path at once each have
/// a stage of their own.
///
/// # Errors
///
/// [`WeightsError::Path`] for a path with no file name, [`WeightsError::Stage`] when the stage cannot be made or a
/// file cannot be moved, and `write`'s own errors. Nothing of a failed save is left behind.
///
/// # Examples
///
/// ```no_run
/// use std::path::Path;
///
/// use the_nn::model::Model;
/// use the_nn::weights::{self, Format, SaveOptions};
///
/// /// Writes `model` as a burnpack over whatever `model.bpk` held, whole or not at all.
/// fn keep(model: &Model) -> Result<(), the_nn::error::NnError> {
///   let path = Path::new("model.bpk");
///   weights::save_staged(path, |staged| weights::save(model, None, staged, Format::Bpk, &SaveOptions::default()))?;
///
///   Ok(())
/// }
/// ```
pub fn save_staged(path: &Path, write: impl FnOnce(&Path) -> Result<Saved, NnError>) -> Result<Saved, NnError> {
  let failed = |reason: String| -> NnError {
    WeightsError::Stage {
      path: path.to_owned(),
      reason,
    }
    .into()
  };
  let name = path
    .file_name()
    .ok_or_else(|| WeightsError::Path { path: path.to_owned() })?;
  let dir = path.parent().unwrap_or_else(|| Path::new(""));
  let stage = dir.join(format!(".{}.{}.partial", name.to_string_lossy(), unique()));

  std::fs::create_dir_all(stage.join(NEW)).map_err(|error| failed(error.to_string()))?;

  let placed = write(&stage.join(NEW).join(name)).and_then(|saved| {
    let names: Vec<&str> = saved.files.iter().map(|file| file.path.as_str()).collect();
    place(&stage, dir, &names).map_err(failed)?;

    Ok(saved)
  });

  // The stage holds nothing anyone needs now: the new files are in place, or the old ones are back.
  let _ = std::fs::remove_dir_all(&stage);

  placed
}

/// `<pid>.<nanoseconds>.<count>`: a part of a stage's name no other call, in this or any other process, uses.
fn unique() -> String {
  let nanos = SystemTime::now()
    .duration_since(UNIX_EPOCH)
    .map_or(0, |since| since.as_nanos());
  let count = STAGES.fetch_add(1, Ordering::Relaxed);

  format!("{}.{nanos}.{count}", std::process::id())
}

/// Moves the files `names` from the stage's new folder into `dir`, the first one (the weight file) last, once what
/// stood at each name is set aside in the stage; on a failure every name holds what it held before.
fn place(stage: &Path, dir: &Path, names: &[&str]) -> Result<(), String> {
  let (new, old) = (stage.join(NEW), stage.join(OLD));
  std::fs::create_dir_all(&old).map_err(|error| error.to_string())?;

  let mut aside = Vec::with_capacity(names.len());

  for &name in names {
    match std::fs::rename(dir.join(name), old.join(name)) {
      Ok(()) => aside.push(name),
      Err(error) if error.kind() == ErrorKind::NotFound => {}
      Err(error) => {
        restore(stage, dir, &aside, &[]);

        return Err(format!("cannot set {name} aside: {error}"));
      }
    }
  }

  // The weight file last, so the file at the path is the new one only once everything beside it is.
  let mut moved = Vec::with_capacity(names.len());

  for &name in names.iter().rev() {
    if let Err(error) = std::fs::rename(new.join(name), dir.join(name)) {
      restore(stage, dir, &aside, &moved);

      return Err(format!("cannot put {name} in place: {error}"));
    }

    moved.push(name);
  }

  Ok(())
}

/// Takes the new files `moved` back out of `dir` and puts the old ones `aside` back; best effort, since it runs on a
/// failure already being reported.
fn restore(stage: &Path, dir: &Path, aside: &[&str], moved: &[&str]) {
  for name in moved {
    let _ = std::fs::rename(dir.join(name), stage.join(NEW).join(name));
  }

  for name in aside {
    let _ = std::fs::rename(stage.join(OLD).join(name), dir.join(name));
  }
}

#[cfg(test)]
mod tests;
