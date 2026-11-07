//! Where the corpus and its reference digests live when nobody names them: beside the store, in the checkout's `res/`.

use std::env;
use std::ffi::OsString;
use std::path::PathBuf;

use zte_store::checkout_res;

use crate::IngestError;

/// The environment variable that names the corpus folder (the extract holding `Matlab files`); it must be absolute.
pub const CORPUS_ENV: &str = "ZTE_CORPUS";

/// The environment variable that names the folder of `tools/parity` reference digests; it must be absolute.
pub const PARITY_ENV: &str = "ZTE_PARITY";

/// The corpus folder inside the checkout's `res/`.
pub(crate) const CORPUS_DIR: &str = "data/zuco";

/// The reference-digest folder inside the checkout's `res/`.
pub(crate) const PARITY_DIR: &str = "parity";

/// The corpus folder to use when none is given: `$ZTE_CORPUS`, else `res/data/zuco` in the checkout.
///
/// # Errors
///
/// [`IngestError::NoDefault`] if neither is there, [`IngestError::RelativeEnv`] if the variable is relative, or
/// [`IngestError::Store`] if the current directory cannot be read.
pub fn default_corpus() -> Result<PathBuf, IngestError> {
  default_dir("corpus", CORPUS_ENV, CORPUS_DIR)
}

/// The reference-digest folder to use when none is given: `$ZTE_PARITY`, else `res/parity` in the checkout.
///
/// # Errors
///
/// [`IngestError::NoDefault`] if neither is there, [`IngestError::RelativeEnv`] if the variable is relative, or
/// [`IngestError::Store`] if the current directory cannot be read.
pub fn default_parity() -> Result<PathBuf, IngestError> {
  default_dir("reference digest", PARITY_ENV, PARITY_DIR)
}

fn default_dir(what: &'static str, var: &'static str, relative: &str) -> Result<PathBuf, IngestError> {
  let set = env::var_os(var).filter(|value| !value.is_empty());
  // The checkout is only looked for when the variable is unset.
  let res = if set.is_some() { None } else { checkout_res()? };

  pick(what, var, set, res, relative)
}

// An explicitly set variable wins even if its folder is missing, so the later error names what the user asked for.
fn pick(
  what: &'static str,
  var: &'static str,
  set: Option<OsString>,
  res: Option<PathBuf>,
  relative: &str,
) -> Result<PathBuf, IngestError> {
  if let Some(dir) = set.map(PathBuf::from) {
    // A relative value would name a different folder in every directory the variable follows the user into.
    if dir.is_relative() {
      return Err(IngestError::RelativeEnv { var, path: dir });
    }

    return Ok(dir);
  }

  let tried = res.map(|res| res.join(relative));
  match tried {
    Some(dir) if dir.is_dir() => Ok(dir),
    tried => Err(IngestError::NoDefault { what, var, tried }),
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  type TestResult = Result<(), Box<dyn std::error::Error>>;

  #[test]
  fn an_absolute_variable_wins_then_the_checkout_folder_then_a_named_error() -> TestResult {
    let res = tempfile::tempdir()?;
    let named = Some(OsString::from("/named/corpus"));
    let found = pick("corpus", CORPUS_ENV, named, Some(res.path().to_owned()), CORPUS_DIR)?;
    assert_eq!(found, PathBuf::from("/named/corpus"));

    let missing = pick("corpus", CORPUS_ENV, None, Some(res.path().to_owned()), CORPUS_DIR);
    assert!(
      matches!(&missing, Err(IngestError::NoDefault { tried: Some(dir), .. }) if dir.ends_with(CORPUS_DIR)),
      "{missing:?}"
    );

    std::fs::create_dir_all(res.path().join(CORPUS_DIR))?;
    let found = pick("corpus", CORPUS_ENV, None, Some(res.path().to_owned()), CORPUS_DIR)?;
    assert_eq!(found, res.path().join(CORPUS_DIR));

    let relative = pick(
      "corpus",
      CORPUS_ENV,
      Some(OsString::from("res/data/zuco")),
      None,
      CORPUS_DIR,
    );
    assert!(matches!(
      relative,
      Err(IngestError::RelativeEnv { var: CORPUS_ENV, .. })
    ));

    let outside = pick("reference digest", PARITY_ENV, None, None, PARITY_DIR);
    assert!(matches!(outside, Err(IngestError::NoDefault { tried: None, .. })));
    Ok(())
  }
}
