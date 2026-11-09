//! The process environment with a host's defaults beneath it, read without ever writing the environment.
//!
//! A host (the `the` binary) registers defaults once with [`set_env_defaults`], from its `.env` file, say; every
//! reader of a `THE_*` variable goes through [`env_var`], which takes the process's value when it is set and not
//! empty, else the default. Nothing calls `std::env::set_var`, so no reader can race a writer.
//!
//! ```
//! // Without a registered default, an unset variable stays unset.
//! assert_eq!(the_store::env_var("THE_EXAMPLE_NEVER_SET"), None);
//! ```

use std::collections::HashMap;
use std::env;
use std::ffi::OsString;
use std::sync::OnceLock;

/// The defaults the host registered with [`set_env_defaults`]; set at most once.
static DEFAULTS: OnceLock<HashMap<String, OsString>> = OnceLock::new();

/// Registers `pairs` as the defaults [`env_var`] falls back to; returns `false` (and changes nothing) if already set.
///
/// Note:
///     The first registration wins, as for [`anchor`](crate::anchor), so a host cannot be redirected after the fact.
///     A name listed twice keeps its last value, as a later line of a `.env` file overrides an earlier one.
pub fn set_env_defaults(pairs: impl IntoIterator<Item = (String, String)>) -> bool {
  let defaults = pairs
    .into_iter()
    .map(|(name, value)| (name, OsString::from(value)))
    .collect();

  DEFAULTS.set(defaults).is_ok()
}

/// The variable `name`: the process's value when set and not empty, else the registered default when not empty.
#[must_use]
pub fn env_var(name: &str) -> Option<OsString> {
  pick(env::var_os(name), || {
    DEFAULTS.get().and_then(|defaults| defaults.get(name)).cloned()
  })
}

/// The process's value if not empty, else `default`'s if not empty; an empty value counts as unset in both.
///
/// # Arguments
///
/// * `process` - the variable's value in the process environment, if set.
/// * `default` - finds the registered default; called only when `process` is unset or empty.
fn pick(process: Option<OsString>, default: impl FnOnce() -> Option<OsString>) -> Option<OsString> {
  let present = |value: &OsString| !value.is_empty();

  process.filter(present).or_else(|| default().filter(present))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_set_process_value_wins_without_consulting_the_default() {
    let unreachable = || -> Option<OsString> { panic!("the default must not be read") };
    assert_eq!(pick(Some("/shell".into()), unreachable), Some("/shell".into()));
  }

  #[test]
  fn an_unset_or_empty_process_value_falls_back_to_the_default() {
    for process in [None, Some(OsString::new())] {
      assert_eq!(pick(process, || Some("/file".into())), Some("/file".into()));
    }
  }

  #[test]
  fn an_empty_default_counts_as_unset() {
    assert_eq!(pick(None, || Some(OsString::new())), None);
    assert_eq!(pick(None, || None), None);
  }
}
