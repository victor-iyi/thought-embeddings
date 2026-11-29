//! [`WithCauses`]: an error's message followed by the causes under it, for a place that keeps one line of text.

use std::error::Error;
use std::fmt;

/// Shows an error and every cause under it on one line, `message: cause: deeper cause`.
///
/// An error says its own context and leaves its cause to [`Error::source`], so its [`Display`](fmt::Display) alone
/// can drop the reason. Where only text survives (a JSON reply, a record on disk, a Python exception), this keeps the
/// whole chain. A cause whose words the line before already holds is skipped, so nothing is said twice.
///
/// # Examples
///
/// ```
/// use the_store::{Store, StoreError, WithCauses};
///
/// let gone = std::io::Error::new(std::io::ErrorKind::NotFound, "no such file");
/// let error = StoreError::Io { path: "/data/a.npy".into(), source: gone };
///
/// assert_eq!(error.to_string(), "cannot read or write /data/a.npy");
/// assert_eq!(WithCauses(&error).to_string(), "cannot read or write /data/a.npy: no such file");
/// ```
#[derive(Clone, Copy)]
pub struct WithCauses<'a>(pub &'a (dyn Error + 'static));

impl fmt::Display for WithCauses<'_> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let mut last = self.0.to_string();

    f.write_str(&last)?;

    let mut cause = self.0.source();

    while let Some(error) = cause {
      let line = error.to_string();

      if !line.is_empty() && !last.contains(&line) {
        write!(f, ": {line}")?;
        last = line;
      }

      cause = error.source();
    }

    Ok(())
  }
}

impl fmt::Debug for WithCauses<'_> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Display::fmt(self, f)
  }
}
