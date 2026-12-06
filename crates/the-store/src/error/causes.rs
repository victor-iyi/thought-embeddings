//! [`WithCauses`]: an error's message followed by the causes under it, for a place that keeps one line of text.

use std::error::Error;
use std::fmt;

/// Shows an error and every cause under it on one line, `message: cause: deeper cause`.
///
/// An error says its own context and leaves its cause to [`Error::source`], so its [`Display`](fmt::Display) alone
/// can drop the reason. Where only text survives (a JSON reply, a record on disk, a Python exception), this keeps the
/// whole chain. Each line comes from [`WithCauses::lines`], so every place that shows a chain skips the same lines.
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

impl<'a> WithCauses<'a> {
  /// The error's message and then each cause that adds something, outermost first.
  ///
  /// A line is left out when it is empty, or when it is the whole of the last line kept or the whole of its tail
  /// after `": "`, as a wrapper that already ends with its cause's words (`cannot read x: no such file`) leaves its
  /// cause nothing to add. A cause that only appears inside the line before, not as its whole tail, is kept: it is a
  /// reason of its own.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{StoreError, WithCauses};
  ///
  /// let denied = std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied");
  /// let error = StoreError::Io { path: "/a: denied".into(), source: denied };
  ///
  /// // The path happens to end with the cause's words, as a wrapper repeating its cause would.
  /// assert_eq!(WithCauses(&error).lines().collect::<Vec<_>>(), ["cannot read or write /a: denied"]);
  ///
  /// let held = std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied");
  /// let error = StoreError::Io { path: "/denied/a".into(), source: held };
  ///
  /// // Inside the line, not its tail: a reason of its own.
  /// assert_eq!(WithCauses(&error).lines().collect::<Vec<_>>(), ["cannot read or write /denied/a", "denied"]);
  /// ```
  pub fn lines(self) -> impl Iterator<Item = String> + 'a {
    let mut cause = Some(self.0);
    let mut last: Option<String> = None;

    std::iter::from_fn(move || {
      while let Some(error) = cause {
        cause = error.source();

        let line = error.to_string();

        if line.is_empty() || last.as_deref().is_some_and(|last| repeats(last, &line)) {
          continue;
        }

        last = Some(line.clone());

        return Some(line);
      }

      None
    })
  }
}

/// Whether `line` adds nothing to `last`: it is all of `last`, or all of what follows a `": "` that ends `last`.
///
/// # Examples
///
/// Shown through [`WithCauses::lines`]'s example, and by the test
/// `a_cause_the_line_before_ends_with_is_skipped_and_one_inside_it_is_kept`.
fn repeats(last: &str, line: &str) -> bool {
  last
    .strip_suffix(line)
    .is_some_and(|head| head.is_empty() || head.ends_with(": "))
}

impl fmt::Display for WithCauses<'_> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    for (at, line) in self.lines().enumerate() {
      if at > 0 {
        f.write_str(": ")?;
      }

      f.write_str(&line)?;
    }

    Ok(())
  }
}

impl fmt::Debug for WithCauses<'_> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Display::fmt(self, f)
  }
}
