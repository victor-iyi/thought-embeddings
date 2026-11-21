//! [`PerProcess`]: a value built once per process, and built again in a forked child.

use std::sync::Mutex;

use crate::wait::lock;

// A `OnceLock` cannot be built again: after a fork the child would hold a runtime or a pool whose threads exist only
// in the parent. The value is leaked, so a reference to it lives for ever; a child forgets the parent's (dropping it
// would join threads that are not there) and builds its own.
/// A value built on first use in each process; its one caller outside the store is `the-io`'s runtime.
///
/// # Examples
///
/// ```
/// use the_store::io::PerProcess;
///
/// static ANSWER: PerProcess<u32> = PerProcess::new();
///
/// let first = ANSWER.get_or_try_init(|| Ok::<_, ()>(42))?;
/// let again = ANSWER.get_or_try_init(|| Err(()))?;
///
/// assert!(std::ptr::eq(first, again), "built once");
/// # Ok::<(), ()>(())
/// ```
#[doc(hidden)]
pub struct PerProcess<T: 'static> {
  /// The process the value was built in, and the value.
  value: Mutex<Option<(u32, &'static T)>>,
}

impl<T: Send + Sync + 'static> PerProcess<T> {
  /// Nothing built yet.
  #[must_use]
  pub const fn new() -> Self {
    Self {
      value: Mutex::new(None),
    }
  }

  /// The value of this process, built by `build` on first use; a forked child builds its own.
  ///
  /// `build` runs under a lock, so at most one value is ever built per process.
  ///
  /// # Errors
  ///
  /// `build`'s error; the next call tries again.
  pub fn get_or_try_init<E>(&'static self, build: impl FnOnce() -> Result<T, E>) -> Result<&'static T, E> {
    self.get_at(std::process::id(), build)
  }

  /// [`PerProcess::get_or_try_init`] as if this process were `pid`; tests use it to stand for a fork.
  ///
  /// # Errors
  ///
  /// `build`'s error.
  #[doc(hidden)]
  pub fn get_at<E>(&self, pid: u32, build: impl FnOnce() -> Result<T, E>) -> Result<&'static T, E> {
    let mut slot = lock(&self.value);

    if let Some((owner, value)) = *slot
      && owner == pid
    {
      return Ok(value);
    }

    // Another process's value is forgotten, never dropped: it is leaked already.
    let made: &'static T = Box::leak(Box::new(build()?));
    *slot = Some((pid, made));

    Ok(made)
  }
}

impl<T: Send + Sync + 'static> Default for PerProcess<T> {
  fn default() -> Self {
    Self::new()
  }
}
