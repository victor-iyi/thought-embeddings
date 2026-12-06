//! [`IoError`]: why a bridge between threads and the runtime gave no value.

use std::any::Any;

/// What a refused blocking call names as its replacement, until [`IoError::instead`] names one.
pub(crate) const ASYNC_FORM: &str = "the `_async` form of this call";

/// Why [`block_on`](crate::block_on), [`compute`](crate::compute), [`blocking`](crate::blocking) or a
/// [`Flight`](crate::Flight) gave no value.
///
/// No message carries a URL, a query string or a token.
///
/// # Examples
///
/// ```
/// use the_io::IoError;
///
/// let refused = IoError::SyncOnWorker { use_instead: "x" }.instead("`fetch_async`");
/// assert!(refused.to_string().contains("`fetch_async`"));
/// ```
#[derive(Debug, thiserror::Error)]
pub enum IoError {
  /// The caller's cancel fired before the value was ready.
  #[error("cancelled")]
  Cancelled,
  /// The work panicked.
  #[error("the work panicked: {what}")]
  Panicked {
    /// The panic's message.
    what: String,
  },
  /// A blocking call on a thread of the async runtime, which must never block.
  #[error("this call blocks, and an async runtime thread must never block; use {use_instead}")]
  SyncInsideRuntime {
    /// The call to use there.
    use_instead: &'static str,
  },
  /// A blocking call on a rayon worker, which would hold the worker while it waits on the runtime.
  #[error(
    "this call blocks, and a rayon worker must not wait on the async runtime; use {use_instead}, or call it from \
     another thread"
  )]
  SyncOnWorker {
    /// The call to use there.
    use_instead: &'static str,
  },
  /// The global rayon pool was asked for in a forked child, where its threads do not exist.
  #[error("the global rayon pool does not exist in a forked child process; pass a pool built in this process")]
  Forked,
  /// The runtime or a pool could not start its threads.
  #[error("cannot start the async runtime or a thread pool")]
  Runtime(#[source] std::io::Error),
  /// The work ended without a result.
  #[error("the work ended without giving a result")]
  Closed,
}

impl IoError {
  /// This error naming `name` as the call to use instead; only the two thread refusals carry one.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_io::IoError;
  ///
  /// let renamed = IoError::SyncInsideRuntime { use_instead: "x" }.instead("`pin_async`");
  /// assert!(matches!(renamed, IoError::SyncInsideRuntime { use_instead: "`pin_async`" }));
  /// assert!(matches!(IoError::Closed.instead("`pin_async`"), IoError::Closed));
  /// ```
  #[must_use]
  pub fn instead(self, name: &'static str) -> Self {
    match self {
      Self::SyncInsideRuntime { .. } => Self::SyncInsideRuntime { use_instead: name },
      Self::SyncOnWorker { .. } => Self::SyncOnWorker { use_instead: name },
      other => other,
    }
  }

  /// Why a joined task gave no value: [`IoError::Panicked`] carrying `what` for a panic, else
  /// [`IoError::Cancelled`] for a task the runtime cancelled or aborted.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_io::IoError;
  ///
  /// let cancel = the_store::Cancel::new();
  /// let task = the_io::try_runtime()?.spawn(std::future::pending::<()>());
  ///
  /// task.abort();
  ///
  /// let joined = the_io::block_on(task, &cancel)?;
  ///
  /// let ended = joined.map_err(|error| IoError::joined(&error, "a fetch task panicked"));
  ///
  /// assert!(matches!(ended, Err(IoError::Cancelled)));
  /// # Ok::<(), IoError>(())
  /// ```
  #[must_use]
  pub fn joined(error: &tokio::task::JoinError, what: &str) -> Self {
    if error.is_panic() {
      Self::Panicked { what: what.to_owned() }
    } else {
      Self::Cancelled
    }
  }
}

/// The error for a panic that carried `payload`.
pub(crate) fn panicked(payload: &(dyn Any + Send)) -> IoError {
  IoError::Panicked {
    what: panic_message(payload),
  }
}

/// The message of a panic that carried `payload`, or a note that it had none.
pub(crate) fn panic_message(payload: &(dyn Any + Send)) -> String {
  payload
    .downcast_ref::<&str>()
    .map(|text| (*text).to_owned())
    .or_else(|| payload.downcast_ref::<String>().cloned())
    .unwrap_or_else(|| "a panic with no message".to_owned())
}
