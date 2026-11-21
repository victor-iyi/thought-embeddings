//! [`OpenUploads`]: a run's uploader handed back unclosed by [`Lifecycle::run_deferred`](super::Lifecycle::run_deferred).

use the_runs::upload::{Counts, Uploader};

use super::LAST_UPLOAD;

/// A run's uploader, still pushing what the run handed it; dropped unclosed, it is closed as
/// [`close`](Self::close) closes it, so no upload is lost.
pub struct OpenUploads {
  /// The uploader; `None` once closed.
  uploader: Option<Uploader>,
}

impl std::fmt::Debug for OpenUploads {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("OpenUploads")
      .field("open", &self.uploader.is_some())
      .finish()
  }
}

impl OpenUploads {
  /// `uploader`, still open.
  pub(super) const fn new(uploader: Uploader) -> Self {
    Self {
      uploader: Some(uploader),
    }
  }

  /// Waits up to [`LAST_UPLOAD`] for the queue to empty, then closes the uploader.
  #[must_use]
  pub fn close(mut self) -> Counts {
    self.shut(true)
  }

  /// Closes the uploader as an attempt's end did before it could be deferred: one more try, no wait.
  pub(super) fn close_now(mut self) {
    self.shut(false);
  }

  /// Closes the uploader, after a wait of up to [`LAST_UPLOAD`] with `wait`; its counts, all zero once closed.
  fn shut(&mut self, wait: bool) -> Counts {
    let Some(uploader) = self.uploader.take() else {
      return Counts::default();
    };

    if wait {
      let _idle = uploader.settle(LAST_UPLOAD);
    }

    let counts = uploader.close();
    tracing::info!(?counts, "the uploader closed");

    counts
  }
}

impl Drop for OpenUploads {
  fn drop(&mut self) {
    self.shut(true);
  }
}
