//! How a fetch deals with a host that fails or goes quiet: how often and after what pause it tries again, what counts
//! as progress, how long it waits for a silent host, and what makes a failure transient or permanent.

use std::time::{Duration, Instant};

use the_adapter::IngestError;
use the_store::Cancel;
use tracing::warn;

use super::{ATTEMPTS, TARGET, fetch_error};

/// Half the pause before the first retry.
///
/// The pause after the `n`th failure in a row without progress is `RETRY_BASE * 2^n`: 2 s, 4 s, 8 s with
/// [`ATTEMPTS`] = 4. An attempt that made progress starts `n` over; a host's `Retry-After` can make a pause longer.
const RETRY_BASE: Duration = Duration::from_secs(1);

/// How often a pause between attempts looks at the cancellation flag.
const PAUSE_SLICE: Duration = Duration::from_millis(50);

// A host that goes silent inside a reply without closing the connection (a dropped route, an address translation
// that timed out) would otherwise hold its download for good, and a cancellation could not reach the blocked read.
// This bounds one read, not the reply: a large file still streams for hours.
/// The longest silence of a host inside a reply before the attempt is given up, to be retried from where it stopped.
const STALL_TIMEOUT: Duration = Duration::from_secs(60);

// Each retry resumes where the last attempt stopped, so an attempt that added bytes is progress, not a repeat: only
// attempts that add less than this count against the limit. Small enough that any working link passes it, large
// enough that a host handing out a few bytes per connection is still given up on.
/// Bytes an attempt must add to its file, beyond the most the file ever held, to count as progress.
const PROGRESS: u64 = 1 << 20;

/// The longest pause a host may ask for with `Retry-After`; it is given no more than this.
const PATIENCE: Duration = Duration::from_secs(120);

/// How a fetch treats a host that fails: how often and after what pause it retries, and how long it waits.
#[derive(Debug, Clone, Copy)]
pub(super) struct Retry {
  /// Attempts in a row that may fail transiently without progress before the failure is final (at least 1).
  pub(super) attempts: u32,
  /// The pause after the first failed attempt; each later pause doubles it.
  pub(super) base: Duration,
  /// The longest wait for the next bytes of a reply.
  pub(super) stall: Duration,
  /// Bytes an attempt must add beyond the most its file ever held to count as progress.
  pub(super) progress: u64,
  /// The longest pause a host's `Retry-After` is honoured for.
  pub(super) patience: Duration,
}

impl Retry {
  /// What [`fetch`](super::fetch) uses.
  ///
  /// [`ATTEMPTS`] attempts without progress, pauses that double from twice [`RETRY_BASE`], and a minute's patience
  /// with a silent host.
  pub(super) const DEFAULT: Self = Self {
    attempts: ATTEMPTS,
    base: RETRY_BASE,
    stall: STALL_TIMEOUT,
    progress: PROGRESS,
    patience: PATIENCE,
  };

  /// The pause after the `attempt`th failure in a row without progress (1-based): `base * 2^attempt`, saturating.
  pub(super) fn pause(&self, attempt: u32) -> Duration {
    self.base.saturating_mul(1_u32.checked_shl(attempt).unwrap_or(u32::MAX))
  }

  /// The pause after the `attempt`th failure in a row without progress, when the host asked for `after`.
  ///
  /// It is the longer of the policy's own pause and the host's ask, the ask cut to [`Retry::patience`].
  pub(super) fn wait(&self, attempt: u32, after: Option<Duration>) -> Duration {
    self.pause(attempt).max(after.unwrap_or_default().min(self.patience))
  }

  /// Calls `attempt` (with its 1-based number) until it succeeds or its failure is final.
  ///
  /// A failure is final if it is permanent, or once [`Retry::attempts`] attempts in a row failed transiently without
  /// progress. The run pauses between attempts.
  ///
  /// A failed attempt that made progress ([`Failure::with_progress`]: it added at least [`Retry::progress`] bytes
  /// past the most its file ever held) starts the count over, and the pauses with it. So a long download on a link
  /// that keeps dropping goes on for as long as each attempt gets that much further.
  ///
  /// `what` names what is attempted (a URL, a file) in the log.
  ///
  /// # Errors
  ///
  /// The last attempt's error; a cancellation (from an attempt or during a pause) at once.
  pub(super) fn run<T>(
    &self,
    cancel: &Cancel,
    what: &str,
    mut attempt: impl FnMut(u32) -> Result<T, Failure>,
  ) -> Result<T, IngestError> {
    let mut number = 0;
    let mut stalled = 0;

    loop {
      number += 1;

      match attempt(number) {
        Ok(value) => return Ok(value),
        // A cancellation is never transient: it reaches here only through `From<IngestError>`, which is permanent.
        Err(failure) if failure.transient => {
          stalled = if failure.progressed { 0 } else { stalled + 1 };

          if stalled >= self.attempts {
            return Err(*failure.error);
          }

          let wait = self.wait(stalled.max(1), failure.after);

          warn!(
            target: TARGET,
            what,
            attempt = number,
            progressed = failure.progressed,
            wait_ms = wait.as_millis(),
            error = %failure.error,
            "transient failure; retrying"
          );

          pause(cancel, wait)?;
        }
        Err(failure) => return Err(*failure.error),
      }
    }
  }
}

/// Sleeps `duration`, waking every [`PAUSE_SLICE`] to see whether `cancel` fired.
///
/// # Errors
///
/// [`IngestError::Cancelled`] as soon as `cancel` fires.
fn pause(cancel: &Cancel, duration: Duration) -> Result<(), IngestError> {
  let until = Instant::now() + duration;

  loop {
    if cancel.is_cancelled() {
      return Err(IngestError::Cancelled);
    }

    let left = until.saturating_duration_since(Instant::now());

    if left.is_zero() {
      return Ok(());
    }

    std::thread::sleep(left.min(PAUSE_SLICE));
  }
}

// The error is boxed: a failure travels through every attempt's `Result`, and an engine error is large.
/// One failed attempt: its error, and whether another attempt could succeed.
#[derive(Debug)]
pub(super) struct Failure {
  /// What went wrong.
  error: Box<IngestError>,
  /// Whether the failure may pass (a dropped connection) rather than repeat (a missing file, a full disk).
  pub(super) transient: bool,
  /// Whether the attempt added at least [`Retry::progress`] bytes past the most its file ever held: such a failure
  /// does not count against the retry limit.
  pub(super) progressed: bool,
  /// The pause the host asked for before the next attempt (`Retry-After`), if it did.
  pub(super) after: Option<Duration>,
}

impl Failure {
  /// A failure that another attempt may not see.
  pub(super) fn transient(error: IngestError) -> Self {
    Self {
      error: Box::new(error),
      transient: true,
      progressed: false,
      after: None,
    }
  }

  /// A failure every attempt would repeat.
  pub(super) fn permanent(error: IngestError) -> Self {
    Self {
      transient: false,
      ..Self::transient(error)
    }
  }

  /// This failure, of an attempt that made progress as [`Failure::progressed`] means it (or did not).
  pub(super) fn with_progress(self, progressed: bool) -> Self {
    Self { progressed, ..self }
  }

  // 408 (timeout), 429 (too many requests) and 5xx say "not now"; every other status says "never". A connection that
  // fails or breaks off, a timeout and a failed name lookup may pass.
  /// The failure of a request to `url`: transient unless the host refused it for good or the request is malformed.
  pub(super) fn request(url: &str, error: &ureq::Error) -> Self {
    let transient = matches!(
      error,
      ureq::Error::StatusCode(408 | 429 | 500..=599)
        | ureq::Error::Io(_)
        | ureq::Error::Timeout(_)
        | ureq::Error::HostNotFound
        | ureq::Error::ConnectionFailed
    );

    Self {
      transient,
      ..Self::permanent(fetch_error(url, error))
    }
  }

  // Requests are sent so that a refusal comes back as a reply, not an error: only a reply carries the `Retry-After`
  // of a host that says "too many requests" or "unavailable". Its seconds form is read; a date is not.
  /// The failure a reply's status stands for, with the pause the host asks for; `None` for a success (`2xx`).
  pub(super) fn status(url: &str, reply: &ureq::http::Response<ureq::Body>) -> Option<Self> {
    if reply.status().is_success() {
      return None;
    }

    let after = reply
      .headers()
      .get("retry-after")
      .and_then(|value| value.to_str().ok())
      .and_then(|seconds| seconds.trim().parse().ok())
      .map(Duration::from_secs);

    Some(Self {
      after,
      ..Self::request(url, &ureq::Error::StatusCode(reply.status().as_u16()))
    })
  }
}

impl From<IngestError> for Failure {
  /// A local failure (the filesystem, a cancellation) is permanent: a retry would only repeat it.
  fn from(error: IngestError) -> Self {
    Self::permanent(error)
  }
}
