//! How a fetch deals with a host that fails or goes quiet: how often and after what pause it tries again, what counts
//! as progress, how long it waits for a silent host, and what makes a failure transient or permanent.

use std::future::Future;
use std::time::Duration;

use the_adapter::IngestError;
use the_store::Cancel;
use tracing::warn;

use super::{ATTEMPTS, TARGET, fetch_error};
use crate::net::describe;

/// Half the pause before the first retry.
///
/// The pause after the `n`th failure in a row without progress is `RETRY_BASE * 2^n`: 2 s, 4 s, 8 s with
/// [`ATTEMPTS`] = 4. An attempt that made progress starts `n` over; a host's `Retry-After` can make a pause longer.
const RETRY_BASE: Duration = Duration::from_secs(1);

// A host that goes silent inside a reply without closing the connection (a dropped route, an address translation
// that timed out) would otherwise hold its download for good. A cancel ends the wait at once; this bounds it when
// nobody cancels. It bounds one read, not the reply: a large file still streams for hours.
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
pub(crate) struct Retry {
  /// Attempts in a row that may fail transiently without progress before the failure is final (at least 1).
  pub(crate) attempts: u32,
  /// The pause after the first failed attempt; each later pause doubles it.
  pub(crate) base: Duration,
  /// The longest wait for the next bytes of a reply.
  pub(crate) stall: Duration,
  /// Bytes an attempt must add beyond the most its file ever held to count as progress.
  pub(crate) progress: u64,
  /// The longest pause a host's `Retry-After` is honoured for.
  pub(crate) patience: Duration,
}

impl Retry {
  /// What [`fetch`](super::fetch) uses.
  ///
  /// [`ATTEMPTS`] attempts without progress, pauses that double from twice [`RETRY_BASE`], and a minute's patience
  /// with a silent host.
  pub(crate) const DEFAULT: Self = Self {
    attempts: ATTEMPTS,
    base: RETRY_BASE,
    stall: STALL_TIMEOUT,
    progress: PROGRESS,
    patience: PATIENCE,
  };

  /// The pause after the `attempt`th failure in a row without progress (1-based): `base * 2^attempt`, saturating.
  pub(crate) fn pause(&self, attempt: u32) -> Duration {
    self.base.saturating_mul(1_u32.checked_shl(attempt).unwrap_or(u32::MAX))
  }

  /// The pause after the `attempt`th failure in a row without progress, when the host asked for `after`.
  ///
  /// It is the longer of the policy's own pause and the host's ask, the ask cut to [`Retry::patience`].
  pub(crate) fn wait(&self, attempt: u32, after: Option<Duration>) -> Duration {
    self.pause(attempt).max(after.unwrap_or_default().min(self.patience))
  }

  /// Tries in a row under this policy: the count of an attempt, and the pause after a failed one.
  pub(crate) const fn tries(&self) -> Tries<'_> {
    Tries {
      retry: self,
      number: 0,
      stalled: 0,
    }
  }

  /// Runs `attempt` (with its 1-based number) until it succeeds or its failure is final.
  ///
  /// A failure is final if it is permanent, or once [`Retry::attempts`] attempts in a row failed transiently without
  /// progress. The run pauses between attempts, holding nothing an attempt took.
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
  pub(crate) async fn run<T, Fut>(
    &self,
    cancel: &Cancel,
    what: &str,
    mut attempt: impl FnMut(u32) -> Fut,
  ) -> Result<T, IngestError>
  where
    Fut: Future<Output = Result<T, Failure>>,
  {
    let mut tries = self.tries();

    loop {
      match attempt(tries.next()).await {
        Ok(value) => return Ok(value),
        Err(failure) => tries.failed(failure, cancel, what).await?,
      }
    }
  }
}

/// Attempts in a row under one [`Retry`]: how many were made, and how many failed in a row without progress.
pub(crate) struct Tries<'a> {
  /// The policy.
  retry: &'a Retry,
  /// Attempts made so far.
  number: u32,
  /// Transient failures in a row without progress.
  stalled: u32,
}

impl Tries<'_> {
  /// The number of the attempt about to be made, from 1.
  pub(crate) const fn next(&mut self) -> u32 {
    self.number += 1;

    self.number
  }

  /// After a failed attempt: waits out the pause and returns if another attempt may follow.
  ///
  /// # Errors
  ///
  /// The failure's error if it is final (permanent, or the last transient one allowed in a row without progress);
  /// [`IngestError::Cancelled`] as soon as `cancel` fires during the pause.
  pub(crate) async fn failed(&mut self, failure: Failure, cancel: &Cancel, what: &str) -> Result<(), IngestError> {
    // A cancellation is never transient: it reaches here only through `From<IngestError>`, which is permanent.
    if !failure.transient {
      return Err(*failure.error);
    }

    self.stalled = if failure.progressed { 0 } else { self.stalled + 1 };

    if self.stalled >= self.retry.attempts {
      return Err(*failure.error);
    }

    let wait = self.retry.wait(self.stalled.max(1), failure.after);

    warn!(
      target: TARGET,
      what,
      attempt = self.number,
      progressed = failure.progressed,
      wait_ms = wait.as_millis(),
      error = %failure.error,
      "transient failure; retrying"
    );

    pause(cancel, wait).await
  }
}

/// Sleeps `duration` on the runtime's timer, or less if `cancel` fires first.
///
/// # Errors
///
/// [`IngestError::Cancelled`] as soon as `cancel` fires.
async fn pause(cancel: &Cancel, duration: Duration) -> Result<(), IngestError> {
  tokio::select! {
    biased;
    () = cancel.cancelled() => Err(IngestError::Cancelled),
    () = tokio::time::sleep(duration) => Ok(()),
  }
}

// The error is boxed: a failure travels through every attempt's `Result`, and an engine error is large.
/// One failed attempt: its error, and whether another attempt could succeed.
#[derive(Debug)]
pub(crate) struct Failure {
  /// What went wrong.
  error: Box<IngestError>,
  /// Whether the failure may pass (a dropped connection) rather than repeat (a missing file, a full disk).
  pub(crate) transient: bool,
  /// Whether the attempt added at least [`Retry::progress`] bytes past the most its file ever held: such a failure
  /// does not count against the retry limit.
  pub(crate) progressed: bool,
  /// The pause the host asked for before the next attempt (`Retry-After`), if it did.
  pub(crate) after: Option<Duration>,
}

impl Failure {
  /// A failure that another attempt may not see.
  pub(crate) fn transient(error: IngestError) -> Self {
    Self {
      error: Box::new(error),
      transient: true,
      progressed: false,
      after: None,
    }
  }

  /// A failure every attempt would repeat.
  pub(crate) fn permanent(error: IngestError) -> Self {
    Self {
      transient: false,
      ..Self::transient(error)
    }
  }

  /// This failure, of an attempt that made progress as [`Failure::progressed`] means it (or did not).
  pub(crate) fn with_progress(self, progressed: bool) -> Self {
    Self { progressed, ..self }
  }

  // 408 (timeout), 429 (too many requests) and 5xx say "not now"; every other status says "never". A connection that
  // fails or breaks off, a timeout and a failed name lookup may pass.
  /// The failure of a request to `url`: transient unless the host refused it for good or the request is malformed.
  pub(crate) fn request(url: &str, error: &reqwest::Error) -> Self {
    let transient = match error.status() {
      Some(status) => passes(status.as_u16()),
      None => error.is_connect() || error.is_timeout() || error.is_request() || error.is_body() || error.is_decode(),
    };

    Self {
      transient,
      ..Self::permanent(fetch_error(url, &describe(error)))
    }
  }

  // Requests are sent so that a refusal comes back as a reply, not an error: only a reply carries the `Retry-After`
  // of a host that says "too many requests" or "unavailable". Its seconds form is read; a date is not.
  /// The failure a reply's `status` stands for, with the pause its `retry_after` header asks for; `None` for a success
  /// (`2xx`).
  pub(crate) fn status(url: &str, status: u16, retry_after: Option<&str>) -> Option<Self> {
    if (200..300).contains(&status) {
      return None;
    }

    let after = retry_after
      .and_then(|seconds| seconds.trim().parse().ok())
      .map(Duration::from_secs);

    Some(Self {
      after,
      transient: passes(status),
      ..Self::permanent(fetch_error(url, &format!("http status: {status}")))
    })
  }
}

/// Whether a reply of `status` may be answered otherwise later: a timeout, too many requests, or a server error.
const fn passes(status: u16) -> bool {
  matches!(status, 408 | 429 | 500..=599)
}

impl From<IngestError> for Failure {
  /// A local failure (the filesystem, a cancellation) is permanent: a retry would only repeat it.
  fn from(error: IngestError) -> Self {
    Self::permanent(error)
  }
}
