//! The wall clock every crate reads its "now" from: milliseconds and seconds since the Unix epoch.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// The time since the Unix epoch now; zero for a clock set before it.
fn since_epoch() -> Duration {
  SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default()
}

/// Milliseconds since the Unix epoch now; 0 for a clock set before it, saturating far in the future.
///
/// # Examples
///
/// ```
/// let before = the_store::now_unix_ms();
/// let after = the_store::now_unix_ms();
///
/// assert!(before > 1_700_000_000_000, "a clock after November 2023");
/// assert!(after >= before || before - after < 1_000, "a wall clock, which may step back a little");
/// ```
#[must_use]
pub fn now_unix_ms() -> u64 {
  u64::try_from(since_epoch().as_millis()).unwrap_or(u64::MAX)
}

/// Seconds since the Unix epoch now, with a fraction; 0.0 for a clock set before it.
///
/// # Examples
///
/// ```
/// let seconds = the_store::now_unix_s();
/// let millis = the_store::now_unix_ms();
///
/// assert!((seconds * 1_000.0 - millis as f64).abs() < 60_000.0, "the same clock in another unit");
/// ```
#[must_use]
pub fn now_unix_s() -> f64 {
  since_epoch().as_secs_f64()
}
