//! Tier claims, listed at most once per period on their own timer, never by the 1 Hz scan: a claim changes only at a
//! renewal, and the tier is a mounted folder. At the same cadence the tier is asked which planned runs it holds a
//! record of, so a plan finished on another machine reads as finished.

#[cfg(test)]
mod tests;

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use the_runs::claims::Listed;
use the_store::{Key, Tier};

/// The claims as last listed.
#[derive(Debug, Default)]
struct Latest {
  /// When they were listed, by the caller's clock.
  at: Option<Instant>,
  /// When, in milliseconds since the Unix epoch.
  at_unix_ms: Option<u64>,
  /// What was listed.
  listed: Arc<Vec<Listed>>,
  /// The asked-about runs the tier held a record of when last asked.
  finished: Arc<BTreeSet<Key>>,
}

/// The most planned runs the tier is asked about at one listing.
const ASKED_RUNS: usize = 1 << 14;

/// The tier's claims as last listed, listed again only when [`ClaimsCache::poll`] finds the period gone by.
pub struct ClaimsCache {
  /// The tier; none lists nothing.
  tier: Option<Arc<dyn Tier>>,
  /// The least time between two listings.
  every: Duration,
  /// What was listed last.
  latest: Mutex<Latest>,
  /// The planned runs no local summary knows, whose records the next listing looks for on the tier.
  asked: Mutex<BTreeSet<Key>>,
}

impl std::fmt::Debug for ClaimsCache {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("ClaimsCache")
      .field("tier", &self.tier.as_ref().map(|tier| tier.describe()))
      .field("every", &self.every)
      .finish_non_exhaustive()
  }
}

impl ClaimsCache {
  /// Claims of `tier`, listed at most once per `every`.
  #[must_use]
  pub fn new(tier: Option<Arc<dyn Tier>>, every: Duration) -> Self {
    Self {
      tier,
      every,
      latest: Mutex::new(Latest::default()),
      asked: Mutex::new(BTreeSet::new()),
    }
  }

  /// Lists the claims when `now` is at least the period after the last listing (or nothing was listed yet); `true`
  /// when it listed. A tier that fails is logged, and its last listing kept.
  ///
  /// The period is checked and taken under the lock, then the tier is listed and asked with no lock held, so a page
  /// that reads the claims meanwhile never waits on the tier; the lock is taken again only to keep what came back.
  pub fn poll(&self, now: Instant) -> bool {
    let Some(tier) = &self.tier else {
      return false;
    };

    let known = {
      let mut latest = crate::locked(&self.latest);

      if latest
        .at
        .is_some_and(|at| now.saturating_duration_since(at) < self.every)
      {
        return false;
      }

      // Taken before the lock goes: a second poll meanwhile waits out the period that begins here.
      latest.at = Some(now);

      Arc::clone(&latest.finished)
    };

    let listed = match the_runs::claims::listed(tier.as_ref()) {
      Ok(listed) => Some(listed),
      Err(error) => {
        tracing::warn!(%error, "listing the tier's claims failed; the last listing stands");
        None
      }
    };

    // A record found once stays: a finished run is never unfinished.
    let asked = crate::locked(&self.asked).clone();
    let finished: BTreeSet<Key> = asked
      .into_iter()
      .filter(|run| {
        known.contains(run)
          || tier.has(run).unwrap_or_else(|error| {
            tracing::warn!(%run, %error, "asking the tier for a run's record failed");
            false
          })
      })
      .collect();

    let mut latest = crate::locked(&self.latest);

    if let Some(listed) = listed {
      latest.listed = Arc::new(listed);
      latest.at_unix_ms = Some(crate::api::now_unix_ms());
    }

    latest.finished = Arc::new(finished);

    true
  }

  /// Whether [`ClaimsCache::poll`] at `now` would list: a tier is set and the period has gone by since the last
  /// listing began.
  pub(crate) fn due(&self, now: Instant) -> bool {
    self.tier.is_some()
      && crate::locked(&self.latest)
        .at
        .is_none_or(|at| now.saturating_duration_since(at) >= self.every)
  }

  /// Sets the planned runs the next listings ask the tier about: the ones no local summary knows. Only the first
  /// [`ASKED_RUNS`] are kept.
  pub(crate) fn ask(&self, runs: impl IntoIterator<Item = Key>) {
    *crate::locked(&self.asked) = runs.into_iter().take(ASKED_RUNS).collect();
  }

  /// The asked-about runs the tier held a record of at the last listing.
  #[must_use]
  pub(crate) fn finished_on_tier(&self) -> Arc<BTreeSet<Key>> {
    Arc::clone(&crate::locked(&self.latest).finished)
  }

  /// The claims as last listed; none before the first listing.
  #[must_use]
  pub fn listed(&self) -> Arc<Vec<Listed>> {
    Arc::clone(&crate::locked(&self.latest).listed)
  }

  /// When the claims were last listed, milliseconds since the Unix epoch.
  #[must_use]
  pub fn listed_at_unix_ms(&self) -> Option<u64> {
    crate::locked(&self.latest).at_unix_ms
  }

  /// Whether the last listing holds a live claim on `run`.
  #[must_use]
  pub fn holds(&self, run: &Key) -> bool {
    let now = crate::api::now_unix_ms();

    self
      .listed()
      .iter()
      .any(|listed| listed.run == Some(*run) && listed.holder.live_at(now))
  }
}
