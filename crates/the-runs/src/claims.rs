//! The claims client: who may continue a run, as advice left on a tier. A claim is never a lock: correctness rests on
//! the uploader's check ([`crate::upload`]), and a run whose claim is lost stops as superseded.
//!
//! A run's claim is named by its key's hex and lives [`LIFETIME`] unless renewed, which a holder does every
//! [`RENEW_EVERY`]. Its note ([`Note`]) says where the run is, for listings and pages; no worker finds a chain
//! through it. A renewal hands back a control request someone left on the tier, so a page on another machine can
//! stop a run within one renewal.

use std::collections::HashMap;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use the_store::{Claim, Claimed, Key, StoreError, Tier};

use crate::control::Request;
use crate::error::RunsError;
use crate::event::Origin;
use crate::list::{RunSummary, State};
use crate::live::{host_name, now_unix_ms};

// Expiry compares wall clocks across machines, so the lifetime is long against their drift and four renewals fit in
// it.
/// How long a claim lives unless renewed.
pub const LIFETIME: Duration = Duration::from_secs(120);

/// How often a holder renews.
pub const RENEW_EVERY: Duration = Duration::from_secs(30);

/// The claim name of a run: its key's hex.
#[must_use]
pub fn name(run: &Key) -> String {
  run.to_hex()
}

/// A claim's note: where the run is, for people and pages.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Note {
  /// Units done.
  pub unit: u64,
  /// The newest segment.
  pub segment: Option<Key>,
  /// The newest state.
  pub state: Option<Key>,
  /// The run's state.
  pub status: Option<State>,
}

impl Note {
  /// The note as a claim carries it.
  fn bytes(&self) -> Vec<u8> {
    serde_json::to_vec(self).unwrap_or_default()
  }

  /// A note read from a claim; `None` for bytes that are not one.
  #[must_use]
  pub fn parse(bytes: &[u8]) -> Option<Self> {
    serde_json::from_slice(bytes).ok()
  }
}

/// A claim as this crate shows it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Holder {
  /// The owner; empty for a claim file another claimer created and has not written yet.
  pub owner: String,
  /// Its machine.
  pub host: String,
  /// Its process there.
  pub pid: u32,
  /// When the claim lapses unless renewed, milliseconds since the Unix epoch.
  pub expires_unix_ms: u64,
  /// Its note, when it reads.
  pub note: Option<Note>,
}

impl Holder {
  /// The owner as a person should read it.
  #[must_use]
  pub fn who(&self) -> &str {
    if self.owner.is_empty() {
      "not written yet"
    } else {
      &self.owner
    }
  }

  /// Whether the claim is live at `now_unix_ms`.
  #[must_use]
  pub fn live_at(&self, now_unix_ms: u64) -> bool {
    self.expires_unix_ms > now_unix_ms
  }
}

impl From<Claim> for Holder {
  fn from(claim: Claim) -> Self {
    Self {
      note: Note::parse(&claim.note),
      owner: claim.owner,
      host: claim.host,
      pid: claim.pid,
      expires_unix_ms: claim.expires_unix_ms,
    }
  }
}

/// What a claim found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Taken {
  /// The run was free, or already ours.
  Mine,
  /// Another worker holds a live claim: skip the run.
  Theirs(Holder),
  /// Another worker's claim had lapsed (it was killed, or lost the tier): the run is ours, and this is the claim it
  /// replaced, note included.
  TakenOver {
    /// The lapsed claim.
    from: Holder,
  },
  /// The tier keeps no claims: workers walk their plans in orders of their own.
  Unsupported,
}

/// What a renewal found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Renewed {
  /// Still ours; with the request someone left, if any.
  Held(Option<TierRequest>),
  /// The tier answered that the claim is no longer ours: it lapsed and `holder` took it over, or it was released
  /// (`None`). The run stops as superseded.
  Lost {
    /// Who holds it now.
    holder: Option<String>,
  },
  /// The tier could not be read or written; nothing is known about who holds the run. The run goes on and renews
  /// again later.
  Failed(String),
}

/// A control request left on the tier for a claim's holder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierRequest {
  /// What is asked.
  pub request: Request,
  /// Who asks.
  pub from: Origin,
}

/// One worker's claim on one run.
#[derive(Clone, Copy)]
pub struct Claimer<'a> {
  /// The tier.
  tier: &'a dyn Tier,
  /// The run.
  run: Key,
  /// The worker: never empty.
  owner: &'a str,
  /// How long a claim lives unless renewed.
  lifetime: Duration,
}

impl std::fmt::Debug for Claimer<'_> {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Claimer")
      .field("tier", &self.tier.describe())
      .field("run", &self.run)
      .field("owner", &self.owner)
      .field("lifetime", &self.lifetime)
      .finish()
  }
}

impl<'a> Claimer<'a> {
  /// `owner`'s claims on `run` on `tier`, living [`LIFETIME`].
  #[must_use]
  pub fn new(tier: &'a dyn Tier, run: Key, owner: &'a str) -> Self {
    Self {
      tier,
      run,
      owner,
      lifetime: LIFETIME,
    }
  }

  /// The same, with claims that live `lifetime`.
  #[must_use]
  pub fn with_lifetime(self, lifetime: Duration) -> Self {
    Self { lifetime, ..self }
  }

  /// The claim this worker writes, carrying `note`.
  fn claim_of(&self, note: &Note) -> Claim {
    let lifetime = u64::try_from(self.lifetime.as_millis()).unwrap_or(u64::MAX);

    Claim {
      owner: self.owner.to_owned(),
      host: host_name().to_owned(),
      pid: std::process::id(),
      expires_unix_ms: now_unix_ms().saturating_add(lifetime),
      note: note.bytes(),
    }
  }

  /// Claims the run, leaving `note`.
  ///
  /// # Errors
  ///
  /// The tier's errors: an empty owner or a name the tier refuses (a bug in the caller), and a tier that cannot be
  /// read or written.
  pub fn claim(&self, note: &Note) -> Result<Taken, RunsError> {
    Ok(match self.tier.claim(&name(&self.run), &self.claim_of(note))? {
      Claimed::Mine => Taken::Mine,
      Claimed::Theirs(claim) => Taken::Theirs(claim.into()),
      Claimed::TakenOver { from } => Taken::TakenOver { from: from.into() },
      Claimed::Unsupported => Taken::Unsupported,
    })
  }

  /// Extends the claim and replaces its note; never fails for the tier's sake.
  ///
  /// # Errors
  ///
  /// Only the caller's own mistakes, answered before the tier is touched and the same every time: an empty owner, a
  /// name the tier refuses.
  pub fn renew(&self, note: &Note) -> Result<Renewed, RunsError> {
    match self.tier.renew(&name(&self.run), &self.claim_of(note)) {
      Ok(request) => Ok(Renewed::Held(
        request.and_then(|bytes| serde_json::from_slice(&bytes).ok()),
      )),
      Err(StoreError::ClaimLost { holder, .. }) => Ok(Renewed::Lost { holder }),
      Err(error @ (StoreError::InvalidPinName(_) | StoreError::EmptyClaimOwner { .. })) => Err(error.into()),
      Err(error) => {
        let error = the_store::WithCauses(&error).to_string();

        tracing::warn!(run = %self.run, %error, "renewing the claim failed; trying again at the next renewal");

        Ok(Renewed::Failed(error))
      }
    }
  }

  /// Gives the claim up. A tier that dropped away answers with an I/O error: log it and go on, the claim lapses by
  /// itself.
  ///
  /// # Errors
  ///
  /// The tier's errors.
  pub fn release(&self) -> Result<(), RunsError> {
    Ok(self.tier.release(&name(&self.run), self.owner)?)
  }
}

/// Leaves `request` for whoever holds `run`'s claim; `false` when no one does. A tier that dropped away is an error,
/// never "no such run".
///
/// # Errors
///
/// The tier's errors.
pub fn request(tier: &dyn Tier, run: &Key, request: Request, from: Origin) -> Result<bool, RunsError> {
  let bytes = serde_json::to_vec(&TierRequest { request, from }).map_err(RunsError::Encode)?;

  Ok(tier.request(&name(run), &bytes)?)
}

/// A claim on a tier, with the run it names when the name is a run key.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Listed {
  /// The claim's name.
  pub name: String,
  /// The run, when the name is a run key.
  pub run: Option<Key>,
  /// The claim.
  pub holder: Holder,
}

/// Every claim on `tier`, live or lapsed, sorted by name.
///
/// # Errors
///
/// The tier's errors.
pub fn listed(tier: &dyn Tier) -> Result<Vec<Listed>, RunsError> {
  Ok(
    tier
      .claims()?
      .into_iter()
      .map(|(name, claim)| Listed {
        run: name.parse().ok(),
        name,
        holder: claim.into(),
      })
      .collect(),
  )
}

/// Adds what live claims say to a listing: a run held on another machine that this one knows only from a plan, or
/// not at all, is [`State::Claimed`], with the holder's host and the units its note states.
pub fn merge(summaries: &mut Vec<RunSummary>, claims: &[Listed], now_unix_ms: u64) {
  // Each claim finds its run by key in a map, not by a scan of every summary; the first summary of a key wins.
  let mut places: HashMap<Key, usize> = summaries
    .iter()
    .enumerate()
    .rev()
    .map(|(at, summary)| (summary.key, at))
    .collect();

  for listed in claims {
    let Some(run) = listed.run else { continue };

    if !listed.holder.live_at(now_unix_ms) {
      continue;
    }

    let at = *places.entry(run).or_insert_with(|| {
      summaries.push(RunSummary::bare(run, State::Pending));
      summaries.len() - 1
    });

    let summary = &mut summaries[at];

    if summary.state != State::Pending {
      continue;
    }

    summary.state = State::Claimed;
    summary.host.clone_from(&listed.holder.host);

    if let Some(note) = &listed.holder.note {
      summary.done = note.unit;
    }
  }
}
