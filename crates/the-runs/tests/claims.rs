//! A killed holder's claim is taken over with its note; a live claim is someone else's and carries requests to its
//! holder; a claim not written yet reads as such; and a takeover refuses a state whose output is not the one its
//! segment states and steps back to the next one.

mod common;

use std::time::{Duration, SystemTime};

use the_runs::artifacts::{StatePart, publish_state};
use the_runs::claims::{self, Claimer, Note, Renewed, Taken, TierRequest};
use the_runs::control::Request;
use the_runs::event::Origin;
use the_runs::list::State;
use the_runs::segment::chain::{self, Sides};
use the_runs::testing::{self, Ending, Synthetic};
use the_store::{DirTier, Key, Store};

use common::Checked;

/// A note at `unit`.
fn note(unit: u64) -> Note {
  Note {
    unit,
    segment: None,
    state: None,
    status: Some(State::Running),
  }
}

/// A run key no store holds.
fn run_key(seed: u64) -> Result<Key, the_runs::RunsError> {
  testing::key(&Synthetic {
    seed,
    ..Synthetic::default()
  })
}

#[test]
fn a_killed_holders_claim_is_taken_over_with_its_note() -> Checked {
  let drive = tempfile::tempdir()?;
  let tier = DirTier::open(drive.path())?;
  let run = run_key(1)?;

  // The holder dies at once: its claim lapses with no renewal.
  let killed = Claimer::new(&tier, run, "worker-a").with_lifetime(Duration::ZERO);
  assert_eq!(killed.claim(&note(40))?, Taken::Mine);

  let taker = Claimer::new(&tier, run, "worker-b");
  let Taken::TakenOver { from } = taker.claim(&note(0))? else {
    return Err("the lapsed claim is taken over".into());
  };

  assert_eq!(from.owner, "worker-a");
  assert_eq!(from.note, Some(note(40)), "with its note");
  assert_eq!(
    killed.renew(&note(41))?,
    Renewed::Lost {
      holder: Some("worker-b".to_owned())
    },
    "the old holder learns it lost the run"
  );

  Ok(())
}

#[test]
fn a_live_claim_is_theirs_and_a_request_reaches_its_holder_at_the_next_renewal() -> Checked {
  let drive = tempfile::tempdir()?;
  let tier = DirTier::open(drive.path())?;
  let run = run_key(2)?;

  let holder = Claimer::new(&tier, run, "worker-a");
  assert_eq!(holder.claim(&note(5))?, Taken::Mine);

  let Taken::Theirs(held) = Claimer::new(&tier, run, "worker-b").claim(&note(0))? else {
    return Err("a live claim is someone else's".into());
  };
  assert_eq!((held.owner.as_str(), held.note), ("worker-a", Some(note(5))));

  assert!(claims::request(&tier, &run, Request::Stop, Origin::Dashboard)?);
  assert_eq!(
    holder.renew(&note(6))?,
    Renewed::Held(Some(TierRequest {
      request: Request::Stop,
      from: Origin::Dashboard
    }))
  );
  assert_eq!(
    holder.renew(&note(7))?,
    Renewed::Held(None),
    "a request is handed over once"
  );

  holder.release()?;
  assert!(
    !claims::request(&tier, &run, Request::Stop, Origin::Dashboard)?,
    "no one holds it now"
  );

  Ok(())
}

#[test]
fn a_listing_shows_claims_with_their_notes_and_a_claim_not_written_yet_as_such() -> Checked {
  let drive = tempfile::tempdir()?;
  let tier = DirTier::open(drive.path())?;
  let (held, unwritten) = (run_key(3)?, run_key(4)?);

  Claimer::new(&tier, held, "worker-a").claim(&note(12))?;
  std::fs::write(
    drive
      .path()
      .join("claims")
      .join(format!("{}.json", claims::name(&unwritten))),
    "",
  )?;

  let listed = claims::listed(&tier)?;
  let find = |run: Key| listed.iter().find(|listed| listed.run == Some(run)).ok_or("listed");

  assert_eq!(find(held)?.holder.note, Some(note(12)));
  assert_eq!(find(unwritten)?.holder.who(), "not written yet");

  // A run held on another machine shows as claimed, with the host and the units its note states.
  let mut summaries = Vec::new();
  let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH)?.as_millis();
  claims::merge(&mut summaries, &listed, u64::try_from(now)?);

  let summary = summaries.iter().find(|summary| summary.key == held).ok_or("merged")?;
  assert_eq!((summary.state, summary.done), (State::Claimed, 12));

  Ok(())
}

#[test]
fn a_takeover_refuses_a_state_whose_output_is_not_the_one_its_segment_states_and_steps_back() -> Checked {
  let (drive, first, other, taker) = (
    tempfile::tempdir()?,
    tempfile::tempdir()?,
    tempfile::tempdir()?,
    tempfile::tempdir()?,
  );
  let spec = Synthetic {
    ending: Ending::Stopped,
    segments: 3,
    ..Synthetic::default()
  };

  // The killed worker pushed every segment and the state each names.
  let killed = Store::open(first.path())?.with_remote(DirTier::open(drive.path())?);
  let run = testing::run(&killed, &spec)?;
  let walked = chain::read(&killed, &run, testing::EPOCH, Sides::Local)?;

  for link in &walked.links {
    killed.push_one(&link.key)?;
    killed.push_one(&link.state().ok_or("a state")?.key)?;
  }

  // The head's state on the tier is replaced by another copy under the same key.
  let head = walked.head().ok_or("a head")?;
  let stated = *head.state().ok_or("a state")?;
  let elsewhere = Store::open(other.path())?;
  let attempt = head.attempt().ok_or("an attempt")?;
  let files = vec![("model.bpk".to_owned(), b"not the state".to_vec())];
  let (forged, _) = publish_state(
    &elsewhere,
    &run,
    stated.unit,
    attempt,
    StatePart::Full,
    testing::EPOCH,
    files,
    &serde_json::json!({}),
  )?;
  assert_eq!(forged.manifest.key, stated.key, "the same key");

  std::fs::remove_dir_all(
    drive
      .path()
      .join("objects")
      .join(stated.key.shard())
      .join(stated.key.to_hex()),
  )?;
  Store::open(other.path())?
    .with_remote(DirTier::open(drive.path())?)
    .push_one(&stated.key)?;

  // The worker that takes the run over walks the chain from the tier and steps back past the head's state.
  let tier = DirTier::open(drive.path())?;
  let lapsed = Claimer::new(&tier, run, "worker-a").with_lifetime(Duration::ZERO);
  lapsed.claim(&note(30))?;
  assert!(matches!(
    Claimer::new(&tier, run, "worker-b").claim(&note(0))?,
    Taken::TakenOver { .. }
  ));

  let store = Store::open(taker.path())?.with_remote(DirTier::open(drive.path())?);
  let found = chain::read(&store, &run, testing::EPOCH, Sides::LocalAndTier)?;
  let restore = chain::restorable(&store, &found)?.ok_or("an older state restores")?;

  assert_eq!(found.links.len(), 3);
  assert_eq!(
    restore.ordinal, 1,
    "the head's state was refused; the one before it verifies"
  );
  assert_ne!(restore.state.manifest.key, stated.key);

  Ok(())
}
