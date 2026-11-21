//! A run's record reaches the tier before its claim may be released, whether its uploader closes inside the run or
//! after it.

use std::time::Duration;

use the_store::{Cancel, Store};

use super::{Lifecycle, Outcome, SelectionRule, Unit};
use crate::matrix::logged::{Event, Logged};
use crate::recipe::Exec;
use crate::testing::{Counter, identity};

/// What a test returns.
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Units the counter runs.
const UNITS: u64 = 6;

/// How long each publish to the slow tier waits: long enough that a push queued last is still waiting when the run
/// hands its uploader back.
const SLOW_PUBLISH: Duration = Duration::from_millis(400);

/// The kinds of the artifacts `tier` was handed, each once per publish, sorted.
fn kinds(tier: &Logged) -> Vec<String> {
  let mut kinds: Vec<String> = tier
    .events()
    .into_iter()
    .filter_map(|event| match event {
      Event::Publish { kind, .. } => Some(kind),
      _ => None,
    })
    .collect();

  kinds.sort();

  kinds
}

#[test]
fn the_record_reaches_the_tier_before_the_claim_is_released_whether_the_close_is_inline_or_deferred() -> Result<()> {
  let exec = Exec::default();
  let mut contents = Vec::new();

  for deferred in [false, true] {
    let (drive, local) = (tempfile::tempdir()?, tempfile::tempdir()?);
    let delay = if deferred { SLOW_PUBLISH } else { Duration::ZERO };
    let tier = Logged::open(drive.path())?.with_delay(delay);
    let store = Store::open(local.path())?.with_remote(tier.clone());
    let cancel = Cancel::new();
    let run = identity(&store, "counter", Unit::Update, SelectionRule::default())?;
    let key = run.key();
    let life = Lifecycle::new(&store, &exec, &cancel)
      .with_remote(&store, "me")
      .with_unit_cadence(2);
    let build = |_: &mut super::RunCx<'_>| Ok(Box::new(Counter::new(UNITS)) as Box<dyn super::Program>);

    let outcome = if deferred {
      let (outcome, uploads) = life.run_deferred(run, build)?;
      let uploads = uploads.ok_or("a run that trained hands its uploader back")?;

      // The slow tier still holds the record's push: only the close waits for it.
      assert!(
        store.tier_manifest(&key)?.is_none(),
        "the record is still on its way when the run hands its uploader back"
      );

      let counts = uploads.close();

      println!("deferred close: {counts:?}");
      outcome
    } else {
      life.run(run, build)?
    };

    // The claim would be released here, by the caller: the record is on the tier already.
    let released = store.tier_manifest(&key)?.is_some();

    assert!(
      matches!(outcome, Outcome::Finished(_)),
      "deferred {deferred}: {outcome:?}"
    );
    assert!(
      released,
      "deferred {deferred}: the record is on the tier before the release"
    );

    contents.push(kinds(&tier));
  }

  assert!(
    contents[0].iter().any(|kind| kind == the_runs::artifacts::SEGMENT_KIND),
    "the run pushed its segments: {:?}",
    contents[0]
  );
  assert_eq!(
    contents[0], contents[1],
    "both closes push the same artifacts, kind by kind: every segment, state and the record"
  );

  Ok(())
}
