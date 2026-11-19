//! Claims on a directory tier: one of two claimers wins, a renewal returns a left request and fails once the
//! claim is lost, an expired claim is taken over by one taker, and a tier that cannot be read is never a lost claim.

mod common;

use std::fs;
use std::sync::{Arc, Barrier};

use common::{TestResult, Watched, shared};
use the_store::{DirTier, Store, StoreError, Tier};

/// A claim by `owner` that lapses at `expires_unix_ms`, with `note`.
fn claim(owner: &str, expires_unix_ms: u64, note: &[u8]) -> the_store::Claim {
  the_store::Claim {
    owner: owner.to_owned(),
    host: "host".to_owned(),
    pid: 1,
    expires_unix_ms,
    note: note.to_vec(),
  }
}

/// Far in the future: a claim that does not lapse during a test.
const LIVE: u64 = u64::MAX;

#[test]
fn of_two_claimers_one_wins() -> TestResult {
  use the_store::Claimed;

  let work = tempfile::tempdir()?;

  for round in 0..100 {
    // Two machines, two stores with two roots, one mounted folder: each opens its own view of the tier.
    let drive = work.path().join(format!("drive-{round}"));
    fs::create_dir(&drive)?;

    let tiers = [DirTier::open(&drive)?, DirTier::open(&drive)?];
    let _stores = [
      Store::open(work.path().join(format!("a-{round}")))?.with_remote(tiers[0].clone()),
      Store::open(work.path().join(format!("b-{round}")))?.with_remote(tiers[1].clone()),
    ];

    let barrier = Arc::new(Barrier::new(2));

    let claimers: Vec<_> = tiers
      .into_iter()
      .zip(["a", "b"])
      .map(|(tier, owner)| {
        let barrier = Arc::clone(&barrier);

        std::thread::spawn(move || {
          barrier.wait();
          tier.claim("run.x", &claim(owner, LIVE, owner.as_bytes()))
        })
      })
      .collect();

    let mut answers = Vec::new();

    for claimer in claimers {
      answers.push(claimer.join().map_err(|_| "claimer panicked")??);
    }

    match answers.as_slice() {
      [Claimed::Mine, Claimed::Theirs(held)] if held.owner == "a" => {}
      [Claimed::Theirs(held), Claimed::Mine] if held.owner == "b" => {}
      other => return Err(format!("round {round}: {other:?}").into()),
    }

    assert_eq!(DirTier::open(&drive)?.claims()?.len(), 1, "round {round}");
  }

  Ok(())
}

#[test]
fn a_renewed_claim_holds_and_returns_a_left_request() -> TestResult {
  use the_store::Claimed;

  let drive = tempfile::tempdir()?;
  let (holder, other) = (DirTier::open(drive.path())?, DirTier::open(drive.path())?);

  assert!(!other.request("run.x", b"stop")?, "no one to leave it for");

  assert_eq!(
    holder.claim("run.x", &claim("holder", LIVE, b"epoch 0"))?,
    Claimed::Mine
  );

  assert_eq!(
    holder.renew("run.x", &claim("holder", LIVE, b"epoch 1"))?,
    None,
    "nothing left yet"
  );

  assert_eq!(
    other.claim("run.x", &claim("other", LIVE, b""))?,
    Claimed::Theirs(claim("holder", LIVE, b"epoch 1")),
    "the renewal holds, with its new note"
  );

  assert!(other.request("run.x", b"pause")?);

  assert!(
    other.request("run.x", b"stop")?,
    "a newer request replaces one not yet taken"
  );

  assert_eq!(
    holder.renew("run.x", &claim("holder", LIVE, b"epoch 2"))?,
    Some(b"stop".to_vec())
  );

  assert_eq!(
    holder.renew("run.x", &claim("holder", LIVE, b"epoch 2"))?,
    None,
    "taken once"
  );

  let refused = other.renew("run.x", &claim("other", LIVE, b""));

  assert!(
    matches!(&refused, Err(StoreError::ClaimLost { holder: Some(holder), .. }) if holder == "holder"),
    "only the holder renews: {refused:?}"
  );

  other.release("run.x", "other")?;

  assert_eq!(
    holder.claims()?,
    [("run.x".to_owned(), claim("holder", LIVE, b"epoch 2"))],
    "not its to release"
  );

  holder.release("run.x", "holder")?;
  assert_eq!(holder.claims()?, Vec::<(String, the_store::Claim)>::new());

  assert_eq!(
    other.claim("run.x", &claim("other", LIVE, b""))?,
    Claimed::Mine,
    "free again"
  );

  Ok(())
}

#[test]
fn an_expired_claim_is_taken_over_by_exactly_one_of_two_takers_who_is_handed_the_note() -> TestResult {
  use the_store::Claimed;

  let work = tempfile::tempdir()?;

  for round in 0..100 {
    let drive = work.path().join(format!("drive-{round}"));
    fs::create_dir(&drive)?;

    // Time moves on by writing a claim that has already lapsed, not by waiting for one to.
    let dead = claim("dead", 1, b"segment 41, state 7");
    assert_eq!(DirTier::open(&drive)?.claim("run.x", &dead)?, Claimed::Mine);

    let barrier = Arc::new(Barrier::new(2));

    let takers: Vec<_> = ["a", "b"]
      .into_iter()
      .map(|owner| {
        let (drive, barrier) = (drive.clone(), Arc::clone(&barrier));

        std::thread::spawn(move || {
          let tier = DirTier::open(&drive)?;
          barrier.wait();
          tier.claim("run.x", &claim(owner, LIVE, owner.as_bytes()))
        })
      })
      .collect();

    let mut answers = Vec::new();

    for taker in takers {
      answers.push(taker.join().map_err(|_| "taker panicked")??);
    }

    let winner = match answers.as_slice() {
      [Claimed::TakenOver { from }, Claimed::Theirs(held)] if *from == dead && held.owner == "a" => "a",
      [Claimed::Theirs(held), Claimed::TakenOver { from }] if *from == dead && held.owner == "b" => "b",
      other => return Err(format!("round {round}: {other:?}").into()),
    };

    let held = DirTier::open(&drive)?.claims()?;

    assert_eq!(
      held,
      [("run.x".to_owned(), claim(winner, LIVE, winner.as_bytes()))],
      "round {round}"
    );

    let left: Vec<_> = fs::read_dir(drive.join("claims"))?.collect::<Result<_, _>>()?;
    assert_eq!(left.len(), 1, "round {round}: no stale file is left behind");
  }

  Ok(())
}

#[test]
fn a_mount_without_exclusive_create_answers_unsupported() -> TestResult {
  use the_store::Claimed;

  // A `claims` that is a file, not a folder: nothing can be created in it, so the test at open time fails.
  let drive = tempfile::tempdir()?;
  fs::write(drive.path().join("claims"), b"in the way")?;

  let tier = DirTier::open(drive.path())?;
  let mine = claim("a", LIVE, b"");

  assert_eq!(tier.claim("run.x", &mine)?, Claimed::Unsupported);
  assert_eq!(tier.renew("run.x", &mine)?, None);
  assert!(!tier.request("run.x", b"stop")?);
  assert_eq!(tier.claims()?, Vec::<(String, the_store::Claim)>::new());
  tier.release("run.x", "a")?;

  assert!(
    drive.path().join("objects").is_dir(),
    "the tier still works for artifacts"
  );

  // A tier that does not implement claims answers the same.
  let watched = Watched::new(DirTier::open(tempfile::tempdir()?.path())?);
  assert_eq!(watched.claim("run.x", &mine)?, Claimed::Unsupported);
  assert_eq!(watched.renew("run.x", &mine)?, None);
  assert!(!watched.request("run.x", b"stop")?);
  assert_eq!(watched.claims()?, Vec::<(String, the_store::Claim)>::new());

  Ok(())
}

#[test]
fn a_renewal_tells_a_claim_that_was_lost_from_a_tier_that_cannot_be_read() -> TestResult {
  use the_store::Claimed;

  let drive = tempfile::tempdir()?;
  let (first, second) = (DirTier::open(drive.path())?, DirTier::open(drive.path())?);

  // Lost to a takeover: the claim lapsed, and another owner holds the name.
  assert_eq!(first.claim("run.x", &claim("first", 1, b""))?, Claimed::Mine);
  assert!(matches!(
    second.claim("run.x", &claim("second", LIVE, b""))?,
    Claimed::TakenOver { .. }
  ));

  let lost = first.renew("run.x", &claim("first", LIVE, b""));

  assert!(
    matches!(
      &lost,
      Err(StoreError::ClaimLost { name, owner, holder })
        if name == "run.x" && owner == "first" && holder.as_deref() == Some("second")
    ),
    "{lost:?}"
  );

  assert_eq!(
    second.claims()?,
    [("run.x".to_owned(), claim("second", LIVE, b""))],
    "and the renewal that lost wrote nothing"
  );

  // Released since: no one holds it, and it is lost all the same.
  second.release("run.x", "second")?;
  let lost = second.renew("run.x", &claim("second", LIVE, b""));

  assert!(
    matches!(&lost, Err(StoreError::ClaimLost { holder: None, .. })),
    "{lost:?}"
  );

  // A tier that cannot be read says nothing about who holds the name, and is not that answer: here a folder lies
  // where the claim file belongs, so reading it fails.
  fs::create_dir(drive.path().join("claims").join("run.y.json"))?;
  let failed = first.renew("run.y", &claim("first", LIVE, b""));

  assert!(matches!(&failed, Err(StoreError::Io { .. })), "{failed:?}");

  Ok(())
}

#[test]
fn a_tier_that_dropped_away_is_a_failed_tier_and_never_a_lost_or_a_free_claim() -> TestResult {
  use the_store::Claimed;

  let work = tempfile::tempdir()?;
  let mine = claim("holder", LIVE, b"");

  // What a drive unmounted under a running worker leaves: no root at all, a root that is an empty folder, or
  // something else where the folder of claims was. Each time the claim file is missing, and so is its folder; the
  // error names that folder, or the file in it that could not be read.
  for (round, gone) in ["the root", "claims/", "claims/ is a file"].into_iter().enumerate() {
    let drive = work.path().join(format!("drive-{round}"));
    fs::create_dir(&drive)?;

    let tier = DirTier::open(&drive)?;
    let claims = drive.join("claims");
    assert_eq!(tier.claim("run.x", &mine)?, Claimed::Mine);

    match gone {
      "the root" => fs::remove_dir_all(&drive)?,
      "claims/" => fs::remove_dir_all(&claims)?,
      _ => {
        fs::remove_dir_all(&claims)?;
        fs::write(&claims, b"in the way")?;
      }
    }

    let renewed = tier.renew("run.x", &mine);
    let asked = tier.request("run.x", b"stop");
    let released = tier.release("run.x", "holder");
    let listed = tier.claims();
    let claimed = tier.claim("run.x", &mine);

    assert!(
      matches!(&renewed, Err(StoreError::Io { path, .. }) if path.starts_with(&claims)),
      "{gone}: the holder is not told it lost the claim: {renewed:?}"
    );

    assert!(
      matches!(&asked, Err(StoreError::Io { path, .. }) if path.starts_with(&claims)),
      "{gone}: a requester is not told no one holds it: {asked:?}"
    );

    assert!(
      matches!(&released, Err(StoreError::Io { path, .. }) if path.starts_with(&claims)),
      "{gone}: a release that released nothing says so: {released:?}"
    );

    assert!(matches!(&listed, Err(StoreError::Io { .. })), "{gone}: {listed:?}");
    assert!(matches!(&claimed, Err(StoreError::Io { .. })), "{gone}: {claimed:?}");
  }

  // The folder is back and the claim file is not: now the tier answers, and the answer is that no one holds it.
  let drive = work.path().join("back");
  fs::create_dir(&drive)?;

  let tier = DirTier::open(&drive)?;
  assert_eq!(tier.claim("run.x", &mine)?, Claimed::Mine);

  fs::remove_dir_all(drive.join("claims"))?;
  fs::create_dir(drive.join("claims"))?;

  let renewed = tier.renew("run.x", &mine);

  assert!(
    matches!(&renewed, Err(StoreError::ClaimLost { holder: None, .. })),
    "{renewed:?}"
  );

  assert!(!tier.request("run.x", b"stop")?);
  tier.release("run.x", "holder")?;

  Ok(())
}

#[test]
fn a_claim_file_not_yet_written_is_another_owners_until_it_is_old() -> TestResult {
  use the_store::Claimed;

  let drive = tempfile::tempdir()?;
  let tier = DirTier::open(drive.path())?;
  let late = claim("late", LIVE, b"");

  // What a claimer on another machine has created and not written yet, as a mount can show it: a name, no content.
  let unwritten = drive.path().join("claims").join("run.x.json");
  fs::write(&unwritten, b"")?;

  let answer = tier.claim("run.x", &late)?;

  let Claimed::Theirs(held) = &answer else {
    return Err(format!("a claim being made is its maker's, not {answer:?}").into());
  };

  assert!(held.owner.is_empty(), "an owner not yet known: {held:?}");
  assert_eq!(fs::read(&unwritten)?, b"", "left for its creator to write");

  // No claimer may call itself by the empty owner, or it would match that file as its own claim.
  let nobody = claim("", LIVE, b"");

  let refused = [
    tier.claim("run.x", &nobody).map(|_| ()),
    tier.renew("run.x", &nobody).map(|_| ()),
    tier.release("run.x", ""),
  ];

  for refused in &refused {
    assert!(
      matches!(refused, Err(StoreError::EmptyClaimOwner { name }) if name == "run.x"),
      "{refused:?}"
    );
  }

  assert_eq!(fs::read(&unwritten)?, b"", "and the file is as its creator left it");

  let renewed = tier.renew("run.x", &late);

  assert!(
    matches!(&renewed, Err(StoreError::ClaimLost { holder: Some(holder), .. }) if holder.is_empty()),
    "{renewed:?}"
  );

  // Its creator writes it: the claim reads as the creator's.
  let first = claim("first", LIVE, b"epoch 0");
  fs::write(&unwritten, serde_json::to_vec(&first)?)?;

  assert_eq!(tier.claim("run.x", &late)?, Claimed::Theirs(first.clone()));

  // One that stays unwritten is what a claimer that died between creating and writing left. Time moves on by
  // making the file old, not by waiting: it has lapsed, and the next claimer takes it over.
  let abandoned = drive.path().join("claims").join("run.y.json");
  fs::write(&abandoned, b"")?;
  common::age(&abandoned, 1)?;

  let answer = tier.claim("run.y", &late)?;

  assert!(
    matches!(&answer, Claimed::TakenOver { from } if from.owner.is_empty()),
    "{answer:?}"
  );

  assert_eq!(
    tier.claims()?,
    [("run.x".to_owned(), first), ("run.y".to_owned(), late)]
  );

  Ok(())
}

#[test]
fn a_claim_name_is_a_pin_name_that_does_not_start_with_a_dot() -> TestResult {
  use the_store::Claimed;

  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (store, tier) = (Store::open(root.path())?, DirTier::open(drive.path())?);
  let (key, mine) = (shared(0)?.key(), claim("a", LIVE, b""));

  // What a pin refuses, a claim refuses.
  for refused in ["", "a/b", "../x", "two words"] {
    assert!(
      matches!(tier.claim(refused, &mine), Err(StoreError::InvalidPinName(_))),
      "{refused:?}"
    );

    assert!(
      matches!(store.pin(refused, &key), Err(StoreError::InvalidPinName(_))),
      "{refused:?}"
    );
  }

  // The one difference: a pin may start with a dot, a claim may not.
  store.pin(".hidden", &key)?;

  assert!(matches!(
    tier.claim(".hidden", &mine),
    Err(StoreError::InvalidPinName(_))
  ));

  // Every other call on a claim refuses such a name the same way.
  for refused in ["", "a/b", ".hidden"] {
    let calls = [
      tier.renew(refused, &mine).map(|_| ()),
      tier.release(refused, "a"),
      tier.request(refused, b"stop").map(|_| ()),
    ];

    for call in &calls {
      assert!(
        matches!(call, Err(StoreError::InvalidPinName(_))),
        "{refused:?}: {call:?}"
      );
    }
  }

  // What both take.
  for accepted in ["run.x", "a-b_c.9"] {
    assert_eq!(tier.claim(accepted, &mine)?, Claimed::Mine, "{accepted:?}");
    store.pin(accepted, &key)?;
  }

  Ok(())
}

// The holder renews a claim that has already lapsed while a taker takes it over: whichever lands second, both may
// never come away believing they hold the name.
#[test]
fn a_renewal_never_writes_over_a_claim_another_worker_took_over() -> TestResult {
  let drive = tempfile::tempdir()?;
  let tier = DirTier::open(drive.path())?;
  let lapsed = claim("holder", 1, b"");
  let rival = claim("taker", LIVE, b"");

  for round in 0..200 {
    let name = format!("run.{round}");
    assert_eq!(tier.claim(&name, &lapsed)?, the_store::Claimed::Mine);

    let start = Barrier::new(2);

    let (renewed, claimed) = std::thread::scope(|scope| {
      let renewing = scope.spawn(|| {
        start.wait();
        tier.renew(&name, &lapsed)
      });

      let taking = scope.spawn(|| {
        start.wait();
        tier.claim(&name, &rival)
      });

      (renewing.join(), taking.join())
    });

    let renewed = renewed.map_err(|_| "the renewal panicked")?;
    let claimed = claimed.map_err(|_| "the claim panicked")??;
    let holder = tier
      .claims()?
      .into_iter()
      .find(|(held, _)| *held == name)
      .map(|(_, held)| held.owner);

    let taker_holds = matches!(claimed, the_store::Claimed::Mine | the_store::Claimed::TakenOver { .. });

    if taker_holds {
      assert_eq!(
        holder.as_deref(),
        Some("taker"),
        "round {round}: the taker's claim was written over"
      );
    }

    if renewed.is_ok() && !taker_holds {
      assert_eq!(holder.as_deref(), Some("holder"), "round {round}");
    }
  }

  Ok(())
}

// The holder releases a claim that has already lapsed while a taker takes it over: the release may move the taker's
// claim aside before the taker has written it, and what it puts back must be the taker's claim, never a part of it.
#[test]
fn a_release_never_leaves_a_part_of_a_claim_another_worker_took_over() -> TestResult {
  let drive = tempfile::tempdir()?;
  let tier = DirTier::open(drive.path())?;
  let lapsed = claim("holder", 1, b"");
  let rival = claim("taker", LIVE, b"");

  for round in 0..100 {
    let name = format!("run.{round}");
    assert_eq!(tier.claim(&name, &lapsed)?, the_store::Claimed::Mine);

    let start = Barrier::new(2);

    let (released, claimed) = std::thread::scope(|scope| {
      let releasing = scope.spawn(|| {
        start.wait();
        tier.release(&name, "holder")
      });

      let taking = scope.spawn(|| {
        start.wait();
        tier.claim(&name, &rival)
      });

      (releasing.join(), taking.join())
    });

    released.map_err(|_| "the release panicked")??;
    let claimed = claimed.map_err(|_| "the claim panicked")??;

    let holder = tier
      .claims()?
      .into_iter()
      .find(|(held, _)| *held == name)
      .map(|(_, held)| held.owner);

    if matches!(claimed, the_store::Claimed::Mine | the_store::Claimed::TakenOver { .. }) {
      assert_eq!(
        holder.as_deref(),
        Some("taker"),
        "round {round}: the taker's claim was left as a part of itself"
      );
    }
  }

  Ok(())
}
