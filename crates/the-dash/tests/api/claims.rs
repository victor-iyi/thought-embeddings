//! The device readings and the tier's claims each carry a live source, and a plan whose runs finished on another
//! machine reads as finished once the tier is asked at the claims' cadence.

use std::sync::Arc;
use std::time::{Duration, Instant};

use the_dash::http::DashOptions;
use the_runs::testing::{self, Ending, Synthetic};
use the_store::{Claim, Claimed, DirTier, Store, Tier};

use crate::support::{self, Checked, get, live_source, options, serve};

#[test]
fn the_device_readings_and_the_tier_claims_each_carry_a_live_source() -> Checked {
  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let store = Store::open(root.path())?;
  let running = Synthetic {
    ending: Ending::Running,
    seed: 790,
    scratch: true,
    ..Synthetic::default()
  };
  testing::run(&store, &running)?;

  let tier = DirTier::open(drive.path())?;
  let expires_unix_ms = the_store::now_unix_ms() + 3_600_000;
  let claim = Claim {
    owner: "worker-a".to_owned(),
    host: "elsewhere".to_owned(),
    pid: 7,
    expires_unix_ms,
    note: Vec::new(),
  };
  assert_eq!(tier.claim("a-claim", &claim)?, Claimed::Mine);

  let options = DashOptions {
    tier: Some(Arc::new(tier)),
    ..options()
  };
  let (dashboard, address) = serve(&store, &options)?;

  // The tier is listed on the claims' own timer, in the server's first moments.
  let deadline = Instant::now() + support::PATIENCE;
  let reply = loop {
    let reply = get(&address, "/api/devices")?.json()?;

    if reply["claims"].as_array().is_some_and(|claims| !claims.is_empty()) || Instant::now() > deadline {
      break reply;
    }

    std::thread::sleep(Duration::from_millis(100));
  };

  assert!(
    live_source(&reply["sample"], "probe"),
    "the machine's sample: {}",
    reply["sample"]
  );
  for device in reply["sample"]["dev"].as_array().into_iter().flatten() {
    assert!(live_source(device, "probe"), "a device's reading: {device}");
  }

  let claims = reply["claims"].as_array().ok_or("claims")?;
  assert_eq!(claims.len(), 1, "the claim is listed");
  assert!(live_source(&claims[0], "tier"), "the claim: {}", claims[0]);
  assert_eq!(claims[0]["source"]["read_unix_ms"], reply["claims_listed_unix_ms"]);

  let holders = reply["holders"].as_array().ok_or("holders")?;
  assert_eq!(holders.len(), 1, "the running run holds its device");
  assert_eq!(holders[0]["scratch"], true, "a holder says whether its run is scratch");

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_plan_whose_runs_finished_on_another_machine_reads_as_finished_once_the_tier_is_asked() -> Checked {
  let (drive, theirs, mine) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
  let specs: Vec<Synthetic> = (0..2)
    .map(|index| Synthetic {
      seed: 780 + index,
      ending: Ending::Pending,
      ..Synthetic::default()
    })
    .collect();

  // The other machine finished the first run and pushed its record; this one planned both and ran neither.
  let other = Store::open(theirs.path())?.with_remote(DirTier::open(drive.path())?);
  let done = testing::run(
    &other,
    &Synthetic {
      ending: Ending::Finished,
      ..specs[0].clone()
    },
  )?;
  other.push_one(&done)?;

  let store = Store::open(mine.path())?;
  testing::plan(&store, &specs)?;

  let mut options = DashOptions {
    tier: Some(Arc::new(DirTier::open(drive.path())?)),
    ..options()
  };
  options.limits.claims_every = Duration::from_millis(200);
  let (dashboard, address) = serve(&store, &options)?;

  // The page names the runs it does not know; the tier is asked about them at the claims' own cadence.
  let deadline = Instant::now() + support::PATIENCE;
  let matrix = loop {
    let now = get(&address, "/api/now")?.json()?;
    let matrix = now["matrices"][0].clone();

    if matrix["finished"] == 1 || Instant::now() > deadline {
      break matrix;
    }

    std::thread::sleep(Duration::from_millis(100));
  };

  assert_eq!(matrix["finished"], 1, "{matrix}");
  assert_eq!(matrix["total"], 2);
  assert_eq!(matrix["cells"][0]["run"], done.to_hex());
  assert_eq!(matrix["cells"][0]["state"], "finished");
  assert_eq!(
    matrix["cells"][0]["source"],
    serde_json::json!({ "artifact": done.to_hex() }),
    "sourced to the record on the tier"
  );
  assert_eq!(matrix["cells"][1]["state"], "pending");

  dashboard.stop()?;

  Ok(())
}
