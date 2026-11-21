//! Retries: which failures are tried again, how long the pauses are, and that a cancellation ends a pause.

use std::net::TcpListener;
use std::time::{Duration, Instant};

use the_adapter::IngestError;
use the_store::Cancel;

use super::{BODY, Bench, FAST, Reply, TestResult, published, serve};
use crate::fetch::retry::{Failure, Retry};

#[test]
fn a_transient_failure_that_persists_is_final_after_the_last_attempt() -> TestResult {
  let (address, server) = serve(|_, _| Reply::status(503));
  let bench = Bench::new()?;

  let error = bench.fetch_file(&published(&address, true), &FAST).unwrap_err();

  assert!(
    matches!(&error, IngestError::Fetch { reason, .. } if reason.contains("503")),
    "{error}"
  );

  assert_eq!(server.seen().len(), 3, "exactly `attempts` requests");

  Ok(())
}

#[test]
fn a_permanent_failure_is_not_retried() -> TestResult {
  let (address, server) = serve(|_, _| Reply::status(404));
  let bench = Bench::new()?;

  let error = bench.fetch_file(&published(&address, true), &FAST).unwrap_err();
  assert!(matches!(error, IngestError::Fetch { .. }), "{error}");
  assert_eq!(server.seen().len(), 1);

  Ok(())
}

#[test]
fn a_cancellation_during_a_pause_ends_the_download_without_waiting_out_the_pause() -> TestResult {
  let bench = Bench::new()?;

  // The host cancels the fetch as it refuses the first request: the pause that follows starts cancelled.
  let (address, server) = {
    let cancel = bench.cancel.clone();

    serve(move |_, _| {
      cancel.cancel();
      Reply::status(503)
    })
  };

  let slow = Retry {
    base: Duration::from_secs(30),
    ..FAST
  };

  let started = Instant::now();
  let error = bench.fetch_file(&published(&address, true), &slow).unwrap_err();

  assert!(error.is_cancelled(), "{error}");
  assert!(started.elapsed() < Duration::from_secs(20), "{:?}", started.elapsed());
  assert_eq!(server.seen().len(), 1);

  Ok(())
}

#[test]
fn a_host_that_asks_for_a_pause_is_given_it_up_to_the_policys_patience() -> TestResult {
  let policy = Retry {
    base: Duration::from_secs(1),
    patience: Duration::from_secs(5),
    ..FAST
  };

  let seconds = |attempt, after: Option<u64>| policy.wait(attempt, after.map(Duration::from_secs)).as_secs();

  assert_eq!(seconds(1, None), 2, "nothing asked: the policy's own pause");
  assert_eq!(seconds(1, Some(3)), 3, "a longer pause asked for is given");
  assert_eq!(seconds(1, Some(600)), 5, "but no more than the patience");
  assert_eq!(seconds(3, Some(3)), 8, "and never less than the policy's own pause");

  // End to end: refused once with a second to wait, the download waits it out, although its own pause is a
  // millisecond. A wait given as a date is not read: the policy's pause is used.
  for (after, least) in [
    ("1", Duration::from_secs(1)),
    ("Wed, 21 Oct 2026 07:28:00 GMT", Duration::ZERO),
  ] {
    let (address, server) = serve(move |_, nth| match nth {
      0 => Reply {
        headers: vec![("retry-after", after.to_owned())],
        ..Reply::status(429)
      },
      _ => Reply::ok(BODY),
    });

    let bench = Bench::new()?;
    let started = Instant::now();

    bench.fetch_file(&published(&address, true), &FAST)?;

    assert!(started.elapsed() >= least, "{after}: {:?}", started.elapsed());
    assert_eq!(server.seen().len(), 2);
  }

  Ok(())
}

#[test]
fn pauses_double_from_the_base_and_saturate() {
  let retry = Retry {
    attempts: 4,
    base: Duration::from_secs(1),
    ..FAST
  };

  let pauses: Vec<u64> = (1..=3).map(|attempt| retry.pause(attempt).as_secs()).collect();
  assert_eq!(pauses, [2, 4, 8], "the pauses the fetch has always used");
  assert_eq!(Retry::DEFAULT.pause(1), Duration::from_secs(2));
  assert_eq!(retry.pause(40), Duration::from_secs(1).saturating_mul(u32::MAX));
}

#[test]
fn a_transient_failure_is_one_another_attempt_may_not_see() -> TestResult {
  // Statuses, answered as asked: `/503` is answered 503.
  let (statuses, _statuses) =
    serve(|request, _| Reply::status(request.path.trim_start_matches('/').parse().unwrap_or(500)));

  // A port nobody listens on: the connection is refused.
  let refused = {
    let listener = TcpListener::bind("127.0.0.1:0")?;

    format!("http://{}/file.csv", listener.local_addr()?)
  };

  // A host that reads the request and says nothing.
  let (silent, quiet) = serve(|_, _| Reply::ok(BODY));
  quiet.set_silent(true);
  quiet.set_hold(Some(Duration::from_secs(5)));

  // A body that breaks off before its declared length.
  let (broken, _broken) = serve(|_, _| Reply {
    headers: vec![("content-length", "40".to_owned())],
    ..Reply::cut(BODY)
  });

  let http = crate::net::build(None)?;
  let cancel = Cancel::new();

  let classes = the_io::block_on(
    async move {
      let transient = |error: &reqwest::Error| Failure::request("u", error).transient;
      let mut classes = Vec::new();

      for code in [408, 429, 500, 503, 599, 400, 401, 403, 404, 410, 416] {
        let reply = http.get(format!("{statuses}/{code}")).send().await?;
        let error = reply.error_for_status().err().ok_or("a refusal is an error")?;

        classes.push((code.to_string(), transient(&error)));
      }

      let error = http.get(&refused).send().await.err().ok_or("refused")?;
      classes.push(("refused".to_owned(), transient(&error)));

      let error = http
        .get(format!("{silent}/file.csv"))
        .timeout(Duration::from_millis(200))
        .send()
        .await
        .err()
        .ok_or("silent")?;
      classes.push(("silent".to_owned(), transient(&error)));

      let mut cut = http.get(format!("{broken}/file.csv")).send().await?;
      let error = loop {
        match cut.chunk().await {
          Ok(Some(_)) => {}
          Ok(None) => return Err("the cut body ended cleanly".into()),
          Err(error) => break error,
        }
      };
      classes.push(("cut".to_owned(), transient(&error)));

      let error = http.get("not a url").send().await.err().ok_or("malformed")?;
      classes.push(("malformed".to_owned(), transient(&error)));

      Ok::<_, Box<dyn std::error::Error + Send + Sync>>(classes)
    },
    &cancel,
  )?
  .map_err(|error| error.to_string())?;

  let expected: Vec<(String, bool)> = [
    ("408", true),
    ("429", true),
    ("500", true),
    ("503", true),
    ("599", true),
    ("400", false),
    ("401", false),
    ("403", false),
    ("404", false),
    ("410", false),
    ("416", false),
    ("refused", true),
    ("silent", true),
    ("cut", true),
    ("malformed", false),
  ]
  .into_iter()
  .map(|(name, transient)| (name.to_owned(), transient))
  .collect();

  assert_eq!(classes, expected);
  assert!(!Failure::from(IngestError::Cancelled).transient);

  Ok(())
}
