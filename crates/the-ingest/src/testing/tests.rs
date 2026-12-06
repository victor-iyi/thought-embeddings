//! Tests of the stand-ins themselves: what the demo refuses, and what the server answers and remembers.

use std::io::{Read as _, Write as _};
use std::net::TcpStream;

use the_adapter::{Adapter, IngestError, Job, Lowering, Unit};
use the_store::Cancel;

use super::{CheckedDemo, Reply, Seen, Server, lower_text};
use crate::net::Client;
use crate::test_support::TestResult;

/// The unit `S1.csv` of subject `S1`.
fn unit() -> Unit {
  Unit {
    name: "S1.csv".to_owned(),
    subject: "S1".to_owned(),
    session: None,
    task: Some("read".to_owned()),
    files: vec!["S1.csv".to_owned()],
    bytes: 0,
  }
}

/// Lowers `text` as the unit [`unit`] into a fresh folder, under a job that `cancel` stops.
fn lower(text: &str, cancel: &Cancel) -> Result<(), IngestError> {
  let dir = tempfile::tempdir().map_err(|error| IngestError::io("a temporary folder", error))?;
  let (unit, progress) = (unit(), |_| {});
  let job = Job::new(cancel, &progress);

  let input = Lowering {
    unit: &unit,
    native: None,
  };

  lower_text(&input, text, dir.path(), &job).map(|_| ())
}

#[test]
fn a_line_with_no_separator_or_with_a_sample_that_is_no_number_is_refused_naming_the_unit_and_the_line() {
  for (text, reason) in [
    ("The cat sat.;1 2\nno separator here\n", "line 2: no `;`"),
    ("The cat sat.;1 two 3\n", "line 1: a sample is not a number"),
  ] {
    let refused = lower(text, &Cancel::new());

    assert!(
      matches!(
        &refused,
        Err(IngestError::Unrecognised { path, reason: why }) if path.ends_with("S1.csv") && why == reason
      ),
      "{refused:?}"
    );
  }

  assert!(lower("The cat sat.;1 2\n", &Cancel::new()).is_ok());
}

#[test]
fn a_cancelled_job_stops_the_lowering_at_its_next_line() {
  let cancel = Cancel::new();
  cancel.cancel();

  let stopped = lower("The cat sat.;1 2\n", &cancel);

  assert!(stopped.as_ref().is_err_and(IngestError::is_cancelled), "{stopped:?}");
}

#[test]
fn the_checked_demo_refuses_to_lower_a_unit_that_has_no_native_artifact() -> TestResult {
  let dir = tempfile::tempdir()?;
  let (unit, cancel, progress) = (unit(), Cancel::new(), |_| {});
  let job = Job::new(&cancel, &progress);

  let input = Lowering {
    unit: &unit,
    native: None,
  };

  let refused = CheckedDemo::default().lower(&input, &mut [], dir.path(), &job);

  assert!(
    matches!(&refused, Err(IngestError::Unrecognised { reason, .. }) if reason.contains("S1.csv has no native artifact")),
    "{refused:?}"
  );

  Ok(())
}

#[test]
fn a_part_claims_the_range_it_is_told_to_and_sends_nothing_from_past_the_end_of_its_body() {
  let honest = Reply::part(b"0123456789", 4, 4);

  assert_eq!((honest.status, honest.body.as_slice()), (206, &b"456789"[..]));
  assert_eq!(honest.headers, [("content-range", "bytes 4-9/10".to_owned())]);

  // A host that answers another range than the one it sends.
  let lying = Reply::part(b"0123456789", 0, 4);

  assert_eq!(lying.body.len(), 10);
  assert_eq!(lying.headers, [("content-range", "bytes 4-9/10".to_owned())]);

  assert_eq!(Reply::part(b"0123456789", 11, 11).body, [] as [u8; 0]);
  assert_eq!(
    Reply::file(b"", Some(0)).status,
    416,
    "an empty file has no byte to start from"
  );
}

#[test]
fn the_server_remembers_a_requests_path_its_range_and_every_coding_it_accepts() -> TestResult {
  let server = Server::files([("x.csv", "0123456789")])?;
  let mut stream = TcpStream::connect(server.address().trim_start_matches("http://"))?;

  // Written by hand: two headers of one name, which a client library may fold into one.
  stream.write_all(
    b"GET /x.csv HTTP/1.1\r\nRange: bytes=5-\r\nAccept-Encoding: identity\r\nAccept-Encoding: gzip\r\n\r\n",
  )?;

  let mut reply = String::new();
  stream.read_to_string(&mut reply)?;

  assert!(reply.starts_with("HTTP/1.1 206 "), "{reply}");
  assert!(reply.contains("content-range: bytes 5-9/10\r\n"), "{reply}");
  assert!(reply.ends_with("\r\n\r\n56789"), "{reply}");

  assert_eq!(
    server.seen(),
    [Seen {
      path: "/x.csv".to_owned(),
      range: Some(5),
      encoding: Some("identity, gzip".to_owned()),
    }]
  );

  Ok(())
}

#[test]
fn a_host_of_files_answers_any_other_path_with_a_404_and_counts_every_request() -> TestResult {
  let server = Server::files([("x.csv", "0123456789")])?;
  let (missing, whole) = (
    format!("{}/y.csv", server.address()),
    format!("{}/x.csv", server.address()),
  );
  let cancel = Cancel::new();

  let flag = cancel.clone();
  let missing = the_io::block_on(
    async move { Client::shared().get_bytes(&missing, 64, &flag).await },
    &cancel,
  )?;

  assert!(
    matches!(&missing, Err(IngestError::Fetch { reason, .. }) if reason.contains("404")),
    "{missing:?}"
  );

  let flag = cancel.clone();
  let whole = the_io::block_on(
    async move { Client::shared().get_bytes(&whole, 64, &flag).await },
    &cancel,
  )??;

  assert_eq!(&whole[..], b"0123456789");
  assert_eq!(server.seen().len(), 2);

  Ok(())
}
