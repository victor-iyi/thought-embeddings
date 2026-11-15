//! What a download is checked against (its published size and checksum, a file already present), and the small
//! helpers behind the checks.

use std::fs;
use std::path::Path;

use sha2::{Digest, Sha256};
use the_adapter::{IngestError, RemoteFile};

use super::{BODY, Bench, FAST, Reply, TestResult, published, serve};
use crate::fetch::Fetched;
use crate::fetch::download::range_start;
use crate::fetch::hashes::hex;
use crate::fetch::partial::partial_path;
use crate::testing::sha256;

#[test]
fn more_bytes_than_published_is_a_permanent_error_that_drops_the_partial() -> TestResult {
  let (address, server) = serve(|_, _| Reply::ok([BODY, BODY].concat()));
  let bench = Bench::new()?;

  let error = bench.fetch_file(&published(&address, true), &FAST).unwrap_err();

  assert!(
    matches!(&error, IngestError::Fetch { reason, .. } if reason.contains("received 40 bytes, more than the published 20")),
    "{error}"
  );

  assert_eq!(server.seen().len(), 1);
  assert!(!bench.partial_left() && bench.read().is_err());

  Ok(())
}

#[test]
fn a_checksum_mismatch_is_refused_and_the_partial_removed() -> TestResult {
  let (address, _) = serve(|_, _| Reply::ok(BODY));
  let bench = Bench::new()?;

  let file = RemoteFile {
    sha256: Some(sha256(b"other")),
    ..published(&address, true)
  };

  let error = bench.fetch_file(&file, &FAST).unwrap_err();

  assert!(
    matches!(&error, IngestError::Checksum { actual, .. } if *actual == sha256(BODY)),
    "{error}"
  );

  assert!(!bench.partial_left() && bench.read().is_err());

  Ok(())
}

#[test]
fn an_upper_case_published_checksum_is_accepted() -> TestResult {
  let (address, _) = serve(|_, _| Reply::ok(BODY));
  let bench = Bench::new()?;

  let file = RemoteFile {
    sha256: Some(sha256(BODY).to_uppercase()),
    ..published(&address, true)
  };

  assert_eq!(bench.fetch_file(&file, &FAST)?.outcome, Fetched::Downloaded);

  Ok(())
}

#[test]
fn a_file_present_at_another_size_is_left_alone_and_named() -> TestResult {
  let (address, server) = serve(|_, _| Reply::ok(BODY));
  let bench = Bench::new()?;
  fs::write(bench.root().join("file.csv"), b"old")?;

  let error = bench.fetch_file(&published(&address, true), &FAST).unwrap_err();

  assert!(
    matches!(&error, IngestError::Unrecognised { reason, .. } if reason.contains("is 3 bytes, but the published file is 20")),
    "{error}"
  );

  assert_eq!(bench.read()?, b"old");
  assert_eq!(server.seen(), []);

  Ok(())
}

#[test]
fn a_file_present_with_no_published_size_is_kept_at_any_size() -> TestResult {
  let (address, server) = serve(|_, _| Reply::ok(BODY));
  let bench = Bench::new()?;
  fs::write(bench.root().join("file.csv"), b"old")?;

  let fetched = bench.fetch_file(&published(&address, false), &FAST)?;
  assert_eq!((fetched.outcome, fetched.bytes), (Fetched::Present, 3));
  assert_eq!(server.seen(), []);

  Ok(())
}

#[test]
fn hex_and_content_range_read_and_write_their_formats() {
  assert_eq!(hex(&[0x00, 0x0f, 0xa5, 0xff]), "000fa5ff");
  assert_eq!(hex(&[]), "");

  assert_eq!(
    hex(&Sha256::digest(b"abc")),
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
  );

  assert_eq!(range_start("bytes 8-19/20"), Some(8));
  assert_eq!(range_start(" bytes 0-0/*"), Some(0));
  assert_eq!(range_start("bytes */20"), None);
  assert_eq!(range_start("items 1-2/3"), None);
}

#[test]
fn the_partial_file_sits_beside_its_target_with_the_suffix() {
  assert_eq!(partial_path(Path::new("a/b.mat")), Path::new("a/b.mat.part"));
}
