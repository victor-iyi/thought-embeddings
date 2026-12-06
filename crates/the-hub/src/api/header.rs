//! Reading a safetensors header with a range request for the first bytes of the file, and a second one only when the
//! header is longer than those.

use the_formats::FormatsError;
use the_formats::safetensors::{self, Header, MAX_HEADER_BYTES};
use the_ingest::Client;
use the_store::Cancel;

use crate::HubError;

// Large enough for the header of nearly any model in one request, small enough that a host which ignores the range
// sends little before the connection is dropped.
/// The bytes asked for first from the start of a safetensors file.
pub(super) const HEADER_PROBE: u64 = 64 << 10;

/// The first bytes of the safetensors file at `url`, as far as its header goes: the 8-byte length and the header it
/// announces.
///
/// One range request asks for [`HEADER_PROBE`] bytes; a header longer than that takes one more for the rest. A host
/// that ignores the range and answers `200` is read only up to the bytes asked for, and the connection is dropped.
/// What comes back may be shorter than the header says (the file ends first); [`parse`] reports that.
///
/// # Errors
///
/// [`HubError::Ingest`] if a request fails, [`HubError::Answer`] if the host answers the second range from another
/// offset, and [`HubError::Cancelled`] once `cancel` fires.
pub(super) async fn read_header(client: &Client, url: &str, cancel: &Cancel) -> Result<Vec<u8>, HubError> {
  let first = client.get_range(url, 0..HEADER_PROBE, HEADER_PROBE, cancel).await?;
  let mut bytes = first.bytes.to_vec();

  let Some(prefix) = bytes.first_chunk::<8>() else {
    return Ok(bytes);
  };

  let needed = u64::from_le_bytes(*prefix).saturating_add(8);
  let got = bytes.len() as u64;

  // A header above the limit is reported by the parser from its length alone; a file shorter than the probe ended.
  if got >= needed || needed > MAX_HEADER_BYTES + 8 || got < HEADER_PROBE {
    bytes.truncate(usize::try_from(needed).unwrap_or(usize::MAX));

    return Ok(bytes);
  }

  let rest = client.get_range(url, got..needed, MAX_HEADER_BYTES + 8, cancel).await?;

  match rest.start {
    0 => bytes = rest.bytes.to_vec(),
    start if start == got => bytes.extend_from_slice(&rest.bytes),
    start => {
      return Err(HubError::Answer {
        what: url_path(url).to_owned(),
        reason: format!("asked for the header from byte {got}, the host sent from byte {start}"),
      });
    }
  }

  bytes.truncate(usize::try_from(needed).unwrap_or(usize::MAX));

  Ok(bytes)
}

/// The URL without its query, which may carry a signature: what an error may name.
fn url_path(url: &str) -> &str {
  url.split_once('?').map_or(url, |(path, _)| path)
}

/// Parses the header at the start of `bytes` (the file `path` of the repository).
///
/// # Errors
///
/// [`HubError::Answer`] if the bytes end before the 8-byte length, and [`HubError::Formats`] if the header is too
/// large, cut short or malformed.
pub(super) fn parse(bytes: &[u8], path: &str) -> Result<Header, HubError> {
  match safetensors::header(bytes) {
    Err(FormatsError::Truncated { needed: 8, have, .. }) if have < 8 => Err(HubError::Answer {
      what: path.to_owned(),
      reason: "the file ends before its 8-byte header length".to_owned(),
    }),
    other => Ok(other?),
  }
}
