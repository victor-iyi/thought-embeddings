//! The request behind one download: the file asked for as it is stored, from the byte a partial file reached, and
//! the reply checked for a range the host answered from another offset or could not satisfy.

use the_adapter::RemoteFile;
use tracing::warn;

use super::download::Fetcher;
use super::partial::Partial;
use super::retry::Failure;
use super::{TARGET, fetch_error};

/// The start offset of a `Content-Range: bytes <start>-<end>/<total>` header, if it parses.
pub(super) fn range_start(header: &str) -> Option<u64> {
  header
    .trim()
    .strip_prefix("bytes ")?
    .split_once('-')?
    .0
    .trim()
    .parse()
    .ok()
}

impl Fetcher<'_> {
  /// Asks the host for `file` from byte `partial.hashes.bytes` on.
  ///
  /// The file is asked for as it is stored (`Accept-Encoding: identity`), so the offset it resumes from, its size
  /// and its checksum all count the same bytes.
  ///
  /// A host is not trusted to resume if it ignores the range, answers it from another offset, or cannot satisfy it
  /// (`416`, as for a partial file that is already whole when no size is published). The partial file is then
  /// dropped ([`Partial::restart`]) and the file comes again from its start.
  ///
  /// Returns the reply, and whether its body continues the partial file (`false`: it is the file from its first
  /// byte).
  ///
  /// # Errors
  ///
  /// A [`Failure`], transient or permanent as [`Failure::request`] and [`Failure::status`] decide; a transient one
  /// after a range the host answered wrongly or could not satisfy (the next attempt asks for the whole file); a
  /// permanent one if the partial file cannot be dropped.
  pub(super) fn ask(
    &self,
    file: &RemoteFile,
    partial: &mut Partial<'_>,
  ) -> Result<(ureq::http::Response<ureq::Body>, bool), Failure> {
    let have = partial.hashes.bytes;
    let mut request = self.agent.get(&file.url).header("Accept-Encoding", "identity");

    if let Some((name, value)) = self.header {
      request = request.header(name, value);
    }

    if have > 0 {
      request = request.header("Range", format!("bytes={have}-"));
    }

    let reply = request
      .config()
      .http_status_as_error(false)
      .build()
      .call()
      .map_err(|error| Failure::request(&file.url, &error))?;

    let status = reply.status().as_u16();

    if status == 416 && have > 0 {
      warn!(
        target: TARGET,
        file = %file.path,
        "the host cannot satisfy the resumed range; downloading from the start"
      );

      partial.restart()?;

      return Err(Failure::transient(fetch_error(&file.url, &"range not satisfiable")));
    }

    if let Some(refused) = Failure::status(&file.url, &reply) {
      return Err(refused);
    }

    if status != 206 {
      if have > 0 {
        warn!(target: TARGET, file = %file.path, status, "the host does not resume; downloading from the start");
        partial.restart()?;
      }

      return Ok((reply, false));
    }

    let start = reply
      .headers()
      .get("content-range")
      .and_then(|value| value.to_str().ok())
      .and_then(range_start);

    if start.is_some_and(|start| start != have) {
      warn!(
        target: TARGET,
        file = %file.path,
        ?start,
        asked = have,
        "the host answered another range; downloading from the start"
      );

      partial.restart()?;

      return Err(Failure::transient(fetch_error(
        &file.url,
        &"the host answered another range",
      )));
    }

    Ok((reply, true))
  }
}
