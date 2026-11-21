//! The embedded files the server answers with: each path of [`assets::FILES`] under `/assets/`, its content type and
//! its `ETag` (the BLAKE3 of the bytes served), sent with `no-cache`. A file's bytes are shared, never copied, per
//! answer: the embedded slice itself, or for a page the one copy that holds the control token.

use std::collections::BTreeMap;

use axum::body::Bytes;

use super::request::Request;
use super::response::Response;
use crate::assets;

/// The placeholder an HTML page holds where the server writes its start-up control token.
pub const CONTROL_TOKEN_PLACEHOLDER: &str = "__THE_CONTROL_TOKEN__";

/// One file as it is served: its bytes (the control token written into a page), type and `ETag`.
#[derive(Debug)]
struct Served {
  /// The bytes.
  bytes: Bytes,
  /// The content type.
  content_type: &'static str,
  /// The quoted BLAKE3 hex of the bytes.
  etag: String,
}

/// The embedded files of one server, made once at start-up.
#[derive(Debug)]
pub(crate) struct Files {
  /// Each file by its path under `/assets/`.
  files: BTreeMap<&'static str, Served>,
}

impl Files {
  /// The files with `control_token` written into each HTML page.
  pub(crate) fn new(control_token: &str) -> Self {
    let files = assets::FILES
      .iter()
      .map(|(path, bytes)| {
        let content_type = content_type(path);
        let bytes = if content_type.starts_with("text/html") {
          Bytes::from(String::from_utf8_lossy(bytes).replace(CONTROL_TOKEN_PLACEHOLDER, control_token))
        } else {
          Bytes::from_static(bytes)
        };
        let etag = format!("\"{}\"", blake3::hash(&bytes).to_hex());

        (
          *path,
          Served {
            bytes,
            content_type,
            etag,
          },
        )
      })
      .collect();

    Self { files }
  }

  /// The answer for `path` under `/assets/`, as its head (a [`Response`] without a body) and its body: the file,
  /// or an empty `304` when the request already holds it; `None` when no such file is embedded.
  pub(crate) fn answer(&self, path: &str, request: &Request) -> Option<(Response, Bytes)> {
    let served = self.files.get(path)?;

    if request.header("if-none-match") == Some(served.etag.as_str()) {
      let head = Response::new(304, served.content_type, Vec::new()).with("ETag", served.etag.clone());

      return Some((head, Bytes::new()));
    }

    let head = Response::new(200, served.content_type, Vec::new()).with("ETag", served.etag.clone());

    Some((head, served.bytes.clone()))
  }
}

/// The content type of a file by its extension.
fn content_type(path: &str) -> &'static str {
  match path.rsplit_once('.').map(|(_, extension)| extension) {
    Some("html") => "text/html; charset=utf-8",
    Some("css") => "text/css; charset=utf-8",
    Some("js") => "text/javascript; charset=utf-8",
    Some("md") => "text/markdown; charset=utf-8",
    Some("svg") => "image/svg+xml",
    Some("json") => "application/json",
    Some("woff2") => "font/woff2",
    _ => "application/octet-stream",
  }
}

#[cfg(test)]
mod tests {
  use super::Files;
  use crate::assets;
  use crate::http::request::parse_head;

  #[test]
  fn a_static_asset_is_served_from_its_embedded_bytes() -> Result<(), Box<dyn std::error::Error>> {
    let files = Files::new("token");
    let request = parse_head(b"GET /assets/styles/tokens.css HTTP/1.1\r\nHost: h\r\n\r\n")?;

    let (head, body) = files.answer("styles/tokens.css", &request).ok_or("the file")?;
    let (_, again) = files.answer("styles/tokens.css", &request).ok_or("the file")?;

    assert_eq!(head.status, 200);
    assert!(head.body.is_empty(), "the head carries no copy of the bytes");
    let embedded = assets::FILES
      .iter()
      .find(|(path, _)| *path == "styles/tokens.css")
      .map(|(_, bytes)| *bytes)
      .ok_or("embedded")?;

    assert_eq!(body.as_ptr(), embedded.as_ptr(), "the embedded slice itself");
    assert_eq!(body.len(), embedded.len());
    assert_eq!(again.as_ptr(), body.as_ptr(), "every answer shares it");

    Ok(())
  }

  #[test]
  fn a_page_is_made_once_with_the_token_and_shared_by_every_answer() -> Result<(), Box<dyn std::error::Error>> {
    let files = Files::new("token-1234");
    let request = parse_head(b"GET / HTTP/1.1\r\nHost: h\r\n\r\n")?;

    let (_, first) = files.answer("index.html", &request).ok_or("the page")?;
    let (_, second) = files.answer("index.html", &request).ok_or("the page")?;

    assert_eq!(first.as_ptr(), second.as_ptr());
    assert!(String::from_utf8_lossy(&first).contains("token-1234"));

    Ok(())
  }
}
