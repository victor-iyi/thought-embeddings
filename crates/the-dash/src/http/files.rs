//! The embedded files the server answers with: each path of [`assets::FILES`] under `/assets/`, its content type and
//! its `ETag` (the BLAKE3 of the bytes served), sent with `no-cache`.

use std::collections::BTreeMap;

use super::request::Request;
use super::response::Response;
use crate::assets;

/// The placeholder an HTML page holds where the server writes its start-up control token.
pub const CONTROL_TOKEN_PLACEHOLDER: &str = "__THE_CONTROL_TOKEN__";

/// One file as it is served: its bytes (the control token written into a page), type and `ETag`.
#[derive(Debug)]
struct Served {
  /// The bytes.
  bytes: Vec<u8>,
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
          String::from_utf8_lossy(bytes)
            .replace(CONTROL_TOKEN_PLACEHOLDER, control_token)
            .into_bytes()
        } else {
          bytes.to_vec()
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

  /// The answer for `path` under `/assets/`: the file, `304` when the request already holds it, `None` when no
  /// such file is embedded.
  pub(crate) fn answer(&self, path: &str, request: &Request) -> Option<Response> {
    let served = self.files.get(path)?;

    if request.header("if-none-match") == Some(served.etag.as_str()) {
      return Some(Response::new(304, served.content_type, Vec::new()).with("ETag", served.etag.clone()));
    }

    Some(Response::new(200, served.content_type, served.bytes.clone()).with("ETag", served.etag.clone()))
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
