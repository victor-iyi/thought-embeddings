//! Test helpers: a fixture registry and replayed Hub answers.
//!
//! [`registry`] holds one tiny pinned entry and one candidate; [`hub`] is a local server that answers as the Hub does
//! for the pinned entry's repository: the revision, the tree, and `resolve/<commit>/<path>`. The fixture's endpoint is
//! `https://hub.invalid`, a name that never resolves, so a call that forgot to point at the server fails instead of
//! reaching the real Hub; [`options`] points one at the server.

use std::collections::BTreeMap;
use std::io;
use std::path::Path;

use serde_json::json;
use the_formats::{Dtype, TensorView, safetensors};
use the_ingest::testing::{Reply, Server, sha256};

use crate::fetch::HubOptions;
use crate::registry::Registry;
use crate::source::{
  Card, Family, LicenseClass, ModelEntry, ModelSource, ModelSpec, Pooling, PoolingKind, Prefixes, Role, SourceFile,
  Status,
};

/// The fixture repository.
pub const REPO: &str = "fixture/tiny-encoder";

/// The fixture commit.
pub const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

/// The endpoint the fixture entries name: it never resolves.
pub const ENDPOINT: &str = "https://hub.invalid";

/// The name of the tensor the fixture's weights hold.
pub const TENSOR: &str = "embeddings.weight";

/// The fixture's files: a tiny safetensors file, a tokeniser, and two small configs, one in a folder.
///
/// # Panics
///
/// Never in practice: the weights are a fixed, valid tensor.
#[must_use]
pub fn files() -> Vec<(String, Vec<u8>)> {
  let values: Vec<u8> = (0..8_u8).flat_map(|value| f32::from(value).to_le_bytes()).collect();

  let mut weights = Vec::new();
  let tensor = TensorView {
    name: TENSOR,
    dtype: Dtype::F32,
    shape: &[4, 2],
    bytes: &values,
  };

  safetensors::write(&mut weights, &[tensor], &BTreeMap::new())
    .unwrap_or_else(|error| panic!("the fixture weights are valid: {error}"));

  vec![
    ("config.json".to_owned(), br#"{"model_type": "bert"}"#.to_vec()),
    ("tokenizer.json".to_owned(), br#"{"version": "1.0"}"#.to_vec()),
    (
      "1_Pooling/config.json".to_owned(),
      br#"{"pooling_mode_mean_tokens": true}"#.to_vec(),
    ),
    ("model.safetensors".to_owned(), weights),
  ]
}

/// Writes [`files`] into `dir`, folders included.
///
/// # Errors
///
/// The error of writing a file.
pub fn write_files(dir: &Path) -> io::Result<()> {
  for (path, bytes) in files() {
    let target = dir.join(path);

    if let Some(parent) = target.parent() {
      std::fs::create_dir_all(parent)?;
    }

    std::fs::write(target, bytes)?;
  }

  Ok(())
}

/// The pinned entry: [`files`] with their sizes and checksums, a permissive licence, an endpoint that never resolves.
#[must_use]
pub fn entry() -> ModelEntry {
  ModelEntry {
    name: "tiny-encoder".to_owned(),
    status: Status::Pinned,
    role: Role::TextEncoder,
    source: ModelSource {
      endpoint: ENDPOINT.to_owned(),
      repo: REPO.to_owned(),
      revision: COMMIT.to_owned(),
      files: files()
        .into_iter()
        .map(|(path, bytes)| SourceFile {
          path,
          bytes: bytes.len() as u64,
          sha256: sha256(&bytes),
        })
        .collect(),
    },
    spec: ModelSpec::TextEncoder {
      family: Family::Bert,
      pooling: Pooling {
        kind: PoolingKind::MaskedMean,
        normalize: true,
      },
      prefixes: Prefixes {
        query: "query: ".to_owned(),
        passage: "passage: ".to_owned(),
      },
      use_prefix: Some("query".to_owned()),
      max_length: 16,
      dim: 2,
    },
    card: Card {
      license: "mit".to_owned(),
      license_class: LicenseClass::Permissive,
      gated: false,
      languages: vec!["en".to_owned()],
    },
  }
}

/// The fixture registry: the pinned `tiny-encoder` and `candidate-encoder`, which has no files yet.
///
/// # Panics
///
/// Never in practice: the two names differ.
#[must_use]
pub fn registry() -> Registry {
  let pinned = entry();

  let candidate = ModelEntry {
    name: "candidate-encoder".to_owned(),
    status: Status::Candidate,
    source: ModelSource {
      repo: "fixture/candidate-encoder".to_owned(),
      files: Vec::new(),
      ..pinned.source.clone()
    },
    spec: ModelSpec::TextEncoder {
      family: Family::XlmRoberta,
      pooling: Pooling {
        kind: PoolingKind::MaskedMean,
        normalize: true,
      },
      prefixes: Prefixes::default(),
      use_prefix: None,
      max_length: 0,
      dim: 0,
    },
    ..pinned.clone()
  };

  Registry::from_entries(vec![pinned, candidate]).unwrap_or_else(|error| panic!("the fixture names differ: {error}"))
}

/// A local server that answers as the Hub does for [`REPO`] at [`COMMIT`], serving `files`.
///
/// `main` and the commit both resolve to [`COMMIT`]. A file named `*.safetensors` is listed with a large-file record
/// (its SHA-256), as the Hub does; the others carry only a size. Every other path is a `404`.
///
/// # Panics
///
/// If a local port cannot be bound.
pub fn hub<N, B>(files: impl IntoIterator<Item = (N, B)>) -> Server
where
  N: AsRef<str>,
  B: Into<Vec<u8>>,
{
  let files: Vec<(String, Vec<u8>)> = files
    .into_iter()
    .map(|(name, body)| (name.as_ref().to_owned(), body.into()))
    .collect();

  let tree: Vec<serde_json::Value> = files
    .iter()
    .map(|(path, body)| {
      let mut item = json!({"type": "file", "oid": "0".repeat(40), "size": body.len(), "path": path});

      if path.ends_with(".safetensors") {
        item["lfs"] = json!({"oid": sha256(body), "size": body.len(), "pointerSize": 134});
      }

      item
    })
    .collect();

  let revision = json!({
    "id": REPO,
    "sha": COMMIT,
    "gated": false,
    "cardData": {"license": "mit", "language": ["en"]},
  });

  let revisions = [
    format!("/api/models/{REPO}/revision/main"),
    format!("/api/models/{REPO}/revision/{COMMIT}"),
  ];
  let listing = format!("/api/models/{REPO}/tree/{COMMIT}?recursive=true");
  let resolve = format!("/{REPO}/resolve/{COMMIT}/");

  Server::start(move |request, _| {
    let path = request.path.as_str();

    if revisions.iter().any(|known| known == path) {
      Reply::ok(revision.to_string())
    } else if path == listing {
      Reply::ok(serde_json::Value::Array(tree.clone()).to_string())
    } else if let Some(name) = path.strip_prefix(&resolve) {
      files
        .iter()
        .find(|(file, _)| file == name)
        .map_or_else(|| Reply::status(404), |(_, body)| Reply::file(body, request.range))
    } else {
      Reply::status(404)
    }
  })
  .unwrap_or_else(|error| panic!("a local port binds: {error}"))
}

/// Options that ask `server` instead of the entry's own endpoint, with no token.
#[must_use]
pub fn options(server: &Server) -> HubOptions {
  HubOptions {
    endpoint: Some(server.address().to_owned()),
    token: None,
    jobs: 2,
  }
}
