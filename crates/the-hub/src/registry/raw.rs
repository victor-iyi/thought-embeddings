//! The TOML form of an entry, and the checks that turn it into a [`ModelEntry`].

use std::collections::BTreeSet;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::SCHEMA;
use crate::HubError;
use crate::licence::classify;
use crate::source::{
  Card, Family, LicenseClass, ModelEntry, ModelSource, ModelSpec, Pooling, PoolingKind, Prefixes, Role, SourceFile,
  Status,
};

/// The whole registry file.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRegistry {
  /// The schema number.
  schema: u32,
  /// The entries.
  #[serde(default)]
  model: Vec<RawModel>,
}

/// A block of entries, as `the models pin` prints it.
#[derive(Serialize)]
struct RawBlock {
  /// The entries.
  model: Vec<RawModel>,
}

/// One `[[model]]` table. Values come before tables, which TOML needs for the output to be valid.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawModel {
  /// What a recipe writes.
  name: String,
  /// How far the entry has been checked.
  status: Status,
  /// What it is used for.
  role: Role,
  /// The architecture, for a text encoder or a static table.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  family: Option<Family>,
  /// The Hub.
  endpoint: String,
  /// `owner/name`.
  repo: String,
  /// The commit.
  revision: String,
  /// The SPDX licence.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  license: Option<String>,
  /// The licence's class; worked out from the licence when absent.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  license_class: Option<LicenseClass>,
  /// Whether the Hub gates the files.
  #[serde(default)]
  gated: bool,
  /// The languages covered.
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  languages: Vec<String>,
  /// The vector width.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  dim: Option<u32>,
  /// The longest input in tokens.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  max_length: Option<u32>,
  /// Which prefix a run uses.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  use_prefix: Option<String>,
  /// How tokens become one vector.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pooling: Option<Pooling>,
  /// What goes before the input.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  prefixes: Option<Prefixes>,
  /// The files.
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  file: Vec<RawFile>,
}

/// One `[[model.file]]` table.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFile {
  /// The path in the repository.
  path: String,
  /// The size in bytes.
  bytes: u64,
  /// The SHA-256; empty before the file is pinned.
  #[serde(default)]
  sha256: String,
  /// `first-use` when the checksum is of the bytes `pin` downloaded, not a record the Hub keeps.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pinned_by: Option<String>,
}

/// Reads the registry's text into entries.
pub(super) fn parse(text: &str, path: &Path) -> Result<Vec<ModelEntry>, HubError> {
  let raw: RawRegistry = toml::from_str(text).map_err(|source| HubError::Toml {
    path: path.to_path_buf(),
    source,
  })?;

  if raw.schema != SCHEMA {
    return Err(HubError::Schema {
      found: raw.schema,
      supported: SCHEMA,
    });
  }

  raw.model.into_iter().map(entry).collect()
}

/// Whether `revision` is a full commit: 40 lowercase hexadecimal digits.
pub(crate) fn is_commit(revision: &str) -> bool {
  revision.len() == 40 && revision.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// Checks one table and builds its entry.
fn entry(raw: RawModel) -> Result<ModelEntry, HubError> {
  let name = raw.name.clone();

  if name.is_empty()
    || !name
      .bytes()
      .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
  {
    return Err(HubError::invalid(&name, "a name is letters, digits, `-`, `_` and `.`"));
  }

  let Some(license) = raw.license.clone().filter(|license| !license.trim().is_empty()) else {
    return Err(HubError::NoLicence { name });
  };

  if !is_commit(&raw.revision) {
    return Err(HubError::BadRevision {
      name,
      revision: raw.revision,
    });
  }

  if raw.repo.split('/').count() != 2 || raw.repo.split('/').any(str::is_empty) {
    return Err(HubError::invalid(&name, "the repository is `owner/name`"));
  }

  let files = files(&name, &raw.file)?;
  let spec = spec(&raw, &name)?;

  let card = Card {
    license_class: raw.license_class.unwrap_or_else(|| classify(&license)),
    license,
    gated: raw.gated,
    languages: raw.languages,
  };

  Ok(ModelEntry {
    status: raw.status,
    role: raw.role,
    source: ModelSource {
      endpoint: raw.endpoint.trim_end_matches('/').to_owned(),
      repo: raw.repo,
      revision: raw.revision,
      files,
    },
    spec,
    card,
    name,
  })
}

/// The files of an entry, each with a plain relative path, none listed twice.
fn files(name: &str, raw: &[RawFile]) -> Result<Vec<SourceFile>, HubError> {
  let mut seen = BTreeSet::new();
  let mut files = Vec::with_capacity(raw.len());

  for file in raw {
    let plain = !file.path.is_empty()
      && !file.path.starts_with('/')
      && !file.path.contains('\\')
      && file
        .path
        .split('/')
        .all(|part| !part.is_empty() && part != "." && part != "..");

    if !plain {
      return Err(HubError::invalid(
        name,
        format!(
          "file {:?}: a path is relative, with no `.`, `..` or empty part",
          file.path
        ),
      ));
    }

    if !seen.insert(file.path.as_str()) {
      return Err(HubError::invalid(name, format!("file {:?} is listed twice", file.path)));
    }

    let sha256 = file.sha256.to_ascii_lowercase();

    let well_formed = sha256.len() == 64 && sha256.bytes().all(|byte| byte.is_ascii_hexdigit());

    if !sha256.is_empty() && !well_formed {
      return Err(HubError::invalid(
        name,
        format!(
          "file {:?}: a SHA-256 is 64 hexadecimal digits, or empty before the file is pinned",
          file.path
        ),
      ));
    }

    files.push(SourceFile {
      path: file.path.clone(),
      bytes: file.bytes,
      sha256,
    });
  }

  Ok(files)
}

/// What the loader builds, from the role and the fields that role needs.
fn spec(raw: &RawModel, name: &str) -> Result<ModelSpec, HubError> {
  // A candidate has not been pinned, so nothing records its width or its longest input yet.
  let candidate = raw.status == Status::Candidate;

  let need = |value: Option<u32>, what: &str| match value {
    Some(value) if value > 0 => Ok(value),
    None if candidate => Ok(0),
    _ => Err(HubError::invalid(
      name,
      format!("a {:?} needs a positive `{what}`", raw.role),
    )),
  };

  match raw.role {
    Role::TextEncoder => {
      let Some(family @ (Family::Bert | Family::XlmRoberta)) = raw.family else {
        return Err(HubError::invalid(
          name,
          "a text encoder has `family` bert or xlm-roberta",
        ));
      };

      let pooling = raw
        .pooling
        .ok_or_else(|| HubError::invalid(name, "a text encoder has `pooling`"))?;
      let prefixes = raw.prefixes.clone().unwrap_or_default();

      if let Some(use_prefix) = &raw.use_prefix
        && !matches!(use_prefix.as_str(), "query" | "passage")
      {
        return Err(HubError::invalid(name, "`use_prefix` is `query` or `passage`"));
      }

      Ok(ModelSpec::TextEncoder {
        family,
        pooling,
        prefixes,
        use_prefix: raw.use_prefix.clone(),
        max_length: need(raw.max_length, "max_length")?,
        dim: need(raw.dim, "dim")?,
      })
    }
    Role::StaticEmbedding => {
      if raw.family.is_some_and(|family| family != Family::Static) {
        return Err(HubError::invalid(name, "a static embedding has `family` static"));
      }

      Ok(ModelSpec::StaticEmbedding {
        normalize: raw.pooling.is_some_and(|pooling| pooling.normalize),
        dim: need(raw.dim, "dim")?,
      })
    }
    Role::Tokenizer => Ok(ModelSpec::Tokenizer),
    Role::LanguageModel => Ok(ModelSpec::LanguageModel),
  }
}

/// The entry as a `[[model]]` block in the registry's own form.
///
/// `first_use` names the files whose checksum is of the bytes `pin` downloaded; each gets `pinned_by = "first-use"`.
///
/// # Errors
///
/// [`HubError::Render`] if the TOML cannot be written.
///
/// # Examples
///
/// ```
/// use std::collections::BTreeSet;
///
/// let registry = the_hub::testing::registry();
/// let entry = registry.get("tiny-encoder")?;
///
/// let block = the_hub::registry::render(entry, &BTreeSet::new())?;
/// let back = the_hub::registry::Registry::parse(&format!("schema = 1\n\n{block}"), "block".as_ref())?;
///
/// assert_eq!(back.get("tiny-encoder")?, entry);
/// # Ok::<(), the_hub::HubError>(())
/// ```
pub fn render(entry: &ModelEntry, first_use: &BTreeSet<String>) -> Result<String, HubError> {
  let (family, pooling, prefixes, use_prefix, max_length, dim) = match &entry.spec {
    ModelSpec::TextEncoder {
      family,
      pooling,
      prefixes,
      use_prefix,
      max_length,
      dim,
    } => (
      Some(*family),
      Some(*pooling),
      Some(prefixes.clone()),
      use_prefix.clone(),
      Some(*max_length),
      Some(*dim),
    ),
    ModelSpec::StaticEmbedding { normalize, dim } => (
      Some(Family::Static),
      Some(Pooling {
        kind: PoolingKind::MaskedMean,
        normalize: *normalize,
      }),
      None,
      None,
      None,
      Some(*dim),
    ),
    ModelSpec::Tokenizer | ModelSpec::LanguageModel => (None, None, None, None, None, None),
  };

  // A zero is the placeholder of an unpinned candidate; the registry leaves such a field out.
  let positive = |value: Option<u32>| value.filter(|value| *value > 0);

  let model = RawModel {
    name: entry.name.clone(),
    status: entry.status,
    role: entry.role,
    family,
    endpoint: entry.source.endpoint.clone(),
    repo: entry.source.repo.clone(),
    revision: entry.source.revision.clone(),
    license: Some(entry.card.license.clone()),
    license_class: Some(entry.card.license_class),
    gated: entry.card.gated,
    languages: entry.card.languages.clone(),
    dim: positive(dim),
    max_length: positive(max_length),
    use_prefix,
    pooling,
    prefixes,
    file: entry
      .source
      .files
      .iter()
      .map(|file| RawFile {
        path: file.path.clone(),
        bytes: file.bytes,
        sha256: file.sha256.clone(),
        pinned_by: first_use.contains(&file.path).then(|| "first-use".to_owned()),
      })
      .collect(),
  };

  Ok(toml::to_string(&RawBlock { model: vec![model] })?)
}
