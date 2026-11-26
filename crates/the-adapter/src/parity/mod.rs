//! Per-pattern digests of a file's values and their comparison with an independent reader's.
//!
//! What any dataset with a [`crate::Parity`] check compares.
//!
//! A [`Digest`] maps each value path pattern (`trials.eeg{}`) to a [`PatternDigest`]: a BLAKE3 hash of the values fed
//! to it, in order, and their count. [`to_json`] writes a digest byte for byte as the independent reader writes it;
//! [`compare`] sets two digests side by side, pattern by pattern, as a [`ParityReport`]; [`compare_json`] does the
//! same on the digests' JSON, and is what [`crate::Parity::compare`] does unless an adapter overrides it.
//!
//! # Examples
//!
//! ```
//! use the_adapter::parity::{Agreement, Digest, PatternDigest, compare};
//!
//! let entry = |byte: u8, count| PatternDigest { blake3: the_store::Key::from_bytes([byte; 32]), count };
//! let ours = Digest::from([("a".to_owned(), entry(0, 2)), ("b".to_owned(), entry(1, 1))]);
//! let theirs = Digest::from([("a".to_owned(), entry(0, 2)), ("b".to_owned(), entry(2, 1))]);
//!
//! let report = compare(&ours, &theirs);
//! assert!(!report.pass);
//! assert_eq!((report.matched, report.mismatched), (1, 1));
//! assert_eq!(report.patterns["b"].agreement, Agreement::Differs);
//! ```

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use the_store::Key;

use crate::adapter::Compared;
use crate::error::IngestError;

/// One pattern's digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatternDigest {
  /// BLAKE3 of every value fed, in order; written as 64 lowercase hex digits.
  pub blake3: Key,
  /// Values fed.
  pub count: u64,
}

/// A file's digest: pattern -> digest, sorted.
pub type Digest = BTreeMap<String, PatternDigest>;

/// The digest as JSON: sorted keys, two-space indentation, a trailing newline, as the independent reader writes it.
///
/// # Arguments
///
/// * `digest` - The digest to write; its map is sorted already, so the keys come out sorted.
///
/// # Errors
///
/// Only if `serde_json` fails to serialize, which a [`Digest`] of strings and counts does not.
///
/// # Examples
///
/// ```
/// use the_adapter::parity::{Digest, PatternDigest, to_json};
/// use the_store::Key;
///
/// let digest = Digest::from([("x".to_owned(), PatternDigest { blake3: Key::from_bytes([0xab; 32]), count: 3 })]);
/// let text = String::from_utf8(to_json(&digest)?).expect("JSON is UTF-8");
/// let hash = "ab".repeat(32);
/// assert_eq!(text, format!("{{\n  \"x\": {{\n    \"blake3\": \"{hash}\",\n    \"count\": 3\n  }}\n}}\n"));
/// # Ok::<(), serde_json::Error>(())
/// ```
pub fn to_json(digest: &Digest) -> Result<Vec<u8>, serde_json::Error> {
  let mut text = serde_json::to_vec_pretty(digest)?;
  text.push(b'\n');

  Ok(text)
}

/// How one pattern compares.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Agreement {
  /// Same hash and count.
  Match,
  /// Both have the pattern, with a different hash or count.
  Differs,
  /// Only our digest has it.
  OnlyOurs,
  /// Only the reference has it.
  OnlyTheirs,
}

/// One pattern of a parity check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatternParity {
  /// How it compares.
  pub agreement: Agreement,
  /// Our digest's entry.
  pub ours: Option<PatternDigest>,
  /// The reference's entry.
  pub theirs: Option<PatternDigest>,
}

/// The outcome of comparing our digest with an independent reference digest ([`compare`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParityReport {
  /// Whether every pattern matches and at least one does: a comparison of nothing proves nothing.
  pub pass: bool,
  /// Patterns that match.
  pub matched: u64,
  /// Patterns that do not: they differ, or only one side has them.
  pub mismatched: u64,
  /// Every pattern of either side.
  pub patterns: BTreeMap<String, PatternParity>,
}

/// Compares two digests pattern by pattern: a pattern matches when both have it with the same hash and count.
///
/// # Arguments
///
/// * `ours` - The digest computed from our parse.
/// * `theirs` - The reference digest, computed independently (by another reader of the source).
///
/// # Returns
///
/// Every pattern of either digest, each with its [`Agreement`] and both entries; it passes only when every pattern
/// matches and there is at least one, so two empty digests do not pass.
///
/// # Examples
///
/// ```
/// use the_adapter::parity::{Agreement, Digest, PatternDigest, compare};
///
/// let entry = PatternDigest { blake3: the_store::Key::from_bytes([0xab; 32]), count: 3 };
/// let ours = Digest::from([("x".to_owned(), entry.clone()), ("extra".to_owned(), entry.clone())]);
/// let theirs = Digest::from([("x".to_owned(), entry)]);
///
/// let report = compare(&ours, &theirs);
/// assert_eq!(report.patterns["x"].agreement, Agreement::Match);
/// assert_eq!(report.patterns["extra"].agreement, Agreement::OnlyOurs);
/// assert!(!report.pass, "a pattern only one side has is a mismatch");
///
/// // Nothing compared is nothing proved.
/// assert!(!compare(&Digest::new(), &Digest::new()).pass);
/// ```
#[must_use]
pub fn compare(ours: &Digest, theirs: &Digest) -> ParityReport {
  let mut patterns = BTreeMap::new();

  for name in ours.keys().chain(theirs.keys()) {
    if patterns.contains_key(name) {
      continue;
    }

    let (a, b) = (ours.get(name), theirs.get(name));

    let agreement = match (a, b) {
      (Some(a), Some(b)) if a == b => Agreement::Match,
      (Some(_), Some(_)) => Agreement::Differs,
      (Some(_), None) => Agreement::OnlyOurs,
      (None, _) => Agreement::OnlyTheirs,
    };

    patterns.insert(
      name.clone(),
      PatternParity {
        agreement,
        ours: a.cloned(),
        theirs: b.cloned(),
      },
    );
  }

  let matched = patterns.values().filter(|p| p.agreement == Agreement::Match).count() as u64;
  let mismatched = patterns.len() as u64 - matched;

  // Two empty digests agree on nothing: under the honesty rule that is no evidence of parity, so no pass.
  ParityReport {
    pass: mismatched == 0 && matched > 0,
    matched,
    mismatched,
    patterns,
  }
}

/// Compares our digest JSON with the reference's, pattern by pattern.
///
/// The report is the [`ParityReport`] as JSON (two-space indentation, a trailing newline). This is the default body
/// of [`Parity::compare`](crate::Parity::compare).
///
/// # Errors
///
/// [`IngestError::Json`] if either side is not a digest's JSON (its path names which: `our digest` or
/// `the reference digest`), or the report cannot be written (path `parity`).
///
/// # Examples
///
/// ```
/// use the_adapter::parity::compare_json;
///
/// let digest = format!(r#"{{"x": {{"blake3": "{}", "count": 3}}}}"#, "ab".repeat(32));
/// let compared = compare_json(digest.as_bytes(), digest.as_bytes())?;
/// assert!(compared.pass);
/// assert_eq!((compared.matched, compared.mismatched), (1, 0));
/// assert!(compared.report.ends_with(b"}\n"));
///
/// // A hash is 64 lowercase hex digits: anything else is no digest.
/// assert!(compare_json(br#"{"x": {"blake3": "AB", "count": 3}}"#, digest.as_bytes()).is_err());
/// # Ok::<(), the_adapter::IngestError>(())
/// ```
pub fn compare_json(ours: &[u8], theirs: &[u8]) -> Result<Compared, IngestError> {
  let parse = |bytes: &[u8], what: &str| {
    serde_json::from_slice::<Digest>(bytes).map_err(|source| IngestError::Json {
      path: what.into(),
      source,
    })
  };

  let parity = compare(&parse(ours, "our digest")?, &parse(theirs, "the reference digest")?);

  let mut report = serde_json::to_vec_pretty(&parity).map_err(|source| IngestError::Json {
    path: "parity".into(),
    source,
  })?;

  report.push(b'\n');

  Ok(Compared {
    pass: parity.pass,
    matched: parity.matched,
    mismatched: parity.mismatched,
    report,
  })
}

#[cfg(test)]
mod tests;
