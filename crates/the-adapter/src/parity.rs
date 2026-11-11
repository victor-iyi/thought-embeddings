//! Per-pattern digests of a file's values and their comparison with an independent reader's: what any dataset with a
//! [`crate::Parity`] check compares.
//!
//! A [`Digest`] maps each value path pattern (`trials.eeg{}`) to a [`PatternDigest`]: a BLAKE3 hash of the values fed
//! to it, in order, and their count. [`to_json`] writes a digest byte for byte as the independent reader writes it;
//! [`compare`] sets two digests side by side, pattern by pattern, as a [`ParityReport`]; [`compare_json`] does both
//! halves of [`crate::Parity::compare`] on the digests' JSON.
//!
//! # Examples
//!
//! ```
//! use the_adapter::parity::{Agreement, Digest, PatternDigest, compare};
//!
//! let entry = |hash: &str, count| PatternDigest { blake3: hash.repeat(64), count };
//! let ours = Digest::from([("a".to_owned(), entry("0", 2)), ("b".to_owned(), entry("1", 1))]);
//! let theirs = Digest::from([("a".to_owned(), entry("0", 2)), ("b".to_owned(), entry("2", 1))]);
//!
//! let report = compare(&ours, &theirs);
//! assert!(!report.pass);
//! assert_eq!((report.matched, report.mismatched), (1, 1));
//! assert_eq!(report.patterns["b"].agreement, Agreement::Differs);
//! ```

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::adapter::Compared;
use crate::error::IngestError;

/// One pattern's digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatternDigest {
  /// BLAKE3 of every value fed, in order, as 64 hex digits.
  pub blake3: String,
  /// Values fed.
  pub count: u64,
}

/// A file's digest: pattern -> digest, sorted.
pub type Digest = BTreeMap<String, PatternDigest>;

/// The digest as JSON: sorted keys, two-space indentation, a trailing newline, as the independent reader writes it.
///
/// # Arguments
///
/// * `digest` - the digest to write; its map is sorted already, so the keys come out sorted.
///
/// # Examples
///
/// ```
/// use the_adapter::parity::{Digest, PatternDigest, to_json};
///
/// let digest = Digest::from([("x".to_owned(), PatternDigest { blake3: "ab".to_owned(), count: 3 })]);
/// let text = String::from_utf8(to_json(&digest)?).expect("JSON is UTF-8");
/// assert_eq!(text, "{\n  \"x\": {\n    \"blake3\": \"ab\",\n    \"count\": 3\n  }\n}\n");
/// # Ok::<(), serde_json::Error>(())
/// ```
///
/// # Errors
///
/// Only if `serde_json` fails to serialize, which a [`Digest`] of strings and counts does not.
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
/// * `ours` - the digest computed from our parse.
/// * `theirs` - the reference digest, computed independently (by another reader of the source).
///
/// # Returns
///
/// Every pattern of either digest, each with its [`Agreement`] and both entries; it passes only when every pattern
/// matches and there is at least one, so two empty digests do not pass.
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

/// Compares our digest JSON with the reference's, pattern by pattern; the report is the [`ParityReport`] as JSON
/// (two-space indentation, a trailing newline).
///
/// # Examples
///
/// ```
/// use the_adapter::parity::compare_json;
///
/// let digest = br#"{"x": {"blake3": "ab", "count": 3}}"#;
/// let compared = compare_json(digest, digest)?;
/// assert!(compared.pass);
/// assert_eq!((compared.matched, compared.mismatched), (1, 0));
/// assert!(compared.report.ends_with(b"}\n"));
/// # Ok::<(), the_adapter::IngestError>(())
/// ```
///
/// # Errors
///
/// [`IngestError::Json`] if either side is not a digest's JSON (its path names which: `our digest` or
/// `the reference digest`), or the report cannot be written (path `parity`).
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
mod tests {
  use super::*;

  /// A digest entry whose hash is `digit` 64 times.
  fn entry(digit: char, count: u64) -> PatternDigest {
    PatternDigest {
      blake3: digit.to_string().repeat(64),
      count,
    }
  }

  /// A digest of `(pattern, entry)` pairs.
  fn digest_of(entries: &[(&str, PatternDigest)]) -> Digest {
    entries
      .iter()
      .map(|(name, e)| ((*name).to_owned(), e.clone()))
      .collect()
  }

  #[test]
  fn every_pattern_of_either_side_is_classified_once() {
    let ours = digest_of(&[
      ("same", entry('a', 1)),
      ("hash", entry('b', 1)),
      ("count", entry('c', 1)),
      ("mine", entry('d', 1)),
    ]);

    let theirs = digest_of(&[
      ("same", entry('a', 1)),
      ("hash", entry('e', 1)),
      ("count", entry('c', 2)),
      ("yours", entry('f', 1)),
    ]);

    let parity = compare(&ours, &theirs);

    let agreements: Vec<(&str, Agreement)> = parity.patterns.iter().map(|(n, p)| (n.as_str(), p.agreement)).collect();

    assert_eq!(
      agreements,
      [
        ("count", Agreement::Differs),
        ("hash", Agreement::Differs),
        ("mine", Agreement::OnlyOurs),
        ("same", Agreement::Match),
        ("yours", Agreement::OnlyTheirs),
      ]
    );

    assert_eq!((parity.pass, parity.matched, parity.mismatched), (false, 1, 4));
    assert_eq!(parity.patterns["mine"].theirs, None);
    assert_eq!(parity.patterns["yours"].ours, None);
    assert_eq!(parity.patterns["count"].theirs, Some(entry('c', 2)));
  }

  #[test]
  fn identical_digests_pass_but_two_empty_ones_compare_nothing_and_do_not() {
    let one = digest_of(&[("x", entry('1', 3)), ("x#dims", entry('2', 1))]);

    assert!(compare(&one, &one).pass);
    assert_eq!(compare(&one, &one).matched, 2);

    let empty = compare(&Digest::new(), &Digest::new());
    assert!(!empty.pass && empty.patterns.is_empty());
    assert_eq!((empty.matched, empty.mismatched), (0, 0));
    assert!(!compare(&one, &Digest::new()).pass, "a missing reference is not a pass");
  }

  #[test]
  fn the_json_form_round_trips_and_ends_in_a_newline() -> Result<(), serde_json::Error> {
    let digest = digest_of(&[("b", entry('1', 3)), ("a", entry('2', 1))]);

    let text = to_json(&digest)?;

    assert_eq!(text.last(), Some(&b'\n'));

    assert!(
      text.windows(3).position(|w| w == b"\"a\"") < text.windows(3).position(|w| w == b"\"b\""),
      "sorted keys"
    );

    assert_eq!(serde_json::from_slice::<Digest>(&text)?, digest);

    Ok(())
  }

  #[test]
  fn the_report_keeps_its_field_names_and_layout_byte_for_byte() -> Result<(), IngestError> {
    let ours = br#"{"a": {"blake3": "11", "count": 1}, "b": {"blake3": "22", "count": 2}}"#;
    let theirs = br#"{"a": {"blake3": "11", "count": 1}}"#;

    let compared = compare_json(ours, theirs)?;

    let expected = r#"{
  "pass": false,
  "matched": 1,
  "mismatched": 1,
  "patterns": {
    "a": {
      "agreement": "match",
      "ours": {
        "blake3": "11",
        "count": 1
      },
      "theirs": {
        "blake3": "11",
        "count": 1
      }
    },
    "b": {
      "agreement": "only_ours",
      "ours": {
        "blake3": "22",
        "count": 2
      },
      "theirs": null
    }
  }
}
"#;

    assert_eq!(String::from_utf8_lossy(&compared.report), expected);
    assert_eq!((compared.pass, compared.matched, compared.mismatched), (false, 1, 1));

    assert!(
      matches!(compare_json(b"[", theirs), Err(IngestError::Json { path, .. }) if path.as_os_str() == "our digest")
    );

    Ok(())
  }
}
