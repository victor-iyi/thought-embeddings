//! Tests of the digest comparison and of the byte layout of its JSON forms.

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
