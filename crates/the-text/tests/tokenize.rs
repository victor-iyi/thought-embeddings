//! Tokeniser ids on the committed tricky strings: the Rust tokenisers give the ids `transformers`' fast tokeniser
//! gave for 17 strings, with and without special tokens, for `WordPiece` and `Unigram`, and the same padded, truncated
//! batch.

mod common;

use common::{PREFIX, TestResult, fixtures};
use serde_json::Value;
use the_store::Cancel;
use the_text::tokenize::TextTokenizer;

/// The committed cases.
fn cases() -> TestResult<Value> {
  Ok(serde_json::from_slice(&std::fs::read(
    fixtures().join("reference/tokenizer_cases.json"),
  )?)?)
}

/// A list of ids from JSON.
fn ids(value: &Value) -> Vec<u32> {
  value.as_array().map_or_default(|ids| {
    ids
      .iter()
      .filter_map(Value::as_u64)
      .filter_map(|id| u32::try_from(id).ok())
      .collect()
  })
}

/// The two tokenisers: kind, folder, pad id.
const KINDS: [(&str, &str, u32); 2] = [("wordpiece", "bert", 0), ("unigram", "xlmr", 1)];

#[test]
fn every_tricky_string_gets_the_reference_ids_with_and_without_special_tokens() -> TestResult {
  let cases = cases()?;
  assert_eq!(cases["prefix"].as_str(), Some(PREFIX));

  for (kind, dir, pad) in KINDS {
    let path = fixtures().join(dir).join("tokenizer.json");
    let with = TextTokenizer::open(&path, None, pad, true)?;
    let without = TextTokenizer::open(&path, None, pad, false)?;
    let list = cases[kind].as_array().ok_or("a list of cases")?;
    let mut equal = 0;

    for case in list {
      let text = case["text"].as_str().ok_or("a text")?;
      let tokenizer = if case["add_special_tokens"].as_bool() == Some(true) {
        &with
      } else {
        &without
      };
      let got = tokenizer.encode(&format!("{PREFIX}{text}"))?.ids;

      assert_eq!(
        got,
        ids(&case["ids"]),
        "{kind} {text:?} special={}",
        case["add_special_tokens"]
      );
      equal += 1;
    }

    println!("{kind}: {equal} of {} encodings equal", list.len());
    assert_eq!(equal, 34, "17 strings, each with and without special tokens");
  }

  Ok(())
}

#[test]
fn a_padded_truncated_batch_of_every_tricky_string_is_the_references() -> TestResult {
  let cases = cases()?;

  for (kind, dir, pad) in KINDS {
    let batch = &cases[format!("{kind}_batch")];
    let max_length = usize::try_from(batch["max_length"].as_u64().ok_or("a length")?)?;
    let tokenizer = TextTokenizer::open(
      &fixtures().join(dir).join("tokenizer.json"),
      Some(max_length),
      pad,
      true,
    )?;
    let texts: Vec<&str> = cases[kind]
      .as_array()
      .ok_or("a list of cases")?
      .iter()
      .step_by(2)
      .filter_map(|case| case["text"].as_str())
      .collect();

    let rows = tokenizer.encode_all(PREFIX, &texts, &Cancel::new())?;
    let encoded: Vec<_> = rows
      .into_iter()
      .map(|ids| the_text::tokenize::Encoded {
        types: vec![0; ids.len()],
        ids,
      })
      .collect();
    let padded = tokenizer.pad(&encoded);

    let flat = |key: &str| -> Vec<i64> {
      batch[key].as_array().map_or_default(|rows| {
        rows
          .iter()
          .filter_map(Value::as_array)
          .flatten()
          .filter_map(Value::as_i64)
          .collect()
      })
    };

    assert_eq!(
      padded.shape,
      [17, max_length],
      "{kind}: the longest string is truncated to the batch width"
    );
    assert_eq!(padded.ids, flat("ids"), "{kind}: ids");
    assert_eq!(padded.mask, flat("mask"), "{kind}: mask");
  }

  Ok(())
}

#[test]
fn a_pad_id_outside_the_vocabulary_is_refused() {
  let refused = TextTokenizer::open(&fixtures().join("bert/tokenizer.json"), None, 1_000_000, true);

  assert!(refused.is_err());
}

#[test]
fn each_word_counts_the_pieces_its_span_overlaps() -> TestResult {
  let tokenizer = TextTokenizer::open(&fixtures().join("bert/tokenizer.json"), None, 0, false)?;
  let text = "the  unbelievable, fox";

  let counts = tokenizer.pieces(text)?;
  let total = tokenizer.encode(text)?.ids.len();

  assert_eq!(counts.len(), 3, "three whitespace-separated words");
  assert_eq!(counts[0], 1, "a word of the vocabulary is one piece");
  assert!(counts[1] >= 2, "a word and its comma are at least two pieces");
  assert_eq!(
    counts.iter().map(|&count| usize::from(count)).sum::<usize>(),
    total,
    "every piece belongs to a word"
  );

  Ok(())
}
