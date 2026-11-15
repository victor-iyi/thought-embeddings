//! Floor parity: the length and signature floors on a text gallery where every text is a query reproduce
//! `length_oracle` and `signature_oracle`, strata and information bits included.

use std::collections::BTreeSet;
use std::error::Error;

use serde_json::Value;
use the_store::Cancel;
use the_verdict::{
  Fit, FloorInputs, FloorSpec, Gallery, GallerySpec, PieceCounts, Ranking, ReadingColumns, Readings, SignatureKind,
  floor_ranking,
};

use crate::check::{Checker, TestResult, expected, float, ids, mean, median, numbers};
use crate::retrieval::Case;

/// A text gallery of `ids` (one reading per text, every text a query) with the given gallery lengths.
fn every_text(ids: &[u64], lengths: &[f64]) -> Result<Gallery, Box<dyn Error>> {
  let n = ids.len();
  let readings = Readings::new(ReadingColumns {
    subjects: vec!["oracle".into()],
    tasks: vec!["read".into()],
    subject: vec![0; n],
    task: vec![0; n],
    stimulus: ids.to_vec(),
    length: vec![0; n],
    recording: None,
  })?;

  Ok(Gallery::text(
    GallerySpec::Text,
    &readings,
    &readings.all_rows(),
    ids,
    lengths,
  )?)
}

/// Compares a floor ranking with a reference oracle block, key by key, and fails for any key it leaves out.
///
/// An oracle's stratum is the tied block holding the query's own text; nothing ranks ahead of it and it holds one
/// positive, so its size is `2 rank - 1`.
fn compare_oracle(check: &mut Checker, what: &str, ranking: &Ranking, block: &Value) {
  let strata: Vec<f64> = ranking.rank.iter().map(|rank| 2.0 * rank - 1.0).collect();
  let n = mean(&ranking.candidates.iter().map(|&c| f64::from(c)).collect::<Vec<_>>());
  let identity_bits = n.log2();
  let conditional = mean(&strata.iter().map(|m| m.log2()).collect::<Vec<_>>());
  let unique = mean(&strata.iter().map(|&m| f64::from(u8::from(m < 1.5))).collect::<Vec<_>>());
  let required: [(&str, f64); 10] = [
    ("n", n),
    ("top1", mean(ranking.hits(1).unwrap_or_default())),
    ("top5", mean(ranking.hits(5).unwrap_or_default())),
    ("top10", mean(ranking.hits(10).unwrap_or_default())),
    ("mrr", mean(&ranking.reciprocal)),
    ("rank_percentile", mean(&ranking.rank_percentile)),
    ("mean_rank", mean(&ranking.rank)),
    ("chance_top1", mean(ranking.chance_hits(1).unwrap_or_default())),
    ("mean_stratum", mean(&strata)),
    ("median_stratum", median(&strata)),
  ];
  let optional: [(&str, f64); 6] = [
    ("min_stratum", strata.iter().copied().fold(f64::INFINITY, f64::min)),
    ("max_stratum", strata.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
    ("unique_fraction", unique),
    ("entropy_bits", identity_bits),
    ("conditional_entropy_bits", conditional),
    ("information_bits", identity_bits - conditional),
  ];
  let mut compared: BTreeSet<&str> = BTreeSet::from(["tol"]);

  for (key, actual) in required {
    check.key(what, block, key, actual);
    compared.insert(key);
  }

  for (key, actual) in optional {
    if block.get(key).is_some() {
      check.key(what, block, key, actual);
      compared.insert(key);
    }
  }

  check.account(what, block, &compared);
}

#[test]
fn floors_on_a_text_gallery_match_the_length_and_signature_oracles() -> TestResult {
  let expected = expected()?;
  let mut check = Checker::default();
  let cancel = Cancel::new();

  for (name, block) in expected["cases"].as_object().ok_or("cases")? {
    for oracle in ["length_oracle_first_reading", "length_oracle_median"] {
      let lengths = numbers(&block[oracle]["lengths"]);
      let text_ids: Vec<u64> = (1..=lengths.len() as u64).collect();
      let gallery = every_text(&text_ids, &lengths)?;

      for tol in 0..=2 {
        let ranking = floor_ranking(
          &FloorSpec::Length { tol },
          &gallery,
          &FloorInputs::default(),
          &Fit::None,
          &cancel,
        )?;
        let reference = &block[oracle]["by_tol"][format!("tol{tol}")];
        let what = format!("{name} {oracle} tol{tol}");

        check.key(&what, reference, "tol", f64::from(tol));
        compare_oracle(&mut check, &what, &ranking, reference);
      }
    }

    let case = Case::open(block["file"].as_str().ok_or("file")?)?;
    let table = case.npz.array("text_word_pieces")?;
    let width = table.shape[1];
    let all_ids: Vec<u64> = case
      .npz
      .array("text_content_id")?
      .to_i64()
      .ok_or("text ids")?
      .iter()
      .filter_map(|&id| u64::try_from(id).ok())
      .collect();
    let counts: Vec<u16> = table
      .to_i64()
      .ok_or("pieces")?
      .iter()
      .map(|&count| u16::try_from(count.clamp(0, 65_535)).unwrap_or(0))
      .collect();
    let pieces = PieceCounts::from_rows(&all_ids, &counts, width);
    let read_ids = ids(&block["signature_oracle"]["text_content_id"]);
    let gallery = every_text(&read_ids, &vec![f64::NAN; read_ids.len()])?;
    let inputs = FloorInputs {
      pieces: Some(&pieces),
      features: Vec::new(),
    };
    let by_kind = &block["signature_oracle"]["by_kind"];

    for kind in SignatureKind::ALL {
      let ranking = floor_ranking(&FloorSpec::Signature { kind }, &gallery, &inputs, &Fit::None, &cancel)?;

      compare_oracle(
        &mut check,
        &format!("{name} signature {kind}"),
        &ranking,
        &by_kind[kind.to_string()],
      );
    }

    // The reference's `words` signature is a text's word count: the exact length floor on the number of words
    // that carry pieces.
    let words: Vec<f64> = read_ids
      .iter()
      .map(|&id| pieces.counts(id).map_or(f64::NAN, |row| float(row.len())))
      .collect();
    let gallery = every_text(&read_ids, &words)?;
    let ranking = floor_ranking(
      &FloorSpec::Length { tol: 0 },
      &gallery,
      &FloorInputs::default(),
      &Fit::None,
      &cancel,
    )?;

    compare_oracle(
      &mut check,
      &format!("{name} signature words"),
      &ranking,
      &by_kind["words"],
    );

    let kinds: BTreeSet<&str> = ["total", "multiset", "profile", "words"].into();
    check.account(&format!("{name} signature kinds"), by_kind, &kinds);
  }

  check.finish("floors and oracles")
}
