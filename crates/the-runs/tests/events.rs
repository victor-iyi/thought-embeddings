//! No event can carry a score without its scorecard key, a selection value never goes without its scorecard's key, a
//! card's bytes in the journal equal Verdict's, retrieval-like scalar names are refused, every example line of the
//! schema parses, and an unknown kind is skipped.

mod common;

use std::collections::BTreeMap;
use std::io::Write;

use serde_json::json;
use serde_json::value::RawValue;
use the_runs::artifacts::{Evaluation, HistoryEntry, SelectionRecord, run_recipe};
use the_runs::event::{Event, Line, Purpose, ScalarName, ScoreRole};
use the_runs::journal::EventSink;
use the_runs::live::{Live, Opened};
use the_runs::segment::chain;
use the_runs::{RunReader, RunsError};
use the_store::{Key, Store};

use common::Checked;

/// The numerics epoch the synthetic runs are keyed by.
const EPOCH: &str = "test-epoch";

/// A whole key, standing in for the abbreviated ones of the schema's examples.
const KEY: &str = "9f2c4be13d9a41c07be2f615e7a9be57c0de5eedb00cf00d1b3f77d019ab0d4e";

/// A card as Verdict writes it: one line, its own key order, `null` where it wrote `null`.
const CARD: &str = r#"{"metrics":[{"name":{"metric":"rank_percentile"},"value":0.61,"ci":null,"chance":0.5,"p":0.001,"basis":{"dataset":"zuco1","queries":{"total":790,"scored":771},"denominator":771},"floors":[{"floor":{"floor":"length","tol":0},"value":0.57,"cleared":true}]}],"per_query":{"rows":[12,40]}}"#;

/// Opens a journal for a new run in `store`.
fn sink(store: &Store, name: &str) -> Result<(Live, EventSink, Key), Box<dyn std::error::Error>> {
  let run = run_recipe(&json!({ "name": name }), &[], EPOCH)?.key();
  let Opened::Mine(live) = Live::open(store, &run)? else {
    return Err("busy".into());
  };

  let chain = chain::read(store, &run, EPOCH, chain::Sides::Local)?;
  let joined = chain::join(&chain, None, &live)?;
  let sink = EventSink::start(&live, &joined)?;

  Ok((live, sink, run))
}

/// The example lines of the event schema, with every abbreviated key written whole.
fn examples() -> Vec<String> {
  let lines = [
    r#"{"k":"open","seq":0,"t":1794731000.1,"u":0,"schema":"the.run.events/1","run":"KEY","attempt":1,"id":"3d9a41c07be2f615","name":"berger/base/zuco1/loso/ZAB/s42","experiment":"berger","arm":"base","scratch":false,"dataset":"zuco1","tasks":["SR","NR"],"protocol":"loso","seed":42,"fold":{"held_out":["ZAB"],"validation":["ZDM","ZJS"],"train":["ZDN","ZGW","ZJM","ZJN","ZKB","ZKH","ZKW","ZMG","ZPH"]},"recipe":{"program":"contrastive"},"exec":{"device":"auto"},"inputs":"KEY","unit":"update","total":4480,"build":{"numerics":"burn-0.22+cubecl-0.11","burn":"0.22.1","cubecl":"0.11.4","features":["metal"],"closure":"a41c"},"host":{"name":"air","os":"macos","cores":10,"memory_bytes":25769803776},"device":{"id":"metal:0","backend":"metal","name":"Apple M5","fingerprint":"77d0","tuning":"19ab"},"numerics":{"precision":"f32","replay":"tolerant","masks":"host","grad_cache":0},"text":{"name":"e5-base-v2","revision":"f52bf8ec","license":"mit","parity":null},"refused":{"long_windows":0,"empty_readings":3},"pid":4242}"#,
    r#"{"k":"phase","seq":1,"t":1794731000.4,"u":0,"phase":"warm","shapes":{"plan":22,"cached":22,"tuned":0}}"#,
    r#"{"k":"scalars","seq":17,"t":1794731093.4,"u":1200,"epoch":10,"v":{"loss/total":2.913,"loss/e2t":2.871,"loss/t2e":2.902,"loss/var":0.041,"loss/cov":0.012,"lr":0.00024,"grad/norm":0.83,"scale":17.2,"time/step_ms":251.0,"time/feed_wait_ms":0.0}}"#,
    r#"{"k":"counter","seq":18,"t":1794731093.4,"u":1200,"v":{"short_band":3}}"#,
    r#"{"k":"score","seq":40,"t":1794731300.0,"u":2464,"role":"validation","purpose":"selection","label":"text_length_band:1","scorecard":"KEY","card":{"metrics":[{"name":{"metric":"rank_percentile"},"value":0.61,"ci":{"low":0.58,"high":0.64,"level":0.95},"chance":0.5,"p":0.001,"basis":{"dataset":"zuco1","gallery":{"kind":"text_length_band","tol":1},"gallery_key":"1b3f","positives":"one_text","queries":{"total":790,"scored":771,"excluded_no_positive":19,"unlabelled":0,"non_finite":0},"denominator":771,"candidates":{"mean":38.2,"median":37.0,"min":2.0,"max":61.0},"fit":{"kind":"train_split","rows":3600},"model":{"kind":"declared","trained_on":["ZDN","ZGW"]},"non_finite_candidates":0},"floors":[{"floor":{"floor":"length","tol":0},"value":0.57,"difference":{"low":0.004,"high":0.07,"level":0.95},"cleared":true,"fit":{"kind":"none"}}]}],"per_query":{"rows":[12,40],"rank_percentile":[0.62,0.48],"reciprocal":[0.2,0.05],"ks":[1,5,10],"hit_at":[[0,0],[1,0],[1,0]]}}}"#,
    r#"{"k":"selection","seq":41,"t":1794731300.0,"u":2464,"of":40,"scorecard":"KEY","value":0.61,"best":true}"#,
    r#"{"k":"control","seq":42,"t":1794731340.0,"u":2520,"request":"pause","from":"dashboard","state":"paused"}"#,
    r#"{"k":"state","seq":43,"t":1794731340.2,"u":2520,"state":"KEY","output":"KEY","weights":"KEY","unit":2464,"part":"weights","bytes":15420000,"wall_ms":130,"why":"best"}"#,
    r#"{"k":"state","seq":44,"t":1794731340.6,"u":2520,"state":"KEY","output":"KEY","weights":"KEY","unit":2520,"part":"full","bytes":46300000,"wall_ms":410,"why":"pause"}"#,
    r#"{"k":"sealed","seq":45,"t":1794731340.8,"u":2520,"ordinal":11,"upto":44,"segment":"KEY","output":"KEY"}"#,
    r#"{"k":"resume","seq":46,"t":1794732000.0,"u":2520,"attempt":2,"id":"7c1e09b2d4a853f6","after":"KEY","restored":{"segment":"KEY","ordinal":11,"state":"KEY","unit":2520},"lost_units":70,"same":{"machine":true,"build":true,"device":true,"tuning":false}}"#,
    r#"{"k":"frozen","seq":90,"t":1794735000.0,"u":4480,"best":{"unit":2464,"state":"KEY"},"packed_before_selection":[143880,31600,0,0]}"#,
    r#"{"k":"warn","seq":91,"t":1794735000.1,"u":4480,"code":"unverified_model","text":"e5-base-v2 is pinned, not verified"}"#,
    r#"{"k":"end","seq":120,"t":1794735100.0,"u":4480,"state":"finished","run":"KEY","output":"KEY","error":null}"#,
  ];

  lines.iter().map(|line| line.replace("KEY", KEY)).collect()
}

#[test]
fn every_example_line_of_the_schema_parses() -> Checked {
  let mut kinds = Vec::new();

  for text in examples() {
    let line = Line::parse(&text)?.ok_or("a known kind")?;
    kinds.push(line.event.kind().name());
  }

  assert_eq!(
    kinds,
    [
      "open",
      "phase",
      "scalars",
      "counter",
      "score",
      "selection",
      "control",
      "state",
      "state",
      "sealed",
      "resume",
      "frozen",
      "warn",
      "end"
    ]
  );
  Ok(())
}

#[test]
fn no_variant_can_serialise_a_score_without_a_scorecard_key() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (_live, mut sink, _) = sink(&store, "score")?;

  let event = Event::Score {
    role: ScoreRole::Validation,
    purpose: Purpose::Selection,
    label: "band".into(),
    scorecard: KEY.parse()?,
    card: RawValue::from_string(CARD.to_owned())?,
  };
  assert!(
    matches!(sink.emit(1, event), Err(RunsError::ScoreThroughEmit)),
    "only `score` writes a score"
  );

  let line = format!(
    r#"{{"k":"score","seq":0,"t":0.0,"u":0,"role":"validation","purpose":"selection","label":"x","card":{CARD}}}"#
  );
  assert!(Line::parse(&line).is_err(), "no scorecard key");

  let line = line.replace(r#""label":"x""#, r#""label":"x","scorecard":null"#);
  assert!(Line::parse(&line).is_err(), "a null scorecard key");
  Ok(())
}

#[test]
fn a_selection_value_is_never_written_without_its_scorecards_key() -> Checked {
  let key: Key = KEY.parse()?;

  // In the event.
  let line = r#"{"k":"selection","seq":1,"t":0.0,"u":5,"of":0,"value":0.61,"best":true}"#;
  assert!(Line::parse(line).is_err());

  let event = Line {
    seq: 1,
    t: 0.0,
    u: 5,
    event: Event::Selection {
      of: 0,
      scorecard: key,
      value: 0.61,
      best: true,
      metric: None,
    },
  };
  assert!(String::from_utf8(event.encode()?)?.contains(KEY));

  // In the cursor's history.
  assert!(serde_json::from_str::<HistoryEntry>("[112, 0.5731]").is_err());
  assert_eq!(
    serde_json::to_value(HistoryEntry(112, 0.5731, key))?,
    json!([112, 0.5731, KEY])
  );

  // In `selection.json`.
  let missing = json!({ "rule": "max", "evaluations": [{ "unit": 112, "value": 0.57 }], "winner": null });
  assert!(serde_json::from_value::<SelectionRecord>(missing).is_err());

  let evaluation = Evaluation {
    unit: 112,
    value: 0.57,
    scorecard: key,
  };
  let record = SelectionRecord {
    rule: json!("max"),
    evaluations: vec![evaluation],
    winner: Some(evaluation),
  };
  assert_eq!(serde_json::to_value(&record)?["winner"]["scorecard"], json!(KEY));
  Ok(())
}

#[test]
fn a_selection_names_its_metric_and_a_line_written_before_that_reads_and_writes_back_unchanged() -> Checked {
  // A line from before the metric field: it reads, names no metric, and encodes to the same bytes.
  let old = format!(
    r#"{{"k":"selection","seq":41,"t":1794731300.0,"u":2464,"of":40,"scorecard":"{KEY}","value":0.61,"best":true}}"#
  );
  let line = Line::parse(&old)?.ok_or("a selection")?;

  let Event::Selection { metric, .. } = &line.event else {
    return Err("a selection".into());
  };
  assert!(metric.is_none());
  assert_eq!(String::from_utf8(line.encode()?)?, format!("{old}\n"));

  // A line that names its metric: the field comes last, as Verdict tags the name, and reads back.
  let named = Line {
    seq: 41,
    t: 1_794_731_300.0,
    u: 2464,
    event: Event::Selection {
      of: 40,
      scorecard: KEY.parse()?,
      value: 0.61,
      best: true,
      metric: Some(json!({ "metric": "rank_percentile" })),
    },
  };
  let text = String::from_utf8(named.encode()?)?;

  // The golden bytes gained the trailing `metric` field when the event began to name the metric it read.
  assert_eq!(
    text,
    format!(
      r#"{{"k":"selection","seq":41,"t":1794731300.0,"u":2464,"of":40,"scorecard":"{KEY}","value":0.61,"best":true,"metric":{{"metric":"rank_percentile"}}}}"#
    ) + "\n"
  );

  let Some(Line {
    event: Event::Selection { metric, .. },
    ..
  }) = Line::parse(text.trim_end())?
  else {
    return Err("a selection".into());
  };
  assert_eq!(metric, Some(json!({ "metric": "rank_percentile" })));
  Ok(())
}

#[test]
fn a_cards_bytes_in_the_journal_equal_verdicts() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (live, mut sink, run) = sink(&store, "card")?;

  sink.score(
    3,
    Purpose::Selection,
    "band",
    KEY.parse()?,
    RawValue::from_string(CARD.to_owned())?,
  )?;
  sink.flush()?;

  let journal = std::fs::read_to_string(live.dir().join("events-000000.jsonl"))?;
  assert!(
    journal.contains(&format!(r#""card":{CARD}"#)),
    "the card is written as it arrived"
  );

  let reader = RunReader::open(&store, &run, EPOCH)?;
  let Event::Score { card, .. } = &reader.lines()[0].line.event else {
    return Err("a score".into());
  };
  assert_eq!(card.get(), CARD, "and read back as it was written");
  Ok(())
}

#[test]
fn a_score_whose_card_lacks_what_a_metric_carries_is_refused() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (_live, mut sink, _) = sink(&store, "refused")?;

  let cards = [
    CARD.replace(r#""chance":0.5,"#, ""),
    CARD.replace(r#""basis""#, r#""based""#),
    r#"{"metrics":[]}"#.to_owned(),
    CARD.replace(',', ",\n"),
  ];

  for card in cards {
    let answer = sink.score(
      1,
      Purpose::Selection,
      "band",
      KEY.parse()?,
      RawValue::from_string(card.clone())?,
    );
    assert!(matches!(answer, Err(RunsError::Card(_))), "{card}");
  }
  Ok(())
}

#[test]
fn a_scalar_with_a_retrieval_like_name_is_refused() -> Checked {
  for name in ["loss/total", "lr", "grad/norm", "scale", "time/step_ms", "batch/size"] {
    ScalarName::new(name)?;
  }

  for name in ["rank_percentile", "top1", "hit_at/1", "loss/", "lrate", "val/rank"] {
    assert!(matches!(ScalarName::new(name), Err(RunsError::ScalarName(_))), "{name}");
  }

  let line = r#"{"k":"scalars","seq":0,"t":0.0,"u":0,"epoch":null,"v":{"top1":0.4}}"#;
  assert!(Line::parse(line).is_err(), "nor read back");

  let nan = Line {
    seq: 0,
    t: 0.0,
    u: 0,
    event: Event::Scalars {
      epoch: None,
      v: BTreeMap::from([(ScalarName::new("loss/total")?, f64::NAN)]),
    },
  };
  let text = String::from_utf8(nan.encode()?)?;
  let Some(Line {
    event: Event::Scalars { v, .. },
    ..
  }) = Line::parse(text.trim_end())?
  else {
    return Err("scalars".into());
  };
  assert!(
    text.contains(r#""loss/total":null"#) && v.values().all(|value| value.is_nan()),
    "a diverged loss reads back"
  );
  Ok(())
}

#[test]
fn an_unknown_kind_is_skipped() -> Checked {
  assert!(Line::parse(r#"{"k":"future","seq":3,"t":0.0,"u":1,"anything":[1,2]}"#)?.is_none());

  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (live, mut sink, run) = sink(&store, "unknown")?;

  sink.emit(0, Event::Note { text: "before".into() })?;
  sink.flush()?;
  std::fs::OpenOptions::new()
    .append(true)
    .open(live.dir().join("events-000000.jsonl"))?
    .write_all(b"{\"k\":\"future\",\"seq\":1,\"t\":0.0,\"u\":0}\n")?;

  let reader = RunReader::open(&store, &run, EPOCH)?;
  assert_eq!(reader.lines().len(), 1);
  Ok(())
}
