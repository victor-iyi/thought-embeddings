//! Cards come back byte for byte, every score, metric, card and interval of a response or a stream message has a
//! source, a pair sends each side's metric whole, a run of another numerics epoch needs attention, a held-out matrix
//! without a label shows one gallery, and one run is answered without listing the others.

use std::time::Instant;

use serde_json::Value;
use the_runs::testing::{self, Ending, Synthetic};
use the_store::{Key, Store};

use crate::support::{self, Checked, Events, every_state, get, options, release, segment, serve};

/// The fields whose value is JSON stored verbatim; the object holding one carries its source.
const VERBATIM: [&str; 8] = [
  "card",
  "metric",
  "line",
  "json",
  "probes",
  "model_fit",
  "notes",
  "record",
];

/// Every place in `value` where a value, an interval, a scorecard or a metric has no source, by path.
fn unsourced(value: &Value, path: &str, out: &mut Vec<String>) {
  match value {
    Value::Object(map) => {
      // A number, an interval, a whole metric (not a metric's name), or a scorecard (not a model's licence card).
      let bound = |name: &str| map.get(name).is_some_and(|bound| bound.is_number() || bound.is_null());
      let holds = map.get("value").is_some_and(Value::is_number)
        || (bound("low") && bound("high"))
        || map.get("metric").is_some_and(|metric| metric.get("value").is_some())
        || map.get("card").is_some_and(|card| card.get("metrics").is_some());
      let sourced = map.get("source").is_some_and(|source| {
        source.get("artifact").is_some() || source.get("journal").is_some() || source.get("scorecards").is_some()
      });

      if holds && !sourced {
        out.push(path.to_owned());
      }

      for (key, inner) in map {
        if !VERBATIM.contains(&key.as_str()) {
          unsourced(inner, &format!("{path}/{key}"), out);
        }
      }
    }
    Value::Array(items) => {
      for (index, inner) in items.iter().enumerate() {
        unsourced(inner, &format!("{path}/{index}"), out);
      }
    }
    _ => {}
  }
}

/// A score as the cards endpoint sends it, its card kept as the bytes sent.
#[derive(serde::Deserialize)]
struct SentCard {
  /// The card.
  card: Box<serde_json::value::RawValue>,
}

/// The cards endpoint's reply.
#[derive(serde::Deserialize)]
struct SentCards {
  /// The scores.
  cards: Vec<SentCard>,
}

#[test]
fn cards_come_back_byte_for_byte() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let spec = Synthetic {
    seed: 701,
    ..Synthetic::default()
  };
  testing::run(&store, &spec)?;
  let (dashboard, address) = serve(&store, &options())?;
  let id = segment(&spec.name());

  let cards = get(&address, &format!("/api/runs/{id}/cards"))?;
  let sent: SentCards = serde_json::from_slice(&cards.body)?;
  let raw: Vec<&str> = sent.cards.iter().map(|card| card.card.get()).collect();
  assert_eq!(raw, [testing::card()], "the score's card as Verdict wrote it");

  let report = get(&address, &format!("/api/runs/{id}/report"))?;
  let written: Value = serde_json::from_str(testing::report())?;
  let fixture = serde_json::to_string(&written["cards"]["synthetic"]["card"])?;
  let sent: Value = report.json()?;
  assert_eq!(serde_json::to_string(&sent["cards"]["synthetic"]["card"])?, fixture);

  // Byte for byte: the report's card text appears in the reply exactly as the stored report holds it.
  let stored = std::fs::read_to_string(
    store
      .get(&sent["report"].as_str().ok_or("a report key")?.parse()?)?
      .ok_or("the report")?
      .path(the_runs::list::REPORT_JSON)?,
  )?;
  let card_at = stored.find(r#""card":"#).ok_or("a card in the report")? + r#""card":"#.len();
  let mut reader = serde_json::Deserializer::from_str(&stored[card_at..]).into_iter::<&serde_json::value::RawValue>();
  let stored_card = reader.next().ok_or("a card")??.get().to_owned();
  assert!(
    report.text().contains(&stored_card),
    "the report's card bytes are sent as stored"
  );

  let events = get(&address, &format!("/api/runs/{id}/events?kinds=score"))?;
  assert!(
    events.text().contains(testing::card()),
    "a score line carries its card verbatim"
  );

  dashboard.stop()?;

  Ok(())
}

#[test]
fn every_score_metric_card_and_interval_of_a_response_has_a_source() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let mut specs = every_state(710);
  specs.push(Synthetic {
    arm: "wide".to_owned(),
    seed: 710,
    ..Synthetic::default()
  });
  testing::plan(&store, &specs)?;
  let (dashboard, address) = serve(&store, &options())?;

  let mut paths = vec![
    "/api/meta".to_owned(),
    "/api/now".to_owned(),
    "/api/runs".to_owned(),
    "/api/devices".to_owned(),
    "/api/models".to_owned(),
    "/api/library".to_owned(),
    "/api/store".to_owned(),
    "/api/matrix?plan=plan.demo.demo.loso".to_owned(),
    "/api/matrix?plan=plan.demo.demo.loso&role=held_out".to_owned(),
  ];

  for spec in specs.iter().filter(|spec| spec.ending != Ending::Pending) {
    let id = segment(&spec.name());

    for tail in [
      "",
      "/series?names=loss/total,lr&px=4",
      "/cards",
      "/system",
      "/events",
      "/lineage",
      "/verify",
    ] {
      paths.push(format!("/api/runs/{id}{tail}"));
    }
  }

  let (a, b) = (segment(&specs[6].name()), segment(&specs[7].name()));
  paths.push(format!("/api/runs/{a}/report"));
  paths.push(format!("/api/diff?runs={a},{b}"));
  paths.push(format!("/api/pair?a={a}&b={b}&label=synthetic"));
  paths.push(format!(
    "/api/pair?a={a}&b={b}&label=synthetic&role=held_out&metric=top-1"
  ));
  paths.push(format!("/api/artifacts/{}", &testing::key(&specs[6])?.to_hex()[..12]));

  for path in &paths {
    let reply = get(&address, path)?;
    assert_eq!(reply.status, 200, "{path}: {}", reply.text());

    let json = reply.json()?;
    let mut missing = Vec::new();
    unsourced(&json, "", &mut missing);
    assert!(missing.is_empty(), "{path}: no source at {missing:?}");

    // A pair sends each side's metric whole, as Verdict wrote it: its value with its chance level and basis.
    if path.starts_with("/api/pair") {
      for side in ["a", "b"] {
        let metric = &json[side]["metric"];
        assert!(
          metric["value"].is_number() && metric["chance"].is_number(),
          "{path}: side {side} carries its value and chance: {metric}"
        );
        assert!(
          metric["basis"]["gallery_key"].is_string() && metric["basis"]["denominator"].is_number(),
          "{path}: side {side} carries its basis: {metric}"
        );
      }

      if json["comparable"] == true {
        assert!(
          json["difference"]["source"]["scorecards"].is_array(),
          "{path}: {}",
          json["difference"]
        );
      }
    }
  }

  // The stream's first `runs` and `now` messages, which hold every run and the home page's data.
  let mut stream = Events::open(&address, "runs=", None)?;
  let deadline = Instant::now() + support::PATIENCE;
  let mut kinds = Vec::new();

  for message in stream.until(deadline, |message| message.event == "now") {
    if message.event == "runs" || message.event == "now" {
      let mut missing = Vec::new();
      unsourced(&message.json()?, "", &mut missing);
      assert!(
        missing.is_empty(),
        "the `{}` message: no source at {missing:?}",
        message.event
      );
      kinds.push(message.event);
    }
  }

  assert_eq!(kinds, ["runs", "now"], "both messages came");

  let now = get(&address, "/api/now")?.json()?;
  let codes: Vec<&str> = now["attention"]
    .as_array()
    .ok_or("attention")?
    .iter()
    .filter_map(|item| item["code"].as_str())
    .collect();
  assert!(codes.contains(&"failed") && codes.contains(&"stale"), "{codes:?}");

  dashboard.stop()?;
  release(&specs)
}

#[test]
fn a_run_of_another_numerics_epoch_needs_attention_as_foreign() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let ours = Synthetic {
    seed: 720,
    ..Synthetic::default()
  };
  let theirs = Synthetic {
    seed: 721,
    epoch: "another-epoch".to_owned(),
    ..Synthetic::default()
  };
  let (ours_key, theirs_key) = (testing::run(&store, &ours)?, testing::run(&store, &theirs)?);
  let (dashboard, address) = serve(&store, &options())?;

  // Finishing removed the run's live folder: what its summary shows was read from its record.
  let record = serde_json::json!({ "artifact": theirs_key.to_hex() });

  let now = get(&address, "/api/now")?.json()?;
  let foreign: Vec<&Value> = now["attention"]
    .as_array()
    .ok_or("attention")?
    .iter()
    .filter(|item| item["code"] == "foreign")
    .collect();
  let runs: Vec<&str> = foreign.iter().filter_map(|item| item["run"].as_str()).collect();
  assert_eq!(runs, [theirs_key.to_hex()], "only the run of the other epoch");
  assert_eq!(foreign[0]["source"], record, "the attention item names the record");

  let runs = get(&address, "/api/runs")?.json()?;
  let row_of = |key: Key| {
    runs["runs"]
      .as_array()
      .and_then(|rows| rows.iter().find(|row| row["key"] == key.to_hex()))
      .cloned()
      .ok_or("a row")
  };
  let (theirs_row, ours_row) = (row_of(theirs_key)?, row_of(ours_key)?);
  assert_eq!(theirs_row["state"], "foreign");
  assert_eq!(ours_row["state"], "finished");
  assert_eq!(theirs_row["source"], record, "the row names the record");
  assert!(
    theirs_row["selection"].is_object(),
    "the record's card holds a selection"
  );
  assert_eq!(
    theirs_row["selection"]["source"], record,
    "the selection names the record"
  );

  let id = segment(&theirs.name());
  let one = get(&address, &format!("/api/runs/{id}"))?.json()?;
  assert_eq!(one["run"]["state"], "foreign");
  assert_eq!(one["run"]["source"], record, "one run's row names the record too");

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_held_out_matrix_without_a_label_shows_one_gallery_in_every_cell() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let specs: Vec<Synthetic> = (0..2)
    .map(|index| Synthetic {
      seed: 730 + index,
      ..Synthetic::default()
    })
    .collect();
  testing::plan(&store, &specs)?;

  // The second run's report holds a second gallery, `reading`, which sorts before the first's only one.
  let run = testing::key(&specs[1])?;
  let pin = the_runs::pins::Pin::Report.name(&run);
  let report = store.pinned(&pin)?.ok_or("the second run's report")?;
  let path = store
    .get(&report)?
    .ok_or("the report")?
    .path(the_runs::list::REPORT_JSON)?;
  let mut two: Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
  two["cards"]["reading"] = two["cards"]["synthetic"].clone();
  let bytes = serde_json::to_vec(&two)?;
  let recipe = the_runs::artifacts::report_recipe(&run, "two-galleries")?;
  let (two, _) = store.get_or_create_prehashed(&recipe, the_store::Determinism::Recipe, move |dir| {
    Ok(vec![the_store::write_file(dir, the_runs::list::REPORT_JSON, &bytes)?])
  })?;
  store.pin(&pin, &two.manifest.key)?;
  let (dashboard, address) = serve(&store, &options())?;

  let matrix = get(&address, "/api/matrix?plan=plan.demo.demo.loso&role=held_out")?.json()?;
  assert_eq!(matrix["label"], "reading", "the first label of every report");
  assert_eq!(matrix["labels"], serde_json::json!(["reading", "synthetic"]));

  let cells = matrix["cells"].as_array().ok_or("cells")?;
  assert_eq!(cells.len(), 2);
  assert!(
    cells[0]["metric"].is_null() && cells[0]["source"].is_null(),
    "the first run's report has no `reading` card, so its cell shows none: {}",
    cells[0]
  );
  assert!(cells[1]["metric"]["value"].is_number(), "{}", cells[1]);
  assert_eq!(
    cells[1]["source"],
    serde_json::json!({ "artifact": two.manifest.key.to_hex() })
  );

  dashboard.stop()?;

  Ok(())
}

#[test]
fn one_run_is_answered_without_listing_the_others() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let shown = testing::run(
    &store,
    &Synthetic {
      seed: 961,
      ..Synthetic::default()
    },
  )?;
  let other = testing::run(
    &store,
    &Synthetic {
      seed: 962,
      ending: Ending::Stopped,
      ..Synthetic::default()
    },
  )?;
  let (dashboard, address) = serve(&store, &options())?;

  // The other run's heartbeat no longer reads: the listing reads it and fails, one run's page never reads it.
  std::fs::write(
    the_runs::live::folder(&store, &other)?.join("status.json"),
    b"{ not json",
  )?;

  assert_eq!(get(&address, "/api/runs")?.status, 500);

  let reply = get(&address, &format!("/api/runs/{}", shown.to_hex()))?;
  assert_eq!(reply.status, 200, "{}", reply.text());
  assert_eq!(reply.json()?["run"]["key"], shown.to_hex());
  assert_eq!(reply.json()?["run"]["state"], "finished");

  dashboard.stop()?;

  Ok(())
}
