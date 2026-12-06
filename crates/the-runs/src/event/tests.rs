//! Unit tests of the line encoding.

use super::*;
use crate::error::RunsError;

#[test]
fn a_line_opens_with_its_kind_then_seq_time_and_units() -> Result<(), RunsError> {
  let line = Line {
    seq: 7,
    t: 1.5,
    u: 3,
    event: Event::Note { text: "hi".into() },
  };

  let bytes = line.encode()?;

  assert_eq!(bytes, b"{\"k\":\"note\",\"seq\":7,\"t\":1.5,\"u\":3,\"text\":\"hi\"}\n");
  Ok(())
}

#[test]
fn a_phase_keeps_its_detail_and_not_the_lines_own_fields() -> Result<(), Box<dyn std::error::Error>> {
  let text = r#"{"k":"phase","seq":1,"t":2.0,"u":0,"phase":"warm","shapes":{"plan":22}}"#;

  let Some(Line {
    event: Event::Phase { phase, detail },
    ..
  }) = Line::parse(text)?
  else {
    return Err("not a phase".into());
  };

  assert_eq!(phase, Phase::Warm);
  assert_eq!(detail.keys().collect::<Vec<_>>(), ["shapes"]);
  Ok(())
}

/// An `open` event's content whose every key is `key`.
fn an_open(key: Key) -> Open {
  Open {
    schema: SCHEMA.to_owned(),
    run: key,
    attempt: 1,
    id: AttemptId::from_bytes([0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef]),
    name: "demo".into(),
    experiment: "e".into(),
    arm: "a".into(),
    scratch: false,
    dataset: "d".into(),
    tasks: vec!["t".into()],
    protocol: "p".into(),
    seed: 1,
    fold: Fold::default(),
    recipe: serde_json::json!({}),
    exec: serde_json::json!({}),
    inputs: key,
    unit: "update".into(),
    total: Some(4),
    build: serde_json::json!({}),
    host: Host::default(),
    device: serde_json::json!({}),
    numerics: serde_json::json!({}),
    text: serde_json::json!({}),
    refused: BTreeMap::new(),
    pid: 1,
  }
}

/// One event of every variant, in the order of [`KINDS`].
fn one_of_each() -> Result<Vec<Event>, Box<dyn std::error::Error>> {
  let key = Key::from_bytes([7; 32]);

  let mut detail = serde_json::Map::new();
  detail.insert("plan".into(), serde_json::json!(2));

  Ok(vec![
    Event::Open(Box::new(an_open(key))),
    Event::Phase {
      phase: Phase::Warm,
      detail,
    },
    Event::Scalars {
      epoch: Some(1),
      v: BTreeMap::from([(ScalarName::new("lr")?, 0.5)]),
    },
    Event::Counter {
      v: BTreeMap::from([("steps".to_owned(), 3)]),
    },
    Event::Score {
      role: ScoreRole::Validation,
      purpose: Purpose::Selection,
      label: "val".into(),
      scorecard: key,
      card: RawValue::from_string(r#"{"metric":1}"#.into())?,
    },
    Event::Selection {
      of: 4,
      scorecard: key,
      value: 0.25,
      best: true,
      metric: Some(serde_json::json!({"metric": "rank_percentile"})),
    },
    Event::State {
      state: key,
      output: key,
      weights: key,
      unit: 2,
      part: StatePart::Full,
      bytes: 10,
      wall_ms: 1,
      why: Why::Cadence,
    },
    Event::Sealed {
      ordinal: 0,
      upto: 5,
      segment: key,
      output: key,
    },
    Event::Control {
      request: Request::Pause,
      from: Origin::Cli,
      state: State::Paused,
    },
    Event::Resume {
      attempt: 2,
      id: AttemptId::from_bytes([0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10]),
      after: Some(key),
      restored: Some(Parent {
        segment: key,
        ordinal: 0,
        state: key,
        unit: 2,
      }),
      lost_units: 1,
      same: Same::default(),
    },
    Event::Frozen {
      best: Best { unit: 2, state: key },
      packed_before_selection: [1, 2, 3, 4],
    },
    Event::Warn {
      code: "w".into(),
      text: "careful".into(),
    },
    Event::Note { text: "hi".into() },
    Event::Episode {
      v: BTreeMap::from([("return".to_owned(), 1.5)]),
    },
    Event::End {
      state: State::Finished,
      run: Some(key),
      output: Some(key),
      error: None,
    },
  ])
}

// Exhaustive on purpose: a new variant does not compile here until it is given a place in `one_of_each`.
/// The place of `event`'s variant in [`one_of_each`].
fn place(event: &Event) -> usize {
  match event {
    Event::Open(_) => 0,
    Event::Phase { .. } => 1,
    Event::Scalars { .. } => 2,
    Event::Counter { .. } => 3,
    Event::Score { .. } => 4,
    Event::Selection { .. } => 5,
    Event::State { .. } => 6,
    Event::Sealed { .. } => 7,
    Event::Control { .. } => 8,
    Event::Resume { .. } => 9,
    Event::Frozen { .. } => 10,
    Event::Warn { .. } => 11,
    Event::Note { .. } => 12,
    Event::Episode { .. } => 13,
    Event::End { .. } => 14,
  }
}

#[test]
fn each_variant_has_one_listed_kind_and_its_line_reads_back() -> Result<(), Box<dyn std::error::Error>> {
  let events = one_of_each()?;

  let places = events.iter().map(place).collect::<Vec<_>>();
  assert_eq!(
    places,
    (0..KINDS.len()).collect::<Vec<_>>(),
    "one event per variant, in order"
  );

  let kinds = events.iter().map(Event::kind).collect::<Vec<_>>();
  assert_eq!(kinds, EventKind::ALL);

  for (seq, event) in (0..).zip(events) {
    let kind = event.kind();
    let written = Line {
      seq,
      t: 1.0,
      u: 2,
      event,
    }
    .encode()?;
    let text = std::str::from_utf8(&written)?.trim_end();

    let Some(read) = Line::parse(text)? else {
      return Err(format!("a line of kind {kind} was skipped").into());
    };

    assert_eq!(read.event.kind(), kind);
    assert_eq!(read.encode()?, written, "{kind}");
  }

  Ok(())
}

#[test]
fn every_kind_is_listed_once_in_snake_case() {
  for kind in super::KINDS {
    assert!(kind.chars().all(|c| c.is_ascii_lowercase() || c == '_'), "{kind}");
    assert_eq!(super::KINDS.iter().filter(|other| **other == kind).count(), 1, "{kind}");
  }
}

#[test]
fn the_written_names_of_kinds_states_and_an_open_are_unchanged() -> Result<(), Box<dyn std::error::Error>> {
  let names = |values: &[State]| serde_json::to_string(values);

  assert_eq!(
    names(&State::ALL)?,
    r#"["pending","claimed","preparing","running","paused","stopped","finishing","finished","failed","stale","foreign"]"#
  );
  assert_eq!(
    KINDS,
    [
      "open",
      "phase",
      "scalars",
      "counter",
      "score",
      "selection",
      "state",
      "sealed",
      "control",
      "resume",
      "frozen",
      "warn",
      "note",
      "episode",
      "end"
    ]
  );

  let open = serde_json::to_string(&an_open(Key::from_bytes([7; 32])))?;
  assert_eq!(open, OPEN_JSON);

  Ok(())
}

/// The golden of [`an_open`]'s serde form.
const OPEN_JSON: &str = concat!(
  r#"{"schema":"the.run.events/1","run":"0707070707070707070707070707070707070707070707070707070707070707","#,
  r#""attempt":1,"id":"0123456789abcdef","name":"demo","experiment":"e","arm":"a","scratch":false,"dataset":"d","#,
  r#""tasks":["t"],"protocol":"p","seed":1,"fold":{"held_out":[],"validation":[],"train":[]},"recipe":{},"#,
  r#""exec":{},"inputs":"0707070707070707070707070707070707070707070707070707070707070707","unit":"update","#,
  r#""total":4,"build":{},"host":{"name":"","os":"","cores":0,"memory_bytes":0},"device":{},"numerics":{},"#,
  r#""text":{},"refused":{},"pid":1}"#
);
