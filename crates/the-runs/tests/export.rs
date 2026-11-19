//! The exports: the `TensorBoard` file has valid checksums and writes lost values as series of their own, the CSV
//! keeps each score's basis columns, the JSON holds the card and every event with its scorecard verbatim, and a
//! `.zst` output is written compressed.

mod common;

use std::io::Read;

use the_runs::export::{self, COLUMNS, Format, crc32c, masked};
use the_runs::testing::{self, Attempt, Synthetic};
use the_store::{Blob, Store};

use common::Checked;

/// A store with one finished synthetic run, and that run's reader.
fn finished() -> Result<(tempfile::TempDir, Store, the_runs::RunReader), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = testing::run(&store, &Synthetic::default())?;
  let reader = the_runs::open(&store, &run.to_hex())?;

  Ok((root, store, reader))
}

/// Reads one little-endian `u32` at `at`.
fn u32_at(bytes: &[u8], at: usize) -> Result<u32, Box<dyn std::error::Error>> {
  Ok(u32::from_le_bytes(bytes.get(at..at + 4).ok_or("short")?.try_into()?))
}

/// The records of a `TensorBoard` file, each checked against its two checksums.
fn records(bytes: &[u8]) -> Result<Vec<Vec<u8>>, Box<dyn std::error::Error>> {
  let mut at = 0;
  let mut records = Vec::new();

  while at < bytes.len() {
    let length_bytes = bytes.get(at..at + 8).ok_or("a length")?;
    let length = usize::try_from(u64::from_le_bytes(length_bytes.try_into()?))?;

    assert_eq!(
      u32_at(bytes, at + 8)?,
      masked(crc32c(length_bytes)),
      "the length's checksum"
    );

    let data = bytes.get(at + 12..at + 12 + length).ok_or("the data")?;
    assert_eq!(
      u32_at(bytes, at + 12 + length)?,
      masked(crc32c(data)),
      "the data's checksum"
    );

    records.push(data.to_vec());
    at += 12 + length + 4;
  }

  Ok(records)
}

/// One protobuf varint at `at`, and where the next field starts.
fn varint(bytes: &[u8], mut at: usize) -> Result<(u64, usize), Box<dyn std::error::Error>> {
  let mut value = 0;

  for shift in (0..64).step_by(7) {
    let byte = *bytes.get(at).ok_or("a varint")?;
    value |= u64::from(byte & 0x7F) << shift;
    at += 1;

    if byte & 0x80 == 0 {
      return Ok((value, at));
    }
  }

  Err("a varint past 64 bits".into())
}

/// One protobuf field: its number, its value when it is a varint, its bytes when it has a length.
type Field = (u64, u64, Vec<u8>);

/// The fields of one protobuf message, in order; fixed-width fields are skipped.
fn fields(bytes: &[u8]) -> Result<Vec<Field>, Box<dyn std::error::Error>> {
  let mut at = 0;
  let mut fields = Vec::new();

  while at < bytes.len() {
    let (key, next) = varint(bytes, at)?;
    let (field, wire) = (key >> 3, key & 7);

    at = match wire {
      0 => {
        let (value, next) = varint(bytes, next)?;
        fields.push((field, value, Vec::new()));
        next
      }
      1 => next + 8,
      5 => next + 4,
      2 => {
        let (length, start) = varint(bytes, next)?;
        let end = start + usize::try_from(length)?;
        fields.push((field, 0, bytes.get(start..end).ok_or("a field's bytes")?.to_vec()));
        end
      }
      _ => return Err(format!("wire type {wire}").into()),
    };
  }

  Ok(fields)
}

/// The step and the tags of one event record.
fn step_and_tags(record: &[u8]) -> Result<(u64, Vec<String>), Box<dyn std::error::Error>> {
  let event = fields(record)?;
  let step = event.iter().find(|field| field.0 == 2).map_or(0, |field| field.1);
  let summary = event.iter().find(|field| field.0 == 5).ok_or("a summary")?;
  let mut tags = Vec::new();

  for value in fields(&summary.2)?.iter().filter(|field| field.0 == 1) {
    let tag = fields(&value.2)?
      .into_iter()
      .find(|field| field.0 == 1)
      .ok_or("a tag")?;
    tags.push(String::from_utf8(tag.2)?);
  }

  Ok((step, tags))
}

#[test]
fn crc32c_gives_its_check_value() {
  assert_eq!(crc32c(b"123456789"), 0xE306_9283);
  assert_eq!(crc32c(b""), 0);
}

#[test]
fn the_tensorboard_file_has_valid_checksums() -> Checked {
  let (_root, store, reader) = finished()?;
  let mut bytes = Vec::new();
  export::export(&store, &reader, Format::TfEvents, &mut bytes)?;

  let records = records(&bytes)?;

  let scalars = reader
    .lines()
    .iter()
    .filter(|line| matches!(line.line.event, the_runs::event::Event::Scalars { .. }))
    .count();

  assert_eq!(
    records.len(),
    1 + scalars,
    "the version, then one event per scalars line"
  );
  assert!(
    records[0].windows(13).any(|window| window == b"brain.Event:2"),
    "the first event names the file version"
  );
  assert!(
    records[1].windows(10).any(|window| window == b"loss/total"),
    "a scalar's tag"
  );

  Ok(())
}

#[test]
fn the_csv_keeps_each_scores_basis_columns() -> Checked {
  let (_root, store, reader) = finished()?;
  let mut bytes = Vec::new();
  export::export(&store, &reader, Format::Csv, &mut bytes)?;
  let text = String::from_utf8(bytes)?;

  let card: serde_json::Value = serde_json::from_str(testing::card())?;
  let metrics = card["metrics"].as_array().ok_or("metrics")?;
  let mut lines = text.lines();

  assert_eq!(lines.next(), Some(COLUMNS.join(",").as_str()));

  let rows: Vec<&str> = lines.filter(|line| line.contains(",score@")).collect();
  assert_eq!(rows.len(), metrics.len(), "one row per metric");

  for (row, metric) in rows.iter().zip(metrics) {
    let basis = serde_json::to_string(&metric["basis"])?;
    let quoted = format!("\"{}\"", basis.replace('"', "\"\""));

    assert!(row.ends_with(&quoted), "the basis is the last column, whole: {row}");
    // The CSV writes a number as Rust prints an f64: 1.0 is `1` there.
    let number = |value: &serde_json::Value| value.as_f64().map(|value| format!(",{value},"));

    assert!(
      row.contains(&number(&metric["chance"]).ok_or("a chance")?),
      "its chance"
    );
    assert!(
      row.contains(&number(&metric["ci"]["low"]).ok_or("an interval")?),
      "its interval"
    );
    let gallery_key = metric["basis"]["gallery_key"].as_str().ok_or("a gallery key")?;

    assert!(row.contains(gallery_key), "its gallery key");
    assert!(row.contains("\"\"floor\"\""), "its floors");
    assert!(row.contains(&testing::scorecard().to_hex()), "its scorecard");
  }

  Ok(())
}

#[test]
fn the_json_export_holds_the_card_and_every_event_with_its_scorecard_verbatim() -> Checked {
  let (_root, store, reader) = finished()?;
  let mut bytes = Vec::new();
  export::export(&store, &reader, Format::Json, &mut bytes)?;
  let text = String::from_utf8(bytes)?;

  let value: serde_json::Value = serde_json::from_str(&text)?;
  let events = value["events"].as_array().ok_or("events")?;

  assert_eq!(events.len(), reader.lines().len(), "every event");
  assert_eq!(value["card"]["name"], Synthetic::default().name(), "the record's card");
  assert_eq!(value["record"], serde_json::json!(reader.run()));
  assert!(
    text.contains(&format!(r#""card":{}"#, testing::card())),
    "the scorecard byte for byte"
  );

  Ok(())
}

#[test]
fn an_output_named_zst_is_written_compressed() -> Checked {
  let (root, store, reader) = finished()?;
  let path = root.path().join("run.csv.zst");
  export::to_file(&store, &reader, Format::Csv, &path)?;

  let mut text = String::new();
  Blob::open(&path)?.read_to_string(&mut text)?;

  assert!(text.starts_with("run,seq,t,u,name,value,source"));
  assert!(text.contains(",score@"));

  Ok(())
}

#[test]
fn a_lost_lines_values_are_a_tensorboard_series_of_their_own_named_by_attempt_only_where_two_meet_at_a_step() -> Checked
{
  // One crashed attempt whose work is redone, then two crashed attempts that each did the same units again.
  for crashed in [1, 2] {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let spec = Synthetic::default();

    let mut attempt = Attempt::start(&store, &spec)?;
    attempt.work(3)?;
    drop(attempt);

    for _ in 1..crashed {
      let mut again = Attempt::resume(&store, &spec)?;
      again.work(3)?;
      drop(again);
    }

    let mut attempt = Attempt::resume(&store, &spec)?;
    attempt.work(3)?;
    let run = attempt.finish()?;

    let reader = the_runs::open(&store, &run.to_hex())?;
    let mut bytes = Vec::new();
    export::export(&store, &reader, Format::TfEvents, &mut bytes)?;

    let valued = reader.lines().iter().filter(|read| {
      matches!(
        read.line.event,
        the_runs::event::Event::Scalars { .. } | the_runs::event::Event::Episode { .. }
      )
    });
    let events = records(&bytes)?;
    let mut lost = std::collections::BTreeSet::new();

    assert_eq!(
      events.len(),
      1 + valued.clone().count(),
      "the version, then one event per valued line"
    );

    for (read, record) in valued.zip(&events[1..]) {
      let (step, tags) = step_and_tags(record)?;

      assert_eq!(step, read.line.u, "a line's step is its units");
      assert_ne!(tags, Vec::<String>::new(), "a valued line has a tag");

      if !read.lost {
        assert!(tags.iter().all(|tag| !tag.starts_with("lost/")), "{tags:?}");
        continue;
      }

      lost.insert(read.attempt);

      let prefix = if crashed == 1 {
        "lost/".to_owned()
      } else {
        format!("lost/attempt-{}/", read.attempt)
      };

      assert!(
        tags
          .iter()
          .all(|tag| tag.starts_with(&prefix) && (crashed > 1 || !tag.contains("attempt-"))),
        "{crashed} crashed, attempt {}: {tags:?}",
        read.attempt
      );
    }

    assert_eq!(lost.len(), crashed, "each crashed attempt's work reads lost: {lost:?}");
  }

  Ok(())
}

#[test]
fn a_failed_export_leaves_the_file_it_was_to_replace_and_no_partial_file() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let attempt = Attempt::start(&store, &Synthetic::default())?;
  let reader = the_runs::open(&store, &attempt.run().to_hex())?;

  // The live attempt's `open.json` is the card a JSON export of an unfinished run carries; one that does not read
  // fails the export.
  std::fs::write(attempt.live().dir().join("open.json"), b"{ not json")?;

  let out = tempfile::tempdir()?;
  let target = out.path().join("run.json");
  std::fs::write(&target, b"the export before")?;

  let failed = export::to_file(&store, &reader, Format::Json, &target);

  assert!(failed.is_err(), "{failed:?}");
  assert_eq!(
    std::fs::read(&target)?,
    b"the export before",
    "the file at the target is untouched"
  );
  assert_eq!(std::fs::read_dir(out.path())?.count(), 1, "no partial file is left");

  export::to_file(&store, &reader, Format::Csv, &target)?;
  assert_ne!(
    std::fs::read(&target)?,
    b"the export before",
    "a whole export is renamed onto the target"
  );
  assert_eq!(std::fs::read_dir(out.path())?.count(), 1);
  Ok(())
}
