//! The Signals reads, on two synthetic datasets shaped like no ZuCo recording: cued trials of imagined speech at
//! 1 kHz with class labels and no gaze, and a listening MEG recording in tesla and tesla per metre. Every route
//! answers, the binary replies decode to what the samples hold, and each refusal is the status it should be.

use the_dash::http::binary::{self, Column};
use the_ir::{
  Access, Channel, ChannelKind, DatasetBuilder, DatasetCard, DatasetId, Event, EventKind, Frame, Level, Modality,
  Montage, Paradigm, PositionsProvenance, Provenance, Recording, RecordingId, RecordingWriter, SignalForm, StreamKind,
  SubjectId, TaskId, Unit,
};
use the_store::{Determinism, FileEntry, Key, Producer, Recipe, Store};

use crate::support::{Checked, Failure, get, options, serve};

/// The rows of each cued trial: two seconds at 1 kHz.
const TRIAL_ROWS: usize = 2000;

/// The trials' class labels, one per trial.
const LABELS: [&str; 3] = ["pat", "pot", "knew"];

/// Sample `row` of channel `channel` of a trial: a sine of `10 + 5 * channel` Hz and 10 µV.
#[expect(clippy::cast_precision_loss, reason = "small test indices")]
fn trial_sample(row: usize, channel: usize) -> f32 {
  let hz = 10.0 + 5.0 * channel as f32;

  10.0 * (std::f32::consts::TAU * hz * row as f32 / 1000.0).sin()
}

/// A card for a synthetic dataset `id`.
fn card(id: &'static str, modality: Modality, paradigm: Paradigm) -> DatasetCard {
  DatasetCard {
    id: DatasetId::from_static(id),
    name: id.to_owned(),
    version: "1".to_owned(),
    modality,
    paradigm,
    languages: vec!["en".to_owned()],
    citation: "synthetic".to_owned(),
    doi: None,
    license: "CC0".to_owned(),
    access: Access::Open,
    url: "https://example.org".to_owned(),
    preprocessing: vec![],
    adapter: "test".to_owned(),
    adapter_version: 1,
  }
}

/// Stores a recording written by `write` and returns its key.
fn recording(
  store: &Store,
  name: &str,
  write: impl FnOnce(&std::path::Path) -> Result<Vec<FileEntry>, the_ir::IrError> + Send,
) -> Result<Key, Failure> {
  let recipe = Recipe::new("test.recording", Producer::built_in("test", "1")).params(&name)?;
  let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| Ok(write(dir)?))?;

  Ok(artifact.key())
}

/// Builds and pins dataset `card` over the stored `recordings`.
fn dataset(store: &Store, card: DatasetCard, recordings: &[Key]) -> Checked {
  let id = card.id.clone();
  let recipe = Recipe::new("test.dataset", Producer::built_in("test", "1")).params(&id.as_str())?;
  let opened: Vec<(Key, Recording)> = recordings
    .iter()
    .map(|key| Ok((*key, Recording::open(&store.get(key)?.ok_or("stored")?.dir)?)))
    .collect::<Result<_, Failure>>()?;

  store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    let mut builder = DatasetBuilder::new(card);

    for (key, recording) in &opened {
      builder.add(*key, recording)?;
    }

    Ok(builder.finish(dir, false, "synthetic")?.1)
  })?;
  store.pin(&id.pin(), &recipe.key())?;

  Ok(())
}

/// Writes subject `P01`'s cued trials: three spans of [`TRIAL_ROWS`] at 1 kHz, four EEG channels on the unit sphere,
/// the third span recorded 10 s in; channel 3 holds one NaN.
fn trials(dir: &std::path::Path) -> Result<Vec<FileEntry>, the_ir::IrError> {
  let id = RecordingId::new(
    DatasetId::from_static("cued"),
    SubjectId::new("P01"),
    TaskId::new("imagined"),
  );
  let mut writer = RecordingWriter::create(
    dir,
    id,
    SignalForm::Continuous,
    Provenance::new("test", 1, "memory"),
    vec![],
  )?;
  let positions = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
  let channels = positions
    .iter()
    .enumerate()
    .map(|(c, &at)| Channel::new(format!("C{c}"), ChannelKind::Eeg, Unit::Microvolt).at(at))
    .collect();
  let montage =
    Montage::new("four", channels).positioned(Frame::HeadUnitSphere, PositionsProvenance::Template, "made up");
  let eeg = writer.add_stream("eeg", StreamKind::Neural, 1000.0, "declared", montage)?;

  for (trial, label) in LABELS.iter().enumerate() {
    let mut samples: Vec<f32> = (0..TRIAL_ROWS)
      .flat_map(|row| (0..4).map(move |c| trial_sample(row, c)))
      .collect();

    if trial == 1 {
      samples[500 * 4 + 3] = f32::NAN;
    }

    let start = (trial == 2).then_some(10_000_000_000);
    let span = writer.append_span(eeg, &samples, start)?;
    let text = writer.text(Level::Label, label)?;
    let event = writer.add_event(Event {
      text: Some(text),
      ..Event::new(EventKind::Trial)
    })?;

    writer.add_extent(event, eeg, span, 0, TRIAL_ROWS as u64)?;
  }

  Ok(writer.finish()?.1)
}

/// Writes a listening MEG recording: 1 s at 1 kHz of two magnetometers (T) and two gradiometers (T/m), and word
/// onsets every 250 ms.
fn meg(dir: &std::path::Path) -> Result<Vec<FileEntry>, the_ir::IrError> {
  let id = RecordingId::new(
    DatasetId::from_static("megsynth"),
    SubjectId::new("M1"),
    TaskId::new("story"),
  );
  let mut writer = RecordingWriter::create(
    dir,
    id,
    SignalForm::Continuous,
    Provenance::new("test", 1, "memory"),
    vec![],
  )?;
  let channels = [
    ("MAG1", ChannelKind::MegMag, Unit::Tesla),
    ("MAG2", ChannelKind::MegMag, Unit::Tesla),
    ("GRAD1", ChannelKind::MegGrad, Unit::TeslaPerMetre),
    ("GRAD2", ChannelKind::MegGrad, Unit::TeslaPerMetre),
  ]
  .map(|(name, kind, unit)| Channel::new(name, kind, unit))
  .into();
  let stream = writer.add_stream(
    "meg",
    StreamKind::Neural,
    1000.0,
    "declared",
    Montage::new("meg", channels),
  )?;
  let samples: Vec<f32> = (0..1000)
    .flat_map(|row| (0..4).map(move |c| 1e-12 * trial_sample(row, c)))
    .collect();
  let span = writer.append_span(stream, &samples, Some(0))?;

  for (n, word) in ["once", "upon", "a", "time"].iter().enumerate() {
    let word_id = writer.text(Level::Word, word)?;
    let onset = writer.add_event(Event {
      word: Some(word_id),
      ..Event::new(EventKind::WordOnset)
    })?;

    writer.add_extent(onset, stream, span, n as u64 * 250, 50)?;
  }

  Ok(writer.finish()?.1)
}

/// A store holding both datasets, served.
fn served() -> Result<(tempfile::TempDir, the_dash::http::Dashboard, String), Failure> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;

  let cued = recording(&store, "cued", trials)?;
  dataset(&store, card("cued", Modality::Eeg, Paradigm::ImaginedSpeech), &[cued])?;
  let listened = recording(&store, "meg", meg)?;
  dataset(
    &store,
    card("megsynth", Modality::Meg, Paradigm::Listening),
    &[listened],
  )?;

  let (dashboard, address) = serve(&store, &options())?;

  Ok((root, dashboard, address))
}

/// `path`'s binary reply, decoded.
fn binary_of(address: &str, path: &str) -> Result<binary::Decoded, Failure> {
  let reply = get(address, path)?;

  if reply.status != 200 {
    return Err(format!("{path}: {} {}", reply.status, reply.text()).into());
  }

  Ok(binary::decode(&reply.body)?)
}

/// The `i16` column `name`.
fn steps(decoded: &binary::Decoded, name: &str) -> Result<Vec<i16>, Failure> {
  match decoded.column(name) {
    Some(Column::I16(values)) => Ok(values.to_vec()),
    other => Err(format!("{name} is not an i16 column: {other:?}").into()),
  }
}

#[test]
fn the_datasets_and_a_recordings_streams_are_listed_with_their_montages() -> Checked {
  let (_root, _dashboard, address) = served()?;

  let listed = get(&address, "/api/data")?.json()?;
  let ids: Vec<&str> = listed["datasets"]
    .as_array()
    .ok_or("a list")?
    .iter()
    .filter_map(|d| d["id"].as_str())
    .collect();

  assert_eq!(ids, ["cued", "megsynth"]);
  assert_eq!(listed["datasets"][0]["recordings"][0]["name"], "P01.imagined");

  let cued = get(&address, "/api/data/cued/P01.imagined")?.json()?;
  let stream = &cued["streams"][0];

  assert_eq!(
    (stream["rate_hz"].as_f64(), stream["rows"].as_u64()),
    (Some(1000.0), Some(6000))
  );
  assert_eq!(
    stream["duration_s"].as_f64(),
    Some(12.0),
    "two trials end to end, the third recorded at 10 s"
  );
  assert_eq!(stream["montage"]["frame"], "head_unit_sphere");
  assert_eq!(
    stream["montage"]["channels"][3]["position"],
    serde_json::json!([0.0, 0.0, 1.0])
  );

  let meg = get(&address, "/api/data/megsynth/M1.story")?.json()?;
  let units: Vec<&str> = meg["streams"][0]["montage"]["channels"]
    .as_array()
    .ok_or("channels")?
    .iter()
    .filter_map(|c| c["symbol"].as_str())
    .collect();

  assert_eq!(units, ["T", "T", "T/m", "T/m"]);

  Ok(())
}

#[test]
fn events_carry_their_labels_and_words_on_the_streams_clock() -> Checked {
  let (_root, _dashboard, address) = served()?;

  let trials = get(&address, "/api/data/cued/P01.imagined/events?t0=0&t1=12")?.json()?;
  let seen: Vec<(f64, &str)> = trials["events"]
    .as_array()
    .ok_or("a list")?
    .iter()
    .filter_map(|event| Some((event["t"].as_f64()?, event["text"].as_str()?)))
    .collect();

  assert_eq!(seen, [(0.0, "pat"), (2.0, "pot"), (10.0, "knew")]);

  let words = get(&address, "/api/data/megsynth/M1.story/events?t0=0.3&t1=0.6")?.json()?;
  let texts: Vec<&str> = words["events"]
    .as_array()
    .ok_or("a list")?
    .iter()
    .filter_map(|e| e["text"].as_str())
    .collect();

  assert_eq!(texts, ["a"], "the onset at 0.5 s; the one at 0.25 s ends at 0.3 s");

  Ok(())
}

#[test]
fn a_whole_read_of_named_kinds_lists_them_over_the_entire_stream() -> Checked {
  let (_root, _dashboard, address) = served()?;

  let trials = get(&address, "/api/data/cued/P01.imagined/events?kind=trial&whole=1")?.json()?;
  let labels: Vec<&str> = trials["events"]
    .as_array()
    .ok_or("a list")?
    .iter()
    .filter_map(|event| event["text"].as_str())
    .collect();

  assert_eq!(labels, ["pat", "pot", "knew"]);

  let words = get(&address, "/api/data/cued/P01.imagined/events?kind=word&whole=1")?.json()?;

  assert_eq!(words["total"], 0, "a cued recording has trials and no words");

  for (path, status) in [
    ("/api/data/cued/P01.imagined/events?whole=1", 400),
    ("/api/data/cued/P01.imagined/events?kind=paragraph&whole=1", 400),
  ] {
    assert_eq!(get(&address, path)?.status, status, "{path}");
  }

  Ok(())
}

#[test]
fn a_wide_wave_is_min_and_max_per_column_and_a_narrow_one_every_sample() -> Checked {
  let (_root, _dashboard, address) = served()?;

  let wide = binary_of(&address, "/api/data/cued/P01.imagined/wave?t0=0&t1=4&ch=0,3&px=40")?;
  let (low, high) = (steps(&wide, "min")?, steps(&wide, "max")?);
  let channel = &wide.header["channels"][0];
  let (scale, offset) = (
    channel["scale"].as_f64().ok_or("scale")?,
    channel["offset"].as_f64().ok_or("offset")?,
  );

  assert_eq!(wide.header["mode"], "minmax");
  assert_eq!((low.len(), high.len()), (80, 80), "two channels of 40 columns");

  // A 10 Hz sine of 10 µV over 100 ms columns reaches both peaks in every column.
  for column in 0..40 {
    let (lo, hi) = (
      f64::from(low[column]) * scale + offset,
      f64::from(high[column]) * scale + offset,
    );

    assert!(lo < -9.9 && hi > 9.9, "column {column}: {lo} to {hi}");
  }

  let narrow = binary_of(&address, "/api/data/cued/P01.imagined/wave?t0=0&t1=0.05&ch=1&px=1000")?;
  let (values, times) = (steps(&narrow, "value")?, narrow.column("t").ok_or("times")?);

  assert_eq!(narrow.header["mode"], "exact");
  assert_eq!((values.len(), times.len()), (50, 50));

  let gaps = binary_of(&address, "/api/data/cued/P01.imagined/wave?t0=0&t1=12&ch=0&px=120")?;

  assert_eq!(
    gaps.header["gaps"],
    serde_json::json!([{ "from": 2.0, "to": 2.0, "known": false }, { "from": 4.0, "to": 10.0, "known": true }])
  );
  assert!(
    steps(&gaps, "min")?[50..90].iter().all(|&step| step == i16::MIN),
    "4 s to 10 s holds no sample"
  );

  Ok(())
}

#[test]
fn a_spectrogram_peaks_at_its_channels_frequency_and_meg_is_labelled_in_its_units() -> Checked {
  let (_root, _dashboard, address) = served()?;

  // Channel 2 is a 20 Hz sine; 1000 / 250 = 4 Hz bins.
  let image = binary_of(
    &address,
    "/api/data/cued/P01.imagined/spectrogram?ch=2&t0=0&t1=2&px=8&nfft=250",
  )?;
  let Some(Column::U8(cells)) = image.column("image") else {
    return Err("a u8 image".into());
  };
  let bins = usize::try_from(image.header["bins"].as_u64().ok_or("bins")?)?;

  assert_eq!((bins, cells.len()), (126, 8 * 126));

  for column in cells.chunks(bins) {
    let peak = (0..bins).max_by_key(|&bin| column[bin]).ok_or("bins")?;

    assert!(peak.abs_diff(5) <= 1, "20 Hz is bin 5, found {peak}");
  }

  let meg = binary_of(
    &address,
    "/api/data/megsynth/M1.story/spectrogram?ch=2&t0=0&t1=1&px=4&nfft=128",
  )?;

  assert_eq!(meg.header["unit"], "(T/m)²/Hz");

  Ok(())
}

#[test]
fn band_power_puts_each_sine_in_its_band_and_leaves_a_nan_channel_nan() -> Checked {
  let (_root, _dashboard, address) = served()?;

  let read = binary_of(&address, "/api/data/cued/P01.imagined/bands?t0=0&t1=4")?;
  let Some(Column::F32(power)) = read.column("log_power") else {
    return Err("an f32 column".into());
  };
  let names: Vec<&str> = read.header["bands"]
    .as_array()
    .ok_or("bands")?
    .iter()
    .filter_map(|b| b["name"].as_str())
    .collect();

  assert_eq!(names, ["delta", "theta", "alpha", "beta", "gamma"]);

  // Channel 0 is 10 Hz (alpha), channel 1 15 Hz and channel 2 20 Hz (beta); channel 3 holds the NaN.
  for (channel, band) in [(0, 2), (1, 3), (2, 3)] {
    let row = &power[channel * 5..channel * 5 + 5];
    let top = (0..5).max_by(|&a, &b| row[a].total_cmp(&row[b])).ok_or("bands")?;

    assert_eq!(top, band, "channel {channel}: {row:?}");
  }

  assert!(power[15..].iter().all(|value| value.is_nan()));

  Ok(())
}

#[test]
fn reads_refuse_what_they_cannot_serve() -> Checked {
  let (_root, _dashboard, address) = served()?;

  for (path, status) in [
    ("/api/data/nothing/P01.imagined", 404),
    ("/api/data/cued/P99.imagined", 404),
    ("/api/data/cued/P01.imagined/wave?t0=50&t1=60", 400),
    ("/api/data/cued/P01.imagined/wave?t0=2&t1=1", 400),
    ("/api/data/cued/P01.imagined/wave?t0=0&t1=700", 400),
    ("/api/data/cued/P01.imagined/wave?ch=0-200", 400),
    ("/api/data/cued/P01.imagined/wave?ch=4", 400),
    ("/api/data/cued/P01.imagined/wave?px=0", 400),
    ("/api/data/cued/P01.imagined/spectrogram?ch=9", 400),
    ("/api/data/cued/P01.imagined/spectrogram?nfft=8", 400),
    ("/api/data/cued/P01.imagined/events?stream=gaze", 400),
  ] {
    let reply = get(&address, path)?;

    assert_eq!(reply.status, status, "{path}: {}", reply.text());
  }

  Ok(())
}
