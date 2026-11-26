//! Channel positions follow the frame's channel order on the positioned twins and are refused as incomplete on the
//! plain fixtures; good channels; `reads` lists what removing breaks `pack`.

pub mod common;

use std::collections::BTreeSet;
use std::error::Error;
use std::path::Path;

use common::{Fixture, TestResult, on_threads, scratch, shared, small_cohort};
use the_ir::{
  Capability, Channel, ChannelKind, DatasetBuilder, DatasetId, Event, EventKind, Level, Montage, PositionsProvenance,
  Recording, RecordingId, RecordingWriter, SignalForm, StreamKind, SubjectId, TaskId, Unit,
};
use the_store::{BoxError, Determinism, Key, Outcome, Producer, Recipe, Store};
use the_view::testing;
use the_view::{Batch, Epoch, Frame, Protocol, Read, ReadRole, Reference, Signal, Split, View, ViewError};

/// The datasets the tests that only read share: every twin, its original, and the bad channel.
const SHARED: [(&str, Fixture); 8] = [
  ("reading", testing::reading),
  ("cap_reading", testing::cap_reading),
  ("readers", testing::readers),
  ("cap_readers", testing::cap_readers),
  ("trials", testing::trial_cohort),
  ("cap_trials", testing::cap_trial_cohort),
  ("cohort", small_cohort),
  ("bad", testing::bad_channel),
];

/// Each dataset id of [`SHARED`] with the anchor its epochs are read through.
const ANCHORS: [(&str, EventKind); 8] = [
  ("reading", EventKind::Fixation),
  ("cap_reading", EventKind::Fixation),
  ("readers", EventKind::Sentence),
  ("cap_readers", EventKind::Sentence),
  ("trials", EventKind::Trial),
  ("cap_trials", EventKind::Trial),
  ("cohort", EventKind::Fixation),
  ("bad", EventKind::Fixation),
];

/// Dataset `id`'s frame over its `stream`, anchored on `anchor`, at the native rate.
fn frame(store: &Store, id: &str, anchor: EventKind, stream: &str) -> Result<Frame, Box<dyn Error>> {
  let view = View::open(store, id)?;

  Ok(view.frame(&view.epochs(&Epoch::new(anchor, stream))?, &Signal::default())?)
}

#[test]
fn positions_follow_the_frames_channel_order_and_are_distinct_on_every_twin() -> TestResult {
  let scratch = shared(&SHARED)?;

  for (id, anchor) in ANCHORS
    .into_iter()
    .filter(|(id, _)| id.starts_with("cap_") || *id == "bad")
  {
    let frame = frame(&scratch.1, id, anchor, "eeg")?;
    let positions = frame.positions()?;

    assert_eq!(
      (positions.frame, positions.provenance),
      (the_ir::Frame::HeadMetres, PositionsProvenance::Template),
      "{id}"
    );
    assert_eq!(positions.xyz.len(), frame.channels().len(), "{id}");
    assert!(positions.neural.iter().all(|&neural| neural), "{id}: EEG only");

    // Each kept channel's position is the one its montage gives it by name, in the frame's order.
    for recording in frame.epochs().recordings() {
      let montage = &recording.recording().streams()[0].meta.montage;
      let position = u32::try_from(recording.position())?;

      for (name, at) in frame.channels().iter().zip(&positions.xyz) {
        let channel = montage
          .channels
          .iter()
          .find(|c| &c.name == name)
          .ok_or("a kept channel")?;
        assert_eq!(channel.position, Some(*at), "{id}: {name}");
      }

      assert_eq!(
        frame.positions_of(position)?,
        positions,
        "{id}: one placement for every recording"
      );
    }

    // On the spiral every point is distinct, and lies on the 9 cm sphere's upper half.
    let distinct: BTreeSet<[u64; 3]> = positions.xyz.iter().map(|p| p.map(f64::to_bits)).collect();
    assert_eq!(distinct.len(), positions.xyz.len(), "{id}");

    for [x, y, z] in &positions.xyz {
      // The radius is computed as sqrt(r^2 - z^2), so the norm comes back within a few ulps of 0.09.
      assert!(
        ((x * x + y * y + z * z).sqrt() - 0.09).abs() < 1e-12 && *z > 0.0,
        "{id}"
      );
    }
  }

  Ok(())
}

#[test]
fn positions_are_refused_as_incomplete_on_the_plain_fixtures_and_a_gaze_stream() -> TestResult {
  let scratch = shared(&SHARED)?;

  let mut frames: Vec<(String, Frame)> = Vec::new();

  for (id, anchor) in ANCHORS
    .into_iter()
    .filter(|(id, _)| !id.starts_with("cap_") && *id != "bad")
  {
    frames.push((id.to_owned(), frame(&scratch.1, id, anchor, "eeg")?));
  }

  // A gaze stream's channels have no positions, even where the EEG has them.
  frames.push((
    "cap_reading gaze".into(),
    frame(&scratch.1, "cap_reading", EventKind::Fixation, "gaze")?,
  ));

  for (id, frame) in &frames {
    let missing = |result: Result<_, ViewError>| matches!(result, Err(ViewError::Unmet { missing, .. }) if missing == [Capability::MontagePositions]);

    assert!(missing(frame.positions()), "{id}");

    let first = u32::try_from(frame.epochs().recordings()[0].position())?;
    assert!(missing(frame.positions_of(first)), "{id}");
  }

  Ok(())
}

#[test]
fn good_channels_mark_the_bad_channel_in_its_recording_only() -> TestResult {
  let scratch = shared(&SHARED)?;
  let frame = frame(&scratch.1, "bad", EventKind::Fixation, "eeg")?;

  // The fixture marks E3 bad in its second recording.
  let third = frame
    .channels()
    .iter()
    .position(|name| name == "E3")
    .ok_or("E3 is kept")?;

  let mut expected = vec![true; frame.channels().len()];
  assert_eq!(frame.good_channels(0)?, expected);

  expected[third] = false;
  assert_eq!(frame.good_channels(1)?, expected);

  assert!(
    matches!(frame.good_channels(2), Err(ViewError::Request(_))),
    "no third recording"
  );
  assert!(matches!(frame.positions_of(2), Err(ViewError::Request(_))));

  // Every other fixture's channels are all good.
  for (id, anchor) in ANCHORS.into_iter().filter(|(id, _)| *id != "bad") {
    let frame = self::frame(&scratch.1, id, anchor, "eeg")?;

    for recording in frame.epochs().recordings() {
      let good = frame.good_channels(u32::try_from(recording.position())?)?;
      assert!(good.len() == frame.channels().len() && good.iter().all(|&g| g), "{id}");
    }
  }

  Ok(())
}

#[test]
fn positions_and_good_channels_are_the_same_on_one_thread_and_on_all_cores() -> TestResult {
  let scratch = shared(&SHARED)?;

  for (id, anchor) in ANCHORS {
    let frame = frame(&scratch.1, id, anchor, "eeg")?;
    let read = || -> Vec<String> {
      let mut found = vec![format!("{:?}", frame.positions())];

      for recording in frame.epochs().recordings() {
        let position = u32::try_from(recording.position()).unwrap_or(u32::MAX);
        found.push(format!(
          "{:?} {:?}",
          frame.positions_of(position),
          frame.good_channels(position)
        ));
      }

      found
    };

    assert_eq!(on_threads(1, read)?, read(), "{id}");
  }

  Ok(())
}

/// A two-channel cap at `x` metres right of centre, and the same mirrored: a channel placed at the given point.
fn cap(x: f64) -> Montage {
  let channel = |name: &str, at: [f64; 3]| Channel {
    position: Some(at),
    ..Channel::new(name, ChannelKind::Eeg, Unit::Microvolt)
  };

  Montage::new(
    "two",
    vec![channel("C3", [-x, 0.0, 0.05]), channel("C4", [x, 0.0, 0.05])],
  )
  .positioned(the_ir::Frame::HeadMetres, PositionsProvenance::Digitised, "measured")
}

/// Builds and pins dataset `id`: two subjects with one trial each on the same two channels, digitised at different
/// points on each head.
fn misplaced(store: &Store, id: &str) -> Result<(), Box<dyn Error>> {
  let dataset: DatasetId = id.parse()?;

  let mut builder = DatasetBuilder::new(the_ir::DatasetCard {
    id: dataset.clone(),
    ..card()
  });

  let mut keys = Vec::new();

  for (subject, x) in [("A", 0.05), ("B", 0.06)] {
    let recipe = Recipe::new("test.recording", Producer::built_in("the-view/tests", "1")).params(&(id, subject))?;

    let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir: &Path| {
      let identity = RecordingId {
        dataset: dataset.clone(),
        subject: SubjectId::new(subject),
        session: None,
        task: TaskId::new("cued"),
        run: None,
        aggregate: false,
      };

      let provenance = the_ir::Provenance {
        adapter: "the-view/tests".into(),
        adapter_version: 1,
        source: "synthetic".into(),
        omissions: vec![],
        notes: vec![],
      };

      let mut writer = RecordingWriter::create(dir, identity, SignalForm::Continuous, provenance, vec![])?;
      let eeg = writer.add_stream("eeg", StreamKind::Neural, 100.0, "synthetic", cap(x))?;
      let span = writer.append_span(eeg, &[0.5; 2 * 20], Some(0))?;
      let label = writer.text(Level::Label, "up")?;

      let trial = writer.add_event(Event {
        text: Some(label),
        ..Event::new(EventKind::Trial)
      })?;

      writer.add_extent(trial, eeg, span, 0, 20)?;
      writer.finish()?;

      Ok::<_, BoxError>(Vec::new())
    })?;

    builder.add(recipe.key(), &Recording::open(&artifact.dir)?)?;
    keys.push(recipe.key());
  }

  let recipe = Recipe::new("test.dataset", Producer::built_in("the-view/tests", "1"))
    .params(&id)?
    .inputs(keys);

  let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    let (_, entries) = builder.finish(dir, false, "synthetic")?;
    Ok::<_, BoxError>(entries)
  })?;

  store.pin(&dataset.pin(), &artifact.key())?;

  Ok(())
}

/// A card for a test dataset.
fn card() -> the_ir::DatasetCard {
  the_ir::DatasetCard {
    id: DatasetId::from_static("test"),
    name: "test".into(),
    version: "1".into(),
    modality: the_ir::Modality::Eeg,
    paradigm: the_ir::Paradigm::ImaginedSpeech,
    languages: vec!["en".into()],
    citation: "none".into(),
    doi: None,
    license: "CC0".into(),
    access: the_ir::Access::Open,
    url: "https://example.org".into(),
    preprocessing: vec![],
    adapter: "the-view/tests".into(),
    adapter_version: 1,
  }
}

#[test]
fn two_recordings_that_place_a_channel_differently_are_refused_together_and_answered_apart() -> TestResult {
  let (_root, store) = scratch(&[])?;
  misplaced(&store, "misplaced")?;

  let frame = frame(&store, "misplaced", EventKind::Trial, "eeg")?;

  assert!(matches!(frame.positions(), Err(ViewError::Request(_))));

  let (a, b) = (frame.positions_of(0)?, frame.positions_of(1)?);
  assert_eq!((a.xyz[1], b.xyz[1]), ([0.05, 0.0, 0.05], [0.06, 0.0, 0.05]));
  assert_eq!(a.provenance, PositionsProvenance::Digitised);

  Ok(())
}

/// The path from a store to a batch: dataset `id`'s epochs anchored on `anchor`, in fold 0 of a LOSO split of
/// `unit`s, read as `signal`, every held epoch packed. Each stage says whether it built its artifact again, so a
/// removal it needed shows.
struct Run {
  /// What the path read, as the frame says.
  reads: Vec<Read>,
  /// The batch.
  batch: Batch,
  /// Whether any stage had to build its artifact again: the epochs, the masks, the splits, or a resampled stream.
  rebuilt: bool,
}

/// Runs [`Run`] over `store`.
fn path(store: &Store, id: &str, anchor: EventKind, unit: EventKind, signal: &Signal) -> Result<Run, Box<dyn Error>> {
  let view = View::open(store, id)?;
  let epochs = view.epochs(&Epoch::new(anchor, "eeg"))?;
  let masks = view.masks(&epochs, unit)?;
  let splits = view.splits(&Split::new(Protocol::Loso, unit))?;

  // The frame builds nothing but resampled streams, so any key it adds is one.
  let before = store.keys()?.len();
  let frame = view.frame(&epochs, signal)?.fold(&masks, &splits, 0)?;
  let resampled = store.keys()?.len() != before;

  let mut batch = Batch::default();
  frame.pack(frame.all(), None, &mut batch)?;

  let rebuilt = [epochs.outcome(), masks.outcome(), splits.outcome()]
    .iter()
    .any(|&outcome| outcome != Outcome::Hit)
    || resampled;

  Ok(Run {
    reads: frame.reads(),
    batch,
    rebuilt,
  })
}

/// Copies the store at `from` into `to`, all but artifact `left_out`.
fn copy_without(from: &Path, to: &Path, left_out: &str) -> std::io::Result<()> {
  std::fs::create_dir_all(to)?;

  for entry in std::fs::read_dir(from)? {
    let entry = entry?;
    let target = to.join(entry.file_name());

    if entry.file_name().to_str() == Some(left_out) {
      continue;
    }

    if entry.file_type()?.is_dir() {
      copy_without(&entry.path(), &target, left_out)?;
    } else {
      std::fs::copy(entry.path(), target)?;
    }
  }

  Ok(())
}

#[test]
fn reads_lists_exactly_the_artifacts_whose_removal_breaks_pack() -> TestResult {
  let cases: [(&str, Fixture, EventKind, EventKind, Signal); 3] = [
    // Resampled: the frame reads each recording's spans and its resampled stream.
    (
      "trials",
      testing::trial_cohort,
      EventKind::Trial,
      EventKind::Trial,
      Signal::default().rate(250.0),
    ),
    // At the native rate: the recordings' parts.
    (
      "readers",
      testing::readers,
      EventKind::Sentence,
      EventKind::Sentence,
      Signal::default(),
    ),
    (
      "cohort",
      small_cohort,
      EventKind::Fixation,
      EventKind::Sentence,
      Signal::default().reference(Reference::Average),
    ),
  ];

  for (id, build, anchor, unit, signal) in cases {
    let (root, store) = scratch(&[(id, build)])?;
    let whole = path(&store, id, anchor, unit, &signal)?;
    let index = store
      .pinned(&id.parse::<DatasetId>()?.pin())?
      .ok_or("the dataset is pinned")?;

    let roles: Vec<ReadRole> = whole.reads.iter().map(|read| read.role).collect();
    assert_eq!(roles.first(), Some(&ReadRole::Epochs), "{id}");
    assert_eq!(&roles[roles.len() - 2..], [ReadRole::Masks, ReadRole::Splits], "{id}");

    let mut breaking = BTreeSet::new();

    for key in store.keys()? {
      let copy = root.path().join(format!("without-{key}"));
      copy_without(store.root(), &copy, &key.to_string())?;

      let rerun = path(&Store::open(&copy)?, id, anchor, unit, &signal);
      std::fs::remove_dir_all(&copy)?;

      // The dataset index is what a view is opened from, not what a frame reads: without it there is no view.
      if key == index {
        assert!(rerun.is_err(), "{id}: no view without its index");
        continue;
      }

      match rerun {
        Err(_) => {
          breaking.insert(key);
        }
        Ok(rerun) => {
          assert_eq!(
            rerun.batch.samples(),
            whole.batch.samples(),
            "{id}: the same batch once rebuilt"
          );

          if rerun.rebuilt {
            breaking.insert(key);
          }
        }
      }
    }

    let listed: BTreeSet<Key> = whole.reads.iter().map(|read| read.key).collect();
    assert_eq!(listed, breaking, "{id}");

    // The NaN runs and the split's units are built on the way, and the frame reads neither.
    let unread = store.keys()?.len() - listed.len() - 1;
    assert!(unread >= 2, "{id}: {unread} artifacts besides the index are not read");

    // Each group names files the artifact holds.
    for read in &whole.reads {
      let manifest = store.manifest(&read.key)?.ok_or("a listed artifact is stored")?;
      let prefix = read.group.as_deref().unwrap_or("");

      assert!(
        manifest.files.iter().any(|file| file.path.starts_with(prefix)),
        "{id}: {read:?}"
      );
    }
  }

  Ok(())
}
