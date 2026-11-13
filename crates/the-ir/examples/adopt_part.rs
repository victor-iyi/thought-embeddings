//! Adopting a file of samples whole, so a recording does not write those samples a second time.
//!
//! `cargo run -p the-ir --example adopt_part`
//!
//! When a source already holds a stream's samples as f32 rows, a recording takes the file as one of its parts. The
//! file is cloned copy-on-write where the filesystem can (APFS, btrfs, XFS) and copied elsewhere. The hash it was
//! published with is reused, so adopting reads no sample. Spans then say which rows of the part belong to the
//! recording: rows no span covers are never read.
//!
//! Every step prints what happened and asserts it. Everything is written into a temporary directory under the
//! workspace's `res/tmp` that is removed on exit.

use the_ir::layout::{self, span};
use the_ir::{
  Channel, ChannelKind, Event, EventKind, Level, Montage, Provenance, Recording, RecordingId, RecordingWriter,
  SignalForm, StreamKind, Unit,
};
use the_store::NpyWriter;

/// Channels of the made-up stream.
const CHANNELS: usize = 2;

/// Rows in the source file.
const ROWS: u16 = 12;

/// Runs each step in a temporary directory in `res/tmp`, removed at the end.
fn main() -> Result<(), Box<dyn std::error::Error>> {
  let tmp = the_store::workspace_res()?
    .ok_or("run inside the thought-embeddings workspace, whose res/tmp holds the scratch")?
    .join("tmp");

  std::fs::create_dir_all(&tmp)?;

  let root = tempfile::tempdir_in(&tmp)?;
  let (source, recording) = (root.path().join("source"), root.path().join("recording"));
  std::fs::create_dir_all(&recording)?;

  // 1. The source: 12 rows of 2 channels, as a native parse of some dataset would publish them. Row r holds
  //    [r, r + 0.5]. Its entry carries the hash made while the file was written.
  let samples: Vec<f32> = (0..ROWS)
    .flat_map(|row| [f32::from(row), f32::from(row) + 0.5])
    .collect();

  let entry = NpyWriter::write_array(&source, "eeg.npy", &[u64::from(ROWS), CHANNELS as u64], &samples)?;

  println!(
    "1. source: {} ({} bytes, blake3 {})",
    entry.path, entry.bytes, entry.blake3
  );

  // 2. A recording with one stream of the same width as the file.
  let id = RecordingId::new("demo", "S01", "reading");
  let provenance = Provenance::new("the_ir::examples::adopt_part", 1, "eeg.npy");
  let mut writer = RecordingWriter::create(&recording, id, SignalForm::Segmented, provenance, vec![])?;

  let channels = ["Cz", "Pz"].map(|name| Channel::new(name, ChannelKind::Eeg, Unit::Microvolt));
  let montage = Montage::new("two electrodes", channels.into());
  let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "declared by the example", montage)?;

  println!("2. a recording with one stream, eeg, of {CHANNELS} channels");

  // 3. Adopt the file as part 0, handing over its entry: the hash is reused, not computed again.
  let part = writer.adopt_part(eeg, &source.join("eeg.npy"), Some(&entry))?;

  println!("3. adopted {} as part {} of stream eeg", entry.path, part.0);

  // 4. Spans say which rows are the recording's. Two sentences were recorded with a pause between them: rows 0..5
  //    and rows 7..12. Rows 5 and 6 stay in the file and belong to no span.
  let first = writer.add_span(eeg, part, 0, 5, None)?;
  let second = writer.add_span(eeg, part, 7, 5, None)?;

  for (text, span_id) in [("The cat sat.", first), ("The dog ran.", second)] {
    let text = writer.text(Level::Sentence, text)?;

    let sentence = writer.add_event(Event {
      text: Some(text),
      ..Event::new(EventKind::Sentence)
    })?;

    writer.add_extent(sentence, eeg, span_id, 0, 5)?;
  }

  println!(
    "4. spans {} and {}: rows 0..5 and 7..12 of the part, one sentence event over each",
    first.0, second.0
  );

  // 5. Finishing returns an entry per file. The part's entry is the source's: same size, same hash, under the
  //    recording's own path.
  let (meta, entries) = writer.finish()?;

  let adopted = entries
    .iter()
    .find(|entry| entry.path == layout::part_path("eeg", 0))
    .ok_or("the adopted part's entry")?;

  assert_eq!((adopted.bytes, adopted.blake3), (entry.bytes, entry.blake3));

  println!("5. entry of {}: blake3 {}", adopted.path, adopted.blake3);

  println!(
    "   stream eeg: {} rows in its part, {} covered by {} spans",
    meta.streams[0].parts[0], meta.streams[0].rows, meta.streams[0].spans
  );

  // 6. Reading goes through the spans, so the uncovered rows are never seen.
  let recording = Recording::open(&recording)?;

  for (index, row) in recording.spans(0)?.iter().enumerate() {
    let samples = recording.span_samples(0, index)?;

    println!(
      "6. span {index}: rows {}..{} of part {}, first row {:?}, last row {:?}",
      row[span::START],
      row[span::START] + row[span::ROWS],
      row[span::PART],
      &samples[..CHANNELS],
      &samples[samples.len() - CHANNELS..]
    );
  }

  assert_eq!(recording.span_samples(0, 1)?[..CHANNELS], [7.0, 7.5]);
  assert_eq!(recording.extent_samples(&recording.extents()?[1])?.len(), 5 * CHANNELS);

  Ok(())
}
