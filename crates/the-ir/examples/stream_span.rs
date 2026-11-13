//! Writing a long span in pieces: a continuous session is one span, and it never has to be in memory whole.
//!
//! `cargo run -p the-ir --example stream_span`
//!
//! A source that releases a session as it was recorded gives one gap-free stretch of samples: one span. The example
//! reads such a session block by block, as a decoder would hand it over, and sends each block straight to disk
//! with `begin_span`, `write` and `finish`. The only samples in memory at any time are one block.
//!
//! Every step prints what happened and asserts it. Everything is written into a temporary directory under the
//! workspace's `res/tmp` that is removed on exit.

use the_ir::{
  Channel, ChannelKind, Event, EventKind, Level, Montage, Provenance, Recording, RecordingId, RecordingWriter,
  SignalForm, StreamKind, Unit,
};

/// Channels of the made-up stream.
const CHANNELS: usize = 3;

/// Sampling rate of the made-up stream, in hertz.
const RATE_HZ: u32 = 250;

/// Rows in the session: one minute.
const ROWS: u32 = 60 * RATE_HZ;

/// Values in one block, as the pretend decoder yields them.
///
/// It is no multiple of the channel count, so most blocks end in the middle of a row. A span only has to hold whole
/// rows when it is finished.
const BLOCK: usize = 1000;

/// Runs each step in a temporary directory in `res/tmp`, removed at the end.
fn main() -> Result<(), Box<dyn std::error::Error>> {
  let tmp = the_store::workspace_res()?
    .ok_or("run inside the thought-embeddings workspace, whose res/tmp holds the scratch")?
    .join("tmp");

  std::fs::create_dir_all(&tmp)?;

  // 1. A recording with one stream, as for any other span.
  let dir = tempfile::tempdir_in(&tmp)?;
  let id = RecordingId::new("demo", "S01", "listening");
  let provenance = Provenance::new("the_ir::examples::stream_span", 1, "session.raw");
  let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;

  let channels = ["Fz", "Cz", "Pz"].map(|name| Channel::new(name, ChannelKind::Eeg, Unit::Microvolt));
  let montage = Montage::new("three electrodes", channels.into());

  let eeg = writer.add_stream(
    "eeg",
    StreamKind::Neural,
    f64::from(RATE_HZ),
    "declared by the example",
    montage,
  )?;

  println!("1. a recording with one stream, eeg, of {CHANNELS} channels at {RATE_HZ} Hz");

  // 2. Begin the span, write it block by block, finish it. The span starts with the recording, at 0 ns. While it
  //    is open the writer is borrowed, so events wait until it is finished.
  let mut span = writer.begin_span(eeg, Some(0))?;
  let (mut count, mut largest) = (0_usize, 0_usize);

  for block in blocks() {
    span.write(&block)?;
    count += 1;
    largest = largest.max(block.len());
  }

  let span = span.finish()?;
  let rows = writer.span_rows(eeg, span).ok_or("the span just finished")?;

  assert_eq!(rows, u64::from(ROWS));

  println!(
    "2. one span of {rows} rows x {CHANNELS} channels, written in {count} blocks of at most {largest} values ({} \
     bytes in memory at a time, {} bytes on disk)",
    largest * size_of::<f32>(),
    usize::try_from(rows)? * CHANNELS * size_of::<f32>()
  );

  // 3. Events go on as usual once the span is finished. A sentence was played from second 10 to second 40: one event
  //    over that stretch of the span.
  let sentence = writer.text(Level::Sentence, "Once upon a time there was a span.")?;

  let listened = writer.add_event(Event {
    text: Some(sentence),
    ..Event::new(EventKind::Sentence)
  })?;

  writer.add_extent(listened, eeg, span, u64::from(10 * RATE_HZ), u64::from(30 * RATE_HZ))?;
  writer.finish()?;

  println!("3. one sentence event over seconds 10 to 40 of the span");

  // 4. Reading it back maps the part: the whole span is one slice, and so is the stretch the event covers.
  let recording = Recording::open(dir.path())?;
  let all = recording.span_samples(0, 0)?;
  let heard = recording.extent_samples(&recording.extents()?[0])?;

  assert_eq!(all.len(), ROWS as usize * CHANNELS);
  assert_eq!(all[all.len() - CHANNELS..], [14_999.0, 14_999.25, 14_999.5]);

  assert_eq!(
    heard[..CHANNELS],
    [2_500.0, 2_500.25, 2_500.5],
    "second 10 is row 2,500"
  );

  println!(
    "4. read back: {} rows in the span, {} under the event, from row {}",
    all.len() / CHANNELS,
    heard.len() / CHANNELS,
    heard[0]
  );

  Ok(())
}

/// The session's samples as the source's decoder would yield them: time-major values, block after block.
///
/// Row `r` holds `[r, r + 0.25, r + 0.5]`, so any sample read back says which row and channel it came from.
fn blocks() -> impl Iterator<Item = Vec<f32>> {
  let mut values = (0..ROWS).flat_map(|row| {
    // Row numbers stay far below 2^24, so each is exact in f32.
    #[expect(clippy::cast_precision_loss, reason = "row numbers below 2^24 are exact in f32")]
    let base = row as f32;

    [base, base + 0.25, base + 0.5]
  });

  std::iter::from_fn(move || {
    let block: Vec<f32> = values.by_ref().take(BLOCK).collect();

    (!block.is_empty()).then_some(block)
  })
}
