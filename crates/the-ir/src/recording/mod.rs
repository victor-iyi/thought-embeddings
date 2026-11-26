//! One recording (a subject, session, task and run) in the IR: streams of samples, events, extents and features.
//!
//! A [`RecordingWriter`] builds a recording in a directory, refusing anything that would break an invariant as it is
//! added; [`Recording::open`] maps the tables back without copying and checks every invariant once, so the accessors
//! after it can trust what they read.
//!
//! ```
//! use the_ir::{
//!   Channel, ChannelKind, DatasetId, Event, EventKind, Level, Montage, Provenance, Recording, RecordingId,
//!   RecordingWriter, SignalForm, StreamKind, SubjectId, TaskId, Unit,
//! };
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let dir = tempfile::tempdir()?;
//! let id = RecordingId::new(DatasetId::from_static("demo"), SubjectId::new("S01"), TaskId::new("cued"));
//! let provenance = Provenance::new("the_data::demo", 1, "S01.csv");
//! let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
//!
//! let montage = Montage::new("one electrode", vec![Channel::new("Oz", ChannelKind::Eeg, Unit::Microvolt)]);
//! let eeg = writer.add_stream("eeg", StreamKind::Neural, 100.0, "declared", montage)?;
//! let span = writer.append_span(eeg, &[0.0, 1.0, 2.0, 3.0, 4.0], Some(0))?;
//! let label = writer.text(Level::Label, "house")?;
//! let trial = writer.add_event(Event { text: Some(label), ..Event::new(EventKind::Trial) })?;
//! writer.add_extent(trial, eeg, span, 1, 3)?;
//! writer.finish()?;
//!
//! let recording = Recording::open(dir.path())?;
//! assert_eq!(recording.extent_samples(&recording.extents()?[0])?, [1.0, 2.0, 3.0]);
//! assert_eq!(recording.meta().counts.events["trial"], 1);
//! # Ok(())
//! # }
//! ```

mod event;
mod meta;
mod reader;
mod rules;
mod writer;

pub use event::{Event, EventId, PartId, SpanId, StreamId};
pub use meta::{FeatureSpec, Omission, Provenance, RecordingCounts, RecordingId, RecordingMeta, StreamMeta};
pub use reader::{Recording, Stream};
pub use writer::{RecordingWriter, SpanWriter};
