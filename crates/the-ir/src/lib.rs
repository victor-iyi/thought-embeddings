//! # the-ir
//!
//! The intermediate representation (THE-IR) that makes thought-embeddings dataset-agnostic. Every dataset, whatever
//! its format, paradigm or device, is lowered once by its adapter into the same few tables, and everything downstream
//! (views, Verdict, training, decoding) reads only these, never a source format:
//!
//! - **Streams** of samples, f32 in each channel's physical unit, time-major, split into **spans** recorded without a
//!   gap; each stream carries its [`Montage`], with electrode positions in a stated [`Frame`] where known, so one
//!   model can read many caps (montage agnosticism).
//! - **Events** (a sentence, a word, a fixation, a word onset, a cued trial), arranged as a tree by `parent`, each
//!   naming the text it presents by [`ContentId`], so the same sentence read by twelve subjects, or in two datasets,
//!   is one id: the cross-subject positive (subject invariance) is a join, not a guess.
//! - **Extents** placing an event in a stream's samples; an event may have extents in several streams (EEG and
//!   gaze), and several in one stream, read end to end.
//! - **Features** the source supplies per event (eye-tracking measures), NaN where absent.
//! - A [`DatasetCard`] stating what the dataset is and what the source already did to it, and the [`Capability`]
//!   list computed from the contents, which experiment recipes are checked against before anything runs.
//!
//! The layout (see [`layout`]) is plain NPY and JSON, so `NumPy`, Polars or any language maps it without this crate.
//! Lossless, format-faithful parses of a source format stay with that dataset's adapter (`the-data`); the IR is their
//! common projection.
//!
//! ```
//! use the_ir::{
//!   Channel, ChannelKind, Event, EventKind, Frame, Level, Montage, PositionsProvenance, Provenance, Recording,
//!   RecordingId, RecordingWriter, SignalForm, StreamKind, Unit,
//! };
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let dir = tempfile::tempdir()?;
//! let id = RecordingId::new("demo", "S01", "reading");
//! let provenance = Provenance::new("the_data::demo", 1, "S01.mat");
//! let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
//!
//! // Two electrodes with positions from the cap's template, in head coordinates.
//! let channels = ["Cz", "Pz"]
//!   .map(|name| Channel::new(name, ChannelKind::Eeg, Unit::Microvolt).at([0.0, 0.0, 0.1]))
//!   .into();
//! let montage =
//!   Montage::new("two", channels).positioned(Frame::HeadMetres, PositionsProvenance::Template, "made up");
//!
//! let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "declared", montage)?;
//! let span = writer.append_span(eeg, &[0.0; 2 * 100], None)?;
//! let text = writer.text(Level::Sentence, "The cat sat.")?;
//! let sentence = writer.add_event(Event { text: Some(text), ..Event::new(EventKind::Sentence) })?;
//! writer.add_extent(sentence, eeg, span, 0, 100)?;
//! writer.finish()?;
//!
//! let recording = Recording::open(dir.path())?;
//! let extent = recording.extents()?[0];
//! assert_eq!(recording.extent_samples(&extent)?.len(), 2 * 100);
//! # Ok(())
//! # }
//! ```

mod card;
mod coded;
mod dataset;
mod error;
mod json;
pub mod layout;
pub mod montage;
mod recording;
mod tables;
#[cfg(feature = "testing")]
pub mod testing;
mod text;

pub use card::{Access, DatasetCard, Modality, Paradigm};
pub use dataset::{
  Capability, Dataset, DatasetBuilder, DatasetIndex, RecordingEntry, RecordingScan, Requirement, StreamSummary,
  dataset_pin,
};
pub use error::IrError;
pub use layout::{EventKind, IR_VERSION, Role, SignalForm, StreamKind, Timing};
pub use montage::{Channel, ChannelKind, ChannelStatus, Frame, Montage, PositionsProvenance, Unit};
pub use recording::{
  Event, EventId, FeatureSpec, Omission, PartId, Provenance, Recording, RecordingCounts, RecordingId, RecordingMeta,
  RecordingWriter, SpanId, SpanWriter, Stream, StreamId, StreamMeta,
};
pub use text::{ContentId, Level, TextTable, normalize};

use the_store::CrateStatus;

/// This crate's status: its phase, whether that phase's gate has passed, and a one-line summary.
pub const STATUS: CrateStatus = CrateStatus {
  name: "the-ir",
  phase: 1,
  built: true,
  summary: "Dataset-agnostic IR: streams, spans, events, extents, features, texts by content id, capabilities",
};
