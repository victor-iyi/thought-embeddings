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
//! - **Extents** placing an event in a stream's samples; an event may have one per stream (EEG and gaze).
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
//!   Channel, ChannelKind, ChannelStatus, Event, EventKind, Frame, Level, Montage, Provenance, Recording, RecordingId,
//!   PositionsProvenance, RecordingWriter, SignalForm, StreamKind, Unit,
//! };
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let dir = tempfile::tempdir()?;
//! let id = RecordingId {
//!   dataset: "demo".into(),
//!   subject: "S01".into(),
//!   session: None,
//!   task: "reading".into(),
//!   run: None,
//!   aggregate: false,
//! };
//! let provenance = Provenance {
//!   adapter: "doc".into(),
//!   adapter_version: 1,
//!   source: "demo".into(),
//!   omissions: vec![],
//!   notes: vec![],
//! };
//! let mut writer = RecordingWriter::create(dir.path(), id, SignalForm::Continuous, provenance, vec![])?;
//! let montage = Montage {
//!   name: "two".into(),
//!   frame: Some(Frame::HeadMetres),
//!   provenance: Some(PositionsProvenance::Template),
//!   positions_source: "made up".into(),
//!   reference: Some("Cz".into()),
//!   channels: ["Cz", "Pz"]
//!     .map(|name| Channel {
//!       name: name.into(),
//!       kind: ChannelKind::Eeg,
//!       unit: Unit::Microvolt,
//!       position: Some([0.0, 0.0, 0.1]),
//!       orientation: None,
//!       status: ChannelStatus::Good,
//!     })
//!     .into(),
//! };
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
mod dataset;
mod error;
pub mod layout;
pub mod montage;
mod recording;
mod text;

pub use card::{Access, DatasetCard, Modality, Paradigm};
pub use dataset::{
  Capability, Dataset, DatasetBuilder, DatasetIndex, RecordingEntry, Requirement, StreamSummary, dataset_pin,
};
pub use error::IrError;
pub use layout::{EventKind, IR_VERSION, Role, SignalForm, StreamKind, Timing};
pub use montage::{Channel, ChannelKind, ChannelStatus, Frame, Montage, PositionsProvenance, Unit};
pub use recording::{
  Event, EventId, FeatureSpec, Omission, PartId, Provenance, Recording, RecordingCounts, RecordingId, RecordingMeta,
  RecordingWriter, SpanId, Stream, StreamId, StreamMeta,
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
