//! A dataset in the IR: its card, every recording's key, the merged texts, and what the data can be used for.
//!
//! A [`DatasetBuilder`] reads each lowered [`Recording`](crate::Recording) once and computes the dataset's
//! [`Capability`] list from what the tables hold; experiments state [`Requirement`]s against that list before anything
//! runs.
//!
//! ```
//! use the_ir::{Capability, Requirement};
//!
//! # fn main() -> Result<(), the_ir::IrError> {
//! let requirement = Requirement::parse("neural.fixation|neural.word_onset")?;
//! assert!(requirement.met_by(&[Capability::NeuralWordOnset]));
//! assert!(!requirement.met_by(&[Capability::NeuralSentence]));
//! # Ok(())
//! # }
//! ```

mod builder;
mod capability;
mod index;
mod reader;

pub use builder::{DatasetBuilder, RecordingScan};
pub use capability::{AnyOf, Capability, Requirement};
pub use index::{DatasetIndex, RecordingEntry, StreamSummary};
pub use reader::{Dataset, dataset_pin};
