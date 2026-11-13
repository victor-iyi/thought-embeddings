//! Stimulus text, identified by content: the same sentence read by twelve people, or in two datasets, is one id.
//!
//! A text unit is a [`Level`] and a [`normalize`]d string; its [`ContentId`] hashes both, so ids agree across
//! recordings, datasets and machines without any shared registry. A [`TextTable`] holds the distinct units of a
//! recording or a dataset and refuses an id that would name two texts.
//!
//! ```
//! use the_ir::{ContentId, Level, TextTable};
//!
//! # fn main() -> Result<(), the_ir::IrError> {
//! let mut table = TextTable::new();
//! let id = table.insert(Level::Sentence, "  The cat\nsat. ")?;
//! assert_eq!(id, ContentId::of(Level::Sentence, "The cat sat."));
//! assert_eq!(table.get(id), Some((Level::Sentence, "The cat sat.")));
//! # Ok(())
//! # }
//! ```

mod content;
mod level;
mod table;

pub use content::{ContentId, normalize};
pub use level::Level;
pub use table::TextTable;
