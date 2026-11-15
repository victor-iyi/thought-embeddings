//! The adapters the engine is tested with beside the library's own (`the_ingest::testing`: the demo dataset of
//! `<subject>.csv` files, plain and with a native parse and a parity check): variants of the demo that group their
//! native artifact, read two files per unit, or disturb their own run.

mod checked;
mod demo;
mod grouped;
mod sourced;

pub(super) use checked::Halting;
pub(super) use demo::{A, B, Doubled, local};
pub(super) use grouped::Grouped;
pub(super) use sourced::{Paired, Rewriting};
