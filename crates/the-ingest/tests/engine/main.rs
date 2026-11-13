//! The engine run on a dataset that names no real one: the library's demo (`the_ingest::testing`), a folder of CSV
//! files, built from local files or fetched from a local HTTP server.
//!
//! What the tests promise: every source byte is read once, every stage is cached, a rerun does nothing, a download
//! resumes and is checked against its published checksum, and a parity check records what it found.

#![expect(clippy::unwrap_used, reason = "tests fail loudly on any unexpected error")]

mod adapters;
mod build;
mod fetch;
mod sources;
mod support;
mod verify;
