//! Stand-ins for tests, doctests and examples (feature `testing`): a demo dataset that names no real one, and a
//! local HTTP server that answers as a test tells it to.
//!
//! - [`Demo`] is the smallest adapter that lowers something: a folder of `<subject>.csv` files, each line one
//!   sentence and the samples recorded over it. [`lower_text`] is its lowering, for adapters built on top of it.
//! - [`CheckedDemo`] is the demo with a native parse and an independent check of it: what a parity check needs.
//! - [`Server`] answers HTTP on localhost with whatever its handler returns ([`Reply`]) and remembers every request
//!   ([`Seen`]). It can delay its replies, go silent, keep connections alive, and count requests, connections, body
//!   bytes and replies in flight ([`Counts`]). [`sha256`] gives the checksum a host would publish for a file.
//!
//! A normal build holds none of this. A crate that wants it asks for the feature in its dev-dependencies:
//! `the-ingest = { workspace = true, features = ["testing"] }`.
//!
//! Each item's own example shows it at work. The example of the [`fetch`](mod@crate::fetch) module uses the server
//! and the demo together; those of [`build`](crate::build) and [`verify`](crate::verify) build and check the demo.

mod checked;
mod demo;
mod server;

pub use checked::CheckedDemo;
pub use demo::{Demo, lower_text};
pub use server::{Counts, Reply, Seen, Server, Wait, sha256};

#[cfg(test)]
mod tests;
