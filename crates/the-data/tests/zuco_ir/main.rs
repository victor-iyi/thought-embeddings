//! ZuCo lowered into THE-IR, on a synthetic two-subject corpus built with the MAT test writers.
//!
//! The corpus runs through the engine (`the_ingest::build`) with the ZuCo 1.0 adapter (MAT v5, single) and with the
//! ZuCo 2.0 adapter (MAT v7.3, double). Every sample, text and measure is then read back against the values the
//! native reader gives for the source file: single samples bit for bit, double ones as their nearest single.

#![expect(clippy::unwrap_used, reason = "tests fail loudly on any unexpected error")]

mod corpus;
mod omissions;
mod readback;
mod rebuild;
mod source;
#[path = "../synthetic/mod.rs"]
mod synthetic;
mod verdict;
