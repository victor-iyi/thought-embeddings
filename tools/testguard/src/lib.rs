//! testguard: a memory-aware, budgeted, cached runner for the workspace's test binaries.
//!
//! It builds the tests once with cargo, then runs each test executable through a measuring child that reports the
//! binary's peak memory and wall time. Binaries run side by side while their memory budgets fit the machine (or
//! container), a binary over its budget fails the run, and a binary that passed is skipped while nothing it could read
//! has changed. Unix only, like the rest of the workspace's CI.

pub mod budgets;
pub mod cache;
pub mod discover;
pub mod error;
pub mod examples;
pub mod fsio;
pub mod measure;
pub mod memory;
pub mod report;
pub mod run;
pub mod schedule;

pub use error::GuardError;
