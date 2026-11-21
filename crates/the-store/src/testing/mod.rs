//! What tests share: the read log and the counting slow tier (behind the `testing` feature), and the helpers of this
//! crate's own unit tests.

#[cfg(test)]
mod helpers;
pub mod reads;
pub mod tier;

#[cfg(test)]
pub(crate) use helpers::{TestResult, bytes};
