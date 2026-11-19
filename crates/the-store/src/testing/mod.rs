//! What tests share: the read log (behind the `testing` feature), and the helpers of this crate's own unit tests.

#[cfg(test)]
mod helpers;
pub mod reads;

#[cfg(test)]
pub(crate) use helpers::{TestResult, bytes};
