//! The packed side table, chunks packed on the worker, the hold, and the thread every upload runs on.
//!
//! # Examples
//!
//! ```text
//! cargo test -p the-train --lib feed::tests
//! ```

mod chunks;
mod hold;
mod reference;
mod side;
mod support;
mod thread;
mod windowed;
