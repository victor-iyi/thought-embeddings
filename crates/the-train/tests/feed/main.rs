//! Tiles hold every window once, padding is masked, resident equals stream bit for bit, both equal `pack` with the
//! fit within 1e-6 after `FitOp`, buffers stop growing, a long window is refused and counted, a held-out row is
//! refused, the fixed-window layout holds one window per word slot, and host masks equal device masks. A feed reads
//! an arena handed in only when it is its source's; a worker's pool of arenas builds one per fold once, shares it,
//! never holds more than its bound, and lets an arena go once nothing holds it.

#![expect(
  clippy::result_large_err,
  reason = "the pool's lease returns the crate's `TrainError`, and the tests hand it from thread to thread as it is"
)]

mod arenas;
mod fit;
mod layout;
mod memory;
mod refusals;
mod stem;
mod support;
