//! # the-lens
//!
//! Walks one reading through a checkpoint and reports, as JSON, the word and channel saliency, the encoder's
//! attention and the latency profile. Every description of the checkpoint is read from the checkpoint itself.

// The crate keeps the dependency it has had since it was laid out, so its pinned closure stays as it is.
use the_store as _;
