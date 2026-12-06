//! # the-telepath
//!
//! Decodes thought embeddings to text. A frozen language model does the writing, steered by a small trained bridge.
//!
//! - Rescoring with PMI and a shared prefix cache is the powered readout.
//! - Free generation runs against eight controls, through the identical decode path. It is reported beside the bit
//!   budget.

// The crate keeps the dependencies it has had since it was laid out, so its pinned closure stays as it is.
use the_nn as _;
use the_store as _;
use the_verdict as _;
