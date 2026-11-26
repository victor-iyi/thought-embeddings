//! The native module's submodules, one file each: what every area exports to Python, with its closed sets' aliases.

pub(crate) mod compute;
pub(crate) mod dash;
pub(crate) mod ingest;
pub(crate) mod ir;
pub(crate) mod models;
pub(crate) mod nn;
pub(crate) mod runs;
pub(crate) mod store;
pub(crate) mod text;
pub(crate) mod train;
pub(crate) mod verdict;
pub(crate) mod view;
pub(crate) mod weights;
pub(crate) mod zuco;
