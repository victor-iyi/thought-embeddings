//! The JSON API's promises, one module per area: what is sourced and sent byte for byte, series and their lost work,
//! the tier's claims and plans finished on it, device readings, and the store's own pages.

#[path = "../support/mod.rs"]
mod support;

mod claims;
mod data;
mod peek;
mod probe;
mod series;
mod sourcing;
mod space;
mod store;
