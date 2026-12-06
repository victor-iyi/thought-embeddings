//! # the-nn
//!
//! The models, defined on Burn. A device selects the backend, not a type parameter.
//!
//! - The thought encoder: a per-sample NaN mask, a spherical-harmonic electrode basis, a stride-4 temporal stem, a
//!   masked rotary temporal transformer, and a word transformer over packed indices.
//! - The windowed model: one fixed window per word slot.
//! - A native Qwen2.5-0.5B.
//! - The Telepath bridge.
//!
//! Parameter counts and FLOPs come from a closed form per module.

pub mod batch;
pub mod blocks;
pub mod config;
pub mod cost;
pub mod dropout;
pub mod encoder;
pub mod error;
pub mod harmonics;
pub mod init;
pub mod model;
pub mod onnx;
pub mod precision;
pub mod weights;
pub mod windowed;
