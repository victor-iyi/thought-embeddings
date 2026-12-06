//! Each reference operation against small cases worked by hand, and each counter against its closed form on random
//! shapes.

#![expect(
  clippy::excessive_precision,
  reason = "tabulated values keep every digit their table gives"
)]
#![expect(
  clippy::many_single_char_names,
  reason = "worked cases use the names of their formulas"
)]
#![expect(clippy::cast_precision_loss, reason = "test shapes and indices are far below 2^53")]

#[path = "../common/mod.rs"]
mod common;
mod counts;
mod fit_and_harmonics;
mod linear_and_conv;
mod losses;
mod norm_and_gelu;
mod rotary_and_attention;
