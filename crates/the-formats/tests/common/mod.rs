//! Helpers every test binary of this crate shares: fixtures, the golden tensors, and byte mutations.
#![allow(
  dead_code,
  reason = "compiled into every test binary, each of which uses only some of the helpers"
)]

use std::path::PathBuf;

use proptest::prelude::*;
use proptest::sample::Index;
use proptest::test_runner::TestCaseError;
use the_formats::{Dtype, FormatsError, TensorView};

/// What a test returns, so a failure is an error rather than a panic.
pub type TestResult = Result<(), Box<dyn std::error::Error>>;

/// One golden tensor: its name, type and shape.
pub type Case = (&'static str, Dtype, Vec<u64>);

/// The error of `result`, or a failure when it succeeded.
pub fn refused<T>(result: Result<T, FormatsError>) -> Result<FormatsError, String> {
  match result {
    Ok(_) => Err("succeeded where an error was expected".into()),
    Err(error) => Ok(error),
  }
}

/// The path of the fixture `name`.
pub fn fixture_path(name: &str) -> PathBuf {
  PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    .join("tests/fixtures")
    .join(name)
}

/// The bytes of the fixture `name`.
pub fn fixture(name: &str) -> std::io::Result<Vec<u8>> {
  std::fs::read(fixture_path(name))
}

/// The bytes of the fixture `name`, for a property test.
pub fn fixture_case(name: &str) -> Result<Vec<u8>, TestCaseError> {
  fixture(name).map_err(|error| TestCaseError::fail(format!("{name}: {error}")))
}

/// The tensors of `rust_state.pt`: every dtype, a scalar, an empty tensor and a large one, in that order.
pub fn golden_tensors() -> (Vec<Case>, Vec<Vec<u8>>) {
  let cases = vec![
    ("f32_2d", Dtype::F32, vec![7, 5]),
    ("f64_1d", Dtype::F64, vec![9]),
    ("f16_3d", Dtype::F16, vec![2, 3, 4]),
    ("bf16_2d", Dtype::Bf16, vec![4, 4]),
    ("i64_1d", Dtype::I64, vec![6]),
    ("i32_2d", Dtype::I32, vec![3, 3]),
    ("i16_1d", Dtype::I16, vec![5]),
    ("i8_1d", Dtype::I8, vec![11]),
    ("u8_2d", Dtype::U8, vec![2, 8]),
    ("bool_1d", Dtype::Bool, vec![13]),
    ("f32_scalar", Dtype::F32, vec![]),
    ("f32_empty", Dtype::F32, vec![0, 4]),
    ("f32_big", Dtype::F32, vec![300, 301]),
  ];
  let datas = cases
    .iter()
    .zip(1..)
    .map(|((_, dtype, shape), seed)| pattern(*dtype, shape.iter().product(), seed))
    .collect();

  (cases, datas)
}

/// Views of `cases` over `datas`.
pub fn views<'a>(cases: &'a [Case], datas: &'a [Vec<u8>]) -> Vec<TensorView<'a>> {
  cases
    .iter()
    .zip(datas)
    .map(|((name, dtype, shape), bytes)| TensorView {
      name,
      dtype: *dtype,
      shape,
      bytes,
    })
    .collect()
}

/// Deterministic bytes for `count` elements of `dtype`: xorshift values, and float edge values first for `f32`.
fn pattern(dtype: Dtype, count: u64, seed: u32) -> Vec<u8> {
  let mut state = seed.wrapping_mul(2_654_435_761) | 1;
  let mut next = || {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    state
  };

  let specials = [
    f32::NAN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    -0.0,
    f32::MIN_POSITIVE / 4.0,
    f32::MAX,
  ];
  let mut bytes = Vec::new();
  for index in 0..count {
    let random = next();
    match dtype {
      Dtype::F32 => {
        let value = usize::try_from(index).ok().and_then(|at| specials.get(at)).copied();
        bytes.extend_from_slice(&value.unwrap_or_else(|| f32::from_bits(random)).to_le_bytes());
      }
      Dtype::F64 => bytes.extend_from_slice(&((u64::from(random) << 32) | u64::from(next())).to_le_bytes()),
      Dtype::F16 | Dtype::Bf16 | Dtype::I16 => bytes.extend_from_slice(&random.to_le_bytes()[..2]),
      Dtype::I64 => bytes.extend_from_slice(&((i64::from(random) << 31) ^ i64::from(next())).to_le_bytes()),
      Dtype::I32 => bytes.extend_from_slice(&random.to_le_bytes()),
      Dtype::I8 | Dtype::U8 => bytes.push(random.to_le_bytes()[0]),
      Dtype::Bool => bytes.push(u8::from(random & 1 == 1)),
    }
  }

  bytes
}

/// A damage done to a file: bit flips (half of them in the first 256 bytes, where headers are) and a truncation.
#[derive(Clone, Debug)]
pub struct Edit {
  /// Where to cut the file, if anywhere.
  cut: Option<Index>,
  /// Bits to flip: where, whether within the first 256 bytes, and which bit.
  flips: Vec<(Index, bool, u8)>,
}

/// Edits with up to eight flips, truncating half the time.
pub fn edits() -> impl Strategy<Value = Edit> {
  (
    proptest::option::of(any::<Index>()),
    proptest::collection::vec((any::<Index>(), any::<bool>(), 0_u8..8), 0..8),
  )
    .prop_map(|(cut, flips)| Edit { cut, flips })
}

/// `bytes` with `edit` applied.
pub fn mutate(bytes: &[u8], edit: &Edit) -> Vec<u8> {
  let mut out = bytes.to_vec();
  if out.is_empty() {
    return out;
  }

  for (at, head, bit) in &edit.flips {
    let span = if *head { out.len().min(256) } else { out.len() };
    let at = at.index(span);
    out[at] ^= 1 << bit;
  }

  if let Some(cut) = &edit.cut {
    out.truncate(cut.index(out.len()));
  }

  out
}
