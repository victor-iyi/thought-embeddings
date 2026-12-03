//! A bounded look inside one file of an artifact: an `.npy` array's type, shape, first rows and summary, or the head
//! of a text file. Only a path the artifact's manifest lists is read, and only from the local store: a peek never
//! fetches, and never passes over more than a bounded sample of a large array.

use std::io::Read;

use serde_json::json;
use the_store::{Dtype, Key, Npy};

use super::{ApiError, ok, required};
use crate::error::DashError;
use crate::http::Shared;
use crate::http::request::Request;
use crate::http::response::Response;

/// The most rows of an array a peek shows.
pub(crate) const MAX_PEEK_ROWS: usize = 16;

/// The most values of one row a peek shows.
pub(crate) const MAX_PEEK_COLUMNS: usize = 32;

// A million values summarise any array to well within a histogram bin and read in a few milliseconds when mapped.
/// The most values a peek's summary and histogram read, evenly strided over the array.
pub(crate) const MAX_PEEK_SAMPLE: usize = 1 << 20;

/// The most bytes of a text file a peek sends.
pub(crate) const MAX_PEEK_BYTES: usize = 64 << 10;

/// The bins of a peek's histogram.
pub(crate) const HISTOGRAM_BINS: usize = 64;

/// The file extensions a peek reads as text.
const TEXT: [&str; 6] = ["json", "toml", "txt", "csv", "md", "jsonl"];

/// `GET /api/artifacts/{key}/peek?path`: a bounded look at one file the artifact lists.
///
/// # Examples
///
/// Crate-private: answered through `GET /api/artifacts/{key}/peek?path=values.npy`.
pub(super) fn peek(shared: &Shared, key: &str, request: &Request) -> Result<Response, DashError> {
  let store = shared.store.without_tier();
  let path = required(request, "path")?;
  let key = match key.parse::<Key>() {
    Ok(key) => key,
    Err(_) => match store.resolve(key)?.as_slice() {
      [key] => *key,
      _ => return Err(ApiError::NotFound(format!("no single artifact is known as `{key}`")).into()),
    },
  };

  let artifact = store
    .get(&key)?
    .ok_or_else(|| ApiError::NotFound(format!("artifact {key} is not in the local store")))?;

  // The manifest's own list is the only way in: no path is joined that it does not name.
  let Some(entry) = artifact.manifest.files.iter().find(|file| file.path == path) else {
    return Err(ApiError::NotFound(format!("artifact {key} lists no file `{path}`")).into());
  };

  let file = artifact.dir.join(&entry.path);
  let extension = path
    .rsplit_once('.')
    .map(|(_, extension)| extension.to_ascii_lowercase());

  match extension.as_deref() {
    Some("npy") => ok(&array(&Npy::open(&file)?, &key, path)),
    Some(extension) if TEXT.contains(&extension) => {
      let mut head = Vec::with_capacity(MAX_PEEK_BYTES.min(usize::try_from(entry.bytes).unwrap_or(usize::MAX)));
      let opened = std::fs::File::open(&file).map_err(|source| the_store::StoreError::Io {
        path: file.clone(),
        source,
      })?;
      opened
        .take(MAX_PEEK_BYTES as u64)
        .read_to_end(&mut head)
        .map_err(|source| the_store::StoreError::Io {
          path: file.clone(),
          source,
        })?;

      // Cut back to a whole character, so a truncated head is still text.
      let text = match std::str::from_utf8(&head) {
        Ok(text) => text,
        Err(error) => std::str::from_utf8(&head[..error.valid_up_to()]).unwrap_or_default(),
      };

      ok(
        &json!({ "key": key, "path": path, "kind": "text", "bytes": entry.bytes, "text": text,
        "truncated": entry.bytes > text.len() as u64 }),
      )
    }
    _ => ok(&json!({ "key": key, "path": path, "kind": "binary", "bytes": entry.bytes })),
  }
}

/// What a peek shows of an array.
fn array(npy: &Npy, key: &Key, path: &str) -> serde_json::Value {
  let (dtype, shape, data) = (npy.dtype(), npy.shape(), npy.data());
  let size = dtype.size();
  let len = data.len() / size.max(1);
  let row = usize::try_from(shape.iter().skip(1).product::<u64>())
    .unwrap_or(usize::MAX)
    .max(1);
  let value = |at: usize| read(dtype, &data[at * size..(at + 1) * size]);

  let rows: Vec<Vec<f64>> = (0..(len / row).min(MAX_PEEK_ROWS))
    .map(|r| (r * row..r * row + row.min(MAX_PEEK_COLUMNS)).map(value).collect())
    .collect();

  // An even stride over the whole array, so a summary of a large one still sees all of it.
  let stride = len.div_ceil(MAX_PEEK_SAMPLE).max(1);
  let sample: Vec<f64> = (0..len).step_by(stride).map(value).collect();
  let finite: Vec<f64> = sample.iter().copied().filter(|value| value.is_finite()).collect();
  let (lo, hi) = finite.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
    (lo.min(v), hi.max(v))
  });

  let mut counts = vec![0_u64; HISTOGRAM_BINS];

  if !finite.is_empty() {
    #[expect(clippy::cast_precision_loss, reason = "a bin count")]
    let width = (hi - lo).max(f64::MIN_POSITIVE) / HISTOGRAM_BINS as f64;

    for &v in &finite {
      #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to the bins"
      )]
      let bin = (((v - lo) / width) as usize).min(HISTOGRAM_BINS - 1);
      counts[bin] += 1;
    }
  }

  #[expect(clippy::cast_precision_loss, reason = "at most MAX_PEEK_SAMPLE values")]
  let mean = (!finite.is_empty()).then(|| finite.iter().sum::<f64>() / finite.len() as f64);
  let bounded = |value: f64| value.is_finite().then_some(value);

  json!({
    "key": key, "path": path, "kind": "npy", "dtype": dtype.descr(), "shape": shape, "values": len,
    "rows": rows, "row_values": row, "columns_shown": row.min(MAX_PEEK_COLUMNS),
    "summary": { "sampled": sample.len(), "stride": stride, "min": bounded(lo), "max": bounded(hi), "mean": mean,
      "nan": sample.iter().filter(|value| value.is_nan()).count() },
    "histogram": { "lo": bounded(lo), "hi": bounded(hi), "counts": counts },
  })
}

/// One little-endian element of `dtype` as `f64` (a `u64` or `i64` past 2^53 rounds).
#[expect(
  clippy::cast_precision_loss,
  reason = "a peek shows values, it does not compute with them"
)]
fn read(dtype: Dtype, bytes: &[u8]) -> f64 {
  let array = |n: usize| -> [u8; 8] {
    let mut out = [0; 8];
    out[..n].copy_from_slice(&bytes[..n]);
    out
  };

  match dtype {
    Dtype::F32 => f64::from(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
    Dtype::F64 => f64::from_le_bytes(array(8)),
    Dtype::U8 | Dtype::Bool => f64::from(bytes[0]),
    Dtype::I8 => f64::from(i8::from_le_bytes([bytes[0]])),
    Dtype::U16 => f64::from(u16::from_le_bytes([bytes[0], bytes[1]])),
    Dtype::I16 => f64::from(i16::from_le_bytes([bytes[0], bytes[1]])),
    Dtype::U32 => f64::from(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
    Dtype::I32 => f64::from(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
    Dtype::U64 => u64::from_le_bytes(array(8)) as f64,
    Dtype::I64 => i64::from_le_bytes(array(8)) as f64,
  }
}
