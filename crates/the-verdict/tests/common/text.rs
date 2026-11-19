//! A text case: readings whose features carry their text's vector, for the floors that map features to texts.

use the_verdict::{Embeddings, Readings, Stream, TextVectors, VerdictError};

/// Three subjects read eight texts; each reading's features are its text's vector plus a little noise, and the text
/// vectors are four-dimensional.
pub struct TextCase {
  /// The readings.
  pub readings: Readings,
  /// The features, one row per reading.
  pub features: Embeddings,
  /// The texts.
  pub texts: TextVectors,
}

/// A [`TextCase`] whose features carry the text with noise of width `noise`.
pub fn text_case(noise: f64) -> Result<TextCase, VerdictError> {
  let cohort = super::reading_cohort(3, 8, 0.0)?;
  let ids: Vec<u64> = (1_000..1_008).collect();
  let mut draw = Stream::new(5, 0);
  let vectors: Vec<f64> = (0..ids.len() * 4).map(|_| draw.unit() - 0.5).collect();
  let texts = TextVectors {
    ids: ids.clone(),
    vectors: Embeddings::new(vectors, 4)?,
  };

  let readings = cohort.readings;
  let mut jitter = Stream::new(5, 1);
  let features: Vec<f64> = (0..readings.len())
    .flat_map(|row| {
      let at = ids.iter().position(|&id| id == readings.stimulus(row)).unwrap_or(0);

      texts.vectors.row(at).to_vec()
    })
    .map(|value| value + noise * (jitter.unit() - 0.5))
    .collect();

  Ok(TextCase {
    readings,
    features: Embeddings::new(features, 4)?,
    texts,
  })
}
