//! Building the gallery a command line names, from readings and the queries a fold or a subject selects.

use color_eyre::eyre::{Result, eyre};
use the::verdict::{Gallery, GallerySpec, Readings};

/// The distinct stimuli of `readings`, sorted: the texts of a text gallery that has no table of its own.
pub(super) fn stimuli(readings: &Readings) -> Vec<u64> {
  let mut texts: Vec<u64> = (0..readings.len())
    .map(|row| readings.stimulus(row))
    .filter(|&stimulus| stimulus != 0)
    .collect();

  texts.sort_unstable();
  texts.dedup();

  texts
}

/// The gallery `spec` names: `queries` ranked among every reading (a reader gallery) or among `texts` (a text
/// gallery, whose lengths are the median word counts of each text's readings).
///
/// # Errors
///
/// An error when a text spec is given no texts or a row is out of range.
pub(super) fn build(
  spec: GallerySpec,
  readings: &Readings,
  queries: &[usize],
  texts: Option<&[u64]>,
) -> Result<Gallery> {
  if spec.is_text() {
    let texts = texts.ok_or_else(|| eyre!("a text gallery needs texts"))?;
    let lengths = Gallery::text_lengths(readings, texts);

    Ok(Gallery::text(spec, readings, queries, texts, &lengths)?)
  } else {
    Ok(Gallery::cross_reader(spec, readings, queries, &readings.all_rows())?)
  }
}
