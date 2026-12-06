//! Derives a frame's per-epoch values in one parallel pass, and the key that names the frame.

use std::sync::Arc;

use rayon::prelude::*;
use the_ir::layout::{NO_TEXT, event_text};
use the_store::{Cancel, Key, Recipe, Store, producer};

use super::{FRAME_VERSION, Folded, Frame, Source, UNSET};
use crate::epochs::{Epochs, epoch};
use crate::signal::Signal;
use crate::table::at;

impl Frame {
  /// The frame over `sources`, its per-epoch values derived on all cores.
  pub(super) fn derive(
    store: Store,
    epochs: Epochs,
    signal: Signal,
    channels: Vec<String>,
    rate_hz: f64,
    subjects: Vec<String>,
    sources: Vec<Source>,
  ) -> Self {
    let tables = epochs.tables();
    let positions = tables.ranges().len();

    let mut source_at = vec![UNSET; positions];

    for (index, source) in sources.iter().enumerate() {
      source_at[source.position] = u32::try_from(index).unwrap_or(UNSET);
    }

    // Each source's event texts, fetched once; a recording whose table does not read has none.
    let texts: Vec<&[[u64; event_text::WIDTH]]> = sources
      .iter()
      .map(|source| source.recording.event_texts().unwrap_or(&[]))
      .collect();

    let (segments, rows) = (tables.segments(), tables.epochs());

    let derived: Vec<(u32, u32, [u64; event_text::WIDTH])> = rows
      .par_iter()
      .map(|row| {
        let index = source_at.get(at(row[epoch::RECORDING])).copied().unwrap_or(UNSET);
        let Some(source) = sources.get(index as usize) else {
          return (UNSET, 0, [NO_TEXT; event_text::WIDTH]);
        };

        let first = at(row[epoch::FIRST]);

        let length: usize = segments[first..first + at(row[epoch::COUNT])]
          .iter()
          .map(|segment| source.len(segment).unwrap_or(0))
          .sum();

        let text = texts[index as usize]
          .get(at(row[epoch::GROUP]))
          .copied()
          .unwrap_or([NO_TEXT; event_text::WIDTH]);

        (index, u32::try_from(length).unwrap_or(u32::MAX), text)
      })
      .collect();

    let source_of: Arc<[u32]> = derived.iter().map(|d| d.0).collect();
    let lengths: Arc<[u32]> = derived.iter().map(|d| d.1).collect();
    let texts: Arc<[u64]> = derived.iter().map(|d| d.2[event_text::TEXT]).collect();
    let words: Arc<[u64]> = derived.iter().map(|d| d.2[event_text::WORD]).collect();

    let all: Arc<[u32]> = (0..source_of.len())
      .into_par_iter()
      .filter(|&row| source_of[row] != UNSET)
      .map(|row| u32::try_from(row).unwrap_or(UNSET))
      .collect::<Vec<_>>()
      .into();

    let resampled: Vec<Key> = sources
      .iter()
      .filter_map(|source| source.resampled.as_ref().map(|r| r.key()))
      .collect();

    let mut frame = Self {
      id: epochs.key(),
      base: epochs.key(),
      store,
      epochs,
      signal,
      channels,
      rate_hz,
      subjects,
      sources: sources.into(),
      resampled,
      source_of,
      lengths,
      texts,
      words,
      all,
      fold: None,
      cancel: Cancel::new(),
    };

    frame.id = frame.identity();
    frame.base = frame.id;

    frame
  }

  /// The key naming everything the frame was derived from: the dataset, the epochs, the signal, the selected
  /// recordings, the resampled artifacts and the fold.
  pub(super) fn identity(&self) -> Key {
    let positions: Vec<usize> = self.sources.iter().map(|source| source.position).collect();
    let fold = self.fold.as_ref().map(Folded::identity);

    let mut recipe = Recipe::new("view.frame", producer!("the-view/frame", FRAME_VERSION))
      .input(self.epochs.dataset())
      .input(self.epochs.key())
      .inputs(self.resampled.iter().copied());

    if let Some((masks, splits, _)) = fold {
      recipe = recipe.input(masks).input(splits);
    }

    // The parameters are a signal (finite rates only, checked when the frame was made), positions and a fold.
    recipe
      .params(&(&self.signal, positions, fold.map(|(_, _, index)| index)))
      .map_or(self.epochs.key(), |recipe| recipe.key())
  }
}
