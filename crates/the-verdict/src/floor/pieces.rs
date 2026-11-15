//! [`PieceCounts`]: sub-word piece counts per word of each stimulus, and the signatures floors compare.

use std::collections::HashMap;
use std::fmt;

use serde::{Deserialize, Serialize};

/// Which signature of a stimulus's piece counts a floor compares.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignatureKind {
  /// The total number of pieces.
  Total,
  /// The per-word counts with their order forgotten.
  Multiset,
  /// The per-word counts in order.
  Profile,
}

impl SignatureKind {
  /// Every kind, coarsest first.
  pub const ALL: [Self; 3] = [Self::Total, Self::Multiset, Self::Profile];
}

impl fmt::Display for SignatureKind {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(match self {
      Self::Total => "total",
      Self::Multiset => "multiset",
      Self::Profile => "profile",
    })
  }
}

/// Sub-word piece counts per word, per stimulus; zero counts (padding) are dropped on insertion.
///
/// The counts come from outside (a tokeniser run in Python, say), since the tokeniser that defines them is not
/// in Rust.
///
/// # Examples
///
/// ```
/// use the_verdict::{PieceCounts, SignatureKind};
///
/// let mut pieces = PieceCounts::default();
/// pieces.insert(1, &[2, 1, 0, 0]);
/// pieces.insert(2, &[1, 2]);
///
/// assert_eq!(pieces.signature(1, SignatureKind::Total), pieces.signature(2, SignatureKind::Total));
/// assert_eq!(pieces.signature(1, SignatureKind::Multiset), pieces.signature(2, SignatureKind::Multiset));
/// assert_ne!(pieces.signature(1, SignatureKind::Profile), pieces.signature(2, SignatureKind::Profile));
/// assert_eq!(pieces.signature(3, SignatureKind::Total), None);
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PieceCounts {
  /// The non-zero per-word counts of each stimulus.
  by_stimulus: HashMap<u64, Vec<u16>>,
}

impl PieceCounts {
  /// Records the counts of `stimulus`, dropping zeros; a stimulus already recorded keeps its first counts.
  pub fn insert(&mut self, stimulus: u64, counts: &[u16]) {
    self
      .by_stimulus
      .entry(stimulus)
      .or_insert_with(|| counts.iter().copied().filter(|&count| count > 0).collect());
  }

  /// Counts from a row-major table of `width` counts per row, row `i` belonging to `stimuli[i]`; the first row of
  /// each stimulus wins and stimulus 0 is skipped.
  #[must_use]
  pub fn from_rows(stimuli: &[u64], table: &[u16], width: usize) -> Self {
    let mut pieces = Self::default();

    if width == 0 {
      return pieces;
    }

    for (&stimulus, row) in stimuli.iter().zip(table.chunks_exact(width)) {
      if stimulus != 0 {
        pieces.insert(stimulus, row);
      }
    }

    pieces
  }

  /// The number of stimuli with counts.
  #[must_use]
  pub fn len(&self) -> usize {
    self.by_stimulus.len()
  }

  /// Whether no stimulus has counts.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.by_stimulus.is_empty()
  }

  /// The non-zero per-word counts of `stimulus`.
  #[must_use]
  pub fn counts(&self, stimulus: u64) -> Option<&[u16]> {
    self.by_stimulus.get(&stimulus).map(Vec::as_slice)
  }

  /// The `kind` signature of `stimulus`, as a comparable key; `None` when it has no counts.
  #[must_use]
  pub fn signature(&self, stimulus: u64, kind: SignatureKind) -> Option<Vec<u32>> {
    let counts = self.counts(stimulus)?;

    Some(match kind {
      SignatureKind::Total => vec![counts.iter().map(|&count| u32::from(count)).sum()],
      SignatureKind::Multiset => {
        let mut sorted: Vec<u32> = counts.iter().map(|&count| u32::from(count)).collect();
        sorted.sort_unstable();

        sorted
      }
      SignatureKind::Profile => counts.iter().map(|&count| u32::from(count)).collect(),
    })
  }
}
