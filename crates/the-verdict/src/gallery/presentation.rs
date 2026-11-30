//! [`Presentation`]: whether a reader gallery's queries meet their positives at their own presentation place, which
//! makes every number on it stimulus-and-position-locked.

use std::fmt;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::Gallery;

/// What the presentation order of a reader gallery's scored queries allows a number to mean.
///
/// A query is position-locked when its own presentation place ([`Gallery::query_place`]: task and position) holds at
/// least one of its positives and none of its other candidates: a scorer that knows only presentation position
/// ranks a positive first for it, so a score there cannot tell stimulus-locked from position-locked information.
/// When every subject saw the stimuli in one order, every query is locked.
///
/// # Examples
///
/// ```
/// use the_verdict::{Gallery, GallerySpec, Presentation, ReadingColumns, Readings};
///
/// // Two subjects saw texts 1 and 2 in one order.
/// let readings = Readings::new(ReadingColumns {
///   subjects: vec!["A".into(), "B".into()],
///   tasks: vec!["read".into()],
///   subject: vec![0, 0, 1, 1],
///   task: vec![0; 4],
///   stimulus: vec![1, 2, 1, 2],
///   length: vec![3, 5, 3, 5],
///   recording: None,
/// })?
/// .with_positions(vec![0, 1, 0, 1])?;
/// let gallery = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &readings.rows_of(0), &readings.all_rows())?;
///
/// let presentation = gallery.presentation(&[0, 1]);
///
/// assert_eq!(presentation, Some(Presentation::Locked { queries: 2 }));
/// assert!(presentation.is_some_and(Presentation::is_locked));
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "order", rename_all = "snake_case")]
pub enum Presentation {
  /// No scored query has a known presentation place: the source records no order.
  Unrecorded,
  /// Every scored query is position-locked: the number is stimulus-and-position-locked.
  #[serde(rename = "stimulus_and_position_locked")]
  Locked {
    /// The scored queries.
    queries: usize,
  },
  /// Some scored queries, perhaps none, are position-locked.
  Partial {
    /// The position-locked queries.
    locked: usize,
    /// The scored queries.
    queries: usize,
  },
}

impl Presentation {
  /// Whether every scored query is position-locked.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::Presentation;
  ///
  /// assert!(Presentation::Locked { queries: 3 }.is_locked());
  /// assert!(!Presentation::Partial { locked: 2, queries: 3 }.is_locked());
  /// ```
  #[must_use]
  pub const fn is_locked(self) -> bool {
    matches!(self, Self::Locked { .. })
  }
}

impl fmt::Display for Presentation {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Unrecorded => f.write_str("presentation order: not recorded"),
      Self::Locked { queries } => write!(
        f,
        "presentation order: STIMULUS-AND-POSITION-LOCKED (each of the {queries} queries meets a positive, and no \
         other candidate, at its own presentation place: position alone ranks a positive first)"
      ),
      Self::Partial { locked, queries } => write!(
        f,
        "presentation order: {locked} of {queries} queries meet a positive, and no other candidate, at their own \
         presentation place"
      ),
    }
  }
}

impl Gallery {
  /// What the presentation order of the scored queries `queries` (gallery query indexes, as
  /// [`Ranking::queries`](crate::Ranking::queries) holds them) allows; `None` on a text gallery, whose candidates
  /// were never presented in an order.
  ///
  /// Each query lists its candidates as [`Gallery::candidates`] does; the queries are split over the caller's pool
  /// and the count does not depend on the thread count.
  ///
  /// # Panics
  ///
  /// When an index of `queries` is not below [`Gallery::query_count`].
  ///
  /// # Examples
  ///
  /// See [`Presentation`].
  #[must_use]
  pub fn presentation(&self, queries: &[u32]) -> Option<Presentation> {
    if self.spec.is_text() {
      return None;
    }

    let known = queries.iter().any(|&query| self.query_place(query as usize).is_some());

    if !known {
      return Some(Presentation::Unrecorded);
    }

    let locked: usize = queries
      .par_iter()
      .map(|&query| usize::from(self.is_locked(query as usize)))
      .sum();

    Some(if locked == queries.len() {
      Presentation::Locked { queries: queries.len() }
    } else {
      Presentation::Partial {
        locked,
        queries: queries.len(),
      }
    })
  }

  /// Whether query `query`'s own place holds one of its positives and none of its other candidates.
  ///
  /// It walks the universe once, with the test [`Gallery::candidates`] makes, and allocates nothing: an entry at
  /// another place is passed over before the subject and length bin are read.
  fn is_locked(&self, query: usize) -> bool {
    let Some(own) = self.query_place(query) else {
      return false;
    };

    let spec = self.spec;
    let bin = spec.length_bin(self.queries.length[query]);

    // A banded query of unknown length has no bin, so no candidate.
    if spec.band().is_some() && bin.is_none() {
      return false;
    }

    let subject = self.queries.subject[query];
    let universe = &self.universe;
    let mut positive_here = false;

    for index in 0..universe.rows.len() {
      // `own` is known, so an unknown place never equals it.
      let here = universe.place[index] == own;
      let candidate = here
        && universe.subject[index] != subject
        && (spec.band().is_none() || spec.length_bin(universe.length[index]) == bin);

      if !candidate {
        continue;
      }

      if !self.is_positive(query, index) {
        return false;
      }

      positive_here = true;
    }

    positive_here
  }
}
