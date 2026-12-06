//! [`CutSums`]: a ranking's hits at the bits cuts, summed per held-out subject in query order, which is all a bits
//! bound reads; the per-query columns stay at the metrics' cut-offs.

use serde::{Deserialize, Serialize};

use crate::{BITS_CUTS, Gallery};

/// The cut-offs one ranking pass ranks at: `ks`, and with `sums` every cut of [`BITS_CUTS`] below the gallery's
/// universe (a query's candidates never outnumber it), rising and without repeats; just `ks` without `sums`.
pub(super) fn pass_cuts(ks: &[u32], universe: usize, sums: bool) -> Vec<u32> {
  if !sums {
    return ks.to_vec();
  }

  let below = |cut: &&u32| usize::try_from(**cut).is_ok_and(|cut| cut < universe);
  let mut cuts: Vec<u32> = ks.iter().chain(BITS_CUTS.iter().filter(below)).copied().collect();

  cuts.sort_unstable();
  cuts.dedup();

  cuts
}

/// A ranking's hits at the bits cuts, summed per held-out subject: what [`scorecard`](crate::scorecard()) reads for
/// its bits bound, in a few numbers per subject instead of a column per cut.
///
/// Every sum adds the scored queries in query order, the order a per-query column would be summed in, so a bound
/// read from these sums is the bound of the columns, bit for bit.
///
/// # Examples
///
/// ```
/// use the_store::Cancel;
/// use the_verdict::{Gallery, GallerySpec, Precomputed, ReadingColumns, Readings, rank, rank_for_card};
///
/// // A and B read texts 7 and 8; each subject's queries are ranked against the other's readings.
/// let readings = Readings::new(ReadingColumns {
///   subjects: vec!["A".into(), "B".into()],
///   tasks: vec!["read".into()],
///   subject: vec![0, 0, 1, 1],
///   task: vec![0; 4],
///   stimulus: vec![7, 8, 7, 8],
///   length: vec![0; 4],
///   recording: None,
/// })?;
/// let gallery = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &readings.all_rows(), &readings.all_rows())?;
/// let scores = Precomputed::new(vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], 4)?;
///
/// let card = rank_for_card(&gallery, &scores, &Cancel::new())?;
/// let sums = card.sums.as_ref().ok_or("a card's ranking holds its sums")?;
///
/// assert_eq!(sums.cuts, vec![1], "the only cut below a universe of 4");
/// assert_eq!((sums.subjects.as_slice(), sums.sizes.as_slice()), ([0, 1].as_slice(), [2, 2].as_slice()));
/// assert_eq!(sums.hits, vec![vec![2.0, 2.0]], "every query ranks its positive first");
/// assert!(rank(&gallery, &scores, &[1], &Cancel::new())?.sums.is_none(), "a plain ranking sums nothing");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CutSums {
  /// The cuts summed: every cut of [`BITS_CUTS`] below the gallery's universe, rising.
  pub cuts: Vec<u32>,
  /// The subject of each cluster ([`Readings::subject`](crate::Readings::subject)), rising; only subjects with a
  /// scored query.
  pub subjects: Vec<u32>,
  /// The scored queries of each cluster.
  pub sizes: Vec<u32>,
  /// Per cut, per cluster, the sum of its queries' hit probabilities.
  pub hits: Vec<Vec<f64>>,
  /// Per cut, per cluster, the sum of its queries' chance hit probabilities.
  pub chance: Vec<Vec<f64>>,
  /// Per cut, the sum over every scored query.
  pub pooled: Vec<f64>,
}

/// [`CutSums`] being filled, one scored query at a time in query order.
pub(super) struct Summer {
  /// Where each summed cut sits among the pass's cuts.
  at: Vec<usize>,
  /// Each subject's cluster, by subject; `usize::MAX` for a subject with no query.
  cluster: Vec<usize>,
  /// The sums so far, over every query subject (empty clusters are dropped at the end).
  sums: CutSums,
}

impl Summer {
  /// A summer of the bits cuts among `cuts` (the pass's cut-offs), over the query subjects of `gallery`.
  pub(super) fn new(gallery: &Gallery, cuts: &[u32], universe: usize) -> Self {
    let summed = pass_cuts(&[], universe, true);
    let at = summed
      .iter()
      .filter_map(|cut| cuts.iter().position(|k| k == cut))
      .collect();
    let subjects = gallery.query_subjects();
    let mut cluster = vec![usize::MAX; subjects.last().map_or(0, |&last| last as usize + 1)];

    for (index, &subject) in subjects.iter().enumerate() {
      cluster[subject as usize] = index;
    }

    let width = subjects.len();

    Self {
      at,
      cluster,
      sums: CutSums {
        hits: vec![vec![0.0; width]; summed.len()],
        chance: vec![vec![0.0; width]; summed.len()],
        pooled: vec![0.0; summed.len()],
        sizes: vec![0; width],
        cuts: summed,
        subjects,
      },
    }
  }

  /// Adds one scored query of `subject`, with its hits and chance hits at the pass's cuts.
  pub(super) fn add(&mut self, subject: u32, hits: &[f64], chance: &[f64]) {
    let Some(&cluster) = self.cluster.get(subject as usize) else {
      return;
    };

    self.sums.sizes[cluster] += 1;

    for (cut, &at) in self.at.iter().enumerate() {
      self.sums.hits[cut][cluster] += hits[at];
      self.sums.chance[cut][cluster] += chance[at];
      self.sums.pooled[cut] += hits[at];
    }
  }

  /// The sums, without the subjects that held no scored query.
  pub(super) fn finish(self) -> CutSums {
    let mut sums = self.sums;
    let kept: Vec<usize> = (0..sums.sizes.len())
      .filter(|&cluster| sums.sizes[cluster] > 0)
      .collect();

    if kept.len() < sums.sizes.len() {
      let keep = |column: &[f64]| kept.iter().map(|&cluster| column[cluster]).collect::<Vec<f64>>();

      sums.hits = sums.hits.iter().map(|column| keep(column)).collect();
      sums.chance = sums.chance.iter().map(|column| keep(column)).collect();
      sums.subjects = kept.iter().map(|&cluster| sums.subjects[cluster]).collect();
      sums.sizes = kept.iter().map(|&cluster| sums.sizes[cluster]).collect();
    }

    sums
  }
}
