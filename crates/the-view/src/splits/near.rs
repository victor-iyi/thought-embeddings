//! Near-duplicate stimuli: canonical texts, their word sets, and the all-pairs join that finds every pair
//! reaching [`NEAR_DUPLICATE`], with the two bounds that stop a build the rule cannot serve.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;
#[cfg(test)]
use the_ir::normalize;
use the_store::Cancel;
use unicode_normalization::UnicodeNormalization;

use super::unit_column::NONE;
use crate::error::ViewError;
use crate::table::{at, code};

// Sources hold sentences that differ only by a quote mark, a dash or an encoding artefact: disjoint by content id,
// yet the same stimulus. Four fifths of the words is a stated choice, not one fitted to any dataset.
/// The word-set Jaccard similarity, as (numerator, denominator), at which two stimuli are near-duplicates.
pub const NEAR_DUPLICATE: (usize, usize) = (4, 5);

// Templated stimuli (one carrier sentence, one slot) make every pair a near-duplicate: 20k such stimuli are 200M
// pairs. Past this the rule says nothing useful, so the build stops; at the bound the graph takes 12 B per pair.
/// The most near-duplicate pairs a units build keeps; beyond it the build fails, naming the count.
pub const MAX_NEAR_PAIRS: usize = 1 << 24;

// Natural texts give a few candidates per text; texts that all share their rarest words give quadratically many,
// most rejected. Memory stays flat (a list keeps only its pairs); time does not, so this bounds the time. On 10 cores,
// 300,000 texts over a 1,000-word vocabulary join in 18 s; a million are refused after 36 s.
/// The most candidate pairs a units build compares; beyond it the build fails, naming the count.
pub const MAX_NEAR_CANDIDATES: usize = 1 << 30;

/// A raw text in the form compared across stimuli: normalised (NFC, whitespace collapsed), then NFKC, lower-cased.
///
/// The build reads stored texts, which are normalised already, through [`canonical_normalized`]; the tests check
/// that the two agree.
#[cfg(test)]
pub(super) fn canonical(text: &str) -> String {
  canonical_normalized(&normalize(text))
}

// THE-IR stores every text normalised and refuses one that is not when it reads a table, so normalising a stored text
// again is a pass over it that changes nothing.
/// The form in which a text is compared across stimuli: NFKC, lower-cased.
///
/// `text` must be normalised already (NFC, whitespace collapsed), as every text of a text table is.
pub(super) fn canonical_normalized(text: &str) -> String {
  text.nfkc().collect::<String>().to_lowercase()
}

/// The words of a canonical text (its alphanumeric runs), each once, sorted.
fn words(text: &str) -> Vec<&str> {
  let mut set: Vec<&str> = text
    .split(|c: char| !c.is_alphanumeric())
    .filter(|word| !word.is_empty())
    .collect();

  set.sort_unstable();
  set.dedup();

  set
}

/// Whether two word sets, as sorted ids, reach [`NEAR_DUPLICATE`] Jaccard similarity.
pub(super) fn near(x: &[u32], y: &[u32]) -> bool {
  let (mut i, mut j, mut shared) = (0, 0, 0);

  while i < x.len() && j < y.len() {
    match x[i].cmp(&y[j]) {
      std::cmp::Ordering::Less => i += 1,
      std::cmp::Ordering::Greater => j += 1,
      std::cmp::Ordering::Equal => (shared, i, j) = (shared + 1, i + 1, j + 1),
    }
  }

  let union = x.len() + y.len() - shared;
  let (numerator, denominator) = NEAR_DUPLICATE;

  union > 0 && denominator * shared >= numerator * union
}

// With threshold t = a/b, a set of n words is near only sets of ceil(t n) to floor(n / t) words, and shares a word
// with each among its first n - ceil(t n) + 1 (words ranked rarest first).
/// The fewest words a set needs to reach [`NEAR_DUPLICATE`] with a set of `n`.
fn least(n: usize) -> usize {
  (NEAR_DUPLICATE.0 * n).div_ceil(NEAR_DUPLICATE.1)
}

/// The most words a set may have to reach [`NEAR_DUPLICATE`] with a set of `n`.
fn most(n: usize) -> usize {
  n * NEAR_DUPLICATE.1 / NEAR_DUPLICATE.0
}

/// The prefix of a word set (ids sorted by rank) that a near-duplicate must share a word with.
fn prefix(set: &[u32]) -> &[u32] {
  &set[..(set.len() - least(set.len()) + 1).min(set.len())]
}

/// Each text's word set as sorted ids, words ranked rarest first (ties by the word), on all cores.
pub(super) fn ranked_sets(texts: &[String]) -> (Vec<Vec<u32>>, usize) {
  let words: Vec<Vec<&str>> = texts.par_iter().map(|text| words(text)).collect();

  let frequency: HashMap<&str, u32> = words
    .par_iter()
    .fold(HashMap::new, |mut counts: HashMap<&str, u32>, set| {
      for &word in set {
        *counts.entry(word).or_default() += 1;
      }

      counts
    })
    .reduce(HashMap::new, |mut a, b| {
      for (word, n) in b {
        *a.entry(word).or_default() += n;
      }

      a
    });

  let mut ranked: Vec<(&str, u32)> = frequency.into_iter().collect();
  ranked.par_sort_unstable_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(b.0)));

  let rank: HashMap<&str, u32> = ranked
    .iter()
    .enumerate()
    .map(|(r, &(word, _))| (word, u32::try_from(r).unwrap_or(u32::MAX)))
    .collect();

  let vocabulary = ranked.len();
  drop(ranked);

  let sets = words
    .into_par_iter()
    .map(|set| {
      let mut ids: Vec<u32> = set.iter().map(|word| rank[word]).collect();
      ids.sort_unstable();

      ids
    })
    .collect();

  (sets, vocabulary)
}

// An all-pairs similarity join: words ranked rarest first, so two sets reaching the threshold share a word among
// their short prefixes; candidates also pass a size filter. Each set is joined only against the sets after it (a
// posting list is read from past it), on all cores, so a pair is found once.
/// The near-duplicate graph among `texts`, as offsets and neighbours (CSR, each list sorted).
///
/// # Arguments
///
/// * `texts` - canonical texts, one per stimulus.
/// * `cancel` - polled before each stimulus is joined.
///
/// # Errors
///
/// [`ViewError::Request`] if more than [`MAX_NEAR_CANDIDATES`] pairs are compared or [`MAX_NEAR_PAIRS`] are
/// near-duplicates, [`ViewError::Cancelled`] once `cancel` fires.
pub(super) fn near_graph(texts: &[String], cancel: &Cancel) -> Result<(Vec<i64>, Vec<u32>), ViewError> {
  let (sets, vocabulary) = ranked_sets(texts);

  // Postings flat, one run per word (a vector per word costs more than its contents in a large vocabulary).
  let mut starts = vec![0_usize; vocabulary + 1];

  for set in &sets {
    for &word in prefix(set) {
      starts[word as usize + 1] += 1;
    }
  }

  for i in 1..starts.len() {
    starts[i] += starts[i - 1];
  }

  let mut next = starts.clone();
  let mut posted = vec![0_u32; starts[vocabulary]];

  for (index, set) in sets.iter().enumerate() {
    let index = u32::try_from(index).unwrap_or(u32::MAX);

    for &word in prefix(set) {
      posted[next[word as usize]] = index;
      next[word as usize] += 1;
    }
  }

  drop(next);

  let postings = |word: u32| &posted[starts[word as usize]..starts[word as usize + 1]];

  let (found, compared) = (AtomicUsize::new(0), AtomicUsize::new(0));
  let sets = &sets;

  let lists = (0..sets.len())
    .into_par_iter()
    .map(|a| {
      cancel.check()?;

      let n = sets[a].len();
      let mut candidates: Vec<u32> = Vec::new();

      for &word in prefix(&sets[a]) {
        let list = postings(word);
        let after = list.partition_point(|&b| b as usize <= a);

        candidates.extend(
          list[after..]
            .iter()
            .copied()
            .filter(|&b| (least(n)..=most(n)).contains(&sets[b as usize].len())),
        );
      }

      candidates.sort_unstable();
      candidates.dedup();

      if compared.fetch_add(candidates.len(), Ordering::Relaxed) + candidates.len() > MAX_NEAR_CANDIDATES {
        return Err(ViewError::Request(format!(
          "more than {MAX_NEAR_CANDIDATES} near-duplicate candidates among {} stimuli: too many texts share their \
           rarest words for the join to finish in bounded time",
          texts.len()
        )));
      }

      candidates.retain(|&b| near(&sets[a], &sets[b as usize]));
      // A list keeps its capacity: without this, the lists hold every candidate rather than every pair.
      candidates.shrink_to_fit();

      if found.fetch_add(candidates.len(), Ordering::Relaxed) + candidates.len() > MAX_NEAR_PAIRS {
        return Err(ViewError::Request(format!(
          "more than {MAX_NEAR_PAIRS} near-duplicate pairs among {} stimuli: texts this alike (templated stimuli) \
           make the word-set rule meaningless",
          texts.len()
        )));
      }

      Ok(candidates)
    })
    .collect::<Result<Vec<Vec<u32>>, ViewError>>()?;

  // Each pair is (a, b) with a < b, found in a's list, b ascending: filling a's slots in order of a puts every
  // stimulus's earlier neighbours (from their lists) before its later ones (its own), so each list comes out sorted.
  let mut offsets = vec![0_i64; texts.len() + 1];

  for (a, bs) in lists.iter().enumerate() {
    offsets[a + 1] += code(bs.len());

    for &b in bs {
      offsets[b as usize + 1] += 1;
    }
  }

  for i in 1..offsets.len() {
    offsets[i] += offsets[i - 1];
  }

  let mut next: Vec<usize> = offsets.iter().map(|&o| at(o)).collect();
  let mut neighbours = vec![0_u32; next[texts.len()]];

  for (a, bs) in lists.into_iter().enumerate() {
    let from = u32::try_from(a).unwrap_or(NONE);

    for b in bs {
      neighbours[next[b as usize]] = from;
      next[b as usize] += 1;
      neighbours[next[a]] = b;
      next[a] += 1;
    }
  }

  Ok((offsets, neighbours))
}
