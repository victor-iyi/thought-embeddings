# Verdict: galleries

A [gallery](../glossary.md#gallery) is what each query is ranked against. This page lists the four kinds, what counts
as right in each, how a query is excluded, how ties are ranked and how scores are made.

This page covers the gallery and the scoring kernel. Start with [Verdict](README.md) for what a metric with basis is.

- [The four kinds](#the-four-kinds)
- [Excluded, never zero](#excluded-never-zero)
- [The key](#the-key)
- [Ties](#ties)
- [Chance](#chance)
- [Scores](#scores)
- [Memory](#memory)

## The four kinds

A gallery is built from a `GallerySpec` (`crates/the-verdict/src/gallery/spec.rs`, `GallerySpec`) and the readings
(`crates/the-verdict/src/gallery/mod.rs`, `Gallery`).

| Spec                         | Candidates of a query                                                  | Positives                                 |
| ---------------------------- | ---------------------------------------------------------------------- | ----------------------------------------- |
| `CrossReader`                | every reading of another subject                                       | candidates of the same stimulus           |
| `CrossReaderLengthBand{tol}` | the same, and within `tol` words of the query's length                 | candidates of the same stimulus           |
| `Text`                       | the distinct texts, one vector per text (for example a text encoder's) | the one text with the query's stimulus id |
| `TextLengthBand{tol}`        | the texts within `tol` words of the query's length                     | the one text with the query's stimulus id |

Two words need care:

- **Cross-reader** asks: can the embedding of one reader's brain find the same sentence read by someone else?
  The query's own subject is never a candidate, so the embedding cannot match its own reading.
- **Text** asks: can the embedding find the sentence itself, from a text encoder's vector for it?

A band keeps a candidate only when `abs(candidate length - query length) <= tol`. It stops length alone from
finding the answer. On a text gallery a text's length is the median word count over the readings of it. A query
whose own text is not in the gallery uses its own word count.

Candidates are worked out per query. Verdict never builds a table of every query by every candidate. A query's
candidates are listed when the query is ranked, and dropped.

## Excluded, never zero

A query is left out and counted when it cannot be right:

| Reason      | When                                                                                 | Counted as             |
| ----------- | ------------------------------------------------------------------------------------ | ---------------------- |
| no positive | no candidate of the query is a positive (also: fewer than 2 texts on a text gallery) | `excluded_no_positive` |
| no stimulus | the reading has stimulus 0, which means "no text"                                    | `unlabelled`           |

The denominator of every pooled value is the number of scored queries. Every labelled query is accounted for:
`scored + excluded_no_positive = total`. The `unlabelled` rows were dropped before that count. A scoring where
nothing is scored is an error (`VerdictError::NothingScored`).

The Python `zte` once gave an excluded query a score of zero. That scoring is retired, and Verdict does not repeat it.

## The key

`Gallery::key` is a BLAKE3 hash, in hex. It covers the spec and every query row and every universe row with its
subject, stimulus and length. A length band changes the key, and so does a different held-out subject.

The key is how two numbers show they share a basis. It also keys the stored floors ([Floors](floors.md)).

## Ties

Cosine scores of embeddings tie more often than they seem to: duplicated texts give identical vectors, and rounded
embeddings give identical scores. A tie must not decide a rank by the order of the rows.

`first_hit_under_ties` (`crates/the-verdict/src/kernel/mod.rs`, `first_hit_under_ties`) ranks one query:

1. A NaN score counts as the lowest score.
2. The best positive has score `best`. Candidates scoring more than `best + 1e-6` are `ahead` of it.
3. Candidates within `1e-6` of `best` form the tied block, of size `t`, holding `k` positives.
4. The first positive is equally likely to sit at any place of the block that leaves it first among the positives.
   The rank is its expected place, `ahead + (t + 1) / (k + 1)`.
5. The reciprocal rank and the hit rate at each K are the sums over those places, weighted by their probabilities.

The probabilities are computed by a running product, not by large binomial coefficients, so a tied block of
20,000 candidates does not overflow. The tolerance is `TIE_TOLERANCE`.

A scorer that gives every candidate the same score gets chance. It does not get a lucky first place.

## Chance

Each query has its own chance level, since each has its own number of candidates and positives. For a query with
`n` candidates, `k` of them positive:

| Chance of       | Is                                                                 |
| --------------- | ------------------------------------------------------------------ |
| top-K           | the probability that a random order puts a positive in the first K |
| rank percentile | `1 - ((n + 1) / (k + 1) - 1) / max(n - 1, 1)`                      |

The chance of a metric is the mean of its queries' chance levels. The binomial tail `p` uses that same level
([Statistics](statistics.md#the-binomial-tail)).

## Scores

A `ScoreSource` fills the scores of a block of queries (`crates/the-verdict/src/score/mod.rs`, `ScoreSource`):

| Source        | What it does                                                                                          |
| ------------- | ----------------------------------------------------------------------------------------------------- |
| `Cosine`      | the cosine of each query's embedding with each candidate's, on rows divided by `norm + 1e-12`, in f64 |
| `Precomputed` | a score matrix a caller made (for example a decoder's rescoring); rows follow the gallery's queries   |

Cosine runs as a dense matrix product per block of queries (`matrixmultiply`'s `dgemm`,
`crates/the-verdict/src/score/gemm.rs`). It is the one `unsafe` call in the crate, behind a safe function that
asserts the three buffer lengths.

## Memory

Scores are never held for every query at once. `rank` (`crates/the-verdict/src/rank.rs`, `rank`) scores blocks of at
most 32 queries as tasks on the caller's rayon pool. All tasks together hold at most 64 MiB of scores, so on a very
large gallery a task scores fewer queries at a time, down to one (`rank_with_budget` sets another budget). The
ranking is the same for every budget. Results are collected in query order, so the output does not depend on the
number of threads. `rank` checks a [`Cancel`](../glossary.md#cancel) between blocks. A precomputed score matrix whose
shape is not the gallery's is refused before anything is scored.

Embeddings are normalised once (`Normalised`, `crates/the-verdict/src/score/cosine.rs`): a leave-one-subject-out sweep
over one archive builds the normalised rows once and every fold reads them, and a scorecard's cache key uses their
digest. A row holding NaN or infinity is refused when the scorer is made
([Verdict](README.md#rows-that-are-not-numbers)).

A test checks that the blocked product equals a plain per-query computation, and that `rank` is identical on pools
of one and of four threads (`crates/the-verdict/tests/threads.rs`).
