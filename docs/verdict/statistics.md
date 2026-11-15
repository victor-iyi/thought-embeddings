# Verdict: statistics

A score is a mean over queries, and a different set of queries would give a different mean. The statistics say
how much. They are all built so that the same seed gives the same number on one thread or on sixteen.

This page covers the random generator, the bootstrap, the binomial tail, the two permutation tests and the sweep over
folds. Start with [Verdict](README.md) for what a metric with basis is.

- [A random generator with no state](#a-random-generator-with-no-state)
- [The bootstrap](#the-bootstrap)
- [The binomial tail](#the-binomial-tail)
- [Permutation tests](#permutation-tests)
- [A sweep over folds](#a-sweep-over-folds)
- [Same on every thread count](#same-on-every-thread-count)

## A random generator with no state

`draw(seed, stream, index)` is a plain function of three numbers (`crates/the-verdict/src/stats/rng.rs`, `draw`). It
mixes them with SplitMix64's finaliser and returns 64 random bits. There is no generator to advance, so no thread can
disturb another.

| Part     | Used as                                                              |
| -------- | -------------------------------------------------------------------- |
| `seed`   | the run's seed, set with `--seed`                                    |
| `stream` | the number of the resample or permutation, so each has its own draws |
| `index`  | the position within it                                               |

A `Stream` wraps one stream and gives bounded integers (Lemire's method, with rejection, so no value is more likely
than another), floats in [0, 1) and coin flips.

Resample number `b` always reads stream `b`. Whichever thread does it, and whenever, it draws the same numbers.

This generator is the one every real interval uses. Parity with Python uses a different one, described
[below](#the-bootstrap).

## The bootstrap

The bootstrap asks: if the queries were drawn again from the same population, how far would the mean move?
(`crates/the-verdict/src/stats/bootstrap.rs`, `bootstrap_interval`, `paired_bootstrap_interval`.)

1. Draw `n` query indices with replacement, where `n` is the number of scored queries.
2. Take the mean of the metric over them.
3. Repeat. The default is 2,000 resamples (`Bootstrap::resamples`).
4. The interval is the 2.5th and 97.5th percentiles of the means, at level 0.95 by default.

The percentile uses numpy's default linear interpolation (`quantile`), so an interval matches the Python one when the
resample means are the same.

**Paired.** To compare a score with a floor, the same resample indices are used for both. The statistic is the mean
over each resample of (score minus floor). Pairing removes the variation that queries share, so a small real gain is
not hidden by easy and hard queries.

The resamples run in parallel and are collected in order. Both calls check a [`Cancel`](../glossary.md#cancel) once
per resample.

**One pass.** A scorecard has many intervals: each metric's own, and one per floor for the paired difference. They
share one set of draws (`interval_table`, `crates/the-verdict/src/stats/bootstrap.rs`). Resample `b` draws its
indices once and every column takes its mean over those indices. A scorecard therefore costs one bootstrap pass, not
one per interval, and a score and a floor are paired by construction.

**Exact against numpy.** The counter-based generator cannot reproduce Python's intervals, because Python draws from
numpy's `default_rng`. For parity only, `NumpyRng` (`crates/the-verdict/src/stats/numpy.rs`) ports numpy's
`SeedSequence`, `PCG64`, `Generator.integers` and pairwise summation, and `numpy_bootstrap_ci` uses them. It is one
sequential stream, so it is not used for real metrics. With it the intervals equal Python's to a relative 1e-12
([Parity with zte](parity.md#tolerances)).

## The binomial tail

For top-K, each query is a hit or a miss. If the model were at chance, the number of hits would follow a binomial
distribution. The tail `p` is the probability of at least the observed hits at the chance level.

| Function               | Computes                                                                         | Used by        |
| ---------------------- | -------------------------------------------------------------------------------- | -------------- |
| `binomial_tail`        | the upper tail, summed directly in log space                                     | every `Metric` |
| `binomial_tail_python` | the Python `zte` formula: 1 minus the lower sum, clipped, with its early returns | parity checks  |

(`crates/the-verdict/src/stats/binomial.rs`.) The two differ for tiny tails. Python's `1 - lower sum` keeps about
1e-16 of absolute precision, so a true tail near 1e-19 comes out as a power of two. `binomial_tail` has no such
floor.

The chance level in a `Metric` is the exact probability that a random order puts a positive in the first K, averaged
over queries. Python used `chance_top1 * K` as the level, which is an upper bound. The exact level is the honest one,
and the Python form is still checked in the parity test through `binomial_tail_python`.

## Permutation tests

Two tests ask whether a result could be a trick of the pairing (`crates/the-verdict/src/stats/permutation.rs`):

| Test                     | Question                                                                                                                  | p-value                                          |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| `sign_flip_test`         | could the per-query differences have a mean this high by chance, if each difference had an equal chance of the other sign | `(1 + #{null >= observed}) / (permutations + 1)` |
| `label_permutation_test` | is the pooled one-nearest-neighbour statistic above that of shuffled labels                                               | the same form                                    |

`label_permutation_test` follows the Python `retrieval_permutation_test`: 500 permutations by default, and a random
subsample of at most 6,000 rows when there are more. It never takes a NaN similarity as the nearest neighbour. Each
test has its own seed and its own streams.

## A sweep over folds

A leave-one-subject-out sweep scores each held-out subject as one fold. `LosoSummary::from_folds`
(`crates/the-verdict/src/loso.rs`, `LosoSummary`) refuses folds that were not scored on one basis
(`VerdictError::MixedFolds`, [Verdict](README.md#fit-honesty)), then gives, per metric:

| Field        | Holds                                                |
| ------------ | ---------------------------------------------------- |
| `folds`      | the number of folds with a value                     |
| `mean`, `sd` | the mean over folds and the sample deviation (n - 1) |
| `min`, `max` | the range over folds                                 |
| `chance`     | the mean of the folds' chance levels                 |
| `per_fold`   | each fold's basis: key, query counts, fit, model fit |

It also counts the folds whose top-1 is above chance and the folds whose top-1 tail is below `FOLD_ALPHA` (0.05).
The ZuCo floor tables on [Floors](floors.md#what-the-floors-score-on-zuco) print exactly this.

The sd is the spread of fold means. It is not the interval of a score: each fold has its own interval.

## Same on every thread count

Every statistic here collects its work in index order and never sums floats in an order that depends on the pool.
Tests check it:

| What                                                      | Test                                                                     |
| --------------------------------------------------------- | ------------------------------------------------------------------------ |
| bootstrap and permutations on pools of different sizes    | `crates/the-verdict/src/stats/tests.rs`                                  |
| `rank` and `evaluate` on pools of one and of four threads | `crates/the-verdict/tests/threads.rs` (a proptest with tie-heavy scores) |
| the parity run on one thread                              | `crates/the-verdict/tests/parity/main.rs` under `RAYON_NUM_THREADS=1`    |

The nightly build also runs every test once with one thread and once with the default ([Testing](../testing/ci.md#nightly)).
