# Verdict: floors

A [floor](../glossary.md#floor) is a score made without the brain signal. A real embedding must beat the floors on
the same queries, or it has learned something a word count could have told it.

This page covers what a floor is, the three kinds, when a score clears one, and the floor numbers measured on ZuCo.
Start with [Verdict](README.md) for what a metric with basis is.

- [Why a floor](#why-a-floor)
- [The same basis](#the-same-basis)
- [The three kinds](#the-three-kinds)
- [Clearing a floor](#clearing-a-floor)
- [Floors in the store](#floors-in-the-store)
- [What the floors score on ZuCo](#what-the-floors-score-on-zuco)

## Why a floor

Sentences of the same length look alike to a length counter. Sentences made of the same word pieces look alike to a
tokeniser. A model that finds the same sentence read by another subject might only be counting words.

So for every score Verdict also ranks the candidates with a retriever that has no brain input. If the model does not
beat it, the model has shown nothing about the brain.

## The same basis

A floor is a score function. It goes through the same kernel and the same exclusion rules as the score
(`crates/the-verdict/src/floor/mod.rs`, `FloorSpec`, `floor_ranking`):

| Same as the score | Why                                                                                  |
| ----------------- | ------------------------------------------------------------------------------------ |
| queries           | a floor on easier queries would look worse than it is                                |
| candidates        | a smaller gallery gives a higher chance level                                        |
| positives         | what counts as right must not change                                                 |
| fit rows          | a floor that standardises on rows the score never saw would not be on the same basis |

Python's `zte` compared a score on one basis with a floor on another in one old table. Verdict does not allow that:
the code that makes a floor ranks it on the score's own gallery ([Parity with zte](parity.md#what-is-not-reproduced)).

What the library checks when it is handed a floor ranking made elsewhere
(`crates/the-verdict/src/rank.rs`, `Ranking::check_paired`; `crates/the-verdict/src/scorecard.rs`, `scorecard`):

| Property          | Checked by `scorecard`?                                                              |
| ----------------- | ------------------------------------------------------------------------------------ |
| scored query rows | yes: the same rows, in the same order                                                |
| candidate counts  | yes: the same count for every query                                                  |
| gallery key       | no: sameness holds because the floor is ranked on the gallery that was passed in     |
| positives         | no: the same reason                                                                  |
| fit rows          | partly: a features floor refuses a fit that saw a query or a held-out subject        |

So the same basis holds by construction on the path that makes floors (`the verdict` and `FloorCache`), and is only
partly checked for a ranking a caller builds by hand. A caller that ranks a floor on another gallery with the same
query rows and candidate counts, or with another fit, would not be stopped.

## The three kinds

| Floor             | Scores a candidate as                                                  | Reads                                   |
| ----------------- | ---------------------------------------------------------------------- | --------------------------------------- |
| `Length{tol}`     | 1 if its word count is within `tol` of the query's, else 0             | word counts                             |
| `Signature{kind}` | 1 if its word-piece signature equals the query's, else 0               | piece counts of each word               |
| `Features{name}`  | the cosine of its feature vector with the query's, after standardising | any brain-free vector a caller supplies |

Details:

- **Length.** The default tolerances are 0, 1 and 2. Where the gallery is a text gallery, lengths are the gallery
  lengths ([Galleries](galleries.md#the-four-kinds)). On a trial dataset such as KaraOne there are no lengths, so the
  length floors are exactly chance.
- **Signature.** A signature comes from the number of sub-word pieces the decoder's tokeniser makes of each word
  (`crates/the-verdict/src/floor/pieces.rs`, `SignatureKind`). `Total` is the sum, `Multiset` the sorted counts and
  `Profile` the counts in word order. The tokeniser is not in Rust: the counts arrive as input, for example the
  `word_pieces` column of an `.npz`.
- **Features.** Gaze (fixation counts and durations) for reading, or a word rate or an acoustic envelope for
  listening. The mean and spread are fitted on the training rows only (a [fit](README.md#fit-honesty) of kind
  `TrainSplit`), then a missing value becomes 0. This is the one floor that needs a fit.

Each of these reproduces a Python function on its own basis: `Length` equals `length_oracle` and `Signature` equals
`signature_oracle` on a text gallery where every text is a query. Tests check both ([Parity with zte](parity.md)).

## Clearing a floor

A score **clears** a floor when the paired bootstrap interval of the per-query difference lies wholly above 0
(`crates/the-verdict/src/metric.rs`, `FloorOutcome`).

- *Paired* means the same queries and the same resamples for the score and the floor. Per query the difference is
  score minus floor, then the mean of those is resampled ([Statistics](statistics.md#the-bootstrap)).
- The scorecard lists every floor, cleared or not. An unmet floor is the finding, not an error.
- The floor's own value is shown beside the score, so a reader sees how far above it the score is, not only that it is.

## Floors in the store

Ranking a floor costs as much as ranking a score of the same size. So a floor is a store artifact, `verdict.floor`,
made once per gallery and floor (`crates/the-verdict/src/artifacts/floors.rs`, `FloorCache`).

| Changes                                  | Still a hit?                   |
| ---------------------------------------- | ------------------------------ |
| the embeddings                           | yes: a floor never reads them  |
| the model, the seed, the training        | yes                            |
| the gallery (another fold, another band) | no: another gallery key        |
| the piece counts or the feature table    | no: their digest is in the key |
| the fit rows of a features floor         | no                             |
| the fit rows of a length or signature floor | yes: those floors fit nothing |

Whichever run asks first makes the floor. The `the verdict floors` command prints, for each fold, how many floors it
`found in the store` and how many it `made`.

## Floors that cannot tell candidates apart

On a banded gallery every candidate is already within the band. A length floor whose tolerance is at least the band
cannot rank one candidate above another, so it scores chance by construction. `the verdict floors` and
`the verdict score` leave such a floor out of the default set and say so on standard error
(`FloorSpec::is_vacuous_on`, `FloorSpec::defaults_for`):

```text
length +-1: left out; on a cross-reader, length band +-1 gallery every candidate is already within its tolerance, so it equals chance
```

A floor named with `--floors` is kept, and the line says `kept as asked`. The runs below leave the vacuous floors out
unless they say otherwise.

## What the floors score on ZuCo

The numbers below come from one run of each command on the store's built ZuCo datasets, in release mode. Every fold
holds one subject out. Its sentence readings are the queries, and the positives are the other subjects' readings of
the same sentence. Every query was scored: none was excluded.

A floor does not read a model, but the command still prints `model fit: undeclared` in its basis. For a floor it
only means that no model was declared, and no number depends on it.

**ZuCo 1.0, band of one word.**

```sh
cargo run --release -p the-cli -- verdict floors --dataset zuco1 --gallery cross-reader-band:1 --loso
```

The gallery is the other readers' readings within one word of the query. The command prints each fold's scored
queries and its median candidate count. Across the 12 folds the queries run from 917 (fold 6) to 1,102 (fold 9), and
the fold's median candidate count from 1,139 to 1,203. In all 12,470 queries were scored. The table gives the mean
over the 12 folds, with the spread across folds.

| Floor      | top-1 (sd)      | top-5 (sd)      | top-10 (sd)     | MRR (sd)        |
| ---------- | --------------- | --------------- | --------------- | --------------- |
| length +-0 | 0.0569 (0.0015) | 0.2011 (0.0031) | 0.3291 (0.0035) | 0.1460 (0.0020) |
| chance     | 0.0225          | 0.0849          | 0.1468          | 0.0695          |

The command leaves the length floors of tolerance 1 and 2 out of this run (see
[above](#floors-that-cannot-tell-candidates-apart)). Named with `--floors length:0,length:1,length:2`, both score
exactly chance: mean top-1 0.0225 with chance 0.0225, and top-1 above chance in 0 of 12 folds. Every candidate is
already within one word, so they cannot tell candidates apart. That follows from the gallery, and is not a fault. The
top-1 of the `+-0` floor is above chance in 12 of 12 folds, with a binomial `p` below 0.05 in each.

**ZuCo 2.0, band of one word.**

```sh
cargo run --release -p the-cli -- verdict floors --dataset zuco2 --gallery cross-reader-band:1 --loso
```

Fold 0 has 518 queries. Across the 18 folds the queries run from 459 to 739, and the median candidate count from
1,342 to 1,452. The table gives the mean over the 18 folds. The command leaves out the same two vacuous floors.

| Floor      | top-1 (sd)      | top-5 (sd)      | top-10 (sd)     | MRR (sd)        |
| ---------- | --------------- | --------------- | --------------- | --------------- |
| length +-0 | 0.0732 (0.0015) | 0.2700 (0.0025) | 0.4342 (0.0027) | 0.1844 (0.0018) |
| chance     | 0.0258          | 0.1125          | 0.1989          | 0.0868          |

**ZuCo 1.0, no band.** The gallery is every other reader's reading: 11,395 candidates per query in fold 0.

```sh
cargo run --release -p the-cli -- verdict floors --dataset zuco1 --gallery cross-reader --loso
```

| Floor      | top-1  | top-5  | top-10 | rank percentile |
| ---------- | ------ | ------ | ------ | --------------- |
| length +-0 | 0.0569 | 0.2011 | 0.3291 | 0.9973          |
| length +-1 | 0.0225 | 0.0849 | 0.1468 | 0.9919          |
| length +-2 | 0.0144 | 0.0547 | 0.0972 | 0.9866          |
| chance     | 0.0010 | 0.0051 | 0.0101 | 0.9165          |

How to read these:

- A word count alone finds the right sentence first for about 6 in 100 queries on ZuCo 1.0, against 1 in 1,000 by
  chance. A model must beat 0.0569 top-1 on this basis to show anything beyond length.
- The numbers belong to their gallery. Chance top-1 is 0.0225 on the banded gallery and 0.0010 on the unbanded one,
  and the length floor of tolerance 1 scores 0.0225 on both. Quote the gallery with the number.
- Run the command twice. The second run prints the same numbers, and every floor is `found in the store`
  (12 of 12 folds print `found in the store, 0 made`).
