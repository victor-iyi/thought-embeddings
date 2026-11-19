# Verdict

Verdict (`crates/the-verdict`) scores embeddings. It says how well an embedding finds the right text, and it never
says it without the [basis](../glossary.md#basis) the number was measured on, its
[chance level](../glossary.md#chance-level) and the brain-free [floors](../glossary.md#floor) it was compared with.

Verdict knows no dataset. Its core takes plain arrays, so the embeddings may come from a model, from a Python `.npz`
file, or from a test. It never names ZuCo, and a gallery, a floor or a statistic never reads a source format.

| Part                                | Answers                                                     | Page                         |
| ----------------------------------- | ----------------------------------------------------------- | ---------------------------- |
| [galleries](../glossary.md#gallery) | what is each query ranked against, and what counts as right | [Galleries](galleries.md)    |
| [floors](../glossary.md#floor)      | what do the same queries score with no brain signal at all  | [Floors](floors.md)          |
| statistics                          | how sure is a number: intervals, tails, permutations, folds | [Statistics](statistics.md)  |
| [parity](../glossary.md#zte-parity) | does Rust give the numbers the Python `zte` gave            | [Parity with zte](parity.md) |

On this page:

- [A number never travels alone](#a-number-never-travels-alone)
- [One query, one gallery, one floor](#one-query-one-gallery-one-floor)
- [The scorecard](#the-scorecard)
- [Fit honesty](#fit-honesty)
- [Rows that are not numbers](#rows-that-are-not-numbers)
- [Where the readings come from](#where-the-readings-come-from)
- [What is stored](#what-is-stored)
- [Run it](#run-it)

## A number never travels alone

A top-1 rate of 0.06 means little. On a gallery of 10 candidates it is poor. On a gallery of 11,000 it is far above
chance. So a [`Metric`](../glossary.md#metric-with-basis) carries everything its value depends on
(`crates/the-verdict/src/metric.rs`, `Metric`, `Basis`):

| Field    | What it holds                                                                                          |
| -------- | ------------------------------------------------------------------------------------------------------ |
| `value`  | the mean over the scored queries                                                                       |
| `ci`     | a bootstrap interval of that mean over queries                                                         |
| `chance` | the mean over queries of each query's own chance level                                                 |
| `p`      | for top-K, the exact binomial tail: how likely this many hits are at the chance level                  |
| `basis`  | the dataset, the gallery and its key, the positives, the query counts, the denominator, the candidates, the fit, the model fit |
| `floors` | the comparison with every floor, cleared or not                                                        |

The `Display` of a `Metric` prints all of it together. There is no way to print the value alone: the `value` field
is public for code that computes with it, and every formatter goes through the whole struct. The `--json` output
holds the same fields.

![A query, its gallery and positives, and a score and a floor measured on the same basis. Subject ZAB reads
sentence 17. The gallery holds other readers' readings within one word of it; two are positives. The score and a
length floor rank the same positives. The score clears the floor when the paired interval of their per-query
difference lies above 0.](../img/verdict-basis.svg)

## One query, one gallery, one floor

The figure shows the whole idea. Four rules follow from it:

- **A query is one reading.** For example, "subject ZAB read sentence 17". A fold's queries are the held-out
  subject's readings.
- **The gallery is built per query.** It lists the candidates and the positives of that query, never a table of all
  queries by all candidates. [Galleries](galleries.md) lists the four kinds.
- **A floor uses the same gallery.** It has the same queries, the same candidates and the same positives as the score.
  It differs only in how it scores a candidate ([Floors](floors.md)).
- **A query that cannot be right is not zero.** A query with no positive among its candidates is left out and
  counted (`excluded_no_positive`). The denominator is the number of scored queries.

Two numbers compare only when their basis is the same. The gallery key makes that checkable: it is a hash of the
specification and of every query and candidate row, so two numbers on different galleries have different keys. The
library checks the part it can see when a floor is paired with a score: the same query rows and the same candidate
count per query ([Floors](floors.md#the-same-basis) says what is checked and what holds by construction).

## The scorecard

A [`Scorecard`](../glossary.md#scorecard) is the metrics of one scoring (`crates/the-verdict/src/scorecard.rs`,
`Scorecard`, `evaluate`):

| Metric          | Reads as                                                       |
| --------------- | -------------------------------------------------------------- |
| top-1           | the share of queries whose best-ranked candidate is a positive |
| top-5, top-10   | the same for the best five or ten                              |
| MRR             | the mean of 1 divided by the rank of the first positive        |
| rank percentile | where the first positive sits, from 1 (best) to 0 (worst)      |

It also keeps each query's own numbers, so a floor can be compared query by query (paired). A scorecard lists every
floor the score cleared and every floor it did not. A floor that is not cleared is shown, not hidden.

Ties are not broken by chance. When several candidates have the same score as the best positive, the kernel gives
the expected rank over all orders of that tied block ([Galleries](galleries.md#ties)). A score that gives every
candidate the same value gets chance, not a lucky first place.

## Fit honesty

Two things can have seen a query before it is scored, and a basis records both.

**Rows a scoring fitted on** (`crates/the-verdict/src/fit.rs`, `Fit`): a model's calibration, or a floor's
standardisation. A scoring is told which rows they were.

| Fit               | Meaning                                                                | Refused when                                   |
| ----------------- | ---------------------------------------------------------------------- | ---------------------------------------------- |
| `Fit::None`       | nothing was fitted                                                     | never                                          |
| `Fit::TrainSplit` | fitted on training rows                                                | a row is a query, or is the held-out subject's |
| `Fit::Enrollment` | fitted on the held-out subject's calibration rows (a list of row numbers) | a row is a query                            |

The refusal is `VerdictError::FitSawQueries`. Verdict checks the rows against the queries. It does not look at labels:
whether an enrollment row's label was used is the caller's rule, not something the crate can see. The same goes for
model selection: Verdict has no model selection, so keeping the held-out subject out of it is a rule for callers.

**Subjects the model was trained on** (`ModelFit`): an archive of embeddings cannot show which subjects its encoder
saw, so the scorer says it.

| Model fit                      | Meaning                                              | Printed in every basis as                                                     |
| ------------------------------ | ---------------------------------------------------- | ----------------------------------------------------------------------------- |
| `ModelFit::Undeclared`         | nobody said (the default)                            | `model fit: undeclared (WARNING: nothing shows the model was not trained on ...)` |
| `ModelFit::Declared{trained_on}` | the model was trained on exactly these subjects    | `model fit: trained on N subjects (...), none scored`                         |

A declared training set is checked against every scored query, with the same `FitSawQueries` refusal. On the
command line `the verdict score --trained-on A,B,C` declares it, and `--trained-on-all-but-holdout` says the archive
was exported from the checkpoint that held out the scored subject (it needs `--holdout` or `--loso`). A
leave-one-subject-out sweep over one archive without either flag prints the warning on every fold, because a single
checkpoint has usually seen most subjects.

A leave-one-subject-out summary is made only from folds scored on one basis: the same dataset, gallery kind, positives and
kind of fit, and either all or none declaring the model's training set. Folds that disagree give
`VerdictError::MixedFolds`, and the summary carries each fold's own basis (key, query counts, fit, model fit)
(`crates/the-verdict/src/loso.rs`, `LosoSummary`).

## Rows that are not numbers

A row of embeddings holding NaN or infinity cannot be ranked honestly, so scoring refuses it by default
(`VerdictError::NonFinite`, from `Cosine::new`). The caller can drop such rows explicitly with
`Gallery::without_non_finite`. The drop is counted and printed in the basis (`0 non-finite` in the sweep lines), and
the gallery key changes when anything was dropped, so a number scored without those rows cannot be mistaken for one
scored with them.

The same rule holds for an `.npz` archive: one without a `content_id` column is refused (`NpzError::NoContentId`).
`NpzReadings` also refuses an `embeddings`, `word_pieces` or `text_vectors` column that is not a 2-D table. The reader
checks each member's CRC-32 and refuses a header whose shape overflows.
Verdict does not guess which readings share a text.

## Where the readings come from

A `Readings` value is one row per reading: subject, task, stimulus, length and recording
(`crates/the-verdict/src/readings.rs`, `Readings`). A stimulus of 0 means "no text", so such a reading can never be a
query or a positive. A length of 0 means "unknown".

| Source                | How                                                                                                   |
| --------------------- | ----------------------------------------------------------------------------------------------------- |
| plain vectors         | `Readings::new` checks them                                                                           |
| a view's folded frame | `Readings::from_frame` (`crates/the-verdict/src/frames/mod.rs`): one reading per epoch with a subject |
| a `.npz` archive      | `NpzReadings` (`crates/the-verdict/src/npz/readings.rs`): reads `np.savez` files without Python       |

From a frame, the subject is the epoch's subject and the stimulus is its text's content id. The length is the
epoch's word count ([Views: epochs](../views/epoch-artifact.md#word-counts)). A trial dataset such as KaraOne has class
labels for stimuli and no lengths, so its length floors sit at chance.

## What is stored

Three kinds of artifact are written, each keyed on what it was made from
(`crates/the-verdict/src/artifacts/mod.rs`, `READINGS_VERSION`, `FLOOR_VERSION`;
`crates/the-verdict/src/artifacts/scorecards.rs`, `SCORECARD_VERSION`):

| Kind                | One artifact per                | The key is made from                                                                                    |
| ------------------- | ------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `verdict.readings`  | (frame, unfolded)               | the frame id, the epochs, masks and splits keys                                                         |
| `verdict.floor`     | (gallery, floor)                | the gallery key, the floor spec, what the floor reads, and the fit rows for a features floor            |
| `verdict.scorecard` | one scoring of one gallery      | readings, gallery, the digests of the vectors, floors, fit, model fit, dataset, bootstrap seed and size |

A floor is ranked once. The next run that asks for it finds it in the store (`FloorCache`,
`crates/the-verdict/src/artifacts/floors.rs`). A scorecard is stored the same way (`cached_scorecard`), so a
leave-one-subject-out sweep that is stopped after some folds finds those folds on the rerun and does only the rest.
A cancelled build publishes nothing and frees its key.

## Run it

Two examples need no data (see [Examples](../guide/examples.md#verdict)):

```sh
cargo run -p the-verdict --example trial_gallery
cargo run -p the-verdict --example reading_gallery
```

On a dataset you built (`the ingest build --dataset zuco1`), the floors of every fold:

```sh
cargo run --release -p the-cli -- verdict floors --dataset zuco1 --gallery cross-reader-band:1 --loso
```

A banded gallery leaves out the length floors that every candidate already passes, so this prints one floor per
fold. Run it twice. The second run prints the same numbers and says `floors: 1 found in the store, 0 made`. The numbers it
prints for ZuCo are on [Floors](floors.md#what-the-floors-score-on-zuco). To score embeddings from a file:

```sh
cargo run --release -p the-cli -- verdict score --embeddings run.npz --loso --trained-on-all-but-holdout
```

Use `--trained-on-all-but-holdout` only for an archive exported from the checkpoint that held that subject out. For
one checkpoint, list the subjects it saw with `--trained-on`. Without either, every fold prints the undeclared
warning. The bootstrap reads `--seed` and `--resamples`. Scorecards go through the store, so a second run of the
same command finds every fold there.

`Ctrl-C` stops a run with status 130. Floors and readings that finished stay in the store.

See also: [Units](units.md), unit readings and the text layout of a scorecard.
