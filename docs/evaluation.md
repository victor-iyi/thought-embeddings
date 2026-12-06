# Views and Verdict: from a dataset to an honest score

A [view](glossary.md#view) answers a question a model asks of a dataset, such as "which samples belong to this
fixation?" or "which sentences train and which test?". Verdict scores the embeddings a model makes, and never prints a
number without what it was measured on. Both read only [THE-IR](glossary.md#ir) or plain arrays, so both work on any
dataset. The crates are `crates/the-view` and `crates/the-verdict`.

## The chain of views

![The chain of views, with a change to the split rippling only into the steps it feeds.](img/view-chain.svg)

A view copies no sample. It writes small tables of row numbers that point into the recordings, as one
[artifact](glossary.md#artifact) in the store. Each artifact's key holds the keys of the ones before it. Asking again
is a [hit](glossary.md#hit); changing a step rebuilds only what follows it. A frame is not filed: it has an id, made
from the same keys, and a batch lives in memory.

| Step | Answers |
| --- | --- |
| [epochs](glossary.md#epoch) | which rows of a stream each event gives |
| [NaN runs](glossary.md#nan-runs) | where a stream's samples are NaN |
| [masks](glossary.md#mask) | which units have data, and which samples of an epoch are NaN |
| [splits](glossary.md#split) | which units train, validate, test or calibrate in each fold |
| [frame](glossary.md#frame) | the epochs read one way, inside one fold |
| [fitted transform](glossary.md#fitted-transform) | a z-score or an alignment learned in a frame |
| [resampling](glossary.md#resampling) | a recording's stream at another rate |
| [band power](glossary.md#band-power) | each epoch's mean envelope per channel and band |
| [packed batch](glossary.md#packed-batch) | epochs laid end to end for a model |

A view is refused before any work when the dataset lacks a [capability](glossary.md#capability) it needs
(`crates/the-view/src/error.rs`, `ViewError::Unmet`).

One thread and many write the same bytes. A stopped build publishes nothing half done, and the rerun builds only the
rest.

## Epochs

![The four policies on a word with three fixations, and an onset window kept in one place and refused at the end of a span.](img/view-epochs.svg)

An epoch is the rows of one stream that belong to one event. Its spec has five fields
(`crates/the-view/src/epochs/spec.rs`, `Epoch`):

| Field | Says | Choices |
| --- | --- | --- |
| [anchor](glossary.md#anchor-epoch) | the event kind that makes the epochs | such as `fixation`, `sentence` or `trial` |
| stream | where the samples come from | ask the view for its neural stream; do not write `eeg` |
| [window](glossary.md#window) | which rows an anchor gives | `extent` (its own rows, default) or `onset` (a fixed window) |
| [policy](glossary.md#policy) | what to keep when anchors share a parent | `all` (default), `first`, `largest` (the first on a tie), `concat` |
| [containment](glossary.md#containment) | what to do with rows that lie in another event's samples | `exclude` (default), `keep` and flag |

A window never crosses the end of its [span](glossary.md#span): that epoch is refused and counted, never trimmed.
Nothing is dropped silently. Each recording gets a report of what was seen, kept, refused and flagged (`EpochReport`).

## Masks

Finding NaN means reading every sample, so it is done once and stored as runs. After that no view reads a sample to
ask about NaN. The masks keep three facts apart and never merge them (`crates/the-view/src/masks/mod.rs`):

| Mask | Says | Asked of |
| --- | --- | --- |
| fixated | the unit has a fixation beneath it; absent, not false, when a dataset has no eye tracking | a unit |
| has samples | the unit has at least one epoch in this epochs view | a unit |
| NaN per sample | which elements of the epoch are NaN, per element and never per channel | an epoch |

## Splits

![Role grids of six subjects by eight units: the held-out subject rotating under `loso`, and fold S4 under `loso_stimulus`.](img/view-protocols.svg)

A split gives every [reading unit](glossary.md#reading-unit) a [role](glossary.md#role-fold) in each
[fold](glossary.md#fold). Every fold holds one subject out, or one group of subjects, except `hold_out_stimuli`, which holds sentences out. The figure draws the
synthetic `readers` dataset. The six [protocols](glossary.md#protocol) are in `crates/the-view/src/splits/spec.rs`,
`Protocol`:

| Protocol | Scored (test) | Trains and validates |
| --- | --- | --- |
| [`loso`](glossary.md#loso) | all of the held-out subject's units | all of the other subjects' units |
| [`loso_stimulus`](glossary.md#loso-stimulus) | the held-out subject's units of a seeded share of its stimuli | the others' units of the other stimuli |
| [`transfer_task`](glossary.md#transfer-task) | the held-out subject's units of every task | the others' units of one training task |
| [`enrollment`](glossary.md#enrollment) | the held-out subject's units outside the calibration share | all of the other subjects' units |
| [`hold_out_groups`](glossary.md#hold-out-groups) | every unit of a seeded group of subjects, one model per group | all of the other subjects' units |
| [`hold_out_stimuli`](glossary.md#hold-out-stimuli) | every subject's units of a seeded share of the sentences, one fold | every subject's units of the other sentences |

**Model selection never sees the held-out subject.** Validation units come from two named training subjects, drawn
from the seed. The [held-out subject](glossary.md#held-out-subject) is only ever in test and
[calibration](glossary.md#calibration), and calibration units are never scored. The promises below are checked from
the data while each fold is built:

- No subject is in two of train, validation and test, and none of the three is empty. A fold that cannot keep this
  is skipped, with its reason kept.
- Where a [stimulus](glossary.md#stimulus) is held out, its [near-duplicates](glossary.md#near-duplicate) go with it.
- A unit with no role is excluded, and the fold counts why.
- Under `loso_stimulus`, the other subjects' units of a held-out stimulus are never trained on. They stay in reader
  galleries as [gallery-only readings](glossary.md#gallery-only-reading): they are a held-out stimulus's only other
  readers, so without them a reader gallery has nothing to score.

## Frames, fits and batches

| Part | What it does | The rule that keeps it honest |
| --- | --- | --- |
| frame | reads every epoch the same way: kept channels, [reference](glossary.md#reference), rate | a row with a gap reads zero and is marked invalid, as a whole |
| z-score | each channel's mean and deviation | fitted on the training role only |
| alignment | Euclidean alignment: one matrix per subject, from that subject's own epochs | uses no label; its basis says it saw the held-out subject |
| resampling | each recording once, per span | windows keep one length after it |
| band power | mean envelope per epoch, channel and band | an epoch with a gap is NaN, not a guess |
| batch | epochs end to end, with offsets, roles, subjects and text ids | no padding; a failed pack leaves it empty |

A fit carries its [basis](glossary.md#fit-basis): `TrainSplit`, `Enrollment` or `Unsplit`
(`crates/the-view/src/transform/mod.rs`, `Basis`). A frame's id changes with its fold, and packing refuses a fit
made in another frame. So a fit from one fold is never applied in another.

## Verdict: a number never travels alone

![A made-up query ranked against its 3-word length bin by the model and by a length floor, on the same candidates.](img/verdict-basis.svg)

A rate means nothing without the size of the gallery it was ranked in. So a
[`Metric`](glossary.md#metric-with-basis) carries everything its value depends on
(`crates/the-verdict/src/metric.rs`, `Metric`, `Basis`). No formatter prints the value alone.

| Field | Holds |
| --- | --- |
| `value`, `ci` | the mean over the scored [queries](glossary.md#queries), and its bootstrap interval |
| `chance`, `p` | the mean of each query's own [chance level](glossary.md#chance-level); for top-K, how likely that many hits are by chance |
| `basis` | dataset, [gallery](glossary.md#gallery) and its key, [positives](glossary.md#positives), query counts, denominator, candidates, fit, model fit |
| `floors` | the comparison with every [floor](glossary.md#floor), cleared or not |

- **The gallery is built per query.** A query with no positive among its candidates is left out and counted, never
  scored as zero.
- **Chance holds against a scorer with no brain in it**: exactly on text galleries, whose bands are fixed
  [length bins](glossary.md#length-bin), and on reader galleries when each subject's readings are exchangeable across
  stimuli, unless the basis says [stimulus-and-position-locked](glossary.md#position-locked).
- **A [floor](glossary.md#floor) is a score with no brain in it.** It ranks the same queries, candidates and
  positives as the model: by word count, by word pieces, by gaze features, or by the place a reading was
  presented at (its task and position).
- **[Clearing a floor](glossary.md#clears-a-floor) is paired.** Score minus floor, per query, must lie above 0. An
  unmet floor is shown, not hidden.
- **[Fit honesty](glossary.md#fit-honesty).** A scoring is refused when anything it fitted saw a query.

Word readings are scored on word galleries (`crates/the-verdict/src/gallery/vocab.rs`, `crates/the-verdict/src/rank/balanced.rs`):

| Reported | What it says |
| --- | --- |
| [balanced top-k](glossary.md#balanced-top-k) on a [`vocab:K`](glossary.md#vocabulary-gallery) gallery | top-k per word, then over words; chance `k / K` |
| unbalanced top-k | top-k over every query; the frequency floor is compared here |
| outside share | how many queries fell outside the `K` words and were not scored |
| floors | frequency, characters, length, position and gaze, on the same queries |

Intervals draw whole sentences, not words, since the words of one sentence are not independent
(`crates/the-verdict/src/stats/clusters.rs`).

## Statistics and the scorecard

![One bootstrap draw lights the same queries for score and floor, and the paired interval of their difference lies above 0.](img/verdict-scorecard.svg)

A [scorecard](glossary.md#scorecard) is the metrics of one scoring, with each query's own numbers kept so a floor can
be compared query by query (`crates/the-verdict/src/scorecard.rs`, `Scorecard`).

| Reported | What it says |
| --- | --- |
| interval | how far the mean moves when the queries are drawn again ([bootstrap](glossary.md#bootstrap)) |
| paired interval | the same draws for score and floor; above 0 means the floor is cleared |
| `p` | how likely this many top-K hits are at the chance level |
| permutation tests | whether a result could be a trick of the pairing |
| sweep summary | mean, deviation, range and chance over folds, and each fold's own basis |

The code is under `crates/the-verdict/src/stats`. Folds scored on different bases are refused
(`VerdictError::MixedFolds`). Floors and scorecards are store artifacts, so a stopped sweep keeps its finished folds.

Two statistics need one model that saw none of the subjects it scores, which only
[`hold_out_groups`](glossary.md#hold-out-groups) gives; under `loso` each subject has its own model, and both refuse.

| Statistic | What it may claim | Code |
| --- | --- | --- |
| [bits lower bound](glossary.md#bits-lower-bound) | at least `L` bits of rank law for clusters like these, under this model, on this gallery of `N` | `crates/the-verdict/src/bits/mod.rs`, `bits_lower_bound` |
| [whole-subject sign flip](glossary.md#subject-sign-flip) | a shared mean of the embeddings; not from a brain-free floor when that floor, through the same pipeline, does not reject and its smallest `p` is at most `alpha / 10`; never more than that about brains | `crates/the-verdict/src/flip/paired.rs`, `shared_mean_test` |

A bits lower bound belongs to its gallery of `N` candidates and is never compared with one on another gallery. A
scorecard's bound sits beside every floor's on the same subjects; a floor without one is listed with its refusal.

## Running it

This page quotes no score: a number belongs with its gallery, its basis and the command that printed it. Run these
and read the basis each one prints.

```sh
# No data needed: the chain of views, a frame to batches, and two galleries, each on a made-up dataset
cargo run -p the-view --example fold_to_samples
cargo run -p the-view --example train_batches
cargo run -p the-verdict --example trial_gallery
cargo run -p the-verdict --example reading_gallery
# The views of a built dataset: also `masks` and `splits` (without --dataset each runs on a made-up one)
cargo run --release -p the --example epochs -- --dataset zuco1
# The brain-free floors of every leave-one-subject-out fold
cargo run --release -p the-cli -- verdict floors --dataset zuco1 --gallery cross-reader-band:1 --loso
# A model's embeddings, each subject held out in turn
cargo run --release -p the-cli -- verdict score --embeddings run.npz --loso --trained-on-all-but-holdout
```

Use `--trained-on-all-but-holdout` only for an archive exported from the checkpoint that held that subject out;
otherwise list the subjects with `--trained-on`. In Python (`bindings/python/examples/evaluation/train_batches.py`,
`bindings/python/examples/evaluation/verdict_scorecard.py`):

```python
import the
store = the.Store(root)                                   # any folder
the.view.synthetic(store, 'trial_cohort', 'trials')       # a made-up dataset: no data needed
view = the.view.View(store, 'trials')
epochs = view.epochs('trial', view.stream('neural'))
masks, splits = view.masks(epochs, 'trial'), view.splits('loso', 'trial')
frame = view.frame(epochs, reference='average', rate=250).fold(masks, splits, 0)
batch = frame.pack(frame.role('train')[:8], frame.fit('zscore'))

embeddings = the.verdict.Embeddings.load('run.npz')
card = the.verdict.score(embeddings, trained_on='all-but-holdout', gallery='cross-reader-band', tol=1, holdout='S0')
print(card.top1)                                          # value, interval, chance, p, basis and every floor
```
