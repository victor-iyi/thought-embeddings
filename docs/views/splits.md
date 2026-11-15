# Views: splits

A [split](../glossary.md#split) says, fold by fold, which units train a model, which pick the model, which are scored,
and which are left out. Every split here holds one subject out per fold.

This page covers the splits view of `the-view`. Start with [Views](README.md) for what a view is.

- [The spec](#the-spec)
- [Units and stimuli](#units-and-stimuli)
- [Roles](#roles)
- [The four protocols](#the-four-protocols)
- [What every fold promises](#what-every-fold-promises)
- [Near-duplicates](#near-duplicates)
- [Reading a split](#reading-a-split)
- [When a split is refused or a fold skipped](#when-a-split-is-refused-or-a-fold-skipped)
- [The artifacts](#the-artifacts)

## The spec

A `Split` has three fields (`crates/the-view/src/splits/spec.rs`, `Split`):

| Field      | Meaning                                                                |
| ---------- | ---------------------------------------------------------------------- |
| `protocol` | how each fold gives its units a role                                   |
| `unit`     | the event kind a fold gives a role to: a sentence, or a trial          |
| `seed`     | the seed of every choice the protocol makes; `Split::new` sets it to 0 |

```rust,ignore
use the_ir::EventKind;
use the_view::{Protocol, Role, Split};

let spec = Split::new(Protocol::LosoStimulus { percent: 20 }, EventKind::Sentence).seed(7);
let splits = view.splits(&spec)?;

for (index, fold) in splits.folds().iter().enumerate() {
  let test = splits.members(index).role(Role::Test).len();
  println!("{} held out, {} validate, {test} units scored", fold.held_out, fold.validation.join(" and "));
}
```

Equal specs share one artifact. The same spec on the same units gives the same folds on every machine.

## Units and stimuli

A fold gives roles to [reading units](../glossary.md#reading-unit): events of the spec's unit kind. A unit has a
subject, a task and a [stimulus](../glossary.md#stimulus).

- The **subject** and the **task** are its recording's.
- The **stimulus** is its text's [content id](../ir/README.md#levels-and-ids). A sentence's stimulus is the sentence. A
  trial's stimulus is its class label. So "hold out a stimulus" works the same way for both.

Not every unit can take part. A unit **qualifies** when it has an extent in a neural stream. The others are
excluded and counted. Whether those samples are finite is the masks' business, not the split's.

The units of a (dataset, unit kind) are built once, as their own artifact. Every protocol, seed and share reads the
same one (`crates/the-view/src/splits/members.rs`, `Splits`).

## Roles

A unit has one of four roles in a fold, or none (`crates/the-view/src/splits/spec.rs`, `Role`):

| Role          | What the unit does                                      | Whose units                  |
| ------------- | ------------------------------------------------------- | ---------------------------- |
| `train`       | trains the model                                        | the training subjects'       |
| `validation`  | selects the model                                       | two named training subjects' |
| `test`        | is scored                                               | the held-out subject's       |
| `calibration` | fits a calibration that uses no labels; is never scored | the held-out subject's       |

A unit with no role is excluded, and the fold says why. The reasons are counted in `Fold::excluded`:

| Reason                                                                     | Under                         |
| -------------------------------------------------------------------------- | ----------------------------- |
| `aggregate recording: no subject`                                          | every protocol                |
| `no neural samples`                                                        | every protocol                |
| `no text to place by stimulus`                                             | `loso_stimulus`, `enrollment` |
| `held-out subject, stimulus not held out`                                  | `loso_stimulus`               |
| `training subject, held-out stimulus`                                      | `loso_stimulus`               |
| `training subject, near-duplicate or equal text of a held-out stimulus`    | `loso_stimulus`               |
| `training subject, another task`                                           | `transfer_task`               |
| `held-out subject, near-duplicate or equal text of a calibration stimulus` | `enrollment`                  |

## The four protocols

![Four grids of six subjects by eight sentence units, one per split protocol, each cell coloured by its role (train,
validation, test, calibration or excluded) in that protocol's fold that holds subject S4
out.](../img/view-protocols.svg)

Each grid shows that protocol's fold with S4 held out, on the synthetic `readers` dataset at seed 0: six subjects,
each with four sentences read and four listened to. `loso` scores all of S4. `loso_stimulus` scores S4 only on the
held-out stimuli (0, 1 and 3) and takes those stimuli away from everyone else. `transfer_task` trains the others on
one task only; it has one fold per training task, and the one drawn trains on `read`. `enrollment` keeps a share of
S4's stimuli (2, 3 and 4) to calibrate and never scores them. Two of the other subjects, drawn from the seed,
validate, and the rest train; `transfer_task` draws its validators per training task, so its pair differs.

`percent: 50` is a share of the held-out subject's 6 distinct stimuli, so 3 are chosen. Stimuli 2 and 3 are in both
tasks, so a chosen stimulus is chosen in both of its columns: that is why 4 cells are test under `loso_stimulus` and
5 cells calibrate under `enrollment`.

The grid draws 48 of the fixture's 54 sentence events: the units that have a text and samples (6 subjects x 8). It
leaves out the aggregate recording's 4 sentences, S1's sentence without text and S2's sentence without samples. S1's
sentence without text still validates under `loso` and `transfer_task`, so those two folds hold one validation unit
more than the grid shows.

The column numbers are indexes into `STIMULI` in `crates/the-view/src/testing/mod.rs`. The dataset is built by
`readers` in `crates/the-view/src/testing/fixtures/readers.rs`.

The same four, in a table (`crates/the-view/src/splits/spec.rs`, `Protocol`):

| Protocol                    | Folds                            | Test                                                          | Train and validation                        |
| --------------------------- | -------------------------------- | ------------------------------------------------------------- | ------------------------------------------- |
| `loso`                      | one per subject                  | all of the held-out subject's units                           | all of the other subjects' units            |
| `loso_stimulus { percent }` | one per subject                  | the held-out subject's units of a seeded share of its stimuli | the others' units of the other stimuli      |
| `transfer_task`             | one per (subject, training task) | the held-out subject's units of every task                    | the others' units of the training task only |
| `enrollment { percent }`    | one per subject                  | the held-out subject's units outside the calibration share    | all of the other subjects' units            |

`loso` stands for leave one subject out ([glossary](../glossary.md#loso)).

Three details:

- **The share.** `percent` is 1 to 99. It is a share of the held-out subject's own distinct stimuli. At least one
  stimulus is chosen, and at most all but one (`crates/the-view/src/splits/seeded.rs`, `share`).
- **Calibration.** Under `enrollment` the chosen share becomes the `calibration` role. Those units are never scored.
- **Transfer.** Under `transfer_task` each fold reports, per task it tests on, how many test stimuli the training
  side saw too (`Overlap` in `crates/the-view/src/splits/spec.rs`): exactly, once normalised, or as a
  near-duplicate. A cell is `novel` when it is another task than the training one and all three counts are 0.

Under `loso`, `transfer_task` and `enrollment` a test stimulus is also read by training subjects. That is by design.
Those protocols hold out a subject, not a stimulus.

## What every fold promises

Each promise is checked from the data while the fold is built (`Protocol` docs, same file):

1. No subject is in two of train, validation and test. The held-out subject is only in test and calibration.
2. Two named training subjects validate. Both have validation units. The held-out subject never validates.
3. Train, validation and test are not empty. Under `enrollment`, calibration is not empty either.
4. Under `loso_stimulus`, no test stimulus is in train or validation. Nor is a stimulus with an equal canonical
   text, nor a near-duplicate of one.
5. Under `enrollment`, the same holds between calibration and test.

A fold that cannot keep promise 2 or 3 is skipped, and the reason is kept (`Splits::skipped`).

The validators are drawn from the seed, among the subjects that still have units in that fold. Under
`transfer_task` they are subjects that did the training task.

## Near-duplicates

Content ids miss texts that differ only a little: a quote mark, a dash, an encoding slip. Two such sentences have
two ids but are one stimulus to a reader.

So the split also compares texts in a looser form
(`crates/the-view/src/splits/near.rs`, `NEAR_DUPLICATE`):

| Step                 | Rule                                                                  |
| -------------------- | --------------------------------------------------------------------- |
| canonical text       | the stored text, then Unicode NFKC, then lower case                   |
| equal canonical text | two ids with the same canonical text are twins                        |
| near-duplicate       | two stimuli whose word sets have a Jaccard similarity of at least 4/5 |

For example, `the cat sat on the mat` and `the cat sat on a mat` share 5 of 6 distinct words. 5/6 is above 4/5, so
they are near-duplicates (`STIMULI` in `crates/the-view/src/testing/mod.rs`).

Where a protocol holds stimuli out, a twin is held out with its twin. This is one hop: a twin's own twins are not
held out. `Fold::near_duplicates` counts the stimuli left out this way.

Two limits stop a build that this rule cannot serve, such as thousands of sentences made from one template:
`MAX_NEAR_PAIRS` (2^24 pairs kept) and `MAX_NEAR_CANDIDATES` (2^30 pairs compared), both in the same file. Past
either, the build fails and names the count.

## Reading a split

`View::splits` returns a `Splits` (`crates/the-view/src/splits/members.rs`, `Splits`).

| Call                           | Returns                                                                                        |
| ------------------------------ | ---------------------------------------------------------------------------------------------- |
| `folds()`                      | one `Fold` per fold, in subject order                                                          |
| `skipped()`                    | the folds that could not be built, each with its reason                                        |
| `members(fold)`                | the fold's units per role, as rows of `unit_rows()`                                            |
| `units(fold, role)`            | the fold's units in one role, from the selected recordings, as (recording position, event row) |
| `unit_rows()`                  | every unit of the dataset: (recording position, event row)                                     |
| `spec()`, `key()`, `outcome()` | the spec, the artifact's key, and whether this call built it                                   |
| `stimuli()`                    | the content id of every stimulus, sorted: a stimulus is its row in this list                   |
| `subject_names()`              | the non-aggregate subjects' names, sorted: row `i` is subject `i` of the units and of a frame |
| `task_names()`                 | every recording's task names, sorted: row `i` is task `i` of the units                         |
| `near(stimulus)`               | the stimuli that are near-duplicates of `stimulus` (rows of `stimuli()`), rising              |

A `Fold` (`crates/the-view/src/splits/spec.rs`, `Fold`) names the held-out subject, the training task (for
transfer), the two validators and the training subjects. It also counts units and distinct stimuli per role, the
exclusions by reason, and the near-duplicates. Its counts cover every recording of the dataset.

The artifact stores each fold's plan, not its members. `members(fold)` works the members out on first use, in one
pass on all cores. The last fold asked for is kept, so a training loop that holds one fold pays once.

`stimuli`, `subject_names` and `task_names` are the lookup tables behind the numbers in the unit columns, so a score
can name a unit's stimulus, subject and task without reading the files. `near` is the near-duplicate join of the
[next section](#near-duplicates), read back. [Verdict](../verdict/README.md) uses them to build its galleries.

A member is a row of `unit_rows()`. The same row in `Masks::units` lists the unit's epochs. That is the path from a
fold to its samples ([Views](README.md#how-the-views-join)).

## When a split is refused or a fold skipped

Refused before any work (`crates/the-view/src/splits/members.rs`, `View::splits`):

| Case                                                | Error                |
| --------------------------------------------------- | -------------------- |
| the dataset lacks `subjects.multi`                  | `ViewError::Unmet`   |
| `transfer_task` and the dataset lacks `tasks.multi` | `ViewError::Unmet`   |
| the dataset has no event of the unit kind           | `ViewError::Request` |
| the dataset has fewer than four subjects            | `ViewError::Request` |
| `percent` is outside 1 to 99                        | `ViewError::Request` |

A fold needs four subjects: one held out, two validating and at least one training.

Refused during the build: fewer than four subjects have qualifying units, or no fold at all could be built.

Skipped, with a reason, while the other folds are built:

- a subject with no qualifying unit has no fold;
- a fold where fewer than three other subjects keep units to validate and train;
- a fold where a role it needs would be empty.

## The artifacts

A split is made of two artifacts. The file names are in `crates/the-view/src/splits/mod.rs`.

**The units**, kind `view.split_units`, one per (dataset, unit kind). The key is made from the unit kind and, for
each recording, its subject, task, neural streams and the content hashes of its events, event texts and extents
tables. It is read from the store's manifests, without hashing any file.

| File                           | Shape, dtype                         | What it holds                                              |
| ------------------------------ | ------------------------------------ | ---------------------------------------------------------- |
| `units.npy`                    | `(units, 2)` i64                     | every unit, qualifying or not: recording, event; sorted    |
| `unit_columns.npy`             | `(units, 4)` u32                     | subject, task, stimulus, has neural samples (1 or 0)       |
| `stimuli.npy`                  | `(stimuli,)` u64                     | the units' content ids, sorted; a stimulus is its row here |
| `classes.npy`                  | `(stimuli,)` u32                     | each stimulus's canonical text, as a class number          |
| `near_offsets.npy`, `near.npy` | `(stimuli + 1,)` i64, `(edges,)` u32 | each stimulus's near-duplicates                            |
| `names.json`                   | JSON                                 | subject and task names, by index                           |

**The split**, kind `view.splits`, one per (spec, units). The key is made from the spec and the content hash of the
units artifact. So lowering a dataset again without changing a unit leaves the split a hit.

| File                 | Shape, dtype       | What it holds                                                     |
| -------------------- | ------------------ | ----------------------------------------------------------------- |
| `plans.npy`          | `(folds, 4)` i64   | held-out subject, training task (-1 for none), the two validators |
| `chosen.npy`         | `(chosen,)` u32    | the held-out or calibration stimuli, fold after fold              |
| `chosen_offsets.npy` | `(folds + 1,)` i64 | fold `f`'s stimuli are `chosen[offsets[f]..offsets[f + 1]]`       |
| `folds.json`         | JSON               | one `Fold` per fold                                               |
| `skipped.json`       | JSON               | one entry per fold that could not be built, with why              |

To see every protocol's split of a dataset:

```sh
cargo run -p the --example splits
```
