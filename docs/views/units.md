# Units

A **unit** is the thing a split holds out and a score counts: one subject's reading of one sentence, or one trial.
This page is about what a [frame](frames.md) knows of its units once it is inside a fold: which epochs make each one up,
in what order, where the channels sit, and what a frame reads.

The code is `crates/the-view/src/frame/units.rs`, `positions.rs` and `reads.rs`.

## A unit and its members

A unit is a row of the units table the masks build ([Masks](masks.md)). Its **[members](../glossary.md#member)** are the epochs that belong to
it. For a reader, a unit is a sentence read once, and its members are the fixations on its words. For a trial, a unit is
the trial, and it has one member.

`Frame::unit_members` gives them all in one pass, on all cores, the same on any number of threads. It works only inside
a fold (outside one it is `ViewError::Request`). Epochs of length 0 are left out.

```text
one sentence of five words, read once (the example in the doc test of `UnitMembers`):

  member (epoch row)            r0    r1    r2    r3    r4    r5
  word index                     1     2     2     3     3     3
  ordinal (nth fixation on it)   0     0     1     0     1     2
```

Members of a unit are sorted by **word index**, then **ordinal**, then row.

| Per epoch row | Accessor | Means |
| --- | --- | --- |
| word index | `Frame::word_index` | the word the epoch's group event is, as the unit wrote it; `None` when the unit has no order (a trial, a sentence epoch) |
| ordinal | `Frame::ordinal` | the order of the epoch among those of its group event: several fixations of one word, in time order; 0 for an epoch the frame does not hold |
| word count | `Frame::unit_words` | the words the unit has as written; 0 for a trial |
| task | `Frame::task` | the unit's task, a row of `Splits::task_names` |
| unit | `Frame::unit` | the unit row; `None` outside a fold |
| unit text | `Frame::unit_text` | the content id of the unit's own text: the sentence, or a trial's class label |

### Why a sort at all

The epochs table follows the order of the events in the recording, and a reader does not always read in order. Take a
regression: the reader skips word 2, reads word 3, then goes back to word 2. Each word is fixated in the slot it is
read in, so word 3's fixations come before word 2's in the epochs table. A model that reads a sentence's words in
order needs them back in (word index, ordinal) order. The sort does that, and `the_view::testing::reading_cohort`
has this very case in its second sentence to hold it.

### Unit text is the unit's, not the epoch's

A fixation's group event is its word, and a word's text need not be its sentence's. `Frame::text` reads what the group
event carries. `Frame::unit_text` reads what the **split** read as the unit's text, so every member of a sentence unit,
fixation or word, gives the sentence's id. Scores use `unit_text`
([Units in the verdict](../verdict/units.md)).

## Where the channels sit

`Frame::positions` gives one position per kept channel, in `Frame::channels` order, from each selected recording's
montage:

| Field of `Positions` | Holds |
| --- | --- |
| `frame` | the coordinate system the positions are in (`head_metres`, ...) |
| `provenance` | how they were obtained |
| `xyz` | one `[x, y, z]` per kept channel |
| `neural` | whether each kept channel is neural |

- Two recordings that place a channel differently are an error for `positions`. Ask for each recording's with
  `positions_of(recording)`, where `recording` is its index in the dataset.
- A recording without complete positions is `ViewError::Unmet`, naming `montage.positions`. A model that needs them
  says so as `needs: montage.positions` ([Models](../models/README.md)).
- A bad channel without a recorded position reads `NaN`. It reads zero in a batch, so where it sits never reaches a
  model. `Frame::good_channels(recording)` says which are good.

Positions are compared bit for bit, so two `NaN`s of a bad channel agree.

## What a frame reads

`Frame::reads` lists every artifact a frame reads, in a fixed order, so a caller can name the exact bytes a batch comes
from. Each `Read` has a `role`, the artifact's `key`, and a `group`: a path prefix inside the artifact, or `None` for
all of it.

| Role | Artifact | Group |
| --- | --- | --- |
| `epochs` | the epochs table | all |
| `samples` | a recording | `streams/<stream>/` |
| `spans` | a recording, when its stream is resampled | the stream's spans table only |
| `resampled` | the resampled stream | all |
| `masks` | a fold's masks | all |
| `splits` | a fold's splits | all |

The order is the epochs first, then for each selected recording the sample parts (or, resampled, the spans table and
the resampled artifact), then in a fold the masks and the splits. A fit is passed beside the frame, not read by it.

This is what a run's [bill of inputs](../design/rekeying.md#exact-and-inexact-inputs) is made from. The groups matter:
a run names a recording's samples by the hash of one stream's files, so a change to another stream of the same
recording moves nothing.

## Try it

The members, positions and reads of synthetic data run in the examples and doc tests of the crate. The fixtures
`testing::reading`, `reading_cohort` (four subjects, one regression), `cap_trial_cohort`
(trials with positions) and `cap_reading` (a reading with a cap) are what they use. `cargo test -p the-view --doc`
runs them.
