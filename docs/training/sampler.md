# The sampler

The sampler decides which training readings share a batch. In a contrastive loss the other readings of a batch are the
negatives, so the sampler shapes what the model must tell apart (`crates/the-train/src/sampler/mod.rs`, `Sampler`).

A batch plan is a **pure function** of three things: the seed, the epoch and the training readings. Nothing holds a
generator. Every order comes from one stateless draw, keyed by the epoch and by what is ordered
(`crates/the-compute/src/counter.rs`, `draw`, `stream::SAMPLER`). So a plan rebuilt after a restart, or on a
different number of threads, is the same plan.

On this page:

- [The two samplers](#the-two-samplers)
- [Length bands](#length-bands)
- [What every sampler keeps](#what-every-sampler-keeps)
- [A resume checks the plan](#a-resume-checks-the-plan)

## The two samplers

| Kind           | Batches are                                                      | Fields                          |
| -------------- | ---------------------------------------------------------------- | ------------------------------- |
| `length_bands` | one task, and a narrow run of sentence lengths, whole stimuli   | `batch`, `readers`, `jitter`    |
| `uniform`      | one task, in a random order with no regard to length            | `batch`                         |

`the parts show sampler.length_bands` prints the defaults. The default `batch` is 128 readings, `readers` is 4 and
`jitter` is 1.0.

## Length bands

Length is a confound: a longer sentence can give a longer reading, so a model could match brain to text by length alone.
Length bands keep the readings of one batch close in length, so length cannot separate them
(`crates/the-train/src/sampler/bands.rs`, `LengthBandsSampler`).

```text
for each task, for each stimulus s with training readers R_s:
  order R_s by a draw of (seed, epoch, s, subject); cut into groups of at most `readers`
for round g = 0, 1, 2, ...:                  round g holds group g of every stimulus that has one
  for each task:
    order that round's groups by words(s) + jitter * u,   u drawn in [-0.5, 0.5)
    fill batches with whole groups, in that order, up to `batch` readings
shuffle the batch order with a draw of (seed, epoch)
```

- Each stimulus's readers are cut into groups of at most `readers`. A batch holds whole groups.
- Groups of about the same word count sit next to each other. `jitter` moves the band edges a little every
  epoch, so the same pairs do not always meet.
- A dataset with no word counts, such as cued trials, has one length class. The same code then gives batches that
  are one task and grouped by stimulus.

## What every sampler keeps

| Property                                      | Why it matters                                                     |
| --------------------------------------------- | ------------------------------------------------------------------ |
| every training reading with a text appears once an epoch | no reading is dropped or counted twice                  |
| a batch is one task                           | a task's difficulty cannot separate negatives from positives       |
| a stimulus adds at most one group to a batch  | the same sentence's readers are positives, not stray negatives     |
| only train units are drawn                    | the sampler takes a `TrainFrame`, which has no other role          |

Tests for these are in `crates/the-train/tests/sampler.rs`.

## A resume checks the plan

A state records the digest of the epoch's plan (`EpochPlan::digest`: a BLAKE3 of the epoch and every batch's units).
A resumed run rebuilds the plan and compares. If they differ, the run refuses with `SamplerError::Changed`, naming
the epoch and both digests. A sampler that changed since the run was sealed would otherwise continue a different
training under the same key.
