# The feed

The feed turns a sampler's batches into device tensors, off the thread that drives the device. It lives in
`crates/the-train/src/feed/mod.rs`; this page is about what it asks of the device.

![The feed: a step plan of integers, a worker that packs or points, a bounded ring, and the device thread](../img/compute-feed.svg)

## One step, in three stages

1. **Plan (integers only).** The sampler is a pure function of the seed and the epoch. For one batch it gives a
   `StepPlan`: the reading rows, the tiles with their [ladder](../glossary.md#ladder) shapes, the word places and the
   loss masks. No sample is touched.
2. **Worker (host).** One thread with its own bounded rayon pool turns the plan into bytes. What it makes depends on
   the feed mode below.
3. **Device thread.** `Feed::next` takes a finished step from a bounded channel and uploads it, or gathers it from the
   [arena](../glossary.md#arena), into one `DeviceBatch` (`crates/the-nn/src/batch/mod.rs`).

The fit is not applied on the host. A tile holds raw samples, and `FitOp` (`crates/the-nn/src/batch/fit.rs`) applies
the fit on the device from small tables. So both feed modes run the same device arithmetic and give the same bits.

## Two feed modes

The [resident](../glossary.md#resident-feed) and [stream](../glossary.md#stream-feed) feeds:

| Mode | What sits on the device | What a step sends | The worker's job |
| --- | --- | --- | --- |
| `resident` | every training and validation sample of the fold, once, in an arena of `[R + 1, C]` f32 and `[R + 1]` flags | integers: each window's first row and length | plan only |
| `stream` | nothing between steps | the step's tiles, zero padded, as f32 | pack each tile on the host |

- The arena's last row is zero. It is the target of every padding sample, so the gather needs no branch.
- Once built, an arena is only read. Runs of one fold share it behind one `Arc` ([Training](../training/README.md)).
  Two folds never share one: their frames and epochs differ.
- A tile of `stream` is made afresh each step. The upload moves the buffer into the tensor without a copy, because the
  tensor needs that memory anyway.

`exec.feed` is `auto`, `resident` or `stream`. `auto` is decided by `choose_mode`:

| Arena size against device memory | `auto` picks |
| --- | --- |
| at most a quarter of `memory_bytes` | `resident` |
| more than a quarter | `stream` |
| the device reports no memory | `stream` |

No backend fills `memory_bytes` today (`the devices ls` prints `-` in its `memory` column), so `auto` picks `stream`
everywhere. Name `resident` to use the arena.
`exec.feed` is an [execution setting](../glossary.md#exec): it is recorded in every card and never keyed.

## The ring

The worker packs ahead of the device, through a [ring](../glossary.md#ring). `exec.prefetch` (default 2) steps wait in a bounded channel, and the worker
holds `prefetch + 2` reusable buffers in a ring, so no step allocates its big buffers twice. The worker's pool has
`exec.feed_threads` threads, or `max(2, cores / 4)` for 0. Both bounds exist so the feed never takes the cores the
device thread needs, and never buffers an unbounded epoch.

## Dropout masks

A mask is a pure function of the run seed, the update, the site and the row's identity
([Training](../training/determinism.md)). So it can be built in either place and give the same bits.

| `exec.masks` | Where the mask is built | Cost |
| --- | --- | --- |
| `host` (default) | on the worker, by `MaskSites` (`crates/the-train/src/feed/masks.rs`), uploaded with the batch | host time and bytes |
| `device` | on the device from each window's row id | device time |

The legacy arm ([Models](../models/legacy.md)) has no host mask sites: its masks are always built on the device.

## What the feed never does

- It never truncates. A window longer than the encoder's `max_tokens` is refused and counted.
- It never reads the held-out subject. Its frame is a `TrainFrame` that holds training and validation rows only
  (`crates/the-train/src/guard/`).
- It is not in a run's key, except its version (`FEED_VERSION`, in `crates/the-train/src/keys/mod.rs`): bump it when
  the batches a recipe yields change.

## Measure it

The feed's speed is measured by the `feed` suite of `the-bench`, not stated here: this page prints no timing. The
suite needs test helpers, so a plain `the bench` leaves it out ([Benchmarks](../guide/benchmarks.md)):

```sh
cargo bench -p the-bench --bench feed
```
