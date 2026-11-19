# Shapes

A GPU kernel is compiled and tuned for one shape. A new shape pays that cost again, so a run keeps its shapes few and
knows them before it starts.

![Ragged window lengths are rounded up the ladder to a few tile shapes](../img/compute-ladder.svg)

## Where the raggedness comes from

A reading is a sentence with some number of words. Each fixated word is a window of EEG, and windows differ in
length. A batch of readings therefore holds windows of many lengths and a different count of words per reading.

## A tile

A **[tile](../glossary.md#tile)** is the windows of one shape: `W` windows, each padded to `n` tokens. The stem turns `4 n + 21` samples into
`n` tokens (`Tile::samples_for` in `crates/the-nn/src/batch/mod.rs`; the stride is 4, the lead 10 samples). A tile
carries `[W, 4 n + 21, C]` samples, their validity flags, each window's fit class and its dropout row id.

`cargo run -p the-nn --example encoder_shapes` prints the shape after every stage for one tile of 3 windows of
`n = 32` tokens on 105 channels:

```text
tile samples [W, 4 n + 21, C]              [3, 149, 105]
stem [W, n, d_t]                           [3, 32, 64]
word pool [W, d_w]                         [3, 256]
```

A step is one or more tiles, one per distinct token class, plus the word axis `L` of its readings.

## The ladder

The ladder (`crates/the-train/src/feed/ladder.rs`, `Ladder`) rounds every size up to a rung. It is the recipe's
`exec.ladder` table, with these fields:

| Field | Default | Rounds |
| --- | --- | --- |
| `token_step` | 16 | tokens per window, up to a multiple of it |
| `windows` | `pow2` | windows per tile: to the next power of two, at least 8; or `step64`, to the next multiple of 64 |
| `word_step` | 8 | word slots per reading, up to a multiple of it |

Two more bounds come from the code, not the recipe:

- A tile never holds more than `TILE_TOKENS` (65,536) padded tokens, unless one window of its shape already does. A
  fuller batch is cut into full tiles of the most windows the guard allows, then one tile of the rest.
- A window of more than the encoder's `max_tokens` is refused and counted, never truncated.

Padding is invisible to the maths. Padding windows and padding words are masked, and a dropout mask follows a row's
identity, not its place in a tile. So the ladder changes how a step is laid out and nothing it computes. It is an
execution detail and is never keyed.

## Know the shapes before the run

`Ladder::shapes` (same file) walks one epoch's plan and lists every distinct tile shape it will meet, sorted. That
list is what a warm-up needs.

```sh
the devices warm EXPERIMENT --dataset DATASET
```

`the devices warm` plans the experiment, takes one run for each distinct keyed recipe (its first fold and seed; a
default taken, owner to confirm), and runs one forward and one backward pass at every distinct shape of that run's
epoch. It prints each shape's first-pass
time. Afterwards the [tuning folder](devices.md#the-tuning-folder) holds the kernels, so the first steps of a matrix
on a fresh device do not pay for compiling them (`crates/the-train/src/contrastive/warm.rs`, `warm`).

| Printed per shape | Meaning |
| --- | --- |
| `tiles` | each tile's samples per window and windows |
| `words` | word slots per reading |
| `rows` | readings in the batch, padding included |
| `texts` | unique texts in the batch: the loss's columns |
| `first_ms` | milliseconds the first pass took, the device waited for |

The times depend on the machine and on what else runs. This page prints none.

## Why not one big shape

One shape for everything would mean padding every window to the longest one. The default encoder allows 256 tokens.
A median window is far shorter, so most of that tile would be zeros. A few rungs cost a few compiles and save that
work ([Cost](../models/cost.md) prints how the work grows with a window's length).
