# The encoder

The thought encoder turns the EEG of a sentence into one vector. It reads windows, one per fixated word, and never
sees a channel index, so one set of weights runs on any montage.

![The encoder: per tile a fit, a montage projection, a stem, a temporal stack and a word pool; per step a gather, a word stack, a sentence pool and a head](../img/models-encoder.svg)

## Stage by stage

`Encoder` (`crates/the-nn/src/encoder/mod.rs`) has seven modules. The first five run per tile, the rest per step.

| Stage | Module | Takes | Gives | Default |
| --- | --- | --- | --- | --- |
| fit | `FitOp` (`crates/the-nn/src/batch/fit.rs`) | raw samples `[W, 4n + 21, C]` | fitted samples, a gain per window | z-score or Euclidean, from tables |
| projection | `MontageProjection` | samples over `C` channels | `[W, 4n + 21, K]` | `K = 32` filters |
| stem | `Stem` | `K` filters over time | tokens `[W, n, d_t]` | kernel 25, stride 4, `d_t = 64` |
| temporal | `RotaryStack` | tokens | tokens | 2 blocks, 8 heads |
| word pool | `WordPool` | a window's tokens | one word vector `[W, d_w]` | `d_w = 256` |
| gather | `Encoder` | the step's table of word vectors | `[B, L, d_w]` | a row per word slot |
| word stack | `RotaryStack` | the words of a reading | words | 4 blocks, 8 heads |
| sentence pool | `AttentivePool` | the words | one vector `[B, d_w]` | |
| head | `Head` | the sentence vector | `[B, d_e]` | hidden width 512 |

The defaults are `EncoderConfig::default()` (`crates/the-nn/src/config/mod.rs`), printed by
`the parts show model.encoder` ([Models](README.md)). Every size is a field of the recipe's `[model]` table. The
stem's stride must be at most its kernel; a larger one is refused with `temporal.stride` named.

`cargo run -p the-nn --example encoder_shapes` runs one synthetic tile and prints the shape after every stage. Here a
tile of 3 windows of `n = 32` tokens on 105 channels, then 2 readings of 2 words:

```text
tile samples [W, 4 n + 21, C]              [3, 149, 105]
projection [W, 4 n + 21, K]                [3, 149, 32]
stem [W, n, d_t]                           [3, 32, 64]
temporal stack [W, n, d_t]                 [3, 32, 64]
word pool [W, d_w]                         [3, 256]
word table [N + 1, d_w]                    [4, 256]
gathered readings [B, L, d_w]              [2, 2, 256]
word stack [B, L, d_w]                     [2, 2, 256]
sentence pool [B, d_w]                     [2, 256]
head [B, d_e]                              [2, 768]
```

The word table holds one row per window plus one zero row. Every empty word slot points at that zero row.

## The montage projection

The projection is what makes the encoder independent of the cap
([Montage agnosticism](../glossary.md#montage-agnosticism)). Its filters are not weights over channel indices. They
are made from where each electrode sits.

![A montage's electrode directions give a basis of spherical harmonics; learned gains and a mix turn the basis into filters](../img/models-montage.svg)

1. The montage gives each channel a position. `MontageBasis::from_positions`
   (`crates/the-nn/src/harmonics.rs`) scales each to unit length, so only its direction counts, and takes the real
   spherical harmonics up to a degree. With degree 6 that is `(6 + 1)^2 = 49` functions per channel: a matrix `Y` of
   `[C, 49]`.
2. `Y` is a constant made on the host in f64, not a parameter. It uses no trigonometry, so it is the same bits on
   every machine.
3. The learned part is small: one log-gain per degree (shared by that degree's `2l + 1` functions) and a mix `P` of
   `[49, K]`. The filters are `A = (Y diag(exp g)) P`, with shape `[C, K]`.
4. The window's samples are multiplied by `A` and scaled by `C / good`, so a recording with bad channels keeps its
   total power. A bad channel reads zero in a batch.

A new montage replaces `Y` only (`MontageProjection::rebase`). The parameters stay. A cap of 105 channels and a cap of
64 run the same weights, because `A` is rebuilt from positions.

## Time and words have positions of their own

- A token's position is a time, not an index: `t * s * 125 / rate_hz`, where `s` is the stem's stride. So a frame at
  another sample rate lands on the same scale (`POSITIONS_PER_SECOND` is 125).
- A word's position is its packed index `0, 1, 2 ...` among the words that have EEG, never its index in the sentence.
  A skipped word leaves no gap.
- Attention is rotary. Queries and keys turn by their position, base 10,000
  (`crates/the-kernels/src/oracle/rotary.rs`, `ROTARY_BASE`).

## Masks and padding

A window pads to its tile's length, a tile to its rung, a reading to its word step ([Shapes](../compute/shapes.md)).
All padding is masked:

- A key mask `[W, 1, 1, n]` is added to the scores, so a padding token gets weight exactly zero. A row with no valid
  key yields zeros.
- The pool takes a masked softmax over the valid rows only. An item with no valid row pools to zeros.
- A padding window's word vector is the word pool's bias, and it changes no other window.

So padding changes how a step is laid out and nothing it computes.

## Dropout

Every site drops at one rate (`dropout`, 0.1). A mask is a function of the run seed, the update, the site and the
row's identity (its epoch row), never of its place in a tile. The sites are numbered in order: the temporal stack's,
then the word stack's, then the head's. The feed can build the masks on the host or the device with the same bits
([The feed](../compute/feed.md)).

## What it does not do

- It does not read a channel name or index. A channel enters only through its position.
- It does not truncate. A window of more than `max_tokens` (256, so 1,024 samples at stride 4) is refused and counted.
- It does not normalise its output: the sentence vectors leave the head as they are.
- The ONNX export holds this encoder and no other model ([ONNX](../weights/onnx.md)).
