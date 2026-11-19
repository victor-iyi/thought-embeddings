# The legacy arm

The legacy arm is the Python system's model, written again module by module so one of its checkpoints loads and runs
here. It is an arm of an experiment: the thing the thought encoder is compared with. It is not a recommendation.

`LegacyEncoder` is in `crates/the-nn/src/legacy/mod.rs`. A recipe picks it with `model.kind = "legacy"`.

## What it is

```text
per word slot:  fit -> [C, T] -> SpatialMixer -> RawConformer (mean over time) -> Linear     [B * L, H]
per reading:    [B, L, H] -> rotary WordStack (key mask) -> AttentivePool -> Head             [B, d_e]
```

The last line is the thought encoder's tail: the word stack, the sentence pool and the head are the same blocks
([The encoder](encoder.md)). The difference is everything before the words.

## How it differs from the encoder

| | Thought encoder | Legacy arm |
| --- | --- | --- |
| A word's input | a window of its own length, padded to a tile | one fixed window of 350 samples (700 ms at 500 Hz) |
| A word that was not fixated | no window, no slot | a zero window |
| Channels | any montage, through spherical harmonics of positions | tied to 105 channels |
| Spatial stage | a projection to 32 filters | attention across the electrodes (`SpatialMixer`) |
| Temporal stage | strided stem, rotary blocks, masked pool | a conformer (`RawConformer`), mean over time |
| Mask on time and electrodes | yes, every padding token is masked | none: zeros stay zeros through the fit |
| Mask on words | the words that have EEG | a slot counts when it holds a fixated word of the sentence; a sentence with none counts every word |
| Word position | packed index among the words that have EEG | every slot of the sentence, a word's index in it |
| Moved to another montage or rate | yes (`rebase`) | refused (`LegacyError::Rebase`) |
| ONNX export | yes | refused |

The confounds are kept on purpose. The arm is what the Python system trained, so any difference between the arms is
a difference between the designs, not a bug fixed on one side.

The Python model asks every attention for 8 heads and shrinks the number to a divisor of each width, so the mixer over
350 samples runs 7 heads where 8 were asked (`largest_divisor`, `crates/the-nn/src/legacy/mod.rs`).

## Sizes

`the parts show model.legacy` prints the defaults:

```text
model.legacy (version 1)
The Python architecture: fixed channels and one fixed window per word slot
needs: montage.positions
  channels               u32            default 105        The fixed channel count the arm is tied to
  window                 u32            default 350        The fixed window, in samples, of every word slot
  degree                 u32            default 6          The degree of the harmonic encoding on the electrode axis
  mixer_heads            u32            default 8          Heads of the spatial mixer's attention over the electrodes
  filters                u32            default 40         Filters of the raw conformer
  kernel                 u32            default 25         The temporal kernel of the conformer's first convolution
  conformer_heads        u32            default 8          Heads of the conformer's transformer layers
  conformer_layers       u32            default 2          The conformer's transformer layers
  words                  StackConfig    default { width = 256, heads = 8, layers = 4 } The word transformer
  head                   HeadConfig     default { kind = "plain", hidden = 512 } The projection head
  dropout                f64            default 0.1        The dropout rate of every site
```

Setting `model.kind` to `legacy` in a recipe resets that table to these values, not to the encoder's sizes
([Parts](../training/parts.md)).

At a text width of 768 the arm has 4,351,680 parameters, against 3,855,145 for the default encoder
([Cost](cost.md)). The first number is asserted by the doc test of `LegacyConfig::with_text`
(`crates/the-nn/src/legacy/cost.rs`), which holds the arm's closed forms. Its parameter counts are held to the built
modules and its multiply-adds to worked rows. Its element operations follow the same conventions, but no independent
count checks them: quote them as estimates.

## The feed

The arm reads a different batch. `LegacyBatch` (`crates/the-nn/src/legacy/batch.rs`) holds `B * L` windows of one fixed
length, the slot masks and the fixated flags. The feed builds it (`crates/the-train/src/feed/legacy.rs`) from the same
packed epochs as the tiles. Its dropout masks are always built on the device, since the arm has no host mask sites
([The feed](../compute/feed.md)).

A matrix of runs cannot estimate the arm's state size from a closed form, so the matrix refuses it unless told to go
on with `--force` ([Training](../training/README.md)).

## Loading a checkpoint of the Python system

```sh
the weights import --from zte FILE --model legacy --recipe RECIPE.toml --dataset DATASET
```

`import_zte` (`crates/the-nn/src/legacy/import/mod.rs`) reads a pickled dict whose `model` key holds the state dict,
and applies it to the arm in order:

1. Each key is renamed to the arm's path (nine regular expressions, in order).
2. Each fused attention projection is split into queries, keys and values.
3. The checkpoint's configuration is read into typed fields only. It must describe this arm at the given sizes, and
   per-degree gains that were frozen are refused.
4. Nothing of the arm may be missing, and nothing may be left over but the two buffers named in `UNUSED_BUFFERS`.
5. The checkpoint's harmonics replace the arm's. Whether its montage was a placeholder is kept as
   `LegacyEncoder::placeholder_montage`.

A checkpoint of another architecture or another channel count is an error that names the field and both values.

`the weights import --check FILE.npz` then compares the loaded model's embeddings with the reference ones unit by
unit, within 1e-4 absolute per value (default taken, owner to confirm).

## What is stale

A number measured under the Python system's mis-fitted length projection is "stale" wherever it is quoted
([Verdict parity](../verdict/parity.md)). The arm reproduces that system's model, not its numbers.
