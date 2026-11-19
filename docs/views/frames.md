# Frames, fits and batches

A [frame](../glossary.md#frame) is what a model asks the views for. It reads a view's [epochs](../glossary.md#epoch)
one way, can sit inside one [fold](../glossary.md#fold), and gives two things: a
[fitted transform](../glossary.md#fitted-transform) and [packed batches](../glossary.md#packed-batch).

The code is in `crates/the-view/src/frame/`, `crates/the-view/src/transform/`, `crates/the-view/src/pack.rs`,
`crates/the-view/src/signal/mod.rs` and `crates/the-view/src/resample/`. Python mirrors it in `thought_embeddings.view`.

On this page:

- [The path from epochs to a batch](#the-path-from-epochs-to-a-batch)
- [How a frame reads samples](#how-a-frame-reads-samples)
- [Asking a frame about a row](#asking-a-frame-about-a-row)
- [Fits](#fits)
- [Batches](#batches)
- [Resampling](#resampling)
- [Band power](#band-power)
- [Python](#python)
- [Speed](#speed)

## The path from epochs to a batch

```mermaid
flowchart LR
  epochs["Epochs"] --> frame["Frame<br/>channels, reference, rate"]
  frame -->|"fold(masks, splits, f)"| folded["Frame in fold f<br/>a role per epoch"]
  folded -->|"fit(Fit)"| fitted["Fitted<br/>typed by frame and basis"]
  folded -->|"pack(rows, fit)"| batch["Batch<br/>unpadded rows + offsets"]
  fitted --> batch
```

```rust,ignore
use the_view::{Batch, Fit, Reference, Role, Signal};

let signal = Signal::default().reference(Reference::Average).rate(250.0);
let frame = view.frame(&epochs, &signal)?.fold(&masks, &splits, 0)?;

let zscore = frame.fit(&Fit::zscore())?;      // fitted on the training epochs, stored once
let mut batch = Batch::default();             // reused from step to step

frame.pack(&frame.role(Role::Train)[..256], Some(&zscore), &mut batch)?;
```

The example `train_batches` runs this path and asserts every step (`crates/the-view/examples/train_batches.rs`).

An epoch is named by its row of the epochs table, as a `u32`. That is the same number
`Masks::epochs_of` gives, so a sampler can move between units, epochs and batches without a lookup.

## How a frame reads samples

Every epoch of a frame is read the same way, in this order (`crates/the-view/src/frame/mod.rs`, `Frame`):

| Step      | What happens                                                                                              |
| --------- | --------------------------------------------------------------------------------------------------------- |
| channels  | a neural stream keeps its neural channels; any other stream keeps every channel                           |
| bad       | a channel marked bad reads zero, and enters no reference and no fit                                       |
| rate      | the [`Signal`](../glossary.md#signal)'s rate, or the recordings' own rate, which must then be one rate    |
| reference | each row re-expressed against the [reference](../glossary.md#reference): `Native`, `Average` or a channel |
| gaps      | a row with a non-finite value in a good channel is invalid as a whole: it reads zero and is marked        |

The kept channels must have the same names, kinds and units in the same order in every selected recording. If not,
the frame is refused and the message names the first recording that differs.

A reference other than `Native` needs a neural stream whose good kept channels are of one kind and one unit. A gaze
stream, or a stream that mixes EEG and MEG channels, is refused rather than averaged across units.

A frame stores nothing. It is derived in one pass over the epochs table. Its id (`Frame::id`) is a key over
everything it was derived from: the dataset, the epochs, the signal, the selected recordings, the resampled
artifacts and the fold.

`Frame::fold` puts the frame in one fold of a [split](../glossary.md#split). Each epoch takes the
[role](../glossary.md#role-fold) of the unit the masks say it belongs to. The id changes with the fold.

## Asking a frame about a row

A frame says what each epoch is, so a score can be built outside the views without reading their tables
(`crates/the-view/src/frame/accessors.rs`, `Frame`). A row is an epoch's row in the epochs table. Every call returns
`None` for an epoch the frame does not hold.

| Call                  | Returns                                                                                       |
| --------------------- | --------------------------------------------------------------------------------------------- |
| `subject(row)`        | the row in `Frame::subjects` of the epoch's subject (`None` for an aggregate recording)       |
| `subject_index(name)` | the row in `Frame::subjects` of a subject's name, the number splits and batches use           |
| `text(row)`           | the content id of the epoch's text, `None` when it has none                                   |
| `stimulus(row)`       | the epoch's row in `Splits::stimuli`; `None` outside a fold or when its unit has no text      |
| `unit(row)`           | the epoch's row in the units table of the masks; `None` outside a fold                        |
| `role_of(row)`        | the epoch's role in the fold                                                                  |

`stimulus` and `unit` need a fold because only a [split](../glossary.md#split) says which units exist.
[Verdict](../verdict/README.md#where-the-readings-come-from) builds its readings from these calls.

## Fits

A `Fit` says what to fit and on what (`crates/the-view/src/transform/mod.rs`, `Fit`):

| Transform   | What it learns                                                   | Default roles | Default groups |
| ----------- | ---------------------------------------------------------------- | ------------- | -------------- |
| `ZScore`    | each channel's mean and standard deviation                       | train         | pooled         |
| `Euclidean` | `R^(-1/2)`, `R` the mean of the epochs' covariances, per subject | every role    | per subject    |

A fit is one store artifact per (frame, spec), kind `view.fit`. It is computed in f64 and read back as f32. Euclidean
shrinkage pulls toward the mean eigenvalue of the channels that have data, and only on their diagonal; a channel no
epoch of the group saw stays zero.

Three rules make a fit honest:

- **It belongs to its frame.** `Frame::pack` refuses a fit made in another frame with `ViewError::Frame`. So a fit
  from fold 0 is never applied in fold 1.
- **It says what it saw.** Its [basis](../glossary.md#fit-basis) is `TrainSplit` (train and validation only), `Enrollment`
  (the held-out subject's own epochs too, without labels) or `Unsplit` (a frame outside any fold).
- **A subject it did not fit is refused.** A per-subject fit on the training role cannot pack the held-out subject.

Rows with a gap are skipped and counted in the fit's report (`FitReport`). A group that saw no valid row has no
parameters: packing one of its epochs is refused, never filled with zeros. Bad channels enter no statistic: a channel
pair of an alignment is averaged over the epochs where both are good. They read zero after the transform too.
Directions of `R` with an eigenvalue below `1e-12` of the largest map to zero
(`crates/the-view/src/transform/eigen.rs`, `RELATIVE_FLOOR`).

A fit is keyed on what its numbers depend on: the frame without its fold, the spec, the basis, and the epochs each
group sees. So a per-subject alignment under leave one subject out is computed once and found in every other fold:
each subject's epochs are the same there. It is still applied only in the frame it was asked for in.

Verdict reports a held-out score on `TrainSplit` or `Enrollment` and refuses `Unsplit`. `Enrollment` covers a fit on
the held-out subject's calibration epochs and one on the very epochs scored (the default alignment does the second);
the roles in the fit's report tell them apart.

## Batches

A `Batch` holds packed epochs (`crates/the-view/src/pack.rs`, `Batch`):

| Field                  | Shape           | What                                                            |
| ---------------------- | --------------- | --------------------------------------------------------------- |
| `samples`              | rows x channels | every epoch's rows end to end, f32, no padding                  |
| `offsets`              | epochs + 1      | epoch `i` is rows `offsets[i]..offsets[i + 1]`                  |
| `valid`                | rows            | 1, or 0 where the row read zero because of a gap                |
| `epochs`, `recordings` | epochs          | the epoch's row, and its recording's position                   |
| `subjects`             | epochs          | a row of `Frame::subjects` (sorted, as splits number them)      |
| `units`, `stimuli`     | epochs          | the unit and stimulus in the fold, or `UNSET` outside a fold    |
| `texts`                | epochs          | the [content id](../glossary.md#content-id) of the epoch's text |
| `roles`                | epochs          | the role in the fold, or `NO_ROLE`                              |

Packing reads each sample once and writes it once. Each epoch is packed on its own core into its own slice, so the
bytes do not depend on the thread count. Packing into the same `Batch` again keeps its buffers. A pack that fails
leaves the batch empty.

## Resampling

`Signal::rate(hz)` resamples every recording whose rate differs. Each one is resampled once into an artifact of kind
`view.resampled`, keyed by the recording, the stream and the ratio (`crates/the-view/src/resample/mod.rs`).

- The ratio is reduced to whole numbers, such as 1/2 for 500 Hz to 250 Hz. Rates must be whole millihertz.
- The filter is the one SciPy's `resample_poly` designs by default: a Kaiser window of beta 5. A Python test checks
  the output against SciPy (`bindings/python/tests/test_view.py`).
- Each span is resampled on its own. An epoch's first output row is the first whose instant falls in it, and its row
  count follows from its length alone (`ceil(rows * up / down)`), so an onset spec's windows keep one length after
  resampling (`crates/the-view/src/resample/mod.rs`, `Resampled::map`).
- As in SciPy, the signal is taken as zero past each span's ends, so about `10 x max(up, down) / down` output rows at
  each end are damped. An epoch there is packed as valid.
- An epoch shorter than one output step can map to no row. It is packed as an empty epoch.

## Band power

`Frame::band_power` gives every epoch's mean envelope per channel and frequency band
(`crates/the-view/src/band/build.rs`). It is one artifact per (frame without its fold, `Bands`), kind
`view.band_power`, so every fold of a frame shares it.

```rust,ignore
let power = frame.band_power(&Bands::classic())?;   // delta, theta, alpha, beta, gamma
let alpha = power.of(row)?;                         // channels x bands for one epoch
power.gather(batch.epochs(), &mut features)?;       // a batch's epochs, in its order
```

How a value is made (`crates/the-view/src/band/kernel/mod.rs`):

1. Each span is read as the frame reads it (channels, rate, reference) and split at its gaps into runs of valid rows.
   Each run is filtered on its own, so a gap never spreads into a neighbouring epoch. A run that holds no epoch is not
   transformed.
2. A run's mean is removed, so the step from its level to the padding makes no power, and it is padded with zeros to
   at least twice its length and past the filter's tail (four edge periods, `4 / transition_hz` seconds), so the
   filter does not wrap the run's end onto its start.
3. One FFT per channel; each band's bins are kept with a raised-cosine fall of `transition_hz` (1 Hz by default,
   always positive) outside each edge. That is a zero-phase band-pass. Its half-power point sits half a transition
   outside the stated edge, so neighbouring bands overlap a little, and their values do not add up to the whole.
4. Negative frequencies are dropped and positive ones doubled, and an inverse FFT gives the analytic signal. Its
   magnitude is the envelope (the Hilbert transform's).
5. The envelope (`Measure::Amplitude`) or its square (`Measure::Power`) is averaged over the epoch's rows.

The whole run is filtered, not the epoch alone, so a short epoch (a fixation of 100 ms) is not limited to a 10 Hz
resolution by its own length. A run longer than 2^16 rows is filtered in overlapping blocks of about equal centres. Each block reads up to the
filter's tail on each side, inside the run, and removes the run's mean, not its own; a piece of the run is credited to
the blocks whose centres hold its rows (`crates/the-view/src/band/blocks/mod.rs`, `layout`). On a drifting noise run
the blocked sums stay within 1e-3 of the whole-run transform. Envelopes are never stored: only the per-epoch values.
Memory does not grow with the number of epochs of a recording, nor with the length of a run. An epoch's sums are written, in epoch order, as soon as it has no span left to read, and are then dropped.

A value is NaN for an epoch with a gap in any row, an epoch with no row, and a channel marked bad. The report counts
the NaN epochs. A Python test compares every epoch with a NumPy version of the same steps, native and resampled, with
and without the common average (`bindings/python/tests/test_view.py`).

The bytes are the same on one thread as on many. Across machines the FFT may take other instruction paths, so the
last bits can differ there.

## Python

```python
from the import Store, view

trials = view.View(store, 'trials')
epochs = trials.epochs('trial', trials.stream('neural'))
masks, splits = trials.masks(epochs, 'trial'), trials.splits('loso', 'trial')

frame = trials.frame(epochs, reference='average', rate=250).fold(masks, splits, 0)
fit = frame.fit('zscore')
batch = frame.pack(frame.role('train')[:256], fit)       # NumPy views, no copy
```

Every table is a read-only NumPy array over Rust memory. Passing `out=batch` refills a batch. A batch keeps up to
three buffers and refills one that no array holds, so a loop that keeps the last step's arrays (a tensor made from
them, say) still allocates nothing, and a held array never changes. Rows may be any ints, or a `uint32`, `int64` or
`uint64` array.

`frame.band_power(bands=None, measure='amplitude', transition=1.0)` gives a `BandPower`: `values` is
`(epochs, channels, bands)` with no copy, and `take(batch.epochs)` gathers a batch's features in its order.

`view.synthetic(store, kind, id)` builds the same made-up datasets the Rust tests use, so all of this runs with no
data. The script `bindings/python/examples/train_batches.py` walks the whole path.

## Speed

The view suite measures each step (`crates/the-bench/src/suites/view/frames.rs`):

```sh
cargo bench -p the-bench --bench view -- frame/ fit/ pack/ resample/ band/
```

It prints time, throughput, peak heap and allocations for `frame/fold`, `fit/zscore/build`,
`fit/euclidean/build`, `fit/hit`, `pack/train`, `pack/step`, `pack/step/euclidean`, `resample/build`, `band/build`,
`band/hit`, `band/long` (every trial's classic bands over one span of 2^20 rows by 16 channels) and
`band/long/half` (the same over 2^19 rows: the two peak heaps show that the heap does not grow with the span). Its
dataset has 16 channels and fixations of 8 to 10 rows, so costs that grow with the square of the channels (alignment) are
smaller there than on a dataset of a hundred channels.
