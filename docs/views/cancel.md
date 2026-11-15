# Views: stopping a build

Every view build can be stopped, for example by `Ctrl-C` in the middle of a long run. A stopped build publishes
nothing, and what already finished stays in the store, so the rerun does only the rest.

This page covers the token, where a build looks at it, and what a stop leaves behind. Start with
[Views](README.md) for what a view is.

- [One token per view](#one-token-per-view)
- [What a stop leaves behind](#what-a-stop-leaves-behind)
- [Where a build looks](#where-a-build-looks)
- [Band power and memory](#band-power-and-memory)

## One token per view

A [`Cancel`](../glossary.md#cancel) is a shared stop flag. A `View` carries one, and so does every `Frame` the view
makes. Nothing in a public signature takes a token, so adding one changed no call.

| Call                 | What it does                                                                                     |
| -------------------- | ------------------------------------------------------------------------------------------------ |
| `View::with_cancel`  | the same view, whose builds poll this token (`crates/the-view/src/view.rs`, `View`)              |
| `View::cancel`       | the token the view carries                                                                       |
| `Frame::with_cancel` | the same frame, for its own builds (`fit`, `band_power`); the frame starts with its view's token |

```rust,ignore
let cancel = Cancel::new();
let view = View::open(&store, "zuco1")?.with_cancel(cancel.clone());

// Another thread, or a signal handler, fires it.
cancel.cancel();

let refused = view.epochs(&Epoch::new(EventKind::Fixation, stream));
assert!(refused.is_err_and(|error| error.is_cancelled()));
```

A stopped build returns `ViewError::Cancelled` (`crates/the-view/src/error.rs`, `ViewError`). `is_cancelled` tells
it from every other error. A store error that says it was cancelled becomes `ViewError::Cancelled` too, so a caller
checks one thing.

## What a stop leaves behind

| Left behind                                  | Why                                                            |
| -------------------------------------------- | -------------------------------------------------------------- |
| nothing of the build that stopped            | the store drops its staging folder and frees its key           |
| every artifact that finished before the stop | each is complete and keyed, so the next call finds it as a hit |

The producers all go through one function, `produce` (`crates/the-view/src/produce.rs`). It turns a build's
cancellation into the store's own cancellation. A plain error would have come back as a failed producer, and the
store would not have known the build was only stopped.

A test builds the epochs, fires the token, and checks that the masks stop with the typed error and publish nothing.
A fresh view then finds the epochs as a hit and builds the masks
(`crates/the-view/tests/cancel.rs`). A token that never fires, and one thread against eight, give the same artifacts.

## Where a build looks

A build checks the token at the start, and then at least once per batch of work.

| Build                   | Looks at the token                                                             |
| ----------------------- | ------------------------------------------------------------------------------ |
| epochs, masks, NaN runs | at entry, per recording, before each batch and each item                       |
| splits and split units  | at entry, per recording, per stimulus of the near-duplicate join, and per fold |
| resampling              | per batch and per piece                                                        |
| a fit                   | per batch and per epoch                                                        |
| band power              | per batch of spans, per prepared span and per task                             |

Two calls do not look: `Splits::members` and `Frame::pack`. They are not builds. `Splits::members` returns its
`Arc<Members>` with no error at all. `Frame::pack` returns a `Result`, but only for a misuse, for example a fit made for
another frame. It copies rows into a batch and does not poll the token.

[Verdict](../verdict/README.md) uses the same token. A stop in a view build, in a floor or in a bootstrap all come
back as one `Cancelled`, and the `the verdict` command ends with status 130.

## Band power and memory

Band power used to keep one running sum for every epoch of a recording until the recording ended. Now an epoch's sums
exist from its first span. The epoch is written, in epoch order, and dropped as soon as it has no span left. Only 4
bytes per epoch span the whole recording. The order of summation inside an epoch did not change. Two tests guard the
values: band power is the same bytes on one thread as on every core, and an epoch of several segments is the
row-weighted mean of its pieces, with epochs in their order (`crates/the-view/tests/band.rs`).
