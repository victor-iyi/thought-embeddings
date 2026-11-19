# Kernels

The models run on Burn's stock operations. No custom kernel exists today. This page says what stands in its place
and what a custom kernel must pass to land.

## The rule

A kernel lands in `the-kernels` (`crates/the-kernels/src/lib.rs`) only when a profile taken on the real batch shape
shows that the stock operation it replaces dominates a step. A kernel nobody measured is code to keep right for no
gain.

Two parts of the crate exist now. Both are plain Rust over `f64` slices, with no tensor library:

| Part | What it is |
| --- | --- |
| `oracle` | an `f64` reference of every operation the models use, each counting its work |
| `harness` | the checks a custom kernel must pass against the oracle |

## The oracle

`crates/the-kernels/src/oracle/mod.rs` holds one function per operation. Each is written to be obviously right, not
fast: the loops are sequential, the layout of every array is named, and a shape that does not match is a panic.

| Operation | Function |
| --- | --- |
| linear map | `linear` |
| 1-D convolution | `conv1d` |
| layer norm | `layer_norm` |
| GELU, with `erf` and `normal_cdf` | `gelu` |
| rotary turn | `rotary` |
| attention | `attention` |
| attentive pool | `attentive_pool` |
| z-score and Euclidean fit | `fit_zscore`, `fit_euclidean` |
| spherical harmonics of a montage | `real_harmonics`, `harmonic_index` |
| the contrastive loss, VICReg, clip scale | `info_nce`, `info_nce_unique`, `vicreg`, `clip_scale` |

Each operation that does counted work takes a `Counter`: multiply-adds (two FLOPs each) of matrix products,
convolutions and attention products, and element operations of norms, activations, softmaxes and pool weightings.
Two things use it:

- the model tests hold each Burn module to the oracle's numbers;
- the closed-form costs of [Cost](../models/cost.md) are held to the oracle's counters, so a formula on a page cannot
  drift from what a module does.

The relative error of `erfc` grows to about 4e-14 below 2, and `normal_cdf` and `gelu` inherit it for x between about
-2.8 and 0. A test holds it under 1e-13 and prints the largest error it finds
(`crates/the-kernels/tests/oracle/norm_and_gelu.rs`,
`erfc_and_the_normal_cdf_near_the_series_limit_are_good_to_about_one_part_in_1e14`; 3.7e-14 on the machine it was
written on):

```sh
cargo test -p the-kernels --test oracle erfc_and_the_normal_cdf_near_the_series_limit -- --nocapture
```

The oracle's harmonics are also what the encoder uses. They use no trigonometry, so the basis is the same bits on
every machine ([The encoder](../models/encoder.md)).

## The harness

A custom kernel lands with a twin that runs on plain slices. The `Op` trait (`crates/the-kernels/src/harness.rs`)
gives its forward and its vector-Jacobian product in `f64`. Two checks run on it:

| Check | Holds | Against |
| --- | --- | --- |
| `check_forward` | the forward | a reference, an oracle function |
| `check_gradient` | the backward | central finite differences of the forward |

Each returns an `Agreement` (values compared, largest absolute and relative difference) or the first value that
missed, as a `HarnessError`. A `Tolerance` is `|got - want| <= absolute + relative * |want|`.

## What stands in for a kernel today

Two small helpers in `the-compute` ([Compute](README.md)) exist because the stock operation was the wrong choice:

- `sum_all` replaces the full `Tensor::sum`, whose reduction order differs between backends
  ([Precision](precision.md)).
- `rows_index` builds the indices of a gather from one short range broadcast across rows, because a long `arange` on
  a fused backend is slow to build (`crates/the-compute/src/ops.rs`).

Both are built from stock operations. They are not kernels.

## Where the evidence would come from

The `compute` and `nn` suites of `the-bench` measure the stock operations. A profile that shows one dominating is the
case for a kernel. Until the suites say so, this page has nothing to add; it prints no timing.
