# Precision

Only `f32` is enabled. `f16` and `bf16` exist as names so a recipe can ask for them now, and a device refuses them
with a sentence that says what is still missing. When one is enabled, no model definition changes.

## What a device plans

`Compute::plan` (`crates/the-compute/src/device/mod.rs`) answers with a `PrecisionPlan`: the dtype activations are
computed in, and the loss scale.

| Asked | Answer | Compute dtype | Loss scale |
| --- | --- | --- | --- |
| `f32` | planned | f32 | 1.0 |
| `f16` | refused with `PrecisionGate` | none | none |
| `bf16` | refused with `PrecisionGate` | none | none |

`cargo run -p the-compute --example devices` prints the answers on this machine:

```text
  f32: computes in F32, loss scale 1
  f16: refused (`f16` is refused on flex:0: it needs the precision check (a gradient cosine against f32 of at least 0.999 for every parameter tensor and a step at least 1.3 times faster, on the real batch shape) and a dynamic loss scaler in the training step; neither is built)
  bf16: refused (`bf16` is refused on flex:0: it needs the precision check (a gradient cosine against f32 of at least 0.999 for every parameter tensor and a step at least 1.3 times faster, on the real batch shape), which is not built)
```

The sentence is `Precision::missing` (`crates/the-compute/src/precision.rs`). It is also the gate:

- A reduced precision must keep, for every parameter tensor, a gradient cosine against f32 of at least 0.999 on the
  real batch shape.
- It must be at least 1.3 times faster per step on that shape.
- `f16` also needs a dynamic loss scaler in the training step.

Neither check is built yet, so nothing runs in reduced precision.

`FloatKind` is a different list: the float types a device can compute in at all (`f64`, `f32`, `f16`, `bf16`). The
`floats` column of `the devices ls` shows it. `f64` is for reference tests only.

## Precision is keyed

`Precision` is keyed: a recipe that asks for another precision is another run, because the numbers change.

## Where each cast happens

The models never call Burn's `Linear::forward` or `LayerNorm::forward`. They go through two functions in
`crates/the-nn/src/precision.rs`. On a half-precision input `Linear` panics and `LayerNorm` panics on bf16, and a
matrix product of two dtypes can return wrong values with no error on a GPU.

| Where | Rule |
| --- | --- |
| a parameter meets an activation (`lin`, `ln`) | the f32 master weight is cast to the activation's dtype, free when they match |
| layer-norm statistics | computed in `reduce_dtype`: f64 stays f64, anything narrower is widened to f32 |
| softmax and pooling | run in `reduce_dtype` too, so a half-precision activation never sums in half |
| matrix product (`matmul`) | both operands must share a dtype; checked in debug builds |
| master weights and optimiser state | always f32 |
| the montage basis | made on the host in f64, rounded once to f32 |
| a full reduction to a scalar | only `the_compute::ops::sum_all`; `Tensor::sum` is refused by a lint |

The last row has a reason that belongs to determinism: a full `Tensor::sum` reduces in an order that differs between
backends, and even between processes on one GPU. `sum_all` flattens and sums along one axis instead
([Determinism](../training/determinism.md)).

## Text targets are always f32 on Flex

The frozen text encoder's vectors are computed on Flex in f32, whatever device a run trains on. Their key leaves the
device out, so another backend is refused ([Text targets](../models/text.md)).

## The numerics epoch

The numerics epoch (`NUMERICS_EPOCH`, `crates/the-compute/src/numerics.rs`) is bumped by hand when Burn's or
CubeCL's minor version moves. A test holds it to the locked versions. It keys every trained result, so a patch
release of a package under Burn never discards a matrix of runs, and a minor release always does
([Re-keying](../design/rekeying.md)).
