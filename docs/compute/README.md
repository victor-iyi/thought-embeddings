# Compute

How a run reaches a device. One crate, `the-compute` (`crates/the-compute/src/lib.rs`), is the only place that names
a Burn backend. Everything above it asks for a device and never says Flex, Metal or CUDA itself.

## What the crate owns

| Part | What it does | Where |
| --- | --- | --- |
| Device | turns a name such as `auto` or `cuda:1` into one open device | `crates/the-compute/src/device/mod.rs` |
| Runtime | sets CubeCL up from code before the first device, with its caches in the store | `crates/the-compute/src/runtime/mod.rs` |
| Precision | says which precisions a device runs, and refuses the rest | `crates/the-compute/src/precision.rs` |
| Counter | the stateless draws everything random is made of | `crates/the-compute/src/counter.rs` |
| Ops | the one full reduction and the one index builder model code may use | `crates/the-compute/src/ops.rs` |
| Measure | device waits and memory readings | `crates/the-compute/src/measure.rs` |
| [Numerics epoch](../glossary.md#numerics-epoch) | the version of the arithmetic a trained result belongs to | `crates/the-compute/src/numerics.rs` |

## Three rules the crate keeps

- **One way to a device.** `Compute::resolve` is the only way to get one. It never calls `Device::default()`, which
  reads `BURN_DEVICE` from the environment. The test `no_crate_calls_device_default`
  (`crates/the-compute/tests/devices.rs`) searches every crate's sources for that call.
- **No configuration from files.** Burn and CubeCL would read `burn.toml`, `cubecl.toml` and `CUBECL_*` variables.
  `init` installs a configuration built from their defaults instead, so a stray file in a parent folder changes
  nothing. Every cache sits in one folder of the store ([Local areas](../store/local-areas.md)).
- **No silent fall to the CPU.** A backend that is not compiled in is an error that names the cargo feature to turn
  on. Only `auto` chooses, and it logs what it chose.

## See it

```sh
the devices ls
```

```text
backends compiled in: flex
device     name                         memory  unified  floats
flex:0     aarch64 CPU                       -  true     f64,f32,f16,bf16
```

This is the output of `target/debug/the devices ls` on the default build, which holds Flex only. A build with a
GPU backend lists that backend as well ([Machines](machines.md)).

## Pages

| Page | What it covers |
| --- | --- |
| [Devices](devices.md) | The device names, how `auto` chooses, and what a missing backend says. |
| [The feed](feed.md) | How batches reach the device: resident data, streaming, and masks on the host or the device. |
| [Shapes](shapes.md) | The shapes a step takes, and how the ladder keeps them few. |
| [Precision](precision.md) | The precisions a model runs at, and where each cast happens. |
| [Kernels](kernels.md) | The reference operations, and when a custom kernel is worth writing. |
| [Machines](machines.md) | What each machine this system runs on can do. |

The models that run on these devices are in [Models](../models/README.md). The runs that train them are in
[Training](../training/README.md).
