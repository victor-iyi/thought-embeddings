# Machines

What each machine this system runs on can do. The answer depends on which backends the binary was built with, and on
what the machine has.

![Three machines and the backends each has run: the laptop, the hosted Linux runner and a CUDA machine](../img/compute-machines.svg)

## The five backends

`Backend::ALL` (`crates/the-compute/src/device/mod.rs`):

| Backend | Runs on | Build it with | Always built? |
| --- | --- | --- | --- |
| `flex` | any CPU, in pure Rust | nothing: it is always there | yes |
| `metal` | Apple GPUs, through wgpu with native MSL | feature `metal` | no |
| `cuda` | NVIDIA GPUs | feature `cuda` | no |
| `rocm` | AMD GPUs, through HIP | feature `rocm` | no |
| `vulkan` | any Vulkan GPU, through wgpu with SPIR-V | feature `vulkan` | no |

The features are on `the-compute`, and `the`, `the-cli` and the Python package forward `metal` and `cuda`. For
example, `cargo build --release --features the-compute/metal` builds a binary that holds Flex and Metal. Cargo
features add code. They never change what a result is: a run's key leaves the device out.

## What has been run

| Machine | Backends | Status |
| --- | --- | --- |
| The development laptop: Apple M5, 10 cores, 24 GB, no fan | Flex, and Metal when built with it | run by the stages that built this crate |
| Hosted Linux runner (CI) | Flex | run on every change |
| A machine with an NVIDIA GPU | CUDA | not run here |
| A machine with an AMD GPU, or any Vulkan GPU | ROCm, Vulkan | not run here |

Where a backend is "not run here", the code can compile it in, but nothing about its speed or its numbers has been
checked. Say so whenever one is quoted.

`the devices ls` on a build with Metal lists `metal:0` as well as `flex:0`. On a Mac with Apple silicon the device
reports unified memory, so an upload is a copy inside RAM. `auto` then picks Metal, because `metal` comes before
`flex` in the order of `BUILT` ([Devices](devices.md)).

Timings depend on the machine and on what else runs on it. The benchmarks compare a run with the last run on the
same machine ([Performance](../design/performance.md)).

## What differs between backends

| Question | Flex | Metal | CUDA, ROCm, Vulkan |
| --- | --- | --- | --- |
| Reports its memory (`memory_bytes`) | no | no, not yet | no, not yet |
| Unified memory | yes | yes on Apple silicon | no |
| Floats it computes in | `f64`, `f32`, `f16`, `bf16` | `f32`, `f16`, `bf16` | not run here |
| Keeps a tuning state | no (the folder stays empty) | yes | yes |
| A stopped and resumed run ends on the same weights | yes, proven in CI, at any thread count | only under three conditions | not run here; recorded as `tolerant` |

The last row is [Determinism](../training/determinism.md). It is the reason a state card records the device
fingerprint, the tuning digest and the exact Burn and CubeCL versions.

## How a test picks a device

A test never names a backend. The device comes from `THE_DEVICE`, and `auto` is the default
([Testing](../testing/ci.md)). The default CI build has Flex only, so GPU code paths are covered by building them, not
by running them, until a runner with a GPU or a software Vulkan joins.

## Memory and the feed

The feed chooses between `resident` and `stream` from the device's memory ([The feed](feed.md)). No backend reports
its memory yet, so `auto` picks `stream`; a run that wants the arena on the device says `exec.feed = "resident"`.
