# Devices

A device name is a short string. `Compute::resolve` (`crates/the-compute/src/device/mod.rs`) turns it into one open
device and tells the rest of the system what that device is.

## The names

| Name | Means |
| --- | --- |
| `auto` | the first backend of this build that reports a device |
| `flex` | Burn's pure-Rust CPU backend, device 0 |
| `metal`, `cuda`, `rocm`, `vulkan` | that backend's device 0 |
| `cuda:1` | any backend name with `:INDEX`: that backend's device number `INDEX` |

The names are the closed set `Backend::ALL`. The command line and Python list the same five.

## How a name is chosen

```mermaid
flowchart TD
  a["the device argument"] -->|"none"| e{"THE_DEVICE set?"}
  e -->|"yes"| n["that name"]
  e -->|"no"| auto["auto"]
  a -->|"a name"| n
  n --> p["parse: auto, or backend[:index]"]
  auto --> o["first of cuda, metal, rocm, vulkan, flex<br/>that is compiled in and opens a device"]
  p --> c{"backend compiled in?"}
  c -->|"no"| ne["NotCompiled: names the cargo feature"]
  c -->|"yes"| i{"that index on this machine?"}
  i -->|"no"| nd["NoDevice: says how many there are"]
  i -->|"yes"| d["the open device"]
  o --> d
```

- An argument beats `THE_DEVICE`. `THE_DEVICE` is read with `the_store::env_var`, so a workspace `.env` fills it.
- The order of `auto` is `the_compute::BUILT`: `cuda`, `metal`, `rocm`, `vulkan`, `flex`, keeping only what the build
  compiled in. Flex is always last and always there, so `auto` always finds a device.
- A recipe's `exec.device` is `auto` unless it names one. It is never part of a run's key
  ([Training](../training/README.md)).

## What a missing backend says

Nothing falls back silently. The three refusals are `ComputeError` variants
(`crates/the-compute/src/error.rs`):

| Case | Variant | The message says |
| --- | --- | --- |
| a name that does not parse | `Spec` | the choices: `auto`, each backend, an optional `:INDEX` |
| a backend this build lacks | `NotCompiled` | the command that builds it: `cargo build --release --features the-compute/<feature>` |
| an index the machine lacks | `NoDevice` | how many devices of that backend the machine has |

The features are `metal`, `cuda`, `rocm` and `vulkan` (`Backend::feature`). Flex has none.

## What a device is

`DeviceIdentity` (`crates/the-compute/src/device/identity.rs`) is read from the device once. It goes into a run's
first event and every state card.

| Field | Holds |
| --- | --- |
| `id` | the name with its index: `flex:0` |
| `name` | the device's own name, or the CPU architecture for Flex |
| `memory_bytes` | the device's memory where the backend reports it; `None` for every backend today |
| `unified_memory` | whether an upload is a copy inside host memory |
| `floats` | the float types the device computes in |
| `fingerprint` | BLAKE3 of backend, name, CubeCL's compile target, OS, CPU architecture, OS version and the exact Burn and CubeCL versions |

`the devices ls` prints the identity of every device of every compiled-in backend. `--json` prints every field of the
table above, with the whole fingerprint.

```sh
the devices ls
```

```text
backends compiled in: flex
device     name                         memory  unified  floats
flex:0     aarch64 CPU                       -  true     f64,f32,f16,bf16
```

## One setup per process

`init` (`crates/the-compute/src/runtime/mod.rs`) runs before the first device. `Compute::resolve` and `devices` call
it, so a host rarely does. It takes one `Settings` value:

| Setting | Meaning |
| --- | --- |
| `autotune` | how hard CubeCL searches for the fastest kernel of a new shape: `minimal` (default) or `balanced` |
| `compile_cache` | whether compiled kernels are kept for the next process (default yes) |
| `tuning` | the folder everything lives under; absolute |

A second call with the same settings does nothing. A second call with other settings fails with
`AlreadyInitialised`. It fails with `ConfigAlreadyRead` when Burn's or CubeCL's configuration was read from files or
variables before `init`; `devices` then lists nothing. A relative tuning path fails with `RelativePath`. Autotune is `exec.autotune` in a recipe, and
it changes speed, never a result, so it is not keyed.

Burn's own settings (fusion, the autodiff log) are set from their defaults in every build. A `burn.toml` in the
working directory or above it is ignored, on Flex as on a GPU backend. So are `cubecl.toml`, `BURN_DEVICE` and the
`CUBECL_*` variables.

## The tuning folder

CubeCL writes what it learned about this machine into one folder, the [tuning folder](../glossary.md#tuning-folder):
`<store>/local/compute/<16 hex digits>` (`the_compute::runtime::tuning_dir`). The store keeps it in its
[local area](../store/local-areas.md) `compute`.

The 16 digits are a [build fingerprint](../glossary.md#build-fingerprint): the OS and its version, the CPU
architecture, the exact Burn and CubeCL versions, and the backends compiled in. They are not the device
fingerprint. CubeCL's configuration must be fixed before any device opens, and nothing that identifies a GPU driver can be read until one does. So:

- A new OS, Burn, CubeCL or backend set starts a clean folder.
- On CUDA or ROCm, a driver upgrade without an OS upgrade keeps the folder. On Metal the driver ships with the OS,
  so an OS upgrade covers it.
- CubeCL keeps each device's kernels apart inside the folder.

`Compute::tuning_digest(&Cancel)` is BLAKE3 over the folder's files (name, size, bytes); it stops between files when
the cancel flag is set. A run records it in its first event,
every state card and every resume event, so a later reader can tell whether the kernels moved
([Determinism](../training/determinism.md)). `the devices warm` fills the folder before a run
([Shapes](shapes.md)).

## Try it

```sh
cargo run -p the-compute --example devices
```

```text
backends compiled in: flex
  flex:0    aarch64 CPU              unified memory: true  floats: f64,f32,f16,bf16     fingerprint daa2a4f7fbdebed9
auto picks: flex:0
  f32: computes in F32, loss scale 1
  f16: refused (`f16` is refused on flex:0: it needs the precision check ...
  bf16: refused (`bf16` is refused on flex:0: it needs the precision check ...
```

The example (`crates/the-compute/examples/devices.rs`) uses a temporary tuning folder. A real host passes the store's
`compute` area. With a GPU backend compiled in, for example `--features metal`, that backend is listed too.
