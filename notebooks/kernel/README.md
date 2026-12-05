# The Rust kernel

`the-rust`, shown in Jupyter as **Rust (the)**: Rust cells on `evcxr_jupyter` 0.23.0, with this project already
linked in. No Python runs in it. It runs on your own machine, and is built for its GPU: `metal` on a Mac, `cuda`
where an NVIDIA driver answers, else the CPU. Rust notebooks are for reading the code; long GPU work belongs in the
Python notebooks, which also run on Colab.

## Set it up: one command per machine, `notebooks/kernel/setup.sh`

Run it in a terminal, from the workspace folder: `notebooks/kernel/setup.sh --install`. A notebook does not run it.

| Step         | What it does                                                                   | On a rerun       |
| ------------ | ------------------------------------------------------------------------------ | ---------------- |
| `tools`      | checks the pinned toolchain with `rust-src`, `evcxr_jupyter` 0.23.0, `jupyter` | `found`          |
| `template`   | builds everything a cell links against, once, in `target/evcxr/template`       | `found, skipped` |
| `check`      | asks cargo to build again; nothing may compile. Then writes the marker         | `found, skipped` |
| `kernelspec` | writes `the-rust` into Jupyter's data folder                                   | `found, skipped` |

> [!NOTE]
> Without `--install` it installs nothing: when a tool is missing it prints the command to run and stops. With it, it
> installs rustup, the pinned toolchain with `rust-src` and `evcxr_jupyter`. On x86_64 Linux rustup and
> `evcxr_jupyter` come from pinned releases, checked by SHA-256; elsewhere rustup is yours to install and cargo
> builds `evcxr_jupyter`. Without `jupyter` on the path, no kernelspec is written, and no notebook can select the
> kernel: install Jupyter and run it again.

Options: `--install`, `--features LIST` (`""` is the CPU only), `--jobs N`, `--remove`. A first build takes `metal`
on macOS, `cuda` where `nvidia-smi -L` answers, else no feature; a rerun keeps the features the kernel was built with.
The kernel is built on the helper crate's own `Cargo.lock`. Before a build, the set-up stops when that lock holds a
version the root `Cargo.lock` has moved from, and says to re-derive it.
The set-up is bash for now: written in Rust it would need a build of its own before this build, and its home is
the `the` command line.

## Open a Rust notebook

Open it on the kernel **Rust (the)** (Jupyter: Kernel -> Change kernel; VS Code or Cursor: Select Kernel -> Jupyter
Kernel -> Rust (the)) and run it from the top. A plain **Rust** kernel has nothing of this project linked in: there
`use the_notebook as nb;` fails.

The first cell brings in the helper crate and the parts of the system the notebook calls:

```rust
use the_notebook as nb;

use nb::the;
use the::store::Store;
```

- Every step is a call into the system, `the`: `Store::open`, `Catalog::load`, `Compute::resolve`,
  `the::train::plan`, `the::train::run`, `the::train::evaluate`. The helper crate, `nb`, only shows values: tables,
  figures, report cards, the status strip.
- The walkthroughs work on the demo workspace (synthetic data), which `the::testing::demo_workspace` writes at
  `res/notebooks/rust-demo` (23M after the first walkthrough, by `du -sh`).
- `THE_DEVICE` names the device (`metal`, `cuda`, `flex`); unset, `Compute::resolve(None, ...)` takes the first GPU
  this build can open, else the CPU. The kernel reads it once, when it starts, so export it in the shell that starts
  Jupyter.
- The workspace's `.env` is not read. Export every `THE_*` variable a notebook needs in that same shell.
- A cell shows one value: its last expression, such as `nb::table(&frame)`.
- `nb::stop("why")` and `nb::must(result)` stop the notebook. A failed `?` does not: the next cell still runs.
  A stop ends the cell's process, so every variable is gone: run the notebook from the top again. The store still
  holds every finished run.
- Each cell is its own small library, with its own copy of the compute runtime's settings. A cell that computes calls
  `the::compute::init(&settings)` first; with the same settings it does nothing else. On the GPU each cell that
  computes pays for that set-up again, so put several runs in one cell, and run a whole plan from a terminal with
  `the train worker`.
- Each open notebook gets its own build folder, `target/evcxr/slot-1` to `slot-3`: a clone of the template. So at
  most 3 Rust notebooks run at once.
- A kernel's own messages are in `target/evcxr/slot-N.log`. The log of the kernel before it is `slot-N.log.1`.
- Do not edit under `crates/` while a Rust notebook is open, and mind other sessions that do. The next cell would
  rebuild those crates inside the slot, with nothing on screen. Shut the notebook down, run `setup.sh`, open it again.

## What it costs

Measured on this Mac (Apple M5, 24 GiB of memory), with the `metal` build.

| What                                  | Measured                                    | Read from                     |
| ------------------------------------- | ------------------------------------------- | ----------------------------- |
| first build, 5 jobs                   | 574 s; the template is 5.0G                 | `template built in`, `du -sh` |
| rerun, nothing changed                | under 1 s                                   | a timer around `setup.sh`     |
| rerun after one helper crate edit     | 7 s                                         | `template built in`           |
| a slot's clone of the template        | 1.9 s; 1.0 s to remove the old one          | a timer around `cp`, `rm`     |
| cell libraries in a slot              | one per cell, up to 165 MB; 16 took 1080 MB | `du -m` on its `libcode_*`    |
| memory of one kernel, three cells     | 4848 MiB at its peak; its cell process 258  | `ps -o rss`, twice a second   |
| `01_first_run`: train one demo run    | 32.65 s on `metal:0`, a fresh store         | the train cell's printed line |
| the same cell when the store has it   | 0.07 s, found in the store                  | the same line                 |
| the whole notebook, fresh then rerun  | 134 s, then 69 s                            | a timer around `nbconvert`    |
| the demo workspace it makes           | 23M                                         | `du -sh`                      |
| the helper crate's own `target/`      | 18G, after its tests                        | `du -sh`                      |

A slot's cell libraries are removed when the next kernel starts in it; until then they stay on disk.

## When it refuses to start

A kernel start never builds: a build there would time out with nothing on screen. Instead the launcher prints one
line where Jupyter was started, and Jupyter reports that the kernel died.

| The line says                             | What happened                                | Do this              |
| ----------------------------------------- | -------------------------------------------- | -------------------- |
| `the kernel is not built`                 | no template, or its build did not finish     | run `setup.sh`       |
| `... changed after the kernel was built`  | a source the kernel links is newer           | run `setup.sh`       |
| `the kernel was built for other settings` | another toolchain, evcxr, features or folder | run `setup.sh`       |
| `all 3 kernel build folders are in use`   | three Rust notebooks are open                | shut one down        |
| `no build folder could be chosen`         | another kernel took 20 s to start            | start this one again |

> [!CAUTION]
> `cargo clean` in the workspace removes `target/evcxr` with everything else. Shut every Rust notebook down first:
> an open one fails at its next cell.

Afterwards `the kernel is not built`, and `setup.sh` builds it all again
(574 s here).

The device cell can refuse too: a `THE_DEVICE` naming a backend the kernel was not built with stops it. Build the
kernel with that backend, `setup.sh --features cuda` say, then restart the kernel.

## Remove it

`notebooks/kernel/setup.sh --remove` removes the kernelspec and `target/evcxr`, and refuses while a Rust notebook
is open. `cargo clean` removes the build folders too, but not the kernelspec.

The helper crate's own tests build into `notebooks/rust/the-notebook/target`, which the workspace's
`cargo clean` does not reach. `cargo clean --manifest-path notebooks/rust/the-notebook/Cargo.toml` frees it; the
kernel does not use it.

## Not proven

> [!WARNING]
> Everything above was measured on one Mac with the `metal` build. The `cuda` build was built and started, with no GPU,
> in an arm64 container with the CUDA 12.6 toolkit: a kernel start compiled nothing. These have not been run:

- CUDA on a GPU: a `cuda` kernel on a real NVIDIA GPU, and the pinned x86_64 downloads on a real Linux machine.
- The kernel in a browser: only headless runs (`jupyter nbconvert --execute`) were made.
- A Jupyter started where a compiler variable (`CC`, `CFLAGS`, `SDKROOT`, `MACOSX_DEPLOYMENT_TARGET`, ...) differs
  from the terminal that ran `setup.sh`: build scripts watch them, so the kernel may build at its start.
- The lock check stops at versions. A notebook checks no lock; whether the kernel builds the facade's closure as
  the root lock does is checked by `notebooks/tools/nb.py check`.
- An edit under `crates/` while a notebook is open (above) was read from how evcxr runs cargo, not run.
