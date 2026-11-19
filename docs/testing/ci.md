# Testing: CI

CI runs the same script a developer runs, `scripts/check.sh`, split into jobs so a failure names its cause. This page
lists each job and what it catches, explains the memory canary, the docs-only job, the nightly build and the cache, and
gives the plan for GPU tests.

Start with [Testing](README.md) for testguard and its budgets.

- [One script, several jobs](#one-script-several-jobs)
- [What each job catches](#what-each-job-catches)
- [The memory canary](#the-memory-canary)
- [Docs-only changes](#docs-only-changes)
- [What CI costs](#what-ci-costs)
- [Caches](#caches)
- [Nightly](#nightly)
- [Reading a failure](#reading-a-failure)
- [The GPU plan](#the-gpu-plan)

## One script, several jobs

```mermaid
flowchart TD
  push["pull request, or push to the default branch"] --> changes["changes<br/>did code change?"]
  changes -->|"code"| rust["rust<br/>Linux, macOS"]
  changes -->|"code"| python["python<br/>Linux, macOS"]
  changes -->|"docs only"| docs["docs<br/>portability, docs tests, cargo doc"]
  changes -->|"push, code"| canary["memory-canary<br/>Linux, 6 GB cap"]
  changes -->|"the-compute or the lock"| metal["metal<br/>macOS, clippy, not required"]
  rust --> gate["ci<br/>the one required check"]
  python --> gate
  docs --> gate
```

The workflow is `.github/workflows/ci.yml`. A local run and a CI run cannot drift apart, because both are
`scripts/check.sh` (`--rust-only` for the Rust jobs, `--python-only` for the Python ones, `--docs-only` for the docs
job). It also runs every example that needs no real data and ends by itself
([Examples](../guide/examples.md#how-to-read-the-tables)), so the examples cannot rot.

A push builds only on the default branch. A branch with a pull request is built once, by the pull request; a second
run for the same commit would double the macOS minutes. A newer push to a pull request cancels the run it replaces. A
run on the default branch is never cancelled, so it saves the caches and every commit there gets a verdict.

## What each job catches

| Job             | Runs on                 | Runs                                | Catches                                                                                                                     |
| --------------- | ----------------------- | ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `changes`       | Linux                   | a paths filter                      | nothing itself: it decides whether the code jobs or the docs job run                                                        |
| `docs`          | Linux                   | `scripts/check.sh --docs-only`      | a home path, a broken link or citation, a stale crate table, a rustdoc warning (docs-only changes)                          |
| `rust`          | Linux and macOS         | `scripts/check.sh --rust-only`      | format, lint, test and doc failures; a binary over its memory budget; a platform difference between Linux and Apple silicon |
| `python`        | Linux and macOS         | `scripts/check.sh --python-only`    | the package build, the stubs, ruff, pyright on tools and pytest                                                             |
| `memory-canary` | Linux, in a 6 GB cgroup | the Rust tests under a memory cap   | a test suite that would run out of memory on the smaller macOS runner (pushes to the default branch only, and nightly)      |
| `metal`         | macOS                   | `cargo clippy --package the-compute --features metal -- -D warnings` | the Metal tree no longer type-checks; not required, runs only when `crates/the-compute/**` or `Cargo.lock` changes, restores the macOS `rust` cache and saves none |
| `ci`            | Linux                   | reads the results of the jobs above | nothing itself: it is the check to require                                                                                  |

Each job has a timeout sized to what a cold cache needs, plus room. A hung test must not hold a runner for the
platform's default of six hours.

The environment sets `CARGO_INCREMENTAL=0` (a fresh runner never reuses incremental files, they only cost disk) and
`CARGO_PROFILE_DEV_DEBUG=line-tables-only` (backtraces stay readable, and links need less memory and disk).
It sets `CARGO_PROFILE_DEV_BUILD_OVERRIDE_DEBUG=line-tables-only` too: the first variable does not reach build
scripts and macros, and with two levels a crate that both sides need is built twice.

The `rust` job also checks the licence of every compiled package: `crates/the/tests/licences.rs` reads the default
tree and refuses an identifier that `ci/licences.toml` does not allow.

## The memory canary

The macOS runner has 7 GB of memory and 3 cores. A Rust test suite can pass on a 24 GB laptop and be killed there.
The canary finds that on cheap Linux minutes first.

It runs on pushes to the default branch and every night, from one reusable workflow
(`.github/workflows/canary.yml`). It is not a pull-request gate and `ci` does not wait for it: it depends on the
runner image's `systemd`, and a pull request should not be blocked by runner drift. A failure is a report to read.

It builds the tests and testguard outside the cap, since a compile needs more memory than any test and is not what the
canary checks. Then it runs the tests inside
`systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0`: a control group of 6 GB with no swap, smaller than
the macOS runner. Two things then guard against running out:

- testguard reads the cgroup limit as its usable memory, so it schedules binaries under 6 GB, not under the
  runner's full memory;
- the kernel kills whatever still passes the cap, so a test that uses more than its budget says shows up as a
  killed process. The doctests run inside the cap too, so a killed doctest compile can also show there.

It has its own result cache, kept apart from the `rust` job's, because a binary that passed outside the cap is no proof
that it passes inside it.

A cap that is not applied would turn the canary into a second copy of the `rust` job. So a step before the tests
reads `memory.max` inside the scope and fails unless it is 6442450944 bytes (6 GiB).

If the user session of `systemd` cannot start on a runner, that preflight fails loudly. The fallback is
`sudo systemd-run --scope`.

## Docs-only changes

The `changes` job runs a paths filter. A change that touches only `docs/**` or Markdown does not run `rust`, `python`
or the canary. It runs the `docs` job instead: the portability scan, the two tests that read README.md and `docs/`
(`docs_citations` and `docs_crates`), and `cargo doc`. Those are the checks a docs page can break.

The `ci` job does not count a skipped job as a pass unless it was meant to be skipped. For a change to code it needs
`rust` and `python` to succeed. For a docs-only change it needs `docs`. If `changes` itself fails, `ci` fails.

Branch protection should require the job named `ci` and none of the others. The earlier required name `check (os)`
no longer exists.

## What CI costs

The repository is private, so minutes are billed. A job's time is rounded up to a minute, and a macOS minute counts ten
times. This is what one push cost, from GitHub's record of one run with warm caches:

```sh
gh run view 43677591389 --json jobs        # prints each job's start and end
```

| Job             | Runner | Wall time today | Billed minutes today | Limit today (minutes) | With Burn |
| --------------- | ------ | --------------: | -------------------: | --------------------: | --------- |
| `docs`          | ubuntu | under 1 min     | 1                    | 30                    | the owner's first push |
| `rust`          | ubuntu | 7 min 50 s      | 8                    | 45                    | the owner's first push |
| `rust`          | macos  | 8 min 17 s      | 90                   | 60                    | the owner's first push |
| `python`        | ubuntu | 5 min 20 s      | 6                    | 45                    | the owner's first push |
| `python`        | macos  | 5 min 7 s       | 60                   | 60                    | the owner's first push |
| `memory-canary` | ubuntu | 7 min 30 s      | 8                    | 40                    | the owner's first push |
| `metal`         | macos  | none yet        | none yet             | 45                    | the owner's first push |
| **A push**      |        |                 | **173**              |                       |                        |

The billed minutes are arithmetic: the wall time rounded up, times 10 on macOS (9 x 10, 6 x 10), and the sum of the
column. They count a push with code changes, where every job runs.

**The "with Burn" column is empty on purpose.** Nothing here has built the workspace with the tensor library on a
GitHub runner, so no figure exists to write down. The owner's first push fills it: run the same command on that run,

```sh
gh run view RUN --json jobs
```

and copy each job's wall time and billed minutes into the column. The limits are ceilings, not forecasts. If the macOS
jobs pass 150 billed minutes each, move the `python` job on macOS to the nightly workflow before cutting anything else.

The cost of the Burn tree has been estimated only on a stub of it, so this page gives no figure for it. The first real
run is the one to read before any limit is set.

## Caches

| Cache                  | Holds                            | Saved by                                  | Key                                                          |
| ---------------------- | -------------------------------- | ----------------------------------------- | ------------------------------------------------------------ |
| `rust-cache`           | compiled dependencies            | the default branch only; each nightly job | a shared key per job family                                  |
| testguard result cache | the keys of binaries that passed | every run, even a failed one              | OS, toolchain and lockfile hash, the commit, the attempt     |

A pull request does not save a build cache: it would fill the quota with caches nobody reuses. The testguard cache
is saved even when a binary failed or timed out, and testguard writes each pass as its binary ends, so the ones that
passed stay skipped on the rerun. A saved cache is never overwritten, so the attempt number is part of the key: a rerun
of the same commit saves what it newly passed. A restore falls back to the cache of the same commit, then the newest of
the same OS and toolchain. The key rule is on [Testing](README.md#the-result-cache).

## Nightly

`.github/workflows/nightly.yml` runs every night at 03:17 UTC, and on demand (`workflow_dispatch`). It checks what
a push does not need to prove each time (the `release` job runs on Linux; macOS gets it weekly):

| Job       | Runs on          | What it runs                                         | Catches                                                                                                                                    |
| --------- | ---------------- | ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `release` | Linux            | `cargo test --release`, then the doctests in release | overflow that a debug build catches and a release build wraps; a result that depends on optimisation; the thin LTO the shipped binary gets |
| `threads` | Linux            | all tests with `--threads 1`, then with `--threads 0` | a result that depends on the thread count; a test that passes only because another test warmed something up                              |
| `canary`  | Linux, 6 GB cap  | the Rust tests under a memory cap                    | a test suite that would run out of memory on the macOS runner                                                                              |
| `arm`     | Linux on aarch64 | `scripts/check.sh --rust-only`                       | a difference between x86-64 and ARM (the other runners are x86-64 Linux and arm64 macOS)                                                   |
| `extras`  | Linux            | the closures, the ONNX export run by tract, a `cargo check` per device feature, PyTorch and onnxruntime on the fixtures, the cache totals | a stale `closures.lock`; a device feature that no longer builds; a weight file the other side's readers refuse; caches near the quota |

| Job         | Limit (minutes) | Billed minutes |
| ----------- | --------------: | -------------- |
| `release`   | 90              | after the first run |
| `threads`   | 90              | after the first run |
| `arm`       | 60              | after the first run |
| `extras`    | 60              | after the first run |

`.github/workflows/weekly.yml` runs `release-macos` (limit 90 minutes), the release-profile tests on macOS, every
Sunday at 04:17 UTC. Both workflows start with a `changed` job: `ci/changed.sh RUNS_JSON CURRENT_RUN CURRENT_SHA
EVENT` prints `true` or `false`, comparing the head with the workflow's own last finished run, so a head already tested
is not tested again. A run started by hand always runs.

Results are specified not to depend on the thread count, so the `threads` job runs both ways and both must pass. The
first run pins every binary to one thread (`RAYON_NUM_THREADS=1`). The second leaves the count unset, so rayon and
libtest use every core of the runner. Neither is the fair-share run of the `rust` job.

Each nightly job saves its own build cache, so only the first night builds cold.

A nightly failure does not block a push. It is a report to read in the morning.

## Reading a failure

| What the log says                                                                         | What it means                                           | What to do                                                                                                 |
| ----------------------------------------------------------------------------------------- | ------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `OVER MEMORY BUDGET` in the table, then a line naming the binary, its peak and its budget | the binary used more memory than 1.25 x budget + 64 MiB | find out why; update the budget only if it is meant ([How to update](README.md#how-to-update-the-budgets)) |
| `slow (over its time budget)` in the table                                                | the binary took longer than its `wall_secs`             | none, unless it keeps growing                                                                              |
| `GREW` in the table                                                                       | the peak passed the strict limit of a budget that was not measured on this system | run `--update-budgets` on this system and commit the section                          |
| `TIMEOUT: <binary>` in the log                                                            | the binary ran past three times its `wall_secs` (at least 120 s) and was killed | find the loop or lock; the log shows the end of its output                                    |
| a killed process in `memory-canary` only                                                  | a test (or a doctest compile) does not fit in 6 GB      | lower the binary's memory, or split it                                                                     |
| a failure in `release` only                                                               | a debug and a release build differ                      | look for overflow and for undefined ordering                                                               |
| a failure in `threads` only                                                               | a result depends on the thread count                    | find the sum or the collect that is not in index order                                                     |

The `rust`, canary and nightly jobs upload the JSON report of testguard as an artifact. It has every binary's measured peak and wall time. The first runs on a new system are the ones to use for `--update-budgets`.

## The GPU plan

GPU code exists: `the-compute` has the `metal`, `cuda`, `rocm` and `vulkan` features, and the command line, the
facade and the Python package forward `metal` and `cuda`. Hosted runners only type-check them (the `metal` job, and the
nightly `extras` job's `cargo check` per feature). `.github/workflows/gpu.yml` runs the device tests by hand on a
self-hosted runner labelled `metal` or `cuda`. This is the plan for the rest.

| Where                | How                                                                                                 |
| -------------------- | --------------------------------------------------------------------------------------------------- |
| hosted Linux runners | Burn's `wgpu` backend on Mesa's lavapipe, a software Vulkan: it runs the GPU code paths with no GPU |
| Apple silicon        | Metal, on a self-hosted Mac runner chosen by a label                                                |
| NVIDIA               | CUDA, on a self-hosted Linux runner chosen by a label                                               |

Rules for the device tests:

- The device comes from `THE_DEVICE`. A test never hard-codes a backend.
- Lavapipe is exact enough to check shapes, indexing and numerics within a tolerance. It says nothing about speed.
  Timing stays in `the-bench`, on a quiet machine.
- Device memory is not host memory, and testguard measures only the host's. A GPU binary's budget is its host
  memory, and device memory needs its own check when the first model arrives.
