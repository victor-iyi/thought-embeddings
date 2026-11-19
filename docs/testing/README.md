# Testing

The tests run through `testguard` (`tools/testguard`), a runner that knows how much memory the machine has. It keeps
a budget for every test binary, runs binaries side by side only while their budgets fit, and skips a binary that
already passed on the same input. This page says what it does, what its budgets mean, and how to change them.

CI is on the next page: [CI](ci.md). It lists the jobs, the memory canary, the nightly build and the plan for GPU
tests.

- [What can go wrong](#what-can-go-wrong)
- [What the check script runs](#what-the-check-script-runs)
- [testguard in one picture](#testguard-in-one-picture)
- [Budgets](#budgets)
- [How to update the budgets](#how-to-update-the-budgets)
- [The result cache](#the-result-cache)
- [Run it](#run-it)

## What can go wrong

A test suite can fail in ways that are not bugs in the code:

| Failure           | What causes it                                                   | What prevents it                                            |
| ----------------- | ---------------------------------------------------------------- | ----------------------------------------------------------- |
| out of memory     | several large test binaries at once on a small runner            | budgets and a memory-aware scheduler                        |
| a runaway test    | a loop that never ends, or a lock that is never freed            | a kill limit per binary, a timeout per CI job               |
| platform drift    | a result that holds on one operating system or architecture only | Linux and macOS jobs, an ARM job at night                   |
| thread dependence | a result that changes with the number of cores                   | a night pass at one thread and one with every core free     |
| cost              | the same tests run again when nothing they read has changed      | the result cache, and a cheap docs job for docs-only changes |

## What the check script runs

`scripts/check.sh` is everything CI runs. The steps are named by the `echo '==> ...'` line that opens them:

| Step             | What it does                                                                 |
| ---------------- | ---------------------------------------------------------------------------- |
| `portability`    | fails on any home path in the repository                                     |
| `rustfmt`        | `cargo fmt --all -- --check`                                                 |
| `clippy`         | `cargo clippy --workspace --all-targets -- -D warnings`                      |
| `tests`          | the test binaries through testguard, then the doctests through cargo         |
| `benchmarks`     | every benchmark once on tiny input, through testguard, so it has budgets too |
| `examples`       | the self-contained examples, many of which assert what they print            |
| `docs`           | `cargo doc` with warnings as errors                                          |
| `python package` | the maturin build, the stubs, ruff and pytest                                |
| `parity oracle`  | the independent MAT reader's own checks                                      |

`scripts/check.sh --rust-only` and `--python-only` run one half. CI uses them to run the halves as separate jobs
(`scripts/check.sh`, usage line). `--docs-only` runs the small set a docs-only change needs: the portability check, the
two tests that read the docs (`docs_citations` and `docs_crates` of the crate `the`) and `cargo doc`. The portability
check runs in every mode.

The test step passes `--require-budgets`, so a new test binary without a budget entry fails the check until its
budget is measured ([How to update the budgets](#how-to-update-the-budgets)).

Doctests are not executables, so testguard cannot run them. The script runs `cargo test --doc` after it. The Python
extension `the-py` is left out of the Rust test run, since pytest runs it against the built package.

## testguard in one picture

```mermaid
flowchart LR
  cargo["cargo test --no-run<br/>every test binary"] --> plan["schedule<br/>longest time budget first"]
  plan --> run["measure each binary<br/>peak memory, wall time"]
  run --> judge["judge against<br/>its budget"]
  judge --> report["table on stdout<br/>JSON report"]
  cache[("result cache")] -.skip a binary that passed.-> plan
  run -.record a pass.-> cache
```

In words:

1. `testguard run -- <cargo test args>` builds the tests with `cargo test --no-run --message-format=json`. It collects
   every test executable with its package and target (`tools/testguard/src/discover`).
2. It starts each binary through a small child of itself, `testguard measure`. The child waits for the binary and
   reads the peak memory and wall time the operating system kept for it, then prints one JSON line. This needs no
   `unsafe` code.
3. It runs binaries side by side while the sum of their memory budgets stays under a fraction of the usable memory,
   and while the count stays at or under half the cores, rounded up (`tools/testguard/src/schedule`). The binary with
   the longest time budget starts first, so the run does not end on one long binary.
4. Usable memory is the cgroup limit on Linux and `hw.memsize` on macOS. Inside the CI memory canary it is the
   canary's 6 GB, not the machine's ([CI](ci.md#the-memory-canary)).
5. A binary that is bigger than the capacity runs alone. It does not stall the queue.
6. Each binary prints a `start:` line when it starts, and an `ok:`, `FAILED:` or `TIMEOUT:` line when it ends, with the
   end of its output if it did not pass. A binary that runs past its kill limit is killed with every process it
   started, and named. The kill limit is three times its `wall_secs`, and never under 120 seconds.
   `--timeout-secs N` sets one limit for every binary.
7. A binary that passes is written to the result cache at once, not when the whole run ends, and the JSON report is
   rewritten after every binary. A job that is cancelled or runs out of time keeps what finished.
8. The table and the final JSON report follow.

Each binary gets `RUST_TEST_THREADS` and `RAYON_NUM_THREADS` from its budget entry, or a fair share of the cores. The
fair share gives every binary two threads where the machine has two cores (one thread would serialize libtest), and
shares the cores out so none sit idle: 3 cores run 2 binaries at 2 threads. `--threads N` sets one count for every
binary. The nightly build uses `--threads 1` for one thread. `--threads 0` leaves the count unset, so every binary
uses all the cores.

## Budgets

The budgets live in `ci/budgets.toml`. One entry per test binary, named `package:target`:

```toml
[default]
rss_mib = 512
wall_secs = 300

[binary."the-cli:verdict"]
rss_mib = 35
wall_secs = 14
```

| Field       | Means                                          | When it is exceeded                                       |
| ----------- | ---------------------------------------------- | --------------------------------------------------------- |
| `rss_mib`   | the peak memory the binary should need, in MiB | the run fails when the peak passes 1.25 x budget + 64 MiB |
| `wall_secs` | the time it should need                        | a warning; at three times it (at least 120 s) it is killed |

A binary with no entry gets `[default]`. A benchmark smoke run is named `bench/<name>`, since the-bench has a test
and a benchmark with the same name.

**Budgets per operating system.** Memory differs between Linux and macOS, so an entry can sit in a section of its
own system: `[linux.binary."the-store:blob"]` or `[macos.binary."the-store:blob"]`. Only an entry in the section of the
system the run is on is calibrated, and gets the strict limit above. Any other entry (the shared `[binary.*]` list, the
other system's section, or `[default]`) was not measured here, so it fails only when the peak passes 2 x budget +
128 MiB, and the table shows `GREW` when the peak passes the strict limit. That keeps a first run on a new system from
failing on a difference that is not growth. Run `--update-budgets` on the system to calibrate it: it writes into that
system's section.

**What the peak is.** The peak is the largest single process in the tree of a test binary, as the operating system
reports it (`getrusage`), not the sum of the processes. A test that runs several programs at the same time is
under-reported. The scheduler adds up the budgets of the binaries it runs side by side, so a binary like that should
have a budget that covers its children, or `threads = 1`.

A failure names the binary, the measured peak and the budget, and says how to update it. The slack of 25 percent plus
64 MiB is there so that a budget fails on growth, not on noise.

Time over budget only warns. Wall time swings with load, and a failure there would teach people to ignore it.

The budgets decide what runs together, so a budget that is too high wastes time and one that is too low breaks the
run. They are measured, not guessed.

## How to update the budgets

After a test binary is new, or has grown on purpose:

```sh
cargo run -q -p the-testguard -- run --update-budgets -- --package the-verdict --package the-cli
```

It runs the named tests, then rewrites `ci/budgets.toml`: each measured binary gets its peak memory times 1.5,
rounded up, and its wall time times 1.5 with a floor of 10 seconds, in the section of the system it ran on. It keeps
the entries for binaries it did not run. It keeps each entry's thread count. It does not keep hand-written comments in
the file. It ignores the result cache, so every named binary is measured, not skipped.

Read the diff before keeping it. A budget that doubled is a finding: ask why the test needs the memory.

Run it on a quiet machine. Memory does not depend much on load, but wall time does.

## The result cache

Run `testguard` with `--cache DIR` and a binary that passed is skipped the next time its key is the same
(`tools/testguard/src/cache/mod.rs`, `key`). `scripts/check.sh` turns the cache on when `TESTGUARD_CACHE` is set. CI
sets it and keeps the folder between runs.

The key is a BLAKE3 hash of:

| Part                                 | Why it is there                                                        |
| ------------------------------------ | ---------------------------------------------------------------------- |
| the executable's bytes               | every `.rs` change reaches the key here, through the compiled code     |
| every other executable of the build  | a test may start a binary or an example, and those are not its own code |
| the arguments it runs with           | a different filter is a different run                                  |
| the environment it can read          | `THE_*`, `PROPTEST_*` and `RUST_*`, except the test thread count       |
| the sorted list of tracked paths     | a file added, removed or renamed changes what a test can find          |
| every tracked file that is not `.rs` | docs, tomls, fixtures and Python are data a test may read when it runs |
| the workspace `.env`, or its absence | `THE_*` variables a test may read come from it                         |

**The rule is conservative on purpose.** Any change to a tracked file that is not Rust re-runs every binary. A new
line in a doc is enough. A change that rebuilds any program of the build (the `the` binary depends on every crate)
does too. That wastes some runs and never skips a needed one.

**Its limits.** The key cannot see:

- a file outside git other than `.env` (an untracked fixture, or a dataset under `res/`): a test that reads one can
  pass from the cache after the file changed. A run with `--ignored` or `--include-ignored` is for that reason never
  cached (`tools/testguard/src/cache/mod.rs`, `reads_untracked_data`);
- the machine: a binary that passed on a Mac is not proof for Linux, so the cache key does not cross operating
  systems (CI keys the cache folder on the OS and the toolchain);
- time and randomness a test reads from the clock, the network or an unseeded generator.

If `git ls-files` fails, the cache turns itself off with a warning. It is never silently stale. The folder keeps at
most 4,096 entries and drops the oldest.

Pass nothing to run without a cache. A local run does exactly that.

Budgets, the report and `closures.lock` are written by staging a file beside the target and renaming it, so a run
that stops half way never leaves a torn file (`tools/testguard/src/fsio/mod.rs`, `write_atomic`).

## Run it

All binaries of two packages, with a report:

```sh
cargo run -q -p the-testguard -- run --report res/tmp/report.json -- --package the-store --package the-view
```

The last lines look like this (from one such run, with the budgets of `ci/budgets.toml` in force; the middle rows
are left out):

```text
binary                 result     wall s    peak MiB  budget MiB  verdict
the-store:blob         passed        3.6        27.1          41  ok
the-store:lib          passed        3.7        89.5          98  ok
the-view:band          passed       36.4        67.3          98  ok
the-view:cancel        passed       21.5        69.5         114  ok
24 binaries: 24 passed, 0 cached, 0 failed, 0 timed out; budgets may add up to 14746 MiB (60% of the 24576 MiB usable), at most 5 binaries at once
```

A second run with `--cache res/tmp/guard-cache` says `cached` for every binary that passed and did not change.
The testguard's own tests build a tiny package and check the budgets, the cache and the thread counts on it
(`tools/testguard/tests/guard/main.rs`).
