# Performance

This page answers one question: **how do I measure?** With the benchmarks in `crates/the-bench`.

What the design does to be fast and to use little memory is on its own page:
[Speed and memory](speed-and-memory.md).

Timings are true for one machine and one build. So every section but one gives the command that prints the number
on your machine. The exception, [Measured before and after](#measured-before-and-after), states the machine and the
method.

- [Measure with the benchmarks](#measure-with-the-benchmarks)
- [The suites](#the-suites)
- [Reading the table](#reading-the-table)
- [Reading "vs previous"](#reading-vs-previous)
- [Heap and max RSS](#heap-and-max-rss)
- [Where reports are kept](#where-reports-are-kept)
- [Measured before and after](#measured-before-and-after)
- [Measure a real file or dataset](#measure-a-real-file-or-dataset)

## Measure with the benchmarks

```sh
cargo bench -p the-bench                    # every suite
cargo bench -p the-bench --bench store      # one suite
cargo bench -p the-bench -- blake3          # only benchmarks whose name contains "blake3"
cargo bench -p the-bench -- --no-save       # measure and print; save nothing
cargo bench -p the-bench -- --json          # the report as JSON
cargo test  -p the-bench --benches          # a smoke run: every benchmark once, on tiny inputs
```

The same suites run from the binary: `the bench`, `the bench --suite store blake3`, `the bench --quick`. See
[Usage](../guide/usage.md#benchmarks) for which suites the binary leaves out.

A run is one of two kinds:

| Kind  | Started by                                      | What it does                                           |
| ----- | ----------------------------------------------- | ------------------------------------------------------ |
| full  | `cargo bench`, or `the bench` without `--quick` | warms up, takes many samples, saves a report, compares |
| quick | `cargo test --benches`, or `--quick`            | runs each benchmark once on tiny inputs; saves nothing |

A quick run proves that the benchmarks still work. It is not a measurement.

The inputs are made by the suites themselves, the same every time. Files a benchmark reads were written a moment
before, so reads come from the operating system's cache. These are warm-cache figures.

The whole description is in the crate's own page, `crates/the-bench/src/lib.rs`. The options are in
`crates/the-bench/src/options.rs` (`USAGE`).

## The suites

| Suite     | What it measures                                                                           |
| --------- | ------------------------------------------------------------------------------------------ |
| `store`   | hashing, keys, publishing, verifying, the file writers and readers, upkeep                 |
| `formats` | the readers of source formats: MAT v5, MAT v7.3, HDF5 datasets, sample conversion          |
| `ir`      | THE-IR: writing, opening and reading a recording, the dataset index, the text table        |
| `ingest`  | the engine on a whole made-up dataset: a first build, a rerun, a verify                    |
| `data`    | each dataset adapter on a made-up file, one stage at a time: parse, lowering, digest       |
| `view`    | the views: epochs under every policy, the NaN scan, masks, splits; built, then found again |
| `corpus`  | a real dataset built from its source folder, in a child process; only with `--corpus <id>` |

The list is `ALL` in `crates/the-bench/src/suites/mod.rs`. Each suite's own file lists its benchmarks and says what
each rate counts, for example `crates/the-bench/src/suites/store/mod.rs`.

## Reading the table

The first line names the suite and the machine. Then there is one row per benchmark.

| Column                | What it says                                                                      |
| --------------------- | --------------------------------------------------------------------------------- |
| `benchmark`           | the name, as `area/thing/variant`                                                 |
| `time (median)`       | the time of one iteration: the middle value of the samples                        |
| `spread`              | how much the samples disagree, as a share of the median                           |
| `throughput`          | bytes or items per second, when the benchmark says how many one iteration handles |
| `peak heap`           | how far the heap grew at its highest point in one iteration                       |
| `allocations`         | how many times that iteration asked for memory                                    |
| `max RSS`, `cpu time` | only for a benchmark run in a child process: its peak memory and its CPU time     |
| `vs previous`         | how the median time moved since the last saved run                                |

Some details:

- One sample runs enough iterations to last about 10 ms. The table shows the median sample.
- `spread` is the median absolute deviation of the samples, divided by the median. A small spread means a steady
  benchmark.
- `-` in a cell means the figure does not apply to that row.
- A cell `a to b` under `peak heap` means the figure moved between counted runs. This happens when a benchmark uses
  several threads.
- Under the rows come the suite's notes, a short legend, and one line that says where the report was saved and what
  it was compared with.

## Reading "vs previous"

Each run is compared with the last saved report of the **same suite**, on the **same hardware**, with the **same
build profile**. A report from another machine, or from a debug build, is never compared.

| The cell says                        | It means                                                           |
| ------------------------------------ | ------------------------------------------------------------------ |
| `same`                               | the change is within noise                                         |
| `12% faster`, `8.5% slower`          | the change is beyond noise                                         |
| `+12% (too few samples: not judged)` | one side has fewer than three samples, so there is no way to judge |
| `new`                                | the previous report does not have this benchmark                   |

- Noise is the larger of 3 % and twice the two runs' own spread.
- A change in the heap figures follows in the same cell, when it is larger than what the counted runs saw by
  themselves.
- The line under the table names the report compared with, and what changed since: the commit, the dependencies,
  the compiler.
- A slower benchmark does not fail the run. The exit status stays 0.
- A filtered run is saved like any other. The next run then finds only those benchmarks to compare, and calls the
  rest `new`. Pass `--no-save` while you work on one benchmark.

The rules are in `crates/the-bench/src/report.rs` (`baseline`, `compare`).

## Heap and max RSS

These are two different measures of memory.

| Measure   | What it counts                                                   | What it leaves out                       |
| --------- | ---------------------------------------------------------------- | ---------------------------------------- |
| peak heap | memory the routine asked for, on every thread                    | mapped files, thread stacks, the program |
| max RSS   | everything the process had in RAM, mapped pages it read included | nothing                                  |

**Heap.** After the timed samples, the routine runs three more times with a counting allocator switched on
(`crates/the-bench/src/alloc.rs`, `Tracking`). The table shows the smallest of the three. Counting costs time, so
no timed run is counted. Mapping a 1 GiB file adds nothing to the heap figure, and reading it adds nothing either.

**Max RSS.** The operating system keeps this number per process, and it never goes down. So it says nothing about
one routine in a process that ran others before it. A benchmark that needs it runs in a child process of its own
(`crates/the-bench/src/process.rs`, `ProcessUsage`). The routine runs twice, in two children:

| Child  | Heap counting | Gives                        |
| ------ | ------------- | ---------------------------- |
| first  | off           | wall time, max RSS, CPU time |
| second | on            | peak heap, allocations       |

Max RSS includes a base of a few MiB: the program itself and its start-up. CPU time is summed over all threads.
Only the `corpus` suite uses child processes today. It runs once, so its time change is shown without a verdict.

## Where reports are kept

A report is one [artifact](../glossary.md#artifact) of kind `bench.report` in the store.

- `cargo bench` saves into the default store: `$THE_STORE`, else `res/store` in the workspace.
- `the bench` saves into the store its flags name.
- The [pin](../glossary.md#pin) `bench-history` names the newest report. Each report links to the one before it, so
  garbage collection keeps the whole history. The pin `bench-latest` names the newest report too.
- Scratch files live under the store's `tmp/` and are removed when a benchmark ends.

The code is `crates/the-bench/src/report.rs` (`HISTORY`, `PIN`).

## Measured before and after

Measured on 2026-11-13 on one machine (Apple M5, 10 cores, 24 GiB, macOS, rustc 1.99.1, release profile). "Before" is
commit `341b1a1` with this bench crate added; "after" is the working tree. Each suite ran three times per tree, the
two trees in turn, with `cargo bench -p the-bench --bench <suite> -- --json --no-save`. A time is the median of the
three runs' medians. The verdict is "faster" or "slower" only when the three runs of one tree all lie on one side of
the three runs of the other; otherwise it is "within noise". The machine was not idle (load average 4 to 9), so read
small differences with care. Heap figures are exact and do not depend on load.

Of 91 benchmarks: 47 faster, 10 slower, 34 within noise.

A selection (inputs are synthetic; run the command for the full table):

| Benchmark                    | Before    | After     | Time  | Verdict      | Peak heap before | Peak heap after | Allocations before | Allocations after |
| ---------------------------- | --------- | --------- | ----- | ------------ | ---------------- | --------------- | ------------------ | ----------------- |
| `get-or-create/hit`          | 67.03 µs  | 57.91 µs  | -14%  | faster       | 8.2 KiB          | 7.5 KiB         | 372                | 278               |
| `publish/1x17600B/prehashed` | 8.66 ms   | 9.06 ms   | +5%   | slower       | 1.0 MiB          | 3.0 KiB         | 211                | 138               |
| `publish/12x16MiB/prehashed` | 137.32 ms | 156.23 ms | +14%  | within noise | 1.5 MiB          | 6.9 KiB         | 859                | 503               |
| `npy/write/64KiB-pieces`     | 57.96 ms  | 44.40 ms  | -23%  | within noise | 2.0 MiB          | 1.5 MiB         | 4,135              | 33                |
| `blob/write/random`          | 42.94 ms  | 23.74 ms  | -45%  | faster       | 1.0 MiB          | 1.0 MiB         | 12                 | 8                 |
| `fingerprint/miss`           | 9.54 ms   | 8.41 ms   | -12%  | faster       | 16.0 MiB         | 2.0 MiB         | 320                | 257               |
| `fingerprint/miss/parallel`  | 6.82 ms   | 5.62 ms   | -18%  | within noise | 128.0 MiB        | 16.0 MiB        | 320                | 256               |
| `fingerprint/hit`            | 173.78 µs | 132.80 µs | -24%  | faster       | 1.0 KiB          | 618 B           | 160                | 128               |
| `manifest/validate/large`    | 10.06 µs  | 28.04 µs  | +179% | slower       | 99 B             | 99 B            | 6                  | 6                 |
| `scan/256-artifacts`         | 5.94 ms   | 3.79 ms   | -36%  | faster       | 414.4 KiB        | 422.4 KiB       | 11,414             | 7,375             |
| `gc/apply/256-artifacts`     | 63.10 ms  | 31.62 ms  | -50%  | faster       | 414.4 KiB        | 104.7 KiB       | 15,039             | 9,469             |
| `mat5/parse/streamed`        | 85.03 ms  | 85.19 ms  | +0%   | within noise | 2.9 MiB          | 2.9 MiB         | 2,289              | 1,474             |
| `mat73/read/in-order`        | 90.39 ms  | 47.28 ms  | -48%  | faster       | 26.6 MiB         | 26.5 MiB        | 5,671              | 4,258             |
| `hdf5/read/whole-row-chunks` | 11.70 ms  | 9.34 ms   | -20%  | faster       | 24.5 MiB         | 24.4 MiB        | 37                 | 1                 |
| `recording/write`            | 18.52 ms  | 14.29 ms  | -23%  | faster       | 5.4 MiB          | 3.4 MiB         | 3,779              | 2,625             |
| `recording/open`             | 1.14 ms   | 472.68 µs | -58%  | faster       | 243.1 KiB        | 51.1 KiB        | 2,494              | 420               |
| `dataset/open`               | 355.68 µs | 190.66 µs | -46%  | faster       | 197.0 KiB        | 21.1 KiB        | 2,255              | 181               |
| `text/read`                  | 3.27 ms   | 484.34 µs | -85%  | faster       | 1.6 MiB          | 504 B           | 21,522             | 18                |
| `build/cold`                 | 352.69 ms | 395.12 ms | +12%  | within noise | 22.8 MiB         | 13.8 MiB        | 28,412             | 18,438            |
| `build/rerun`                | 21.07 ms  | 1.47 ms   | -93%  | faster       | 67.7 KiB         | 97.1 KiB        | 11,030             | 8,845             |
| `build/rerun-touched`        | 50.84 ms  | 9.48 ms   | -81%  | faster       | 22.8 MiB         | 9.0 MiB         | 13,912             | 9,589             |
| `verify/cold`                | 247.99 ms | 215.11 ms | -13%  | faster       | 1.3 MiB          | 196.4 KiB       | 21,461             | 11,356            |
| `verify/rerun`               | 22.00 ms  | 1.53 ms   | -93%  | faster       | 73.4 KiB         | 73.6 KiB        | 10,060             | 6,797             |
| `zuco1/parse`                | 69.28 ms  | 61.47 ms  | -11%  | faster       | 15.8 MiB         | 7.7 MiB         | 5,269              | 3,634             |
| `zuco1/digest`               | 11.48 ms  | 5.01 ms   | -56%  | faster       | 402.2 KiB        | 355.7 KiB       | 185                | 166               |
| `zuco2/parse`                | 82.56 ms  | 73.92 ms  | -10%  | faster       | 43.6 MiB         | 36.0 MiB        | 13,665             | 8,651             |
| `zuco2/lower`                | 6.47 ms   | 5.26 ms   | -19%  | faster       | 4.0 MiB          | 9.4 MiB         | 2,716              | 1,509             |
| `zuco2/digest`               | 22.30 ms  | 8.91 ms   | -60%  | faster       | 402.2 KiB        | 355.7 KiB       | 185                | 166               |
| `epochs/all/build`           | 17.17 ms  | 15.33 ms  | -11%  | faster       | 14.8 MiB         | 11.4 MiB        | 272,257            | 25,423            |
| `epochs/all/hit`             | 423.31 µs | 111.31 µs | -74%  | faster       | 9.8 KiB          | 6.3 KiB         | 371                | 241               |
| `nan/build`                  | 12.95 ms  | 12.93 ms  | -0%   | within noise | 10.0 MiB         | 10.0 MiB        | 5,320              | 1,226             |
| `nan/hit`                    | 1.34 ms   | 26 ns     | -100% | faster       | 46.5 KiB         | 3 B             | 4,870              | 1                 |
| `masks/build`                | 13.40 ms  | 16.66 ms  | +24%  | slower       | 7.2 MiB          | 5.6 MiB         | 16,764             | 15,587            |
| `masks/hit`                  | 1.85 ms   | 47.66 µs  | -97%  | faster       | 35.6 KiB         | 4.7 KiB         | 5,087              | 173               |
| `splits/loso/build`          | 8.96 ms   | 9.04 ms   | +1%   | within noise | 1.0 MiB          | 62.3 KiB        | 891                | 762               |

What got slower, and why:

- `manifest/validate/*` now also checks the manifest's format, the order of its paths and its output hash.
- `masks/build` writes three more tables.
- A small publication does the same flushes as before. It moved by a few percent between runs.

## Measure a real file or dataset

The benchmarks above use made-up inputs. These commands measure real data. Each prints its own times; none are
copied here.

```sh
# a whole dataset, built from scratch in a child process
cargo bench -p the-bench --bench corpus -- --corpus zuco1

# one MAT v5 file: the parse, then plain inflate (the fastest any parse could be)
cargo run --release -p the-adapter --example mat_stream -- <file.mat>
cargo run --release -p the-adapter --example mat_stream -- <file.mat> --inflate-only

# one MAT v7.3 file: bytes read and time, in order and out of order
cargo run --release -p the-adapter --example mat73_read -- <file.mat>

# one ZuCo 1.0 file into its native parse, then its digest
cargo run --release -p the-data --example zuco1_l2 -- --file <file.mat>

# opening a recording, stage by stage
cargo run --release -p the-ir --example open_throughput

# time and peak memory of any command (macOS; on Linux use -v)
/usr/bin/time -l ./target/release/the ingest build --dataset zuco1
```

The `corpus` suite builds the dataset into an empty scratch store, so every file is parsed. It also builds the
largest [unit](../glossary.md#unit-source) alone, to show what one unit costs with nothing running beside it
(`crates/the-bench/src/suites/corpus.rs`).
