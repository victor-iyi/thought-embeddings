# First run

This page plans, trains, pauses, resumes, compares and exports a run, from the command line, with no data and no
download. It uses the [demo workspace](../glossary.md#demo-workspace): a small workspace of synthetic data in which
the ordinary commands work. Every command below is copy-pasteable. The outputs were printed by these commands in a
debug build; yours may differ in times and, if the build differs, in keys.

On this page:

- [Make the demo workspace](#make-the-demo-workspace)
- [Plan](#plan)
- [Run one](#run-one)
- [Pause, stop and resume](#pause-stop-and-resume)
- [Compare two arms](#compare-two-arms)
- [Export](#export)
- [A scratch run](#a-scratch-run)
- [Look at it](#look-at-it)

## Make the demo workspace

From the workspace root (the folder that holds `experiments/catalog.toml`):

```sh
cargo build -p the-cli                                    # once: builds target/debug/the
cargo run -p the --example demo_workspace -- res/demo
cd res/demo
alias the=../../target/debug/the
```

A shell that exports `THE_STORE` must unset it for these commands (`unset THE_STORE`), or they read another store.

The example writes a catalogue, two recipes, a model registry with a tiny text encoder, and a store with two synthetic
datasets, `demo` and `demo-trials`. It prints what it made:

```text
demo workspace  res/demo
store           res/demo/res/store (23 artifacts)
text encoder    tiny-bert (models/registry.toml, its files in the store)
experiment      demo on dataset demo: tasks ["listen", "read"], arms ["base", "band2"], seeds [1, 2], held-out subjects ["S1", "S2", "S3", "S4", "S5", "S6"]
experiment      demo-trials on dataset demo-trials: tasks ["cued"], arms ["base"], seeds [1], held-out subjects ["P01", "P02", "P03", "P04", "P05"]
```

The catalogue and the registry are found from the working directory: that is why you work inside `res/demo`. The
commands take no flag for it. Log lines go to stderr; add `-q` to hide them.

## Plan

```sh
the train plan demo --dataset demo --arms base --seeds 1
```

```text
plan demo/demo/loso: 6 run(s)
state      arm    held out      seed  key               name
pending    base   S1               1  5dfce7e5074d6206  demo/base/demo/loso/S1/1
pending    base   S2               1  a584de0dd737bc57  demo/base/demo/loso/S2/1
pending    base   S3               1  8cca9695d007c5bc  demo/base/demo/loso/S3/1
pending    base   S4               1  2e7ba080950096c5  demo/base/demo/loso/S4/1
pending    base   S5               1  b2d47ced6a7a24fc  demo/base/demo/loso/S5/1
pending    base   S6               1  20209a05d4338c83  demo/base/demo/loso/S6/1
plan key: 89a068145b13cbb9322182ce096406a12facb1db57cff31c7705a2b068a9ac26
```

Nothing has trained. One run for each held-out subject, each with its key. Planning built the text targets once
and found them again for every other run ([The catalogue](../training/catalogue.md#a-plan)).

## Run one

```sh
the train run demo --dataset demo --held-out S1 --seed 1
```

```text
run 5dfce7e5074d6206 (demo/base/demo/loso/S1/1)
finished demo/base/demo/loso/S1/1 (5dfce7e5074d620681442455984d6174c1c2b0e468e6367e535e860b8128912e)
held out: cross_reader: top-1 0.1250 [0.0000, 0.3750] (95% CI), chance 0.1875, binomial p 8.101e-1
  basis: demo on a cross-reader gallery (key da2e81991c21), positives: other readers of the same stimulus; 8 of 8 queries scored (...)
  floors: 0 of 6 cleared
    length +-0: 0.1875, score minus floor [-0.2188, 0.2344] (95% CI), not cleared
    ...
```

The held-out number comes with its basis, its chance level and its floors. A model trained for 12 updates on
synthetic data does not clear a floor, and the output says so. Run the same command again: the run is a store hit
and nothing trains.

```sh
the runs ls
the runs show 5dfce7e5074d6206
```

## Pause, stop and resume

The demo run is short, too short to steer. To have time to steer one, train a long scratch run in the background:

```sh
the train run --recipe experiments/recipes/demo.toml --scratch --dataset demo --held-out S2 --seed 1 \
  --set budget.epochs=400 --set exec.checkpoint.secs=2 > long.out 2>&1 &
sleep 5
RUN=$(the runs ls 2>/dev/null | awk '$1 == "running" { print $4 }')
the runs ls
```

```text
state     attempt          done  id                scratch   name
running         1      472/1600  004c3351fbb36518  scratch   scratch/base/demo/loso/S2/1
```

```sh
the runs pause $RUN
the runs resume $RUN
the runs stop $RUN
```

```text
Pause of run 004c3351fbb36518: answered, the run is paused
Resume of run 004c3351fbb36518: answered, the run is running
Stop of run 004c3351fbb36518: answered, the run is stopped
```

A **pause** finishes the update and parks with nothing lost. A **stop** publishes a state and leaves. A stopped run has
no process, so `the runs resume` cannot reach it. Start it again:

```sh
the runs ls | head -3
the train resume $RUN
```

```text
stopped         1     1024/1600  004c3351fbb36518  scratch   scratch/base/demo/loso/S2/1
...
finished scratch/base/demo/loso/S2/1 (004c3351fbb3651878fbf37788a6ffd93d43bc7612818ab11fdcbf5022dcf372)
```

It joined its chain as a second attempt and finished. `the runs show $RUN` lists both attempts' segments. Ctrl-C does
what `stop` does ([Pause and resume](../runs/pause-resume.md)).

## Compare two arms

The experiment has a second arm, `band2`, whose negatives may be two words apart instead of one.

```sh
the train run demo --arm band2 --dataset demo --held-out S1 --seed 1
the runs diff 5dfce7e5074d6206 673e8ed4a62da10a
```

```text
/arm: "base" -> "band2"
/recipe/loss/band: 1 -> 2
```

The two runs differ in the arm's name and in one recipe field. The ids are the ones `the runs ls` prints for the two
runs. With every fold and seed trained, `the runs summary --plan PLAN --label text` gives Verdict's per-arm summary.

## Export

```sh
the runs export 5dfce7e5074d6206 --format tfevents --out res/base-s1.tfevents
the runs export 5dfce7e5074d6206 --format csv --out res/base-s1.csv
```

The TensorBoard file opens with `tensorboard --logdir res`. The CSV has one row for each value ([Exports](../runs/exports.md)).

## A scratch run

A recipe outside the catalogue runs only as a scratch run. It is marked in its card and in every number made from it.

```sh
the train run --recipe experiments/recipes/demo.toml --scratch --dataset demo --held-out S1 --set loss.band=2
```

```text
finished scratch/base/demo/loso/S1/0 (07ec82ca73791b0a...)
held out: cross_reader: top-1 0.1250 [0.0000, 0.3750] (95% CI), chance 0.1875, ...
```

The scratch run's seed is 0 unless you pass `--seed`. `the runs prune --scratch` lists scratch runs to forget.

## Look at it

```sh
the dash
```

Open the address it prints. The runs you made are on Now and Runs, and the two arms are on Compare
([The dashboard](../dashboard/README.md)). To keep the demo or throw it away, it is the
folder `res/demo`: nothing else was touched.

The same steps from Python are in [Training from Python](python-training.md).
