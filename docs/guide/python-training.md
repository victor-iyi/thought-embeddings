# Training from Python

The Python package plans, trains, steers and reads runs with the same Rust code as the command line, and the same keys.
It adds three modules: `the.train`, `the.runs` and `the.dash` ([Python](python.md) has the others). Everything here
works in the [demo workspace](../glossary.md#demo-workspace) with no download.

On this page:

- [The demo workspace](#the-demo-workspace)
- [Plan and run](#plan-and-run)
- [A scratch run](#a-scratch-run)
- [Swap a part](#swap-a-part)
- [Steer a run](#steer-a-run)
- [Read a run](#read-a-run)
- [The dashboard](#the-dashboard)
- [The same thing, two ways](#the-same-thing-two-ways)

## The demo workspace

`the.demo_workspace(root)` writes the same workspace `cargo run -p the --example demo_workspace` writes. The catalogue
and the model registry are found from the working directory, so the calls that read them run inside it. The store is
always passed.

```python
import contextlib
import tempfile

import the

demo = the.demo_workspace(tempfile.mkdtemp())
store = the.Store(demo.store)
```

`demo.root`, `demo.store`, `demo.experiment` (`'demo'`) and `demo.dataset` (`'demo'`) name what it made. Every Python
example that plans or trains starts this way.

## Plan and run

```python
with contextlib.chdir(demo.root):
    plan = the.train.plan(store, 'demo', 'demo', arms=['base'], seeds=[1])   # the keys `the train plan` prints
    run = the.train.run(store, plan[0], device='flex')                        # blocks; Ctrl-C stops it, state kept

print(run.report()['text'])   # Verdict's own scorecard: every metric with its basis and floors
```

- Training runs on a thread of the extension with the interpreter released. `run(..., wait=False)` returns once the key
  is known; `run.wait()` waits.
- Ctrl-C while waiting is a stop: the run finishes its update and publishes a state, then `KeyboardInterrupt` is raised.
  The same call again continues it.
- `the.train.matrix(store, plan, devices=['flex'])` trains a whole plan with one worker for each device.

## A scratch run

```python
with contextlib.chdir(demo.root):
    recipe = the.train.Recipe.load('experiments/recipes/demo.toml')
    spec = the.train.scratch(recipe, dataset=demo.dataset, held_out='S1', seed=1)
    run = the.train.run(store, spec, device='flex')
```

`scratch` takes no store: the fold is split when `run` starts, in the store `run` is given. It marks the spec scratch,
as `--scratch` does ([First run](first-run.md#a-scratch-run)). `train_scratch.py` prints the held-out score with its
basis.

## Swap a part

```python
base = the.train.catalog().recipe(demo.experiment)
wider = base.replace({'loss.band': 2})

for difference in wider.diff(base):
    print(difference['path'])
```

`replace` takes dotted paths, as `--set` does, and a changed `kind` resets that table to the new part's defaults.
`the.train.parts()` lists every part ([Parts](../training/parts.md)). `swap_a_part.py` trains both recipes and prints
their keys and held-out scores.

## Steer a run

```python
run = the.train.run(store, spec, device='flex', evaluate=False, wait=False)

for event in run.events(kinds=['scalars'], follow=True, timeout=60):
    print(event.u, event.data['v']['loss/total'])
    break

run.pause(timeout=60)
run.resume()
run.stop(timeout=60)
```

`pause`, `resume`, `stop` and `seal` send the requests `the runs pause` sends ([Pause and resume](../runs/pause-resume.md)).
`run.state`, `run.units` and `run.wait()` say where it is. Calling `run` again on a stopped spec continues it.
`watch_a_run.py` does exactly this.

## Read a run

`the.runs` needs no workspace: the store holds the run.

```python
summary = the.runs.ls(store, state='finished')[0]
run = the.runs.open(store, summary.key[:12])      # a prefix is enough

loss = run.series('loss/total')                   # read-only NumPy arrays: .units, .values, .seconds
cards = run.scorecards(label='text')              # validation cards, never the held-out subject
report = run.report()                             # the held-out report, scored once
lineage = the.runs.verify(store, run.key)         # checks the chain; moves nothing
```

`run.events()` yields `Event` objects, lost (redone) lines included with `lost=True`; `run.series` and `run.scorecards`
leave them out. `run.export(path, format='tfevents')` writes the exports of
[Exports](../runs/exports.md). `the.runs.summary(store, plan, label='text')` is Verdict's per-arm summary.
`read_a_run.py` and `log_to_tensorboard.py` are the examples.

In a notebook, a `Run`, a `Plan` and a `Scorecard` draw the dashboard's own score bars, with the same refusals
([The score bar](../dashboard/score-bar.md)).

## The dashboard

```python
with the.dash.serve(store, port=0) as served:
    print(served.url)

path = the.dash.snapshot(store, 'plan.html', plan=plan.key)   # one offline file
```

`serve` runs the server on threads of this process and stops when the block ends. A resume from its page starts the
`the` binary found on `PATH`, since this process's executable is Python. `dashboard_snapshot.py` serves and snapshots.

## The same thing, two ways

| Command line                                                           | Python                                                                      |
| ---------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| `the train plan demo --dataset demo --arms base --seeds 1`             | `the.train.plan(store, 'demo', 'demo', arms=['base'], seeds=[1])`           |
| `the train run --recipe FILE --scratch --dataset demo --held-out S1`   | `the.train.run(store, the.train.scratch(the.train.Recipe.load(FILE), dataset='demo', held_out='S1'))` |
| `the runs pause RUN`                                                   | `run.pause()`                                                               |
| `the runs show RUN`                                                    | `run.report()['text']`                                                      |
| `the runs export RUN --format tfevents --out F`                        | `run.export(F, format='tfevents')`                                          |
| `the runs summary --plan P --label L`                                  | `the.runs.summary(store, P, label=L)`                                       |

Default taken, owner to confirm: `the.train.matrix` runs its workers as threads of this process, one for each device,
because the wheel ships no `the` binary. So the disk bound and the free-space check of `the train matrix` are not
applied from Python.
