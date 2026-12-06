# Notebooks

The folder `notebooks/` holds Jupyter notebooks, in Python and in Rust, that walk through the system, run experiments
and read their results. [`notebooks/README.md`](../notebooks/README.md) lists each one with its question. Start with
`notebooks/00_preflight.ipynb`, then a `01_first_run`.

**Status.** Every notebook starts on the [demo workspace](glossary.md#demo-workspace) or a synthetic fixture, so "Run
all" needs no data and no GPU. They have run on a local machine only: never on Google Colab itself, on CUDA, against
a real Google Drive or on a real experiment. The host package has changed since the Python notebooks last ran: its
tests pass, and the preflight and the Python first run have run from start to end on it. The other Python notebooks
have not.

## A Python session

![A Python notebook runs cell by cell: host cells go to the host kernel, plain cells go on through the bridge to the
Python child, and each output comes back under its cell](img/notebooks-session.svg)

Colab cannot run a custom kernel. So a Python notebook opens with the plain `python3` kernel, the
[host](glossary.md#notebook-host), and the host's [bridge](glossary.md#notebook-bridge) passes each cell to the
[Python child](glossary.md#python-child). A host that is itself Python 3.14 with `the` installed runs the cells
itself, and no child starts. A [Rust notebook](#rust-notebooks) does not use the host: it opens on the Rust kernel, on
your own machine.

| A cell | Runs on |
| --- | --- |
| the bootstrap cell, the setup cell, a cell that names `the_colab`, `%%bash`, `%%host` and other host magics | the host |
| every other cell, `!cmd` included | the Python child |

## Opening a Python notebook

| Way | What you set |
| --- | --- |
| local | nothing: `uv` and `cargo` on the path, and a kernel of Python 3.12 or newer with IPython |
| Colab, from the repository | nothing: the header's Open in Colab link, then Run all; the first cell fetches `main`; for another branch, edit its `%env THE_REF=main` line in Colab. Optional secrets: `THE_REPO`, `GITHUB_TOKEN` |
| Colab, from a [source bundle](glossary.md#source-bundle) | the secret `THE_SOURCE`: the bundle's path under `/gdrive` |
| Colab, with Drive | nothing: setup mounts Drive at `/gdrive` and finds `MyDrive/thought-embeddings/res` or `MyDrive/<folder>/thought-embeddings/res`, or makes `MyDrive/Sharables/thought-embeddings/res`. To pick another, the secret `THE_DRIVE_ROOT`: the folder under `/gdrive` that holds `store/` |

On Colab, Drive is the lasting `res/`: `store/` is the [remote tier](glossary.md#tier-remote) of the VM's own
store, `data/` is `THE_DATA`, and `notebooks/` keeps builds and results. Dataset pins live there too, so a fresh VM
finds a dataset built on another machine and fetches it instead of building it. A run is found by its key. The
store stays on the VM's disk: Drive's
mount is slow for training's many small reads. Run `the store push` once where datasets were built before, and the
end cell before you leave Colab, so Drive has everything.

The [bootstrap cell](glossary.md#bootstrap-cell) is the same few lines in every Python notebook: on Colab it clones
the repository, then it runs `notebooks/tools/bootstrap.ipy`, which finds the workspace and loads the host package. The
[setup cell](glossary.md#setup-cell) is a form and one call:

```python
# @title Setup
gpu = 'auto'  # @param ['auto', 'cuda', 'metal', 'none']
seed = 1  # @param {type: 'integer'}
import the_colab

session = the_colab.setup(workspace='demo', gpu=gpu, params={'gpu': gpu, 'seed': seed})
```

Setup makes the Python 3.14 environment from `notebooks/uv.lock`, finds or builds the wheel (and the `the` binary when
the call asks for it) and starts the child. Then it prints the [runtime card](glossary.md#runtime-card): the machine,
the source, the device, the store and how cells are routed.

Change a form field, then run the setup cell again: with the same arguments it builds nothing. `gpu='auto'` uses a GPU
when the runtime has one and the CPU backend (`flex`) otherwise. The first setup on a machine compiles the workspace,
so it is slow; `notebooks/00_preflight.ipynb` times each step.

## Colab

![Your machine pushes a plan to Drive's tier; a Colab VM mounts Drive, fetches the wheel, trains the runs and sends
every state and bundle to Drive; then the VM goes and Drive keeps it all](img/notebooks-colab.svg)

Colab is a worker: it trains a [plan](glossary.md#plan) that was made where the data lives.

```sh
uv run --project notebooks python notebooks/tools/nb.py bundle-source -o source.tar.gz   # then upload it to Drive
cargo run --release -p the-cli -- train plan EXPERIMENT --dataset ID --remote TIER --push-inputs --json > plan.json
```

`TIER` is Drive's `store/` folder, the [remote tier](glossary.md#tier-remote); the plan's key is in the output. On
Colab, from the same commit or bundle, open `python/experiments/02_experiment_matrix` with `mode='open by key'` and
`plan_key`. After the end cell, disconnect the runtime in Colab's menu so it stops using compute.

## Rust notebooks

![A Rust notebook sends each Rust cell to the Rust kernel, which compiles it into a small library beside a template
built once per machine by setup.sh, runs it on the device and shows its last value](img/notebooks-rust.svg)

A Rust notebook is for reading the code. It runs on your own machine, on the [Rust kernel](glossary.md#rust-kernel),
`the-rust`, with Rust cells only. Long GPU work (training plans, evaluations, experiments) belongs in the Python
notebooks, which also run on Colab; each Rust walkthrough has a Python twin.

Build the kernel once per machine with `notebooks/kernel/setup.sh --install`, then open the notebook on the kernel
**Rust (the)** and run it from the top.

[evcxr](glossary.md#evcxr) runs the cells. Each cell calls the [facade](glossary.md#facade) `the` itself
(`the::train::plan`, `the::train::run`, `the::train::evaluate`), so you read every step. The
[helper crate](glossary.md#helper-crate), `the-notebook`, imported as `nb`, only shows values: tables, figures and
report cards. It re-exports `the`, `polars` and `plotly`.

The kernel carries each cell's variables to the next, and it can carry only values that own their data. In a cell
you write, keep an owned value (`.clone()`, `.to_vec()`), and keep a borrowed one inside a `{ }` block.

[`notebooks/kernel/README.md`](../notebooks/kernel/README.md) has the set-up, the first cell, what stops a notebook
and a kernel that refuses to start. [`notebooks/rust/the-notebook/README.md`](../notebooks/rust/the-notebook/README.md)
has what the helper crate shows and the rule for its own lock.

## Reading results

![A results bundle is read into frames; frames feed figures with a status strip and the four predicates; controls
shuffle a run's vectors and send them back to Verdict](img/notebooks-results.svg)

An experiment notebook exports a [results bundle](glossary.md#results-bundle); an analysis notebook reads one and
never trains. No cell computes a score: every number is one of Verdict's ([Evaluation](evaluation.md)).

| Piece | What it does |
| --- | --- |
| `figures` | plotly; the footer names the dataset, gallery, basis, chance and n |
| [status strip](glossary.md#status-strip) | on every figure: device never checked, text-model parity, scratch, fixture |
| [predicates](glossary.md#falsification-predicate) | four fixed rules: chance, required floors, the fixed-length arm, the length probe |
| `controls` | `negative_control` shuffles a run's vectors within a subject and scores them again |

A figure refuses a row without basis or chance, mixed galleries and a number that is not held out. A predicate
refuses fewer than `MIN_FOLDS` folds, and ends `holds`, `fails`, `not shown` or `not evaluable`. Print the rules first
with `predicates.rules()`: their constants are fixed in code and the owner has not signed them off. The length probe
is `not evaluable` today because no probe rows reach a bundle.

## What the work cost

A cell marks a stage with `resources.stage(...)`: a named stretch of work with an outcome. While a stage is open the
sampler reads CPU, RAM, disk and each NVIDIA GPU. Every stop mark copies the session's ledger beside the results, so
on Drive it outlives a VM.

| Outcome | Meaning | Billed |
| --- | --- | --- |
| `computed` | the work ran here, from the start | its wall time |
| `resumed` | the work went on from a saved state | its wall time |
| `hit` | the store already held the finished result | nothing |

`resources.table` sums the sessions of one experiment per stage name, plan and run; stages nest, so add up only the
rows of depth 0.

## Writing a notebook

![Edit the percent text; from-text writes the stamped notebook; check reads it and either passes or sends you back
to the text](img/notebooks-writing.svg)

Edit a Python notebook as [percent text](glossary.md#percent-text), never as JSON. Only `.ipynb` files are
committed. A Rust notebook is edited as the `.ipynb` itself: `to-text` and `from-text` skip it, and `stamp` gives
it the Rust kernel's spec and no Colab link.

```sh
export THE_NO_DOTENV=1; alias nb='uv run --project notebooks python notebooks/tools/nb.py'
nb to-text notebooks/python/walkthroughs/01_first_run.ipynb -o first_run.py   # edit it; keep it out of notebooks/
nb from-text first_run.py -o notebooks/python/walkthroughs/01_first_run.ipynb
nb check                                                      # every notebook; exits 1 on a finding or a skipped check
uv run --project notebooks python -m pytest notebooks/tests -q -p no:cacheprovider -rs   # THE_NB_TEST_BIN: a built `the`
```

`check` (`notebooks/tools/nbtools/check.py`, `run_check`) refuses:

| Refused | Why |
| --- | --- |
| cells out of order, an edited bootstrap cell, kept outputs, a home path | every Python notebook has one stamped form |
| markdown that looks like a result number | a number appears only on the system's card or a figure, with its basis |
| `the_colab` in a child cell; `the.<name>` or `the_notebook.` in a host cell, even in a comment | routing reads the cell's text |
| in a Rust notebook: a Colab link; a line that starts with `%`, `!` or `:`; a first code cell that does not begin `use the_notebook as nb;`; a cell `rustfmt` would change | it runs on your own machine, and every cell is plain Rust; only its syntax is checked |

## When a notebook stops

A stop is one plain line with no traceback. The cell that printed it says where to look.

| The line starts | Cause | What to do |
| --- | --- | --- |
| `No workspace found.` | locally, the notebook is outside the workspace | open it from inside the workspace |
| `Could not get <ref> of <repo>.` | a private repository without `GITHUB_TOKEN`, or a `THE_REF` that does not exist | add the secret, with notebook access, or fix the ref |
| `the-rust: refused: ...` (Rust) | the Rust kernel is not built, or is older than a source | run `notebooks/kernel/setup.sh` in a terminal, then restart the kernel |
| `gpu='cuda' needs an NVIDIA GPU` | the form names a backend the runtime lacks | set `gpu` to `auto`, or choose a GPU runtime |
| `... holds no store/` | `THE_DRIVE_ROOT` names a folder one level too high or too low | point it at the folder that holds `store/` |
| `several drive roots hold a store/ or data/` | two `thought-embeddings/res` folders on Drive | name one with the secret `THE_DRIVE_ROOT` |
| `the 'the' kernel died` | the child crashed or ran out of memory; its variables are gone | run the setup cell again, then the cells after it |
| `the session has ended: run the setup cell again` | a cell ran after the end cell | run the setup cell again |
| `No plan <key> in this store or its tier` (Python) | the plan was not pushed, or the tier is another folder | plan with `--push-inputs` to the same tier |
