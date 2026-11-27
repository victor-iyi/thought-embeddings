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

![One Python notebook session: the host passes each cell to the kernel that runs it](img/notebooks-session.svg)

Colab cannot run a custom kernel. So a Python notebook opens with the plain `python3` kernel, the
[host](glossary.md#notebook-host), and the host's [bridge](glossary.md#notebook-bridge) passes each cell to the
[Python child](glossary.md#python-child). A host that is itself Python 3.14 with `the` installed runs the cells
itself, and no child starts. A [Rust notebook](#rust-notebooks) has no host: its own kernel runs every cell.

| A cell | Runs on |
| --- | --- |
| the bootstrap cell, the setup cell, a cell that names `the_colab`, `%%bash`, `%%host` and other host magics | the host |
| every other cell, `!cmd` included | the Python child |

## Opening a Python notebook

| Way | What you set |
| --- | --- |
| local | nothing: `uv` and `cargo` on the path, and a kernel of Python 3.12 or newer with IPython |
| Colab, from the repository | the secrets `THE_REPO` and `THE_REF` (a commit), and `GITHUB_TOKEN` when it is private |
| Colab, from a [source bundle](glossary.md#source-bundle) | the secret `THE_SOURCE`: the bundle's path under `/content/drive` |
| Colab, with Drive | also `THE_DRIVE_ROOT`: the folder under `/content/drive` that already holds `store/` |

The [bootstrap cell](glossary.md#bootstrap-cell) is the same text in every Python notebook: it finds or fetches
the workspace. The [setup cell](glossary.md#setup-cell) is a form and one call:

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

![Plan where the data is, push the inputs to Drive, train on Colab by plan key; below, what a lost VM loses and what
Drive keeps](img/notebooks-colab.svg)

Colab is a worker: it trains a [plan](glossary.md#plan) that was made where the data lives.

```sh
uv run --project notebooks python notebooks/tools/nb.py bundle-source -o source.tar.gz   # then upload it to Drive
cargo run --release -p the-cli -- train plan EXPERIMENT --dataset ID --remote TIER --push-inputs --json > plan.json
```

`TIER` is Drive's `store/` folder, the [remote tier](glossary.md#tier-remote); the plan's key is in the output. On
Colab, from the same commit or bundle, open `python/experiments/02_experiment_matrix` with `mode='open by key'` and
`plan_key`. After the end cell, disconnect the runtime in Colab's menu so it stops using compute.

## Rust notebooks

```mermaid
flowchart LR
  setup["notebooks/kernel/setup.sh<br/>once per machine"] -->|"builds, registers"| kernel["Rust kernel<br/>the-rust"]
  kernel -->|"runs"| cell["a Rust cell<br/>built on the helper crate"]
  cell --> store["store<br/>plans, runs, reports"]
```

A Rust notebook holds only Rust cells and runs on the [Rust kernel](glossary.md#rust-kernel), `the-rust`. It has no
host, no bootstrap cell, no setup cell and no Python. [evcxr](glossary.md#evcxr) runs the cells. They build on the
[helper crate](glossary.md#helper-crate), named `nb`: it re-exports the [facade](glossary.md#facade) `the`, `polars`
and `plotly`. The kernel has never run on Colab.

[`notebooks/kernel/README.md`](../notebooks/kernel/README.md) has the set-up, the first cell, what stops a notebook
and a kernel that refuses to start. [`notebooks/rust/the-notebook/README.md`](../notebooks/rust/the-notebook/README.md)
has what a cell calls and the rule for the helper crate's own lock.

## Reading results

```mermaid
flowchart LR
  runs["a plan's runs"] -->|"bundle.export"| bundle["results bundle"]
  bundle --> frames["frames<br/>polars"] --> figures["figures<br/>each with a status strip"]
  frames --> predicates["predicates"]
  bundle --> controls["controls<br/>scored again by Verdict"]
```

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

```mermaid
flowchart LR
  text["NAME.py<br/>percent text"] -->|"nb.py from-text"| nb["NAME.ipynb<br/>stamped"]
  nb -->|"nb.py check"| ok{"0 findings?"}
  ok -->|"yes"| run["run it"]
  ok -->|"no"| text
  nb -->|"nb.py to-text"| text
```

Edit a Python notebook as [percent text](glossary.md#percent-text), never as JSON. Only `.ipynb` files are
committed. A Rust notebook is edited as the `.ipynb` itself: `to-text`, `from-text` and `stamp` skip it.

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
| in a Rust notebook: a line that starts with `%`, `!` or `:`; a first code cell that does not begin `use the_notebook as nb;`; a cell `rustfmt` would change | every cell is plain Rust; only its syntax is checked |

## When a notebook stops

A stop is one plain line with no traceback. The cell that printed it says where to look.

| The line starts | Cause | What to do |
| --- | --- | --- |
| `No workspace found.` | no `THE_SOURCE`, and no `THE_REPO` with `THE_REF`; locally, the notebook is outside the workspace | set the secrets and give the notebook access |
| `Could not get <ref> of <repo>.` | a private repository without `GITHUB_TOKEN` | add the secret, with notebook access |
| `gpu='cuda' needs an NVIDIA GPU` | the form names a backend the runtime lacks | set `gpu` to `auto`, or choose a GPU runtime |
| `... holds no store/` | the drive root is one folder too high or too low | point `THE_DRIVE_ROOT` at the folder that holds `store/` |
| `the 'the' kernel died` | the child crashed or ran out of memory; its variables are gone | run the setup cell again, then the cells after it |
| `the session has ended: run the setup cell again` | a cell ran after the end cell | run the setup cell again |
| `No plan <key> in this store or its tier` (Python) | the plan was not pushed, or the tier is another folder | plan with `--push-inputs` to the same tier |
