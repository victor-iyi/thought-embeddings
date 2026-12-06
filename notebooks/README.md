# Notebooks

Jupyter notebooks that walk through thought-embeddings, run its experiments and read their results. Eighteen of them:
fourteen in Python and four in Rust.

- **Python notebooks** do the real work: training, evaluation, experiments, analysis. They are written for Google
  Colab, your own Jupyter and VS Code, and open on a plain Python 3 kernel. Each header has an **Open in Colab** link:
  click it on GitHub, then choose Runtime -> Run all. The first cells fetch the repository's `main` branch and set
  everything up. To run another branch, change the `%env THE_REF=main` line of the first setup cell in Colab before
  Run all.
- **Rust notebooks** are for reading the code: every step is a call into the system, with charts and tables. They run
  on your own machine, on the kernel **Rust (the)**; see [The Rust kernel](#the-rust-kernel). Each has a Python twin.

> [!TIP]
> Every notebook starts on the demo workspace or a synthetic fixture. So "Run all" works on a new machine with no data
> and no download. Real data is a choice in a Python notebook's form. Demo and fixture outputs are marked as such:
> they are not results.
<!-- markdownlint-disable-next no-blanks-blockquote -->
> [!WARNING]
> **What has been checked, and what has not.** Every Python notebook ran twice, start to end, on a local machine, under
> a kernel pinned like Colab's, on its default form. The host package has changed since those runs. On the changed
> host its tests pass, with real child kernels, and two Python notebooks have run from start to end, headless, on one
> Mac on Metal: `00_preflight.ipynb` and `python/walkthroughs/01_first_run.ipynb`. The other twelve have not. The four
> Rust notebooks, in their current form, ran headless on one Mac, on the kernel **Rust (the)**. Nothing has run on
> Google Colab itself, on x86_64 Linux, on a CUDA GPU or against real Google Drive. No real ZuCo experiment has run
> through the notebooks yet. Each notebook's header says what it could not be checked on.

- [Notebooks](#notebooks)
  - [The notebooks](#the-notebooks)
  - [What they can show about the five properties](#what-they-can-show-about-the-five-properties)
  - [What you need](#what-you-need)
  - [Three ways to open a Python notebook](#three-ways-to-open-a-python-notebook)
  - [The Rust kernel](#the-rust-kernel)
  - [The folder](#the-folder)
  - [More to read](#more-to-read)

## The notebooks

The rows below are copied from each notebook's own header cell. If they ever differ, the header is right.

**Start with `00_preflight.ipynb`, then a first run.** Walkthroughs teach one part of the system. Experiments run a
catalogued experiment and write a results bundle. Analysis notebooks read a bundle and never train.

| Notebook                                                                                                       | Question                                                                                             | Engine                                          | Dataset                                                                                                                      | Needs                                                                                                                                                               |
| -------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- | ----------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`00_preflight.ipynb`](00_preflight.ipynb)                                                                     | Is this runtime ready, and what will the first build cost?                                           | python, plus the `the` binary                   | demo (synthetic)                                                                                                             | nothing: the demo workspace is made locally. Optional: a GPU, a tier folder (Drive on Colab), Rust for the reference tests                                          |
| [`python/walkthroughs/01_first_run.ipynb`](python/walkthroughs/01_first_run.ipynb)                             | What is a thought-embedding experiment, end to end, in five minutes?                                 | python                                          | demo (synthetic readers; no real brain data)                                                                                 | nothing: the demo workspace is made locally                                                                                                                         |
| [`python/walkthroughs/02_data_and_views.ipynb`](python/walkthroughs/02_data_and_views.ipynb)                   | What does a dataset look like after it is lowered to THE-IR, and how does a view cut it for a model? | python                                          | any built dataset, from the form; default `demo` (synthetic), plus any dataset in the same store that has fixations and gaze | nothing by default: the `fixture:readers` workspace is made locally and holds the demo datasets and a synthetic reading dataset with gaze                           |
| [`python/walkthroughs/03_training_and_runs.ipynb`](python/walkthroughs/03_training_and_runs.ipynb)             | How do I change an experiment and keep every run reproducible?                                       | python                                          | demo (synthetic); any catalogued experiment and dataset through the form                                                     | nothing: the demo workspace is made locally; no GPU                                                                                                                 |
| [`python/walkthroughs/04_scoring_with_verdict.ipynb`](python/walkthroughs/04_scoring_with_verdict.ipynb)       | How is an embedding scored, and when is a score worth believing?                                     | python                                          | demo (synthetic); any catalogued experiment and dataset through the form                                                     | nothing: the demo workspace is made locally; no GPU                                                                                                                 |
| [`python/walkthroughs/zuco/01_ingest_zuco.ipynb`](python/walkthroughs/zuco/01_ingest_zuco.ipynb)               | How do the ZuCo files become a built dataset?                                                        | python                                          | ZuCo 1.0 or 2.0; by default the committed synthetic ZuCo 1.0-shaped corpus                                                   | dry run: nothing. Ingest: the source folder (or the network and the disk for a fetch), once per machine                                                             |
| [`python/experiments/01_floors.ipynb`](python/experiments/01_floors.ipynb)                                     | How well can a model with no brain data do?                                                          | python, the `the` binary (`the verdict floors`) | any built dataset; the default is the demo (synthetic)                                                                       | nothing for the demo; a real dataset needs the workspace and the store it was built into                                                                            |
| [`python/experiments/02_experiment_matrix.ipynb`](python/experiments/02_experiment_matrix.ipynb)               | How do I run a whole experiment, here or on Colab as a worker?                                       | python                                          | any catalogued experiment on a built dataset; the default is the demo experiment (synthetic)                                 | nothing for the demo; to plan here, the built dataset; to open by key, the tier the plan was pushed to                                                              |
| [`python/experiments/03_text_spaces.ipynb`](python/experiments/03_text_spaces.ipynb)                           | Does the choice of text embedding space matter, and what do newer models cost?                       | python                                          | demo (synthetic) by default; any built dataset whose experiment the catalogue lists                                          | nothing for the defaults; the network to pin and fetch candidates (an opt-in box); a reference `.npz` per model for parity, made outside this notebook with PyTorch |
| [`python/analysis/01_results_overview.ipynb`](python/analysis/01_results_overview.ipynb)                       | What did the experiment find, and how far does each finding reach?                                   | python                                          | the bundle's own (default: the demo bundle, synthetic data)                                                                  | nothing for the default: the demo bundle is made here; else a results bundle folder                                                                                 |
| [`python/analysis/02_embedding_geometry.ipynb`](python/analysis/02_embedding_geometry.ipynb)                   | What do the embeddings look like, and is that more than a brain-free feature would give?             | python                                          | any results bundle; default the demo bundle (synthetic)                                                                      | nothing for the default; a bundle folder for real results; the `maps` extra for UMAP or PaCMAP; CuPy (the `gpu` extra, CUDA) for the GPU backend                    |
| [`python/analysis/03_dynamics_and_resources.ipynb`](python/analysis/03_dynamics_and_resources.ipynb)           | How did training go, and what did it cost?                                                           | python                                          | any results bundle; default the demo bundle (synthetic)                                                                      | nothing for the default; a bundle folder for real results; the store that holds the plan for the static cost                                                        |
| [`python/analysis/04_confounds_and_falsification.ipynb`](python/analysis/04_confounds_and_falsification.ipynb) | What would show that the embeddings carry nothing from the brain, and did it happen?                 | python                                          | the bundle's own (default: the demo bundle, synthetic data)                                                                  | nothing for the default: the demo bundle is made here; else a results bundle folder                                                                                 |
| [`python/analysis/zuco/zuco1_vs_zuco2.ipynb`](python/analysis/zuco/zuco1_vs_zuco2.ipynb)                       | How do the two ZuCo datasets differ before any model sees them?                                      | python, and the `the` binary for the floors     | ZuCo 1 and ZuCo 2 where both are built; default two synthetic datasets of the `readers` fixture                              | nothing for the default; for ZuCo, a store where both are built (`the ingest build --dataset zuco1`, then `zuco2`)                                                  |
| [`rust/walkthroughs/01_first_run.ipynb`](rust/walkthroughs/01_first_run.ipynb)                                 | What does one thought-embedding run look like, end to end, in plain Rust?                            | Rust, on the kernel **Rust (the)**              | demo (synthetic)                                                                                                             | the kernel **Rust (the)**, built once per machine by `notebooks/kernel/setup.sh`. No data and no download                                                          |
| [`rust/walkthroughs/02_data_and_views.ipynb`](rust/walkthroughs/02_data_and_views.ipynb)                       | What does a dataset look like in THE-IR, and how does a view cut it for a model?                     | Rust, on the kernel **Rust (the)**              | demo, and `readers` (synthetic, with gaze)                                                                                   | the kernel **Rust (the)**, built once per machine by `notebooks/kernel/setup.sh`. No data and no download                                                          |
| [`rust/walkthroughs/03_training_and_runs.ipynb`](rust/walkthroughs/03_training_and_runs.ipynb)                 | How do I change an experiment and keep every run reproducible?                                       | Rust, on the kernel **Rust (the)**              | demo (synthetic)                                                                                                             | the kernel **Rust (the)**, built once per machine by `notebooks/kernel/setup.sh`. No data and no download                                                          |
| [`rust/walkthroughs/04_scoring_with_verdict.ipynb`](rust/walkthroughs/04_scoring_with_verdict.ipynb)           | How is an embedding scored, and when is a score worth believing?                                     | Rust, on the kernel **Rust (the)**              | demo (synthetic)                                                                                                             | the kernel **Rust (the)**, built once per machine by `notebooks/kernel/setup.sh`. No data and no download                                                          |

Only the notebooks under a `zuco/` or `zuco1/` folder name a real dataset in code. The Python ones take theirs from
their form. The Rust ones name the demo in their first code cell.

## What they can show about the five properties

A thought embedding must meet five properties. The notebooks hold evidence for some of them, and only in the form
below. On the demo every output is a fixture run, so none of it is evidence yet: it shows the machinery.

| Property                       | Evidence here                                                                                                                                                                                                                                  | Kind                                                                                                      | Missing                                                                                                                                                                                               |
| ------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| subject invariance             | held-out scores on the cross-reader galleries, one subject left out per fold, and the summary per gallery (`python/experiments/02_experiment_matrix.ipynb`, `python/analysis/01_results_overview.ipynb`)                                       | Verdict's held-out reports; geometry in `python/analysis/02_embedding_geometry.ipynb` is description only | a real ZuCo run through the notebooks; a subject probe in the package                                                                                                                                 |
| falsifiability                 | brain-free floors per fold, the fixed-length arm against the base arm, the negative control, the four predicates with their rules printed first (`python/experiments/01_floors.ipynb`, `python/analysis/04_confounds_and_falsification.ipynb`) | floors and predicates read from Verdict's fields; no threshold is set in a notebook                       | probe rows in bundles (the length probe cannot be read yet); a headline-gallery report in the demo bundles; piece counts and text vectors in bundles; the owner's sign-off on the predicate constants |
| decodability                   | closed-set text retrieval (`python/walkthroughs/04_scoring_with_verdict.ipynb`, `python/experiments/03_text_spaces.ipynb`)                                                                                                                     | a proxy only: picking the right text from a fixed set is not decoding                                     | decoding to text, which comes in a later phase                                                                                                                                                        |
| compositionality               | none                                                                                                                                                                                                                                           | -                                                                                                         | a test of how the parts of a thought combine; text vectors in bundles for the geometry against text targets                                                                                           |
| device and montage agnosticism | none: `python/walkthroughs/02_data_and_views.ipynb` and `python/analysis/zuco/zuco1_vs_zuco2.ipynb` show what THE-IR records about channels, montage and devices                                                                               | description of the data, not a test                                                                       | a protocol that holds out a montage, a device or a dataset; runs on more than one device                                                                                                              |

## What you need

This table is for the Python notebooks. The Rust notebooks need only [the Rust kernel](#the-rust-kernel).

| Where            | What                                                                                                                                                                                                                                                                          |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Google Colab     | a Google account; for the source, the repository and a token, or a source bundle on Drive; any runtime: the forms default to `gpu='auto'`, which uses a GPU when the runtime has one and the CPU backend otherwise. Setup installs `uv` and Rust when the runtime lacks them. |
| your own machine | the workspace; [`uv`](https://docs.astral.sh/uv/); a Rust toolchain through [rustup](https://rustup.rs) (the setup cell builds the Python package and the `the` binary); a Jupyter kernel of Python 3.12 or newer with IPython and `jupyter_client`                           |

You never make the Python 3.14 environment by hand. The setup cell makes it under `res/notebooks/env/` from
`notebooks/uv.lock`, then builds or finds the products. The first setup on a machine compiles the workspace, so it is
slow. Later ones find what was built. `00_preflight.ipynb` times each step.

Everything a notebook makes lives under `res/notebooks/` in the workspace. The real store `res/store` is used only
when a form asks for it (`store='workspace'`), or on Colab.

## Three ways to open a Python notebook

| Way                         | How the source gets there                                                        | What you set                                                                          |
| --------------------------- | -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| Colab, from the repository  | the bootstrap cell fetches `THE_REF` (`main`; edit the cell's `%env` line for another branch) | nothing. Optional secrets: `THE_REPO`, `GITHUB_TOKEN` |
| Colab, with a source bundle | the bootstrap cell unpacks a bundle from Drive (`nb.py bundle-source` makes one) | the Colab secret `THE_SOURCE`: the bundle's path under `/gdrive`                      |
| local Jupyter or VS Code    | nothing: the notebook is already in the workspace                                | nothing; open it with the kernel above                                                |

On Colab, open the `.ipynb` any way you like (its Open in Colab link, Drive, or an upload) and choose Run all. The
bootstrap cell fetches the repository at `THE_REF` into `/content/thought-embeddings`, and the setup cell builds the rest. Locally,
the notebook already sits in the workspace. The bootstrap cell is short: it links `.workspace` to the workspace and
runs `notebooks/tools/bootstrap.ipy`, where the real work lives. A failure there stops Run all with one line. The
secrets are read by that file, after the first clone of the public repository: they switch to another tree, but
cannot replace that clone.

Every Python notebook has the same shape: a header, the bootstrap cell, a setup cell with a form, the work, a closing
cell that says what this run showed, and an end-session cell. Change a form field, then run the setup cell again
before the cells that read it.

## The Rust kernel

A Rust notebook runs on your own machine only, on the kernel **Rust (the)**: Colab cannot select a kernel of its own.
It holds Rust cells only, and no setup cell. There are four, under `rust/walkthroughs/`, `01` to `04`, each the twin of
the Python walkthrough of the same number.

Build the kernel once per machine with `notebooks/kernel/setup.sh --install`, in a terminal, then open the notebook on
the kernel **Rust (the)** and run it from the top. [`kernel/README.md`](kernel/README.md) has the steps, the times
measured, `THE_DEVICE`, and a kernel that refuses to start.

## The folder

```text
notebooks/
  00_preflight.ipynb      is this runtime ready?
  python/                 walkthroughs/, experiments/, analysis/: the Python notebooks
  rust/
    walkthroughs/         the Rust notebooks
    the-notebook/         the helper crate: tables, figures and cards for the Rust cells
  kernel/                 the Rust kernel: setup.sh builds and registers it, launch.sh starts it
  support/                the two packages of the Python notebooks
    the_colab/            the host package: setup, the bridge to the Python child, products, Drive
    the_notebook/         the child package: session, plans, bundles, frames, figures, predicates, resources
  tools/
    nb.py                 stamp, check and convert notebooks; derive the helper lock; pack a source bundle
    bootstrap.ipy, .py    what every Python notebook's bootstrap cell runs: find the workspace, load the host
  models/candidates.toml  candidate text models for the text-spaces notebook
  tests/                  tests of both packages and of the tools
  typings/                type stubs for the parts of Colab the host package calls
  pyproject.toml, uv.lock the notebooks' own Python project
```

A Python notebook is edited as percent text, not in the `.ipynb`: `nb.py to-text`, edit, `nb.py from-text`, then
`nb.py check`. A Rust notebook is edited as the `.ipynb` itself, and `nb.py check` checks it too.
[Writing a notebook](../docs/notebooks.md#writing-a-notebook) has the loop and the rules.

## More to read

| Page                              | What it covers                                                                                       |
| --------------------------------- | ---------------------------------------------------------------------------------------------------- |
| [Notebooks](../docs/notebooks.md) | a Python session, opening one, Colab, Rust notebooks, reading results, resources, writing one, stops |
| [Glossary](../docs/glossary.md)   | every term used here                                                                                 |
