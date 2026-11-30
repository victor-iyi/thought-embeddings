# thought-embeddings documentation

**Thought embeddings: a universal neural codec.** Any neural signal in, one shared space out, words back.

Seven pages. Each one leads with figures and keeps the words short. New words are in the [glossary](glossary.md).

![The system on one page: source files, ingest, THE-IR, views, training and Verdict in a row, each tagged with the page
that explains it, each filing its result in a drawer of the store below](img/system-map.svg)

## The pages

| Page | Read it to |
| --- | --- |
| 🚀 [Guide](guide.md) | run it: a first run with no data, the commands, where files go, Python, examples, tests |
| 🧠 [Getting a dataset in](data.md) | see how any dataset becomes THE-IR, and add one |
| ⚖️ [Views and Verdict](evaluation.md) | cut a dataset into epochs, folds and batches, and score honestly |
| 🏋️ [Models, training and runs](training.md) | follow a recipe from a model to a run on disk and the dashboard |
| 🧩 [How it fits together](architecture.md) | understand the store, keys and threads |
| 📓 [Notebooks](notebooks.md) | open, write and read the Jupyter notebooks, locally or on Colab |
| 📖 [Glossary](glossary.md) | look up a word |

## Where to start

| If you want to | Read, in order |
| --- | --- |
| see it work in five minutes | [First run](guide.md#first-run), then [the commands](guide.md#the-commands) |
| use it from Python | [one package, two names](guide.md#one-package-two-names), then the [Python package](../bindings/python/README.md) |
| bring in a new dataset | [Getting a dataset in](data.md), then [Adding a dataset](data.md#adding-a-dataset) |
| trust, or doubt, a score | [Views and Verdict](evaluation.md), from [a number never travels alone](evaluation.md#verdict-a-number-never-travels-alone) |
| train and compare models | [Models, training and runs](training.md), then the [dashboard](training.md#the-dashboard) |
| change the code | [How it fits together](architecture.md), then [tests](guide.md#tests) |

> [!TIP]
> Every number on these pages names the file, symbol or command it came from, and
> `crates/the/tests/docs_citations.rs` checks that every path and link they give exists.

## Beside these pages

- The root [README](../README.md) has the pitch, the quick start and the crates.
- [Datasets](../datasets/README.md) explains the dataset registry.
- [`notebooks/README.md`](../notebooks/README.md) lists each notebook with its question.
- Every crate has rustdoc (`cargo doc --workspace --no-deps --open`) and runnable examples
  (`cargo run -p the-store --example` lists one crate's).
