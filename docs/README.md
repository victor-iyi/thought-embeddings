# thought-embeddings documentation

Seven pages. Each one leads with figures and keeps the words short.

![The system on one page: source files, ingest, THE-IR, views, training and Verdict over the store, coloured by the page that explains each](img/system-map.svg)

## The pages

| Page | Read it to |
| --- | --- |
| [Guide](guide.md) | run it: a first run with no data, the commands, where files go, Python, examples, tests |
| [Getting a dataset in](data.md) | see how any dataset becomes THE-IR, and add one |
| [Views and Verdict](evaluation.md) | cut a dataset into epochs, folds and batches, and score honestly |
| [Models, training and runs](training.md) | follow a recipe from a model to a run on disk and the dashboard |
| [How it fits together](architecture.md) | understand the store, keys and threads |
| [Notebooks](notebooks.md) | open, write and read the Jupyter notebooks, locally or on Colab |
| [Glossary](glossary.md) | look up a word |

## Beside these pages

- The root [README](../README.md) has the pitch, the quick start and the status of every crate.
- [Datasets](../datasets/README.md) explains the dataset registry.
- [`notebooks/README.md`](../notebooks/README.md) lists each notebook with its question.
- Every crate has rustdoc (`cargo doc --workspace --no-deps --open`) and runnable examples
  (`cargo run -p the-store --example` lists one crate's).
