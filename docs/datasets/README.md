# Datasets

How a dataset gets into thought-embeddings: the contract an adapter keeps, how to write one, and one folder per
dataset that says what is special about it. The list of every dataset the project knows, with its evidence, is the
[dataset registry](../../datasets/README.md).

| Page                                        | What it covers                                                 |
| ------------------------------------------- | -------------------------------------------------------------- |
| [Adding a dataset](adding-a-dataset.md)     | how to write an adapter, step by step                          |
| [The adapter contract](adapter-contract.md) | what an adapter must write, and what the engine hands it       |
| [ZuCo](zuco/README.md)                      | ZuCo 1.0 and ZuCo 2.0 side by side, and which module owns what |

The ZuCo folder goes deeper on [the pipeline](zuco/pipeline.md), [the L2 layout](zuco/l2.md),
[parity](zuco/parity.md) and [reading it from Python](zuco/python.md).
