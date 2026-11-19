# Design

How the system fits together: the crates, a dataset's path through them, what makes the store compute something again,
and how to measure and read speed and memory.

| Page                                         | What it covers                                                   |
| -------------------------------------------- | ---------------------------------------------------------------- |
| [Architecture](architecture.md)              | the crates, what each owns, and how they depend on each other    |
| [How the crates work together](data-flow.md) | a dataset's path through the crates, from source files to views  |
| [Re-keying](rekeying.md)                     | which changes make the store compute something again             |
| [Performance](performance.md)                | how to measure with the benchmarks, and how to read their tables |
| [Speed and memory](speed-and-memory.md)      | what the design does to be fast and to use little memory; bounds |

The parts themselves have their own folders: [the store](../store/README.md), [THE-IR](../ir/README.md),
[the ingest engine](../ingest/README.md) and [views](../views/README.md).
