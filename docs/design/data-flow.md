# How the crates work together

How a dataset moves through the crates, from its source files to the views a model reads. The crates themselves are in
[Architecture](architecture.md).

A dataset enters once, through its [adapter](../glossary.md#adapter). It leaves as THE-IR in the store. Everything
after that reads THE-IR.

```mermaid
flowchart LR
  src["res/data/&lt;id&gt;<br/>source files"]
  subgraph engine["the-ingest (same for every dataset)"]
    build["build: one unit per recording,<br/>largest first, every core"]
  end
  subgraph data["the-data (the adapter)"]
    native["Native::parse<br/>(lossless, optional)"]
    lower["Adapter::lower"]
  end
  subgraph store["the-store (res/store)"]
    l2[("native artifact<br/>e.g. zuco1.l2")]
    rec[("ir.recording<br/>one per unit")]
    idx[("ir.dataset + ingest.source<br/>pinned dataset.&lt;id&gt;, source.&lt;id&gt;")]
    views[("view.epochs, view.masks,<br/>view.splits, ...")]
  end
  view["the-view"]
  hosts["the-cli, the-py,<br/>later phases"]

  src --> build
  build --> native --> l2
  l2 --> lower --> rec
  rec --> idx
  idx --> view --> views
  idx --> hosts
  views --> hosts
```

Step by step:

1. The engine finds the dataset's [units](../glossary.md#unit-source). A unit is the files of one recording.
2. For each unit it runs the adapter's [native parse](../glossary.md#native-parse), if the adapter has one. The result
   is an artifact.
3. It runs the adapter's [lowering](../glossary.md#lowering). The result is one `ir.recording` artifact.
4. It writes two indexes and pins them: `source.<id>` and `dataset.<id>`.
5. A reader opens the pinned dataset index and maps recordings when it needs them.
6. A view reads the recordings and stores small tables of rows that point into them.

Every step asks the store first ([`get_or_create`](../glossary.md#get-or-create)). So a second run on unchanged files
does no work.

More detail: the build in [The ingest engine](../ingest/README.md), reading in [THE-IR: writing and
reading](../ir/api.md#reading), and the views in [Views](../views/README.md).
