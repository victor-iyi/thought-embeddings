# Weights

Four containers hold a model's weights. Each can read and write what its format allows, and `the weights formats`
says which. This page is the matrix.

![The four containers, what each reads and writes, and what rides along](../img/weights-matrix.svg)

## The matrix

`the weights formats` prints it. The text is the program's own, not a copy written by hand:

```sh
the weights formats
```

```text
format       ext          read  write  names        limits
bpk          bpk          yes   yes    burn         Burn names only; written from memory, not streamed.
safetensors  safetensors  yes   yes    burn,torch   No graph and no parameter ids; the optimiser state rides along keyed by tensor path only with a train state.
torch        pt           yes   yes    torch        A state dict with PyTorch names: no optimiser state, no graph, little-endian, at most 4 GiB (no zip64).
onnx         onnx         no    yes    burn         The encoder's inference graph only, written by `onnx::export`; never read back as a module.
```

Read more on each:

| Container | Reads | Writes | Rides along | Limits |
| --- | --- | --- | --- | --- |
| `.bpk` (Burnpack, native) | yes | yes | tensors with parameter ids, the optimiser record, string metadata; any dtype | the only container a run resumes from; read lazily from the file, not memory-mapped; Burn's writer has no streaming sink, so a state is written from memory |
| safetensors | yes, memory-mapped; Burn names, or Hub and PyTorch names through an adapter | yes, with Burn or PyTorch names, through our own writer so the bytes depend only on the weights | tensors and a string metadata map; with `--state`, the optimiser moments by tensor path and the cursor | no graph; parameter ids are not stored and need not be |
| PyTorch (`.pt`, `.pth`, `.bin`) | yes: a state dict, or a checkpoint under a top-level key, with remaps and splits; the reader is a parser and runs no pickle code | yes, a state dict only ([PyTorch](torch.md)) | tensors; with a checkpoint, plain numbers and strings beside them | never a pickled module, optimiser or scheduler; little-endian only; at most 4 GiB; no shared storages or strides |
| ONNX | `inspect` only: a graph is never run as a model here | yes, for the thought encoder ([ONNX](onnx.md)) | the graph, the weights as initialisers, a metadata card | inference only; the fit and the training montage are baked in; `kind = "encoder"` only |

A parameter's id is a function of its path, so an optimiser state follows the weights through a container that stores
no ids. A safetensors file with `--state` holds the optimiser's tensors under `optim/<path>/<field>` and the cursor
under the metadata key `the.cursor`.

## Who does what

| Crate | Holds |
| --- | --- |
| `the-formats` (`crates/the-formats/src/lib.rs`) | container code with no tensor library: `inspect` for all four containers by magic bytes, the safetensors header reader and writer, the PyTorch archive writer, the ONNX builder and checker, the tensor digest |
| `the-nn` (`crates/the-nn/src/weights/mod.rs`) | module-level reads and writes on Burn's `BurnpackStore`, `SafetensorsStore` and `PytorchStore`, with their adapters (linear weights transposed; norm `gamma` and `beta` against `weight` and `bias`) |

`the weights inspect FILE` reads a header only. It never compiles Burn into the picture, and it never loads a tensor.

## What a load and a save do

```mermaid
flowchart LR
  m["a module"] -->|"save: format, naming, state?"| f["a file + export.json"]
  f -->|"load"| m2["a module"]
  m -. "same digest" .- m2
  f --> r["LoadReport:<br/>applied, missing, unused"]
```

- A load returns a `LoadReport`. `missing` not empty is an error unless the load is partial.
- A save writes `export.json` beside the file: the weights digest, the tensor count, the format's limits and the
  caller's metadata. The sidecar's name is `SIDECAR` in `crates/the-nn/src/weights/mod.rs`.
- The **[weights digest](../glossary.md#weights-digest)** is BLAKE3 over a module's tensors sorted by Burn path, with each type, shape and bytes. It
  names the weights whatever container holds them. A file converted to safetensors and back has the same digest, and
  a test says so.

`cargo run -p the-nn --example weight_formats` writes one module in every container, reads each back into a fresh
module and prints whether the digest survived:

```text
weights digest: c2bb2d4bd4a2f88c9f0b43fc81a97560408cf3746d40e41cb4a8565da23e7661
format       naming  file                   bytes  applied  missing  unused  digest
bpk          burn    net.bpk               403972       36        0       0  same
safetensors  burn    net.safetensors       403892       36        0       0  same
safetensors  torch   net.safetensors       403892       36        0       0  same
torch        torch   net.pt                411561       36        0       0  same
```

## Names and layouts

| Naming | Linear weight | Norm | Enum variants |
| --- | --- | --- | --- |
| `burn` | `[in, out]` | `gamma`, `beta` | in the path |
| `torch` | `[out, in]` | `weight`, `bias` | none |

A `.bpk` is Burn names only. A `.pt` is PyTorch names only. A safetensors file says which it holds in its metadata
(`the.naming`), and a load reads that unless told otherwise.

## The commands

| Command | Does |
| --- | --- |
| `the weights formats` | prints the matrix above |
| `the weights inspect FILE` | container, tensors, metadata and graph; header only |
| `the weights export RUN --format F --out PATH` | writes a finished run's weights; `--naming`, `--state` and `--device` refine it |
| `the weights import FILE --from SOURCE --model KIND --recipe R --dataset D` | loads a checkpoint into the model a recipe builds and reports what applied |
| `the weights import ... --check REF.npz --held-out SUBJECT` | also embeds a fold and compares it with a reference within 1e-4 absolute (default taken, owner to confirm) |

An export refuses what its format cannot hold before it reads the run: `torch` with Burn names, `--state` for a
`.pt`, a state for a run that kept none (`exec.checkpoint.keep` is `best` by default, so `--state` needs `last` or
`all`). The check is `the_train::export::check`.

## Not built

Importing an ONNX graph as a Burn module is not built. It would add a build-time generator and many crates, and the
graph is only the encoder's inference path. It is the route for a frozen language model in a later phase, behind a
feature.

## Pages

| Page | What it covers |
| --- | --- |
| [PyTorch](torch.md) | The PyTorch state-dict archive. |
| [ONNX](onnx.md) | The ONNX graph the models export to. |
