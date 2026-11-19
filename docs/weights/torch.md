# PyTorch

A state dict, written as `torch.save` writes one, so `torch.load(path, weights_only=True)` reads it. Nothing in the
file can run code.

The writer is `crates/the-formats/src/torch/mod.rs` (`write_state_dict`). It needs no tensor library and streams into
any `io::Write`.

## The archive

A `.pt` is a zip file that stores its entries without compression. Every entry's data starts at a multiple of 64
bytes, which `torch.load` expects.

| Entry | Holds |
| --- | --- |
| `archive/data.pkl` | the pickle: an `OrderedDict` of the tensors |
| `archive/data/<n>` | the raw bytes of tensor `n` |
| `archive/version` | `3` |
| `archive/byteorder` | `little` |
| `archive/.format_version` | `1` |
| `archive/.storage_alignment` | `64` |

The pickle uses protocol 2 and only what `weights_only` allows (`crates/the-formats/src/torch/pickle.rs`):
`torch._utils._rebuild_tensor_v2` called on persistent storages. It never names a module, an optimiser or a class
that runs code on load.

## What the bytes depend on

Only on the tensors and the options. Two processes write the same file. The archive's size is known before the first
byte is written, so a file that would pass the limit is refused before anything is.

Tests (`crates/the-formats/tests/torch.rs`):

- `the_golden_state_dict_is_written_byte_for_byte` holds a tiny dict to its exact bytes.
- `an_archive_above_the_zip_limit_is_refused_before_a_byte_is_written`.
- `an_archive_torch_wrote_is_listed_with_its_markers` reads the directory of a file real PyTorch wrote.
- `a_big_endian_archive_is_refused_with_the_stated_error`.

The golden file of the first test, `crates/the-formats/tests/fixtures/rust_state.pt`, is what this writer produces, and
`torch_state.pt` beside it is a file real PyTorch wrote. Whether real PyTorch loads a file this writer makes with `weights_only=True` is not a required Rust test: no script of
this repository does it yet. The `formats` group of `tools/reference` (`uv sync --group formats`) installs torch, onnx
and onnxruntime for such a check. Name the torch version a result was measured on whenever one is quoted.

## A state dict, or a checkpoint

| Call | Pickle holds |
| --- | --- |
| no extra values | the `OrderedDict` of tensors |
| with a dict of plain values | a dict: the state dict under `model`, then the values |

The plain values are numbers, strings, lists and dicts with string keys (`Plain`). A checkpoint written this way is
`torch.load(path)["model"]` for the weights and the other keys for the rest. `model` is `STATE_DICT_KEY`; the extra
values may not use it.

## Limits

| Limit | Why |
| --- | --- |
| a state dict only: never a pickled module, optimiser or scheduler | a pickle that runs code on load is a liability for everyone who opens it |
| little-endian only | the file says so in `byteorder`; a big-endian archive is refused |
| at most 4 GiB (`MAX_BYTES`) | zip64 is not written; a larger file is refused with a clear error |
| no shared storages, no strides | every tensor has its own contiguous storage |
| no optimiser state | use safetensors or `.bpk` with `--state` |

## Names

A `.pt` carries PyTorch names and layouts: linear weights `[out, in]`, norm `weight` and `bias`, no enum variants in
paths. Burn names in a `.pt` are refused. `the weights export --format torch` defaults to `--naming torch`
([Weights](README.md)).

## Reading one

The reader is a parser. `the_nn::weights::load` hands a `.pt` to Burn's `PytorchStore`, which reads the pickle as
data and never runs it. A checkpoint under a top-level key (`"model"`, `"state_dict"`) takes `top_level_key`. Names
can be remapped with regular expressions, and one tensor can feed several parameters (a fused attention projection is
split into queries, keys and values). The Python system's checkpoints load through this path
([The legacy arm](../models/legacy.md)).

`the weights inspect FILE.pt` lists a `.pt` without loading it: the zip directory and its markers (`version`,
`byteorder`). It never interprets pickle opcodes, so it lists no tensors.
