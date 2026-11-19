r"""Reads the committed weight and graph fixtures, and an ONNX export, with PyTorch's and ONNX's own readers.

The Rust writers of `crates/the-formats` and `crates/the-nn` produce `.pt`, safetensors and `.onnx` files. This script
is the independent check that the other side's readers accept them:

- every `.pt` fixture loads with `torch.load(weights_only=True)` and holds only finite floats;
- every safetensors fixture has a header whose offsets tile the data exactly, and finite float tensors;
- every `.onnx` fixture passes `onnx.checker` with the full check;
- with `--onnx-dump FOLDER` (the folder `THE_ONNX_DUMP` names when the `onnx-run` test of `the-nn` runs), each
  `model-C.onnx` is also shape-inferred strictly and run in onnxruntime on each `io-C-N.json` case, and its outputs
  must equal the Flex outputs the test recorded to within `--tolerance`.
- with `--cpu-torch`, torch must be the CPU-only build (a version ending in `+cpu`).

It exits non-zero on the first failure.

Run it in this tool's own environment:

    cd tools/reference && uv sync --group formats && uv run python formats_roundtrip.py [--onnx-dump FOLDER]

Example:
    >>> read_safetensors_header(b'\x02\x00\x00\x00\x00\x00\x00\x00{}')
    ({}, 10)
"""

# This script runs in this tool's own environment (`uv sync --group formats`), not the package's: torch, onnx and
# onnxruntime resolve there and not here.
# pyright: reportMissingImports=false

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

# The largest f32 difference between onnxruntime and Flex on the exported graph (both are f32 with different
# summation orders); well above the 1e-6 seen on the 768-wide model, well below any real disagreement.
DEFAULT_TOLERANCE = 1e-4

# Names of the dump's graph inputs, in the layout the exporter documents.
INT_INPUTS = {'window_lengths': 'lengths', 'window_class': 'classes'}


def parse_arguments() -> argparse.Namespace:
    """Reads the command line.

    Returns:
        argparse.Namespace: `fixtures`, the folders searched for fixtures, `onnx_dump` and `tolerance`.
    """
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    parser.add_argument(
        '--fixtures',
        type=Path,
        nargs='+',
        default=[root / 'crates/the-formats/tests/fixtures', root / 'crates/the-nn/tests/fixtures'],
        help='folders searched, recursively, for .pt, .safetensors and .onnx files',
    )
    parser.add_argument('--onnx-dump', type=Path, help='the folder THE_ONNX_DUMP named for the `onnx-run` test')
    parser.add_argument('--tolerance', type=float, default=DEFAULT_TOLERANCE, help='largest |onnxruntime - Flex|')
    parser.add_argument(
        '--cpu-torch',
        action='store_true',
        help="fail unless torch is a CPU-only build (a version ending in '+cpu', as PyTorch's CPU index ships)",
    )

    return parser.parse_args()


def read_safetensors_header(data: bytes) -> tuple[dict[str, dict], int]:
    """Reads a safetensors file's JSON header.

    Args:
        data (bytes): The start of the file, at least the length prefix and the header.

    Returns:
        tuple[dict[str, dict], int]: The header's entries without `__metadata__`, and the offset where data starts.

    Raises:
        ValueError: If the header does not fit in the bytes given.
    """
    (length,) = struct.unpack('<Q', data[:8])
    if 8 + length > len(data):
        raise ValueError(f'the header claims {length} bytes and the file holds {len(data) - 8}')
    header = json.loads(data[8 : 8 + length])
    header.pop('__metadata__', None)

    return header, 8 + length


def check_safetensors(path: Path) -> str:
    """Checks that a safetensors file's offsets tile its data and that its float tensors are finite.

    Args:
        path (Path): The file.

    Returns:
        str: One line saying what the file holds.

    Raises:
        ValueError: If the offsets leave a gap, overlap, or run past the end, or a float is not finite.
    """
    data = path.read_bytes()
    header, start = read_safetensors_header(data)
    dtypes = {'F32': np.float32, 'F64': np.float64, 'F16': np.float16}
    cursor = 0
    for name, entry in sorted(header.items(), key=lambda item: item[1]['data_offsets'][0]):
        begin, end = entry['data_offsets']
        if begin != cursor:
            raise ValueError(f'{path.name}: `{name}` starts at {begin}, the previous tensor ended at {cursor}')
        cursor = end
        dtype = dtypes.get(entry['dtype'])
        if dtype is not None:
            values = np.frombuffer(data[start + begin : start + end], dtype=dtype)
            if values.size != math.prod(entry['shape']) or not np.isfinite(values).all():
                raise ValueError(f'{path.name}: `{name}` has the wrong size or a value that is not finite')
    if start + cursor != len(data):
        raise ValueError(f'{path.name}: {len(data) - start - cursor} bytes follow the last tensor')

    return f'{path.name}: {len(header)} tensors, offsets tile the data'


def check_state_dict(path: Path) -> str:
    """Loads a PyTorch archive with `weights_only=True` and checks its float tensors are finite.

    Args:
        path (Path): The `.pt` file.

    Returns:
        str: One line saying what the file holds.

    Raises:
        ValueError: If a floating-point tensor holds a value that is not finite.
    """
    state = torch.load(path, map_location='cpu', weights_only=True)
    tensors = {k: v for k, v in state.items() if isinstance(v, torch.Tensor)} if isinstance(state, dict) else {}
    for name, tensor in tensors.items():
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise ValueError(f'{path.name}: `{name}` is not finite')

    return f'{path.name}: {len(tensors)} tensors, torch.load(weights_only=True) accepts it'


def load_checked(path: Path) -> onnx.ModelProto:
    """Loads a graph file and runs the ONNX checker on it, in full.

    Args:
        path (Path): The `.onnx` file.

    Returns:
        onnx.ModelProto: The graph, as the checker accepted it.
    """
    model = onnx.load(path)
    onnx.checker.check_model(model, full_check=True)

    return model


def check_graph(path: Path) -> str:
    """Runs the ONNX checker, in full, on a graph file.

    Args:
        path (Path): The `.onnx` file.

    Returns:
        str: One line saying what the graph holds.
    """
    model = load_checked(path)
    opsets = [o.version for o in model.opset_import]

    return f'{path.name}: checker(full_check) OK, opset={opsets}, nodes={len(model.graph.node)}'


def check_export(dump: Path, tolerance: float) -> list[str]:
    """Runs each exported model of an `onnx-run` dump in onnxruntime against the outputs Flex gave.

    Args:
        dump (Path): The folder with `model-C.onnx` and `io-C-N.json`.
        tolerance (float): The largest allowed `|onnxruntime - Flex|`.

    Returns:
        list[str]: One line per model and per case.

    Raises:
        ValueError: If no model is in the folder, or a case differs by more than the tolerance.
    """
    lines = []
    models = sorted(dump.glob('model-*.onnx'))
    if not models:
        raise ValueError(f'{dump} holds no model-*.onnx: run the onnx-run test with THE_ONNX_DUMP set to it')
    for path in models:
        onnx.shape_inference.infer_shapes(load_checked(path), strict_mode=True)
        session = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
        channels = path.stem.removeprefix('model-')
        for case in sorted(dump.glob(f'io-{channels}-*.json')):
            io = json.loads(case.read_text())
            rows, slots = io['rows'], io['slots']
            feeds = {
                'windows': np.asarray(io['samples'], dtype=np.float32).reshape(io['shape']),
                'place': np.asarray(io['place'], dtype=np.int64).reshape(rows, slots),
                'word_mask': np.asarray(io['mask'], dtype=bool).reshape(rows, slots),
            }
            feeds.update({name: np.asarray(io[key], dtype=np.int64) for name, key in INT_INPUTS.items()})
            (got,) = session.run(None, feeds)
            want = np.asarray(io['want']).reshape(got.shape)
            gap = float(np.abs(got - want).max())
            if not np.isfinite(got).all() or gap > tolerance:
                raise ValueError(f'{path.name} {case.name}: max|ort - flex| = {gap:.3e} (tolerance {tolerance:.0e})')
            lines.append(f'{path.name} {case.name}: max|ort - flex| = {gap:.3e}')

    return lines


def main() -> int:
    """Checks every fixture and, when given, an ONNX dump; prints a line each.

    Returns:
        int: The process exit code: 0 when everything checks, 1 on the first failure.
    """
    arguments = parse_arguments()
    checks = {'.pt': check_state_dict, '.safetensors': check_safetensors, '.onnx': check_graph}
    try:
        print(f'torch {torch.__version__}, onnx {onnx.__version__}, onnxruntime {ort.__version__}')
        if arguments.cpu_torch and not torch.__version__.endswith('+cpu'):
            raise ValueError(f'torch {torch.__version__} is not the CPU-only build')
        for folder in arguments.fixtures:
            for path in sorted(folder.rglob('*')):
                if path.suffix in checks:
                    print(checks[path.suffix](path))
        if arguments.onnx_dump is not None:
            for line in check_export(arguments.onnx_dump, arguments.tolerance):
                print(line)
    except ValueError as error:
        print(f'FAILED: {error}', file=sys.stderr)

        return 1

    return 0


if __name__ == '__main__':
    sys.exit(main())
