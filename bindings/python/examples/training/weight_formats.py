"""The weight containers: what each can do, what a file holds, and its tensors read back as read-only arrays.

The script writes a tiny safetensors file itself, so it needs no model and no data. Reading is done in Rust without a
tensor library; PyTorch is needed only by `the.weights.to_torch`, which the script does not call.

Run it from `bindings/python`:

    uv run python examples/training/weight_formats.py
"""

import argparse
import json
import pathlib
import struct
import tempfile

import numpy as np

import the


def write_safetensors(path: pathlib.Path, tensors: dict[str, np.ndarray]) -> None:
    """Writes `float32` tensors in the safetensors layout: an eight-byte length, a JSON header, then the bytes.

    Args:
        path (pathlib.Path): The file to write.
        tensors (dict[str, np.ndarray]): The tensors, by name.
    """
    header: dict[str, object] = {}
    body = b''

    for name, array in tensors.items():
        data = array.astype('<f4').tobytes()
        header[name] = {'dtype': 'F32', 'shape': list(array.shape), 'data_offsets': [len(body), len(body) + len(data)]}
        body += data

    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack('<Q', len(encoded)) + encoded + body)


def main() -> None:
    """Prints the containers, writes a small file, inspects it and reads a tensor back."""
    parse_arguments()

    # 1. The containers as data: what each reads, writes and carries.
    for row in the.weights.formats():
        print(f'1. {row.name:<12} read={row.read!s:<5} write={row.write!s:<5} namings={list(row.namings)}')

    with tempfile.TemporaryDirectory() as root:
        path = pathlib.Path(root) / 'tiny.safetensors'
        write_safetensors(path, {'layer.weight': np.arange(6).reshape(2, 3), 'layer.bias': np.array([0.5, -1.5])})

        # 2. What the file holds, from its header alone.
        contents = the.weights.inspect(path)
        print(f'2. {contents.format} with {len(contents.tensors)} tensors')

        for tensor in contents.tensors:
            print(f'   {tensor.name}: {tensor.dtype} {tensor.shape}, {tensor.len} bytes at {tensor.offset}')

        # 3. The tensors by name, as read-only arrays copied out of the file.
        weights = the.weights.load(path)
        matrix = weights.tensor('layer.weight')
        print(f'3. {weights.names}; layer.weight {matrix.shape}, read-only: {not matrix.flags.writeable}')

        # 4. A digest that names the tensors whatever container or order holds them.
        print(f'4. digest {weights.digest[:16]}...')


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments (there are none besides `--help`).
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    return parser.parse_args()


if __name__ == '__main__':
    main()
