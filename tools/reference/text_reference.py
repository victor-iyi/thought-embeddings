r"""Writes the reference a text encoder's parity gate reads, from the real model run by PyTorch.

`the models parity NAME --reference FILE.npz` compares the native encoder with this file. The script reads the
model's files from a local folder (the files the registry pins, at the commit it pins), runs `transformers` with
eager attention, and writes, with `np.savez`:

| Array | Holds |
| --- | --- |
| `texts` | the texts, deduplicated in order |
| `revision` | the commit, as given |
| `max_length` | the truncation length |
| `prefix_names`, `prefix_values` | the prefixes the ids are given under |
| `ids_<name>`, `offsets_<name>` | each text's ids under that prefix, special tokens on, truncated, concatenated |
| `batch_offsets`, `batch_rows` | which texts each batch holds |
| `b<i>_ids`, `b<i>_mask` | batch `i` as fed, under the prefix in use, padded on the right |
| `b<i>_hidden_f64`, `b<i>_pooled_f64` | the last hidden state and the unit masked mean, in f64 (`model.double()`) |
| `b<i>_hidden_f32`, `b<i>_pooled_f32` | the same in f32 |
| `sdpa_f32` | the largest f32 hidden-state difference between eager and SDPA attention over the batches |

The batches mix lengths: the first holds the longest text (cut at the maximum length) and the shortest; the second
holds one text alone, so it has no padding; the rest are drawn across the length range. A mask bug shows only on a
padded batch, and a truncation bug only at the limit.

Run it in this tool's own environment, on texts that include `texts.txt` and every distinct sentence of the dataset:

    cd tools/reference && uv sync --group text
    uv run python text_reference.py --model PATH/TO/e5-base-v2 --revision COMMIT \
        --texts texts.txt --texts sentences.txt --out e5-base-v2.npz

Example:
    >>> batches_of([5, 1, 9, 3], batch_size=2, count=3)
    [[2, 1], [3], [0, 3]]
"""

# This script runs in this tool's own environment (`uv sync --group text`), not the package's: torch,
# transformers and tokenizers resolve there and not here.
# pyright: reportMissingImports=false

import argparse
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModel


def parse_arguments() -> argparse.Namespace:
    """Reads the command line.

    Returns:
        argparse.Namespace: The parsed arguments.
    """
    parser = argparse.ArgumentParser(description='Writes the reference a parity gate reads.')
    parser.add_argument('--model', type=Path, required=True, help='the folder of the model files')
    parser.add_argument('--revision', required=True, help='the commit the files are, as the registry pins it')
    parser.add_argument('--texts', type=Path, action='append', required=True, help='a file of texts, one per line')
    parser.add_argument('--out', type=Path, required=True, help='the .npz to write')
    parser.add_argument('--max-length', type=int, default=512, help='the truncation length')
    parser.add_argument('--query-prefix', default='query: ', help='the query prefix')
    parser.add_argument('--passage-prefix', default='passage: ', help='the passage prefix')
    parser.add_argument('--use-prefix', choices=['query', 'passage'], default='query', help='the prefix in use')
    parser.add_argument('--batch-size', type=int, default=8, help='the rows of a padded batch')
    parser.add_argument('--batches', type=int, default=4, help='how many batches to write')

    return parser.parse_args()


def read_texts(paths: list[Path]) -> list[str]:
    """Reads texts, one per line, dropping empty lines and repeats.

    Args:
        paths (list[Path]): The files.

    Returns:
        list[str]: The texts, in first-seen order.
    """
    seen: dict[str, None] = {}
    for path in paths:
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                seen.setdefault(line, None)

    return list(seen)


def batches_of(lengths: list[int], batch_size: int, count: int) -> list[list[int]]:
    """Chooses the batches: the longest text with the shortest, one text alone, then mixes across the length range.

    Args:
        lengths (list[int]): Each text's length in tokens.
        batch_size (int): The rows of a padded batch.
        count (int): How many batches.

    Returns:
        list[list[int]]: The text indices of each batch.
    """
    order = sorted(range(len(lengths)), key=lambda index: (-lengths[index], index))
    longest, shortest = order[0], order[-1]
    batches = [[longest, shortest], [order[len(order) // 2]]]

    # The rest stride through the sorted order, so each mixes long and short texts.
    rest = order[1:-1] or order
    stride = max(1, len(rest) // max(1, batch_size))
    for start in range(max(0, count - len(batches))):
        rows = rest[start::stride][:batch_size]
        if rows:
            batches.append(rows)

    return batches[:count]


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The masked mean over tokens, then unit length (sentence-transformers' Pooling and Normalize).

    Args:
        hidden (torch.Tensor): The last hidden state, `[rows, seq, width]`.
        mask (torch.Tensor): One for a real token, `[rows, seq]`.

    Returns:
        torch.Tensor: One unit vector per row.
    """
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * weights).sum(1) / weights.sum(1).clamp(min=1e-9)

    return torch.nn.functional.normalize(pooled, p=2, dim=1)


def padded(rows: list[list[int]], pad_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Pads rows of ids on the right to the longest.

    Args:
        rows (list[list[int]]): The ids of each row.
        pad_id (int): The pad id.

    Returns:
        tuple[np.ndarray, np.ndarray]: The ids and the mask, int64 `[rows, longest]`.
    """
    width = max(len(row) for row in rows)
    ids = np.full((len(rows), width), pad_id, dtype=np.int64)
    mask = np.zeros((len(rows), width), dtype=np.int64)
    for index, row in enumerate(rows):
        ids[index, : len(row)] = row
        mask[index, : len(row)] = 1

    return ids, mask


def run(model: torch.nn.Module, ids: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The last hidden state and the pooled vectors of a batch.

    Args:
        model (torch.nn.Module): The model, already in its dtype.
        ids (np.ndarray): The ids.
        mask (np.ndarray): The mask.

    Returns:
        tuple[np.ndarray, np.ndarray]: The hidden state and the pooled vectors.
    """
    with torch.no_grad():
        hidden = model(
            input_ids=torch.from_numpy(ids),
            attention_mask=torch.from_numpy(mask),
            token_type_ids=torch.zeros_like(torch.from_numpy(ids)),
        ).last_hidden_state

    return hidden.numpy(), mean_pool(hidden, torch.from_numpy(mask)).numpy()


def main() -> None:
    """Writes the reference."""
    arguments = parse_arguments()
    texts = read_texts(arguments.texts)

    tokenizer = Tokenizer.from_file(str(arguments.model / 'tokenizer.json'))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=arguments.max_length, strategy='longest_first', direction='right')

    model = AutoModel.from_pretrained(arguments.model, attn_implementation='eager').eval()
    sdpa = AutoModel.from_pretrained(arguments.model, attn_implementation='sdpa').eval()
    pad_id = model.config.pad_token_id

    prefixes = {'query': arguments.query_prefix, 'passage': arguments.passage_prefix}
    arrays: dict[str, np.ndarray] = {
        'texts': np.array(texts),
        'revision': np.array([arguments.revision]),
        'max_length': np.array([arguments.max_length], dtype=np.int64),
        'prefix_names': np.array(list(prefixes)),
        'prefix_values': np.array(list(prefixes.values())),
    }

    ids_by_prefix: dict[str, list[list[int]]] = {}
    for name, value in prefixes.items():
        rows = [encoding.ids for encoding in tokenizer.encode_batch([value + text for text in texts])]
        ids_by_prefix[name] = rows
        arrays[f'ids_{name}'] = np.array([token for row in rows for token in row], dtype=np.int64)
        arrays[f'offsets_{name}'] = np.cumsum([0] + [len(row) for row in rows], dtype=np.int64)

    used = ids_by_prefix[arguments.use_prefix]
    batches = batches_of([len(row) for row in used], arguments.batch_size, arguments.batches)
    arrays['batch_offsets'] = np.cumsum([0] + [len(rows) for rows in batches], dtype=np.int64)
    arrays['batch_rows'] = np.array([row for rows in batches for row in rows], dtype=np.int64)

    sdpa_difference = 0.0
    for number, rows in enumerate(batches):
        ids, mask = padded([used[row] for row in rows], pad_id)
        arrays[f'b{number}_ids'], arrays[f'b{number}_mask'] = ids, mask

        hidden_f32, pooled_f32 = run(model.float(), ids, mask)
        hidden_sdpa, _ = run(sdpa.float(), ids, mask)
        sdpa_difference = max(sdpa_difference, float(np.abs(hidden_f32 - hidden_sdpa).max()))
        arrays[f'b{number}_hidden_f32'], arrays[f'b{number}_pooled_f32'] = hidden_f32, pooled_f32

        hidden_f64, pooled_f64 = run(model.double(), ids, mask)
        arrays[f'b{number}_hidden_f64'], arrays[f'b{number}_pooled_f64'] = hidden_f64, pooled_f64

    arrays['sdpa_f32'] = np.array([sdpa_difference])
    # Keywords from a dict could name `allow_pickle` as far as the checker knows; these names never do.
    np.savez(arguments.out, **arrays)  # pyright: ignore[reportArgumentType]
    print(f'{len(texts)} texts, {len(batches)} batches, eager against sdpa in f32: {sdpa_difference:.3e}')


if __name__ == '__main__':
    main()
