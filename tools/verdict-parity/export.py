r"""Exports a trained Python `zte` checkpoint as a Verdict-ready `.npz`: `zte-extract` plus the columns Verdict needs.

`zte-extract --level sentence` writes embeddings, subjects, tasks, sentence indices and word counts, but not which
text a reading is of, nor the sub-word pieces of its words. This script embeds the same readings and adds both:

- `content_id`: the id of the reading's text, derived exactly as `zte.cli.evaluate.collect_embeddings` derives its
  `sent_content_ids` (`pd.factorize` over the sentence text), plus one, because `0` means "no stimulus" to Verdict.
- `n_words`: the reading's word count, as `zte-extract` records it.
- `word_pieces`: `(n, max_words)` int16, the sub-word count of each word of the reading's text under the decoder
  tokeniser (`Qwen/Qwen2.5-0.5B` unless `--tokenizer` says otherwise), from `zte`'s own token alignment, so the
  piece signatures are the ones `zte.evaluation.audit.rebaseline.piece_signatures` is run on.

Note:
    This needs two things that are not in this repository and that this script never fetches: the checkpoint (a
    `best.pt` from the Drive run archive, downloaded beforehand, for example with the `zte-drive-harvest` skill) and
    the ZuCo data it was trained on (`--root` with the `.mat` files, or `--bundle`). The tokenizer is read from the
    HuggingFace cache; if it is not there `zte` downloads it, so run it once online or point `--tokenizer` at a
    local snapshot directory.

The dataset is rebuilt from the checkpoint's own `DatasetConfig` (raw alignment, montage, signature, omitted
words and all), not only the few fields `zte-extract` copies, so a raw-frontend run sees the tensors it was trained
on. `--root` is any folder holding the `results<SUBJ>_<TASK>.mat` files, flat or nested.

Run it inside the Python `zte` environment, from the repository holding the checkpoint's code:

    cd ../zte && uv run python ../thought-embeddings/tools/verdict-parity/export.py \
        --ckpt res/runs/<run>/best.pt --root res/data/zuco_extracted --out res/embeddings/<run>.npz

Example:
    >>> ids = content_ids(['a b', 'c', 'a b'])
    >>> ids.tolist()
    [1, 2, 1]
"""

# This script runs inside the Python `zte` environment, not this repository's: there `zte` is the Python repository
# and resolves, which it does not here.
# pyright: reportMissingImports=false

import argparse
import dataclasses
import importlib
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np

# The `zte` dataset object is untyped upstream; named so the one signature that returns it stays honest.
type ZteDataset = Any
"""A built `zte` dataset (`ZuCoDataset`)."""

ZTE_ROOT_ENV: Final[str] = 'THE_ZTE_ROOT'
"""The environment variable naming the Python `zte` repository."""

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
"""The thought-embeddings workspace holding this script."""

DEFAULT_TOKENIZER: Final[str] = 'Qwen/Qwen2.5-0.5B'
"""The decoder tokeniser `zte` aligns word pieces with: the default `lm_source` of its `DecoderConfig`."""

KEY_COLUMNS: Final[tuple[str, ...]] = ('subject', 'task', 'sentence_idx')
"""The columns that join a sentence reading to its dataset sentence row."""


def zte_root(argument: Path | None) -> Path:
    """Finds the Python `zte` repository from the argument, the environment, or the folder beside this one.

    Args:
        argument (Path | None): The `--zte-root` value.

    Returns:
        Path: The repository root.

    Raises:
        SystemExit: If no candidate holds `src/zte`.
    """
    candidates = [argument, Path(value) if (value := os.environ.get(ZTE_ROOT_ENV)) else None]
    candidates.append(PROJECT_ROOT.parent / 'zte')

    for candidate in candidates:
        if candidate is not None and (candidate / 'src' / 'zte').is_dir():
            return candidate.resolve()

    raise SystemExit(f'No zte repository found: pass --zte-root or set ${ZTE_ROOT_ENV}.')


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments, adding `zte`'s own data-source options.

    Returns:
        argparse.Namespace: The parsed arguments.
    """
    # `zte` must be importable before its option helpers are, so its location is read first.
    first = argparse.ArgumentParser(add_help=False)
    first.add_argument('--zte-root', type=Path, default=None)
    known, _ = first.parse_known_args()
    sys.path.insert(0, str(zte_root(known.zte_root) / 'src'))

    sources = importlib.import_module('zte.cli.support.sources')

    parser = argparse.ArgumentParser(
        description='Export a zte checkpoint as a Verdict .npz (needs the checkpoint and the ZuCo data; downloads '
        'nothing).',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--zte-root', type=Path, default=None, help=f'The zte repository (else ${ZTE_ROOT_ENV}).')
    parser.add_argument('--ckpt', type=Path, required=True, help='Checkpoint (best.pt/last.pt), already downloaded.')
    sources.add_data_source_args(parser, include_bundle=True)
    sources.add_extract_dir(parser)
    parser.add_argument('--out', type=Path, required=True, help='The .npz file to write.')
    parser.add_argument(
        '--cache-dir',
        type=Path,
        default=None,
        help="Where the prepared dataset bundle is cached (default: the checkpoint's `cache_dir`, relative to the "
        "working directory). The checkpoint's `cache_remote` is never used.",
    )
    parser.add_argument('--tokenizer', type=str, default=DEFAULT_TOKENIZER, help='Tokeniser id or local snapshot.')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    parser.add_argument(
        '--batch-size',
        type=int,
        default=64,
        help="Sentences per forward pass (zte's default is 64); lower it when the device runs out of memory.",
    )

    return parser.parse_args()


def content_ids(texts: Sequence[str]) -> np.ndarray:
    """Derives the content id of each reading as `collect_embeddings` does, shifted so none is `0`.

    Args:
        texts (Sequence[str]): The text of each reading.

    Returns:
        np.ndarray: `(n,)` int64 ids, equal for equal texts, in order of first appearance, starting at 1.
    """
    seen: dict[str, int] = {}
    ids = [seen.setdefault(text, len(seen) + 1) for text in texts]

    return np.array(ids, dtype=np.int64)


def pad_pieces(table: np.ndarray, width: int) -> np.ndarray:
    """Pads or checks a `(rows, words)` piece table to a fixed width with `0`, the padding the signatures drop.

    Args:
        table (np.ndarray): The `(rows, words)` table.
        width (int): The width wanted; never narrower than the table.

    Returns:
        np.ndarray: The `(rows, width)` int16 table.
    """
    out = np.zeros((table.shape[0], max(width, table.shape[1])), dtype=np.int16)
    out[:, : table.shape[1]] = table

    return out


def reading_text_rows(texts: Sequence[str], readable: dict[str, str], vocab: dict[str, int]) -> np.ndarray:
    """Maps each reading's text to its row in the token alignment.

    Args:
        texts (Sequence[str]): The text of each reading.
        readable (dict[str, str]): `{stimulus_key: readable sentence}` of the dataset.
        vocab (dict[str, int]): `{stimulus_key: text id}`, the alignment's row of each stimulus.

    Returns:
        np.ndarray: `(n,)` int64 alignment row per reading.

    Raises:
        KeyError: If a reading's text is not a sentence of the dataset's text vocabulary.
    """
    row_of = {text: vocab[key] for key, text in readable.items() if key in vocab}

    return np.array([row_of[text] for text in texts], dtype=np.int64)


def build_dataset(args: argparse.Namespace) -> ZteDataset:
    """Builds the dataset from the checkpoint's whole `DatasetConfig`, with the cache kept local.

    Args:
        args (argparse.Namespace): The parsed arguments (`ckpt`, the data source, `cache_dir`).

    Returns:
        ZteDataset: The built `zte` dataset (`ZuCoDataset`).
    """
    sources = importlib.import_module('zte.cli.support.sources')
    config_module = importlib.import_module('zte.config')
    checkpoint = importlib.import_module('zte.training.checkpoint')

    payload = checkpoint.CheckpointManager.load(args.ckpt)
    config = config_module.ZTEConfig.from_dict(payload['config'])

    # The run's `cache_remote` is a Drive mount that does not exist here; never read or write it.
    changes: dict[str, str | None] = {'cache_remote': None}
    if args.cache_dir is not None:
        changes['cache_dir'] = str(args.cache_dir)

    return sources.dataset_for_config(args, dataclasses.replace(config.dataset, **changes))


def export(args: argparse.Namespace) -> Path:
    """Embeds every sentence reading of the checkpoint's dataset and writes the Verdict `.npz`.

    Args:
        args (argparse.Namespace): The parsed arguments.

    Returns:
        Path: The file written.

    Raises:
        SystemExit: If the checkpoint or the data cannot be found.
    """
    if getattr(args, 'drive', None):
        raise SystemExit('--drive downloads the data; this tool never downloads: use --root or --bundle.')
    if not args.ckpt.is_file():
        raise SystemExit(f'No checkpoint at {args.ckpt}: download it from the Drive run archive first.')

    tokens = importlib.import_module('zte.data.targets.tokens')
    torch_dataset = importlib.import_module('zte.data.torch_dataset')
    embed = importlib.import_module('zte.inference.embed')

    args.ckpt = str(args.ckpt)
    dataset = build_dataset(args)
    embedder = embed.ZTEEmbedder.from_checkpoint(
        args.ckpt, dataset, device=importlib.import_module('zte.device').resolve_device(args.device)
    )
    embeddings, meta = embedder.embed(dataset, level='sentence', batch_size=args.batch_size)

    # The text of each reading, joined from the dataset exactly as `collect_embeddings` joins it.
    merged = meta.merge(dataset.sentences[[*KEY_COLUMNS, 'text']], on=list(KEY_COLUMNS), how='left')
    texts = [str(text) for text in merged['text']]
    ids = content_ids(texts)

    torch_ds = torch_dataset.ZuCoTorchDataset(dataset)
    source = args.tokenizer or DEFAULT_TOKENIZER
    alignment = tokens.build_token_alignment(torch_ds.ordered_texts(), torch_ds.ordered_words(), source)
    rows = reading_text_rows(texts, torch_ds.stimulus_texts, torch_ds.text_vocab)
    word_pieces = pad_pieces(alignment.word_pieces[rows], alignment.max_words)

    columns: dict[str, np.ndarray] = {
        # Fixed-width Unicode, not pandas' object arrays: an object array is pickled, and neither `np.load` (safely)
        # nor the Rust reader loads a pickle.
        'subject': np.asarray(merged['subject'].astype(str).to_numpy(), dtype=np.str_),
        'task': np.asarray(merged['task'].astype(str).to_numpy(), dtype=np.str_),
        'sentence_idx': merged['sentence_idx'].to_numpy(dtype=np.int64),
        'n_words': merged['n_words'].to_numpy(dtype=np.int64),
        'content_id': ids,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        'embeddings': np.asarray(embeddings, dtype=np.float32),
        'meta_columns': np.array(list(columns)),
        **{f'meta__{name}': values for name, values in columns.items()},
        'word_pieces': word_pieces,
        'tokenizer': np.array(source),
        'tokenizer_fingerprint': np.array(alignment.fingerprint),
        'alignment_coverage': np.array(alignment.coverage),
    }
    pickled = [name for name, values in arrays.items() if values.dtype == object]
    if pickled:
        raise SystemExit(f'object arrays would be pickled into the archive: {pickled}')

    # numpy types its keyword arrays loosely (`allow_pickle: bool` shares the `**` slot), which a dict of arrays trips.
    np.savez_compressed(args.out, **arrays)  # pyright: ignore[reportArgumentType]

    return args.out


def main() -> None:
    """Exports the checkpoint named on the command line."""
    out = export(parse_arguments())
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
