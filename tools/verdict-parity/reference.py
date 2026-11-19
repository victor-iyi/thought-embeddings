r"""Writes a Verdict parity reference for a real exported archive, scored by the Python `zte`'s own functions.

`generate.py` makes small synthetic cases. This script takes an archive `export.py` wrote from a real checkpoint and
runs the same instruments on it: `cross_subject_holdout_retrieval` and `stratified_retrieval` (tolerance none, 0, 1,
2) for every subject, `length_oracle` and `signature_oracle` on the archive's texts, and `_bootstrap_ci` on the
held-out hits. The result is an `expected.json` in the schema `the verdict parity` reads, beside the `zte` commit,
the archive's SHA-256 and the arguments. Nothing is re-implemented: every number is one `zte` returned.

Run it inside the Python `zte` environment, so the instruments are the ones that produced the published numbers:

    cd ../zte && uv run python ../thought-embeddings/tools/verdict-parity/reference.py \
        --npz <archive>.npz --metrics <run>/evaluation/metrics.json

`--dump-scores <file>.npz` also writes the float32 similarities `stratified_retrieval` ranks, which `the verdict
parity --scores` scores the stratified blocks from.

Then check Rust against it: `cargo run --release -p the-cli -- verdict parity --npz <archive>.npz --expected
<archive>.expected.json`.

Note:
    The archive holds raw embedder output. A run's own `held_out_retrieval` is measured after whitening, removing the
    top component, the length projection and, for a factored model, keeping only the first `content_dim` columns.
    `--dims N` keeps the first N columns and writes that archive beside the reference, since Rust reads whatever the
    archive holds. `--metrics` prints what of the run's block this archive can and cannot reproduce.

Example:
    >>> medians(np.array([3, 5, 5, 4]), np.array([1, 2, 2, 1])).tolist()
    [3.5, 5.0, 5.0, 3.5]
"""

# This script runs inside the Python `zte` environment, not this repository's: there `zte` is the Python repository
# and resolves, which it does not here.
# pyright: reportMissingImports=false

import argparse
import hashlib
import importlib
import json
import platform
import sys
import zipfile
from pathlib import Path
from typing import Final

import numpy as np
from cases import Readings, TextTable
from generate import git_state, zte_root
from oracle import (
    KS,
    LENGTH_TOLS,
    Json,
    ZteModule,
    call,
    jsonable,
    oracle_blocks,
    rescore_blocks,
    retrieval_blocks,
)

TEXT_COLUMNS: Final[frozenset[str]] = frozenset(
    {'text_content_id', 'text_vectors', 'text_word_pieces', 'text_n_words_median'}
)
"""The text-level arrays a synthetic archive carries and a real export does not."""

BOOTSTRAP_SEED: Final[int] = 0
"""The seed of the bootstrap over held-out hits, the one `stratified_retrieval` defaults to."""

# The run's own pooled numbers that depend only on ids, subjects and word counts, never on the embedding values.
EXACT_KEYS: Final[tuple[str, ...]] = ('n_queries', 'excluded_no_positive', 'chance_top1', 'chance_rank_percentile')
"""The keys of a run's `held_out_retrieval` block that any archive of the same readings reproduces."""

STRATIFIED_EXACT_KEYS: Final[tuple[str, ...]] = (
    'n_queries',
    'excluded_no_positive',
    'chance_top1',
    'chance_rank_percentile',
    'mean_gallery',
    'median_gallery',
)
"""The same for the run's `length_stratified` block, which keys its galleries on per-text median word counts."""


class Archive:
    """The columns of an exported `.npz` that the reference needs."""

    def __init__(self, path: Path, dims: int | None) -> None:
        """Reads the archive, keeping the first `dims` embedding columns when asked.

        Args:
            path (Path): The exported `.npz`.
            dims (int | None): The number of leading embedding columns to keep, or `None` for all.

        Raises:
            SystemExit: If a column the reference needs is missing, or `dims` exceeds the width.
        """
        with np.load(path) as blob:
            names = set(blob.files)
            needed = {'embeddings', 'meta__subject', 'meta__content_id', 'meta__n_words', 'word_pieces'}
            if missing := needed - names:
                raise SystemExit(f'{path} lacks {sorted(missing)}: export it again with export.py.')

            self.arrays: dict[str, np.ndarray] = {name: blob[name] for name in blob.files}

        width = self.arrays['embeddings'].shape[1]
        if dims is not None:
            if not 0 < dims <= width:
                raise SystemExit(f'--dims {dims} is not within the archive width {width}.')

            self.arrays['embeddings'] = np.ascontiguousarray(self.arrays['embeddings'][:, :dims])

        self.embeddings = self.arrays['embeddings']
        self.subjects = self.arrays['meta__subject'].astype(str)
        self.content_id = self.arrays['meta__content_id'].astype(np.int64)
        self.n_words = self.arrays['meta__n_words'].astype(np.int64)
        self.word_pieces = self.arrays['word_pieces']

    def write(self, path: Path) -> None:
        """Writes the archive, with the embeddings as sliced, to `path`.

        Args:
            path (Path): The `.npz` to write.
        """
        # numpy types its keyword arrays loosely (`allow_pickle: bool` shares the `**` slot), which a dict trips.
        np.savez_compressed(path, **self.arrays)  # pyright: ignore[reportArgumentType]


def medians(n_words: np.ndarray, content_id: np.ndarray) -> np.ndarray:
    """Replaces each reading's word count with the median over the readings of its text, in one pass.

    Args:
        n_words (np.ndarray): `(n,)` word count of each reading.
        content_id (np.ndarray): `(n,)` id of each reading's text.

    Returns:
        np.ndarray: `(n,)` float64 median word count of each reading's text.
    """
    ids, inverse = np.unique(content_id, return_inverse=True)
    order = np.argsort(inverse, kind='stable')
    bounds = np.searchsorted(inverse[order], np.arange(len(ids) + 1))
    per_text = np.array(
        [np.median(n_words[order[lo:hi]]) for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)], dtype=np.float64
    )

    return per_text[inverse]


def text_table(archive: Archive) -> TextTable:
    """Reads the archive's own text tables, else derives them: a text's pieces are those of its first reading.

    Args:
        archive (Archive): The archive.

    Returns:
        TextTable: One row per distinct text, in order of text id; `vectors` only when the archive holds them.
    """
    own = archive.arrays
    if TEXT_COLUMNS <= own.keys():
        return TextTable(
            own['text_content_id'].astype(np.int64),
            own['text_n_words_median'],
            own['text_word_pieces'],
            own['text_vectors'],
        )

    ids, first = np.unique(archive.content_id, return_index=True)
    per_text = medians(archive.n_words, archive.content_id)[first]

    return TextTable(ids, per_text, archive.word_pieces[first])


def sha256(path: Path) -> str:
    """Hashes a file in chunks.

    Args:
        path (Path): The file.

    Returns:
        str: The hex SHA-256.
    """
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(1 << 24):
            digest.update(chunk)

    return digest.hexdigest()


def bootstrap_block(sb: ZteModule, cross: dict[str, Json]) -> dict[str, Json]:
    """Runs `_bootstrap_ci` on the held-out top-1 hits `zte` itself reports for each holdout.

    Args:
        sb (ZteModule): The imported scoreboard module.
        cross (dict[str, Json]): `cross_subject_holdout_retrieval` per holdout, as written.

    Returns:
        dict[str, Json]: The `(mean, lo, hi)` per holdout.
    """
    cases: list[Json] = []
    for holdout, block in cross.items():
        hits = np.asarray(block['top1_hits'], dtype=np.float64) if isinstance(block, dict) else np.zeros(0)
        result = sb._bootstrap_ci(hits, n_boot=2000, alpha=0.05, seed=BOOTSTRAP_SEED)
        cases.append({'name': holdout, 'n': len(hits), 'by_seed': {f'seed{BOOTSTRAP_SEED}': jsonable(result)}})

    return call(
        'zte.evaluation.audit.scoreboard._bootstrap_ci',
        f'values=top1_hits of cross_subject_holdout_retrieval per holdout, n_boot=2000, alpha=0.05, '
        f'seed={BOOTSTRAP_SEED}; returns (mean, lo, hi)',
        cases=cases,
    )


def run_comparison(metrics: Path, holdout: str, cross: Json, stratified: Json) -> dict[str, Json]:
    """Sets the run's recorded held-out block beside this archive's numbers, key by key.

    Args:
        metrics (Path): The run's `evaluation/metrics.json`.
        holdout (str): The run's held-out subject, which must be the one `metrics` names.
        cross (Json): This archive's `cross_subject_holdout_retrieval` block for `holdout`.
        stratified (Json): This archive's tolerance-1 `stratified_retrieval` block for `holdout`.

    Returns:
        dict[str, Json]: The run's block, and `exact` and `depends_on_postprocessing` pairs of (run, archive).

    Raises:
        SystemExit: If the run has no held-out block or names another held-out subject.
    """
    board = json.loads(metrics.read_text(encoding='utf-8')).get('scoreboard', {})
    block = board.get('held_out_retrieval')
    if not block or board.get('holdout_subject') != holdout:
        raise SystemExit(f'{metrics} has no held-out block for {holdout}.')

    ours = cross if isinstance(cross, dict) else {}
    ours_band = stratified if isinstance(stratified, dict) else {}
    band = block.get('length_stratified') or {}

    exact = {f'held_out_retrieval.{k}': [block.get(k), ours.get(k)] for k in EXACT_KEYS}
    exact |= {f'length_stratified.{k}': [band.get(k), ours_band.get(k)] for k in STRATIFIED_EXACT_KEYS}
    moving = {k: [block.get(k), ours.get(k)] for k in ('top1', 'top5', 'top10', 'mrr', 'rank_percentile')}
    moving |= {f'length_stratified.{k}': [band.get(k), ours_band.get(k)] for k in ('top1', 'top5', 'top10', 'mrr')}

    return {
        'metrics_file': metrics.name,
        'holdout': holdout,
        'postprocess_fit': block.get('postprocess_fit'),
        'alignment_fit': block.get('alignment_fit'),
        'embedding_checksum_of_the_run': block.get('embedding_checksum'),
        'exact': jsonable(exact),
        'depends_on_postprocessing': jsonable(moving),
    }


def dump_scores(rb: ZteModule, archive: Archive, path: Path) -> None:
    """Writes the float32 similarity rows `stratified_retrieval` ranks, one holdout at a time.

    `stratified_retrieval` normalises in float32 and ranks `emb[q_idx] @ emb.T` whatever the length tolerance, so one
    matrix per holdout serves every tolerance. The rows are rebuilt with those two lines, then checked bit for bit
    against what `zte` itself hands its tie-breaking rank function (the tolerance-none gallery), so a drift between
    this copy and `zte` stops the dump instead of passing silently.

    Args:
        rb (ZteModule): The imported `zte.evaluation.audit.rebaseline` module.
        archive (Archive): The archive scored.
        path (Path): The `.npz` to write: `queries__<subject>` (int64 rows) and `scores__<subject>` (float32).

    Raises:
        SystemExit: If a row `zte` ranked differs from the dumped one.
    """
    emb = archive.embeddings.astype(np.float32)
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    subjects = sorted(set(archive.subjects.tolist()))
    original = rb.first_hit_under_ties

    with zipfile.ZipFile(path, 'w', zipfile.ZIP_STORED, allowZip64=True) as bundle:
        for holdout in subjects:
            queries = np.where(archive.subjects == holdout)[0].astype(np.int64)

            # Every query of a holdout shares its subject, so the other subjects' rows and ids are found once.
            cross = np.flatnonzero(archive.subjects != holdout)
            cross_ids = set(archive.content_id[cross].tolist())

            scores = emb[queries] @ emb.T
            seen: list[np.ndarray] = []

            def capture(sims: np.ndarray, same_mask: np.ndarray, ks: tuple[int, ...]) -> object:
                seen.append(np.array(sims, copy=True))

                return original(sims, same_mask, ks)

            rb.first_hit_under_ties = capture
            try:
                rb.stratified_retrieval(
                    archive.embeddings, archive.content_id, archive.subjects, holdout, None, length_tol=1, ks=KS
                )
            finally:
                rb.first_hit_under_ties = original

            # Answerable queries only reach the rank function, in query order; the others have no positive.
            answerable = [row for row, i in enumerate(queries) if archive.content_id[i] in cross_ids]
            if len(answerable) != len(seen):
                raise SystemExit(f'{holdout}: zte ranked {len(seen)} queries, expected {len(answerable)}.')

            for row, sims in zip(answerable, seen, strict=True):
                if not np.array_equal(scores[row, cross], sims):
                    raise SystemExit(f'{holdout}: row {row} differs from the scores zte ranked.')

            for name, array in ((f'queries__{holdout}', queries), (f'scores__{holdout}', scores)):
                with bundle.open(f'{name}.npy', 'w', force_zip64=True) as member:
                    np.lib.format.write_array(member, np.ascontiguousarray(array), allow_pickle=False)

            print(f'  scores {holdout}: {scores.shape}, {len(seen)} ranked rows verified bit for bit')


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Write a Verdict parity reference for an exported real archive, from zte's own functions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--npz', type=Path, required=True, help='The archive export.py wrote.')
    parser.add_argument('--out', type=Path, default=None, help='The reference to write [default: <npz>.expected.json].')
    parser.add_argument('--zte-root', type=Path, default=None, help='The zte repository (else $THE_ZTE_ROOT).')
    parser.add_argument('--dims', type=int, default=None, help='Keep the first N columns; writes <npz>-dimsN.npz.')
    parser.add_argument('--holdout', type=str, default=None, help="The run's held-out subject, recorded and compared.")
    parser.add_argument('--metrics', type=Path, default=None, help="The run's evaluation/metrics.json, to compare.")

    parser.add_argument(
        '--dump-scores', type=Path, default=None, help='Write the float32 scores stratified_retrieval ranks.'
    )

    return parser.parse_args()


def main() -> None:
    """Scores the archive with `zte`'s own instruments and writes the reference."""
    args = parse_arguments()
    root = zte_root(args.zte_root)
    sys.path.insert(0, str(root / 'src'))

    rb = importlib.import_module('zte.evaluation.audit.rebaseline')
    sb = importlib.import_module('zte.evaluation.audit.scoreboard')

    archive = Archive(args.npz, args.dims)
    scored = args.npz
    if args.dims is not None:
        scored = args.npz.with_name(f'{args.npz.stem}-dims{args.dims}.npz')
        archive.write(scored)

    out = args.out or scored.with_suffix('.expected.json')
    readings = Readings(archive.embeddings, archive.content_id, archive.subjects, archive.n_words)
    texts = text_table(archive)
    case = {
        'file': scored.name,
        'n_readings': len(archive.embeddings),
        'n_texts': len(np.unique(archive.content_id)),
        'dim': archive.embeddings.shape[1],
        'subjects': sorted(set(archive.subjects.tolist())),
        'n_words_constant_within_text': bool(
            np.array_equal(archive.n_words, medians(archive.n_words, archive.content_id))
        ),
        **retrieval_blocks(readings, sb, rb),
        **(rescore_blocks(readings, texts, sb) if texts.vectors is not None else {}),
        **oracle_blocks(archive.content_id, archive.n_words, texts, rb),
    }

    cross = case['cross_subject_holdout_retrieval']['by_holdout']
    case['bootstrap_ci'] = bootstrap_block(sb, cross)

    # The run's `length_stratified` keys on per-text median word counts; record that variant beside the archive-keyed
    # one the Rust command compares, so a reader can see whether the two differ on these readings.
    median_lengths = medians(archive.n_words, archive.content_id)
    case['stratified_retrieval_text_median_lengths'] = call(
        'zte.evaluation.audit.rebaseline.stratified_retrieval',
        'n_words=stimulus_median_lengths(n_words, content_id), length_tol=1, ks=(1, 5, 10), n_boot=2000, seed=0',
        by_holdout={
            holdout: jsonable(
                rb.stratified_retrieval(
                    archive.embeddings,
                    archive.content_id,
                    archive.subjects,
                    holdout,
                    median_lengths,
                    length_tol=1,
                    ks=KS,
                )
            )
            for holdout in case['subjects']
        },
    )

    meta: dict[str, Json] = {
        'zte_root_name': root.name,
        'zte_git': git_state(root),
        'generator': 'tools/verdict-parity/reference.py',
        'archive': {'file': scored.name, 'sha256': sha256(scored), 'source_file': args.npz.name, 'dims': args.dims},
        'arguments': {'ks': list(KS), 'length_tols': list(LENGTH_TOLS), 'bootstrap_seed': BOOTSTRAP_SEED},
        'numpy': np.__version__,
        'python': platform.python_version(),
        'tolerance': {'deterministic': 'relative 1e-9'},
    }
    if args.metrics is not None:
        holdout = args.holdout or json.loads(args.metrics.read_text(encoding='utf-8'))['scoreboard']['holdout_subject']
        meta['run'] = run_comparison(
            args.metrics, holdout, cross[holdout], case['stratified_retrieval']['by_holdout'][holdout]['tol1']
        )
    elif args.holdout is not None:
        meta['run'] = {'holdout': args.holdout}

    expected = {'meta': meta, 'cases': {scored.stem: case}}
    out.write_text(json.dumps(expected, indent=1, allow_nan=False) + '\n', encoding='utf-8')
    if args.dump_scores is not None:
        dump_scores(rb, archive, args.dump_scores)

    print(f'wrote {out} ({len(case["subjects"])} holdouts, case {scored.stem})')


if __name__ == '__main__':
    main()
