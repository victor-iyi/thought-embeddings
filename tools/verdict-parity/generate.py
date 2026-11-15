r"""Writes the Verdict parity fixtures: seeded synthetic readings scored by the Python `zte`'s own functions.

The Rust `the-verdict` crate must reproduce every deterministic number the frozen Python system computes. This script
builds small seeded cases (`case-*.npz`), calls the Python instruments themselves on them, and records every output
beside the exact function, arguments and `zte` git commit in `expected.json`. Nothing here re-implements a metric: a
number in `expected.json` is a number `zte` returned.

Run it inside the Python `zte` environment, so the instruments are the ones that produced the published numbers:

    cd ../zte && uv run python ../thought-embeddings/tools/verdict-parity/generate.py

The `zte` repository is found from `--zte-root`, else `$THE_ZTE_ROOT`, else a `zte` directory beside this
repository. Nothing is downloaded and nothing is committed; the files land in
`crates/the-verdict/tests/fixtures/parity/` unless `--out` says otherwise.

Note:
    Each `.npz` follows the `zte-extract` sentence layout (`embeddings`, `meta_columns`, `meta__<column>`) with a
    `content_id` column, plus: `word_pieces` (one int16 row per reading, the sub-word count per word of that
    reading's text, `0` padding), and the text-level tables `text_content_id`, `text_vectors`, `text_word_pieces`
    and `text_n_words_median`. `content_id` is never `0`, because `0` means "no stimulus" in the Rust `Readings`.
    A JSON `null` stands for NaN in `expected.json`, which has no NaN literal.

Example:
    >>> case = make_case(Spec(name='demo', n_subjects=3, n_texts=8, dim=4, seed=1))
    >>> case.embeddings.shape[1], int(case.content_id.min()) >= 1
    (4, True)
"""

# This script runs inside the Python `zte` environment, not this repository's: there `zte` is the Python repository
# and resolves, which it does not here.
# pyright: reportMissingImports=false

import argparse
import importlib
import json
import math
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

type Json = None | bool | int | float | str | Sequence[Json] | Mapping[str, Json]
"""A JSON value; `NaN` and infinities are written as `null`, which is how the Rust reader sees them."""

# zte's functions return plain dicts of mixed values and take untyped arrays; one named alias says so once.
type Block = dict[str, Any]
"""A result block exactly as a `zte` function returned it."""

ZTE_ROOT_ENV: Final[str] = 'THE_ZTE_ROOT'
"""The environment variable naming the Python `zte` repository."""

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
"""The thought-embeddings workspace holding this script."""

FIXTURE_DIR: Final[Path] = PROJECT_ROOT / 'crates' / 'the-verdict' / 'tests' / 'fixtures' / 'parity'
"""Where the fixtures are written by default."""

KS: Final[tuple[int, ...]] = (1, 5, 10)
"""The top-K cut-offs every retrieval call is scored at."""

LENGTH_TOLS: Final[tuple[int, ...]] = (0, 1, 2)
"""The word-count tolerances of the stratified galleries and the length oracle."""

SIGNATURE_KINDS: Final[tuple[str, ...]] = ('total', 'multiset', 'profile')
"""The piece-signature kinds the signature oracle is run for."""

MAX_FIXTURE_BYTES: Final[int] = 500_000
"""The size the whole fixture directory must stay under."""

MIN_WORDS: Final[int] = 3
"""The fewest words a synthetic text has."""

MAX_WORDS: Final[int] = 20
"""The most words a synthetic text has."""

BINARY_RATE: Final[float] = 0.2
"""The share of ones in the binary bootstrap vector."""


@dataclass(frozen=True, slots=True)
class Spec:
    """The recipe of one synthetic case."""

    name: str
    """File stem, so the case is written to `case-<name>.npz`."""

    n_subjects: int
    """Distinct readers."""

    n_texts: int
    """Distinct texts, half in each of the two tasks."""

    dim: int
    """Embedding width."""

    seed: int
    """Seed of the case's generator."""

    quantise: bool = False
    """Round the embeddings to integers, so many different readings tie exactly."""

    missing: float = 0.1
    """Probability that a subject did not read a text."""


@dataclass(frozen=True, slots=True)
class Readings:
    """The columns of a case that the reader galleries are scored on."""

    embeddings: np.ndarray
    """`(n, d)` reading embeddings."""

    content_id: np.ndarray
    """`(n,)` id of each reading's text."""

    subjects: np.ndarray
    """`(n,)` subject of each reading."""

    n_words: np.ndarray
    """`(n,)` word count of each reading."""


@dataclass(frozen=True, slots=True)
class TextTable:
    """What the brain-free floors need to know about each distinct text."""

    content_id: np.ndarray
    """`(n_texts,)` int64 id of each text."""

    n_words_median: np.ndarray
    """`(n_texts,)` median over the readings of the text's word counts."""

    word_pieces: np.ndarray
    """`(n_texts, max_words)` int16 sub-word counts per word of each text."""

    vectors: np.ndarray | None = None
    """`(n_texts, d)` float32 text vectors, the gallery of a text encoder, when the archive has them."""


@dataclass(frozen=True, slots=True)
class Case:
    """One generated case: the readings and the text-level tables."""

    spec: Spec
    """The recipe it came from."""

    embeddings: np.ndarray
    """`(n, dim)` float32 reading embeddings."""

    subjects: np.ndarray
    """`(n,)` subject codes."""

    tasks: np.ndarray
    """`(n,)` task codes."""

    sentence_idx: np.ndarray
    """`(n,)` index of the text inside its task."""

    n_words: np.ndarray
    """`(n,)` word count of the reading."""

    content_id: np.ndarray
    """`(n,)` int64 id of the reading's text, never 0."""

    word_pieces: np.ndarray
    """`(n, MAX_WORDS)` int16 sub-word count per word of the reading's text."""

    text_content_id: np.ndarray
    """`(n_texts,)` int64 id of each text."""

    text_vectors: np.ndarray
    """`(n_texts, dim)` float32 text vectors, the gallery of a text encoder."""

    planted: list[dict[str, Json]]
    """The exact duplicates planted among the readings, for the record."""

    text_word_pieces: np.ndarray
    """`(n_texts, MAX_WORDS)` int16 sub-word counts per text."""

    text_n_words_median: np.ndarray
    """`(n_texts,)` median over the readings of the text's word counts."""


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description='Write the Verdict parity fixtures from the Python zte instruments.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--zte-root', type=Path, default=None, help=f'The zte repository (else ${ZTE_ROOT_ENV}).')
    parser.add_argument('--out', type=Path, default=FIXTURE_DIR, help='The fixture directory to write.')
    parser.add_argument('--seed', type=int, default=20261114, help='Base seed of every case.')

    return parser.parse_args()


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


def git_state(root: Path) -> dict[str, Json]:
    """Reads the `zte` commit and whether its working tree has changes, read-only.

    Args:
        root (Path): The `zte` repository.

    Returns:
        dict[str, Json]: `commit` and `dirty` (tracked-file changes only).
    """
    commit = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True)
    status = subprocess.run(
        ['git', '-C', str(root), 'status', '--porcelain', '--untracked-files=no'],
        capture_output=True,
        text=True,
        check=True,
    )

    return {'commit': commit.stdout.strip(), 'dirty': bool(status.stdout.strip())}


def jsonable(value: object) -> Json:
    """Converts a `zte` result to JSON, with NaN and infinities as `null`.

    Args:
        value (object): A scalar, array, tuple, list or dict of those.

    Returns:
        Json: The same content in plain JSON types.

    Raises:
        TypeError: If a value has no JSON form.
    """
    match value:
        case None | bool() | str():
            return value
        case np.ndarray():
            return jsonable(value.tolist())
        case dict():
            return {str(key): jsonable(item) for key, item in value.items()}
        case list() | tuple():
            return [jsonable(item) for item in value]
        case np.integer() | int():
            return int(value)
        case np.floating() | float():
            number = float(value)
            return number if math.isfinite(number) else None
        case _:
            raise TypeError(f'No JSON form for {type(value).__name__}.')


def piece_row(rng: np.random.Generator, n_words: int) -> np.ndarray:
    """Draws the sub-word count of each word of one text, padded with `0` to `MAX_WORDS`.

    Args:
        rng (np.random.Generator): The case's generator.
        n_words (int): Words in the text.

    Returns:
        np.ndarray: `(MAX_WORDS,)` int16 counts of 1 to 4 pieces per word.
    """
    row = np.zeros(MAX_WORDS, dtype=np.int16)
    row[:n_words] = rng.choice([1, 1, 1, 2, 2, 3, 4], size=n_words)

    return row


def plant_duplicates(
    embeddings: np.ndarray, subject: np.ndarray, text: np.ndarray, rng: np.random.Generator
) -> list[dict[str, Json]]:
    """Overwrites some readings with exact copies of others, so exact score ties exist on purpose.

    Args:
        embeddings (np.ndarray): `(n, dim)` embeddings, edited in place.
        subject (np.ndarray): `(n,)` subject row per reading.
        text (np.ndarray): `(n,)` text row per reading.
        rng (np.random.Generator): The case's generator.

    Returns:
        list[dict[str, Json]]: Which row was copied onto which, and the kind of pair, for the record.
    """
    plan = [('cross_subject_other_text', 3), ('cross_subject_same_text', 2), ('same_subject_other_text', 2)]
    planted: list[dict[str, Json]] = []
    n = len(embeddings)

    for kind, count in plan:
        done = 0
        while done < count:
            a, b = (int(v) for v in rng.integers(0, n, size=2))
            same_subject = subject[a] == subject[b]
            same_text = text[a] == text[b]
            ok = {
                'cross_subject_other_text': not same_subject and not same_text,
                'cross_subject_same_text': not same_subject and same_text,
                'same_subject_other_text': same_subject and not same_text,
            }[kind]
            if not ok:
                continue

            embeddings[b] = embeddings[a]
            planted.append({'kind': kind, 'source_row': a, 'target_row': b})
            done += 1

    return planted


def make_case(spec: Spec) -> Case:
    """Builds one seeded case: text vector plus subject offset plus noise, with ties planted on purpose.

    Args:
        spec (Spec): The recipe.

    Returns:
        Case: The readings and the text-level tables.
    """
    rng = np.random.default_rng(spec.seed)
    n_texts, n_subjects = spec.n_texts, spec.n_subjects

    text_vec = rng.normal(size=(n_texts, spec.dim))
    offset = rng.normal(scale=0.6, size=(n_subjects, spec.dim))
    text_words = rng.integers(MIN_WORDS, MAX_WORDS + 1, size=n_texts)
    text_pieces = np.stack([piece_row(rng, int(w)) for w in text_words])

    # Texts 3 and 11 (and 5 and 8) are twins: the same vector, and for the second pair the same pieces, so the Text
    # gallery and the signature oracle both see exact ties. They also share a length, as a collision.
    for first, second in ((3, 11), (5, 8)):
        if second < n_texts:
            text_vec[second] = text_vec[first]
            text_words[second] = text_words[first]
            text_pieces[second] = text_pieces[first]

    # `read[s, t]`: most subjects read most texts; the last text is read by one subject only, so that subject's query
    # has no positive and must be excluded and counted; the one before is read by two subjects.
    read = rng.random((n_subjects, n_texts)) >= spec.missing
    read[:, -1] = False
    read[0, -1] = True
    read[:, -2] = False
    read[n_subjects - 1, -2] = True
    read[0, -2] = True

    rows = np.argwhere(read)
    rows = rows[rng.permutation(len(rows))]
    subject_row, text_row = rows[:, 0], rows[:, 1]

    embeddings = text_vec[text_row] + offset[subject_row] + rng.normal(scale=0.5, size=(len(rows), spec.dim))
    if spec.quantise:
        embeddings = np.round(embeddings)
    embeddings = embeddings.astype(np.float32)

    planted = plant_duplicates(embeddings, subject_row, text_row, rng)

    # Eye-tracking segmentation lets a reading's count differ from its text's by one now and then.
    jitter = rng.choice([-1, 0, 0, 0, 0, 0, 0, 1], size=len(rows))
    n_words = np.clip(text_words[text_row] + jitter, MIN_WORDS, MAX_WORDS).astype(np.int64)

    ids = (1 + rng.permutation(n_texts)).astype(np.int64)
    half = n_texts // 2
    task_of_text = np.where(np.arange(n_texts) < half, 'SR', 'NR')
    index_in_task = np.where(np.arange(n_texts) < half, np.arange(n_texts), np.arange(n_texts) - half)

    # Median over the readings of each text, the unit a text gallery is measured in.
    medians = np.array([np.median(n_words[text_row == t]) if (text_row == t).any() else 0.0 for t in range(n_texts)])

    # The seeded generator must have produced a collision in length, or the length floor is not being exercised.
    assert len(set(text_words.tolist())) < n_texts

    return Case(
        spec=spec,
        embeddings=embeddings,
        subjects=np.array([f'Z{chr(65 + s)}{chr(65 + s)}' for s in subject_row]),
        tasks=task_of_text[text_row],
        sentence_idx=index_in_task[text_row].astype(np.int64),
        n_words=n_words,
        content_id=ids[text_row],
        word_pieces=text_pieces[text_row],
        text_content_id=ids,
        text_vectors=text_vec.astype(np.float32),
        planted=planted,
        text_word_pieces=text_pieces,
        text_n_words_median=medians,
    )


def save_case(case: Case, path: Path) -> None:
    """Writes a case as a `zte-extract`-shaped `.npz`.

    Args:
        case (Case): The case.
        path (Path): The `.npz` file.
    """
    columns = {
        'subject': case.subjects,
        'task': case.tasks,
        'sentence_idx': case.sentence_idx,
        'n_words': case.n_words,
        'content_id': case.content_id,
    }
    arrays: dict[str, np.ndarray] = {
        'embeddings': case.embeddings,
        'meta_columns': np.array(list(columns)),
        **{f'meta__{name}': values for name, values in columns.items()},
        'word_pieces': case.word_pieces,
        'text_content_id': case.text_content_id,
        'text_vectors': case.text_vectors,
        'text_word_pieces': case.text_word_pieces,
        'text_n_words_median': case.text_n_words_median,
    }
    # numpy types its keyword arrays loosely (`allow_pickle: bool` shares the `**` slot), which a dict of arrays trips.
    np.savez_compressed(path, **arrays)  # pyright: ignore[reportArgumentType]


def unit_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalises rows in float64 with the audit path's `+ 1e-12` in the norm.

    Args:
        matrix (np.ndarray): `(n, d)` rows.

    Returns:
        np.ndarray: The float64 unit rows.
    """
    wide = np.asarray(matrix, dtype=np.float64)

    return wide / (np.linalg.norm(wide, axis=1, keepdims=True) + 1e-12)


def call(function: str, arguments: str, **fields: object) -> dict[str, Json]:
    """Starts a result block recording the exact `zte` function and arguments.

    Args:
        function (str): The dotted path of the function.
        arguments (str): The argument list as it was called, in words.
        **fields (object): The recorded inputs and outputs, converted with `jsonable`.

    Returns:
        dict[str, Json]: The block.
    """
    return {'function': function, 'arguments': arguments, **{name: jsonable(value) for name, value in fields.items()}}


def retrieval_blocks(readings: Readings, sb: Any, rb: Any) -> dict[str, Json]:
    """Runs the readings-gallery functions for every held-out subject.

    Args:
        readings (Readings): The readings scored.
        sb (Any): The imported `zte.evaluation.audit.scoreboard` module.
        rb (Any): The imported `zte.evaluation.audit.rebaseline` module.

    Returns:
        dict[str, Json]: `cross_subject_holdout_retrieval` and `stratified_retrieval` per subject and tolerance.
    """
    embeddings, content_id = readings.embeddings, readings.content_id
    subject_codes, n_words = readings.subjects, readings.n_words
    subjects = sorted({str(s) for s in subject_codes})
    cross: dict[str, Json] = {}
    stratified: dict[str, Json] = {}

    for holdout in subjects:
        cross[holdout] = jsonable(
            sb.cross_subject_holdout_retrieval(embeddings, content_id, subject_codes, holdout, KS)
        )

        cells: dict[str, Json] = {
            'none': jsonable(rb.stratified_retrieval(embeddings, content_id, subject_codes, holdout, None, ks=KS))
        }
        for tol in LENGTH_TOLS:
            cells[f'tol{tol}'] = jsonable(
                rb.stratified_retrieval(embeddings, content_id, subject_codes, holdout, n_words, length_tol=tol, ks=KS)
            )
        stratified[holdout] = cells

    return {
        'cross_subject_holdout_retrieval': call(
            'zte.evaluation.audit.scoreboard.cross_subject_holdout_retrieval',
            'sent_emb=embeddings, content_ids=content_id, subjects=subject, holdout=<subject>, ks=(1, 5, 10)',
            by_holdout=cross,
        ),
        'stratified_retrieval': call(
            'zte.evaluation.audit.rebaseline.stratified_retrieval',
            'sent_emb=embeddings, content_ids=content_id, subjects=subject, holdout=<subject>, '
            'n_words=None | n_words, length_tol=0|1|2, ks=(1, 5, 10), n_boot=2000, seed=0',
            by_holdout=stratified,
        ),
    }


def rescore_blocks(readings: Readings, texts: TextTable, sb: Any) -> dict[str, Json]:
    """Runs `_rescore_cell` for the Text and TextLengthBand galleries, with and without a text left out.

    Args:
        readings (Readings): The readings scored.
        texts (TextTable): The text-level table, with its `vectors`.
        sb (Any): The imported `zte.evaluation.audit.scoreboard` module.

    Returns:
        dict[str, Json]: The score matrices' inputs and every cell's output, per held-out subject.
    """
    if texts.vectors is None:
        raise ValueError('rescoring needs the text vectors')

    subjects = sorted({str(s) for s in readings.subjects})
    unit_text = unit_rows(texts.vectors)
    unit_read = unit_rows(readings.embeddings)

    # A text no reader saw has no length; it stays out of the gallery as it does in `zte`, where galleries are
    # built from the texts that were read. Two read texts are also left out of the `subset` gallery on purpose, so
    # their queries fall back to the reading's own word count and have no positive (excluded).
    present = np.isin(texts.content_id, readings.content_id)
    left_out = np.flatnonzero(present)[[1, 7]]
    variants = {
        'full': np.flatnonzero(present),
        'subset': np.array([t for t in np.flatnonzero(present) if t not in left_out]),
    }

    out: dict[str, Json] = {}
    for variant, gallery in variants.items():
        g_ids = texts.content_id[gallery]
        g_words = texts.n_words_median[gallery]
        by_holdout: dict[str, Json] = {}

        for holdout in subjects:
            q = np.flatnonzero(readings.subjects == holdout)
            scores = unit_read[q] @ unit_text[gallery].T
            q_ids = readings.content_id[q]
            q_words = sb._lengths_in_gallery_units(q_ids, g_ids, g_words, readings.n_words[q])

            cells: dict[str, Json] = {'text': jsonable(sb._rescore_cell(scores, q_ids, g_ids, None, None, 0, KS, 0))}
            for tol in LENGTH_TOLS:
                cells[f'band_tol{tol}'] = jsonable(sb._rescore_cell(scores, q_ids, g_ids, q_words, g_words, tol, KS, 0))
            by_holdout[holdout] = {
                'query_rows': jsonable(q),
                'query_gallery_lengths': jsonable(q_words),
                'cells': cells,
            }
        out[variant] = jsonable(
            {
                'gallery_text_rows': gallery,
                'gallery_content_id': g_ids,
                'gallery_lengths': g_words,
                'by_holdout': by_holdout,
            }
        )

    return {
        'rescore_cell': call(
            'zte.evaluation.audit.scoreboard._rescore_cell',
            'scores=cos(embeddings[query rows], text_vectors[gallery rows]) in float64 (unit rows, +1e-12 in the '
            'norm; not stored), q_ids, g_ids, '
            'q_words=None | _lengths_in_gallery_units(...), g_words=None | gallery_lengths, length_tol=0|1|2, '
            'ks=(1, 5, 10), seed=0',
            variants=out,
        )
    }


def oracle_blocks(
    content_id: np.ndarray,
    n_words: np.ndarray,
    texts: TextTable,
    rb: Any,
) -> dict[str, Json]:
    """Runs the brain-free floors on the distinct texts.

    Args:
        content_id (np.ndarray): `(n,)` id of each reading's text.
        n_words (np.ndarray): `(n,)` word count of each reading.
        texts (TextTable): The text-level ids, median lengths and piece counts.
        rb (Any): The imported `zte.evaluation.audit.rebaseline` module.

    Returns:
        dict[str, Json]: `length_oracle` over first-reading and median lengths, and `signature_oracle` per kind.
    """
    # The report takes one length per distinct stimulus, from the first reading in sorted-id order.
    order = np.argsort(content_id, kind='stable')
    _, first = np.unique(content_id[order], return_index=True)
    first_reading = n_words[order][first].astype(np.float64)

    present = np.isin(texts.content_id, content_id)
    median = texts.n_words_median[present]

    first_block = {f'tol{t}': jsonable(rb.length_oracle(first_reading, tol=t, ks=KS)) for t in LENGTH_TOLS}
    median_block = {f'tol{t}': jsonable(rb.length_oracle(median, tol=t, ks=KS)) for t in LENGTH_TOLS}

    pieces = texts.word_pieces[present]
    signatures: dict[str, Json] = {}
    for kind in (*SIGNATURE_KINDS, 'words'):
        signatures[kind] = jsonable(rb.signature_oracle(rb.piece_signatures(pieces, kind), name=kind, ks=KS))

    return {
        'length_oracle_first_reading': call(
            'zte.evaluation.audit.rebaseline.length_oracle',
            'lengths=n_words of the first reading (stable sort by content_id) of each distinct stimulus, '
            'tol=0|1|2, ks=(1, 5, 10)',
            lengths=first_reading,
            by_tol=first_block,
        ),
        'length_oracle_median': call(
            'zte.evaluation.audit.rebaseline.length_oracle',
            'lengths=median word count over the readings of each read text (text_n_words_median), tol=0|1|2, '
            'ks=(1, 5, 10)',
            lengths=median,
            by_tol=median_block,
        ),
        'signature_oracle': call(
            'zte.evaluation.audit.rebaseline.signature_oracle',
            'signatures=piece_signatures(text_word_pieces[read texts], kind), name=kind, ks=(1, 5, 10)',
            text_content_id=texts.content_id[present],
            by_kind=signatures,
        ),
    }


def case_block(case: Case, file: str, sb: Any, rb: Any) -> dict[str, Json]:
    """Collects everything `zte` returns for one case.

    Args:
        case (Case): The case.
        file (str): The `.npz` file name.
        sb (Any): The imported scoreboard module.
        rb (Any): The imported rebaseline module.

    Returns:
        dict[str, Json]: The case's description and results.
    """
    readings = Readings(case.embeddings, case.content_id, case.subjects, case.n_words)
    texts = TextTable(case.text_content_id, case.text_n_words_median, case.text_word_pieces, case.text_vectors)

    return {
        'file': file,
        'seed': case.spec.seed,
        'n_readings': len(case.embeddings),
        'n_texts': len(case.text_content_id),
        'dim': case.embeddings.shape[1],
        'subjects': sorted({str(s) for s in case.subjects}),
        'planted_duplicates': case.planted,
        **retrieval_blocks(readings, sb, rb),
        **rescore_blocks(readings, texts, sb),
        **oracle_blocks(case.content_id, case.n_words, texts, rb),
    }


def kernel_cases(sb: Any) -> dict[str, Json]:
    """Scores hand-made tie cases with `first_hit_under_ties`.

    Args:
        sb (Any): The imported scoreboard module.

    Returns:
        dict[str, Json]: The inputs and the `zte` outputs of every case.
    """
    nan = float('nan')
    wide = [0.5] * 200
    cases: list[tuple[str, list[float], list[bool], tuple[int, ...]]] = [
        ('no_ties_first', [0.9, 0.5, 0.1, -0.2], [True, False, False, False], (1, 2, 3, 5)),
        ('no_ties_third', [0.9, 0.8, 0.5, 0.1], [False, False, True, False], (1, 2, 3, 5)),
        ('two_positives_apart', [0.2, 0.9, 0.5, 0.7], [True, False, True, False], (1, 2, 3, 5)),
        ('all_tied_one_positive', [0.3] * 6, [False, True, False, False, False, False], (1, 2, 3, 6, 10)),
        ('all_tied_two_positives', [0.3] * 6, [False, True, False, True, False, False], (1, 2, 3, 6, 10)),
        ('all_tied_all_positive', [0.3] * 4, [True] * 4, (1, 2, 4)),
        (
            'ahead_then_tied_block',
            [0.9, 0.8, 0.5, 0.5, 0.5, 0.1],
            [False, False, True, False, True, False],
            (1, 3, 4, 5),
        ),
        ('tie_inside_tolerance', [0.5, 0.5 + 5e-7, 0.5 - 5e-7, 0.1], [True, False, False, False], (1, 2, 3)),
        ('tie_just_outside_tolerance', [0.5, 0.5 + 2e-6, 0.1], [True, False, False], (1, 2, 3)),
        ('tolerance_edge_exact', [0.5, 0.5 + 1e-6, 0.1], [True, False, False], (1, 2, 3)),
        ('nan_scores_rank_last', [nan, 0.4, nan, 0.9], [True, False, False, False], (1, 2, 3, 4)),
        ('positive_is_nan', [nan, 0.4, nan, 0.9], [True, False, True, False], (1, 2, 3, 4)),
        ('all_nan', [nan] * 5, [False, True, False, False, False], (1, 3, 5)),
        ('negative_scores', [-0.9, -0.1, -0.5], [False, False, True], (1, 2, 3)),
        ('single_candidate', [0.2], [True], (1, 5)),
        ('large_tie_three_positives', wide, [i in (4, 90, 177) for i in range(200)], (1, 10, 50, 100, 200)),
        ('large_tie_after_leaders', [0.9] * 5 + wide, [False] * 5 + [i % 50 == 0 for i in range(200)], (1, 5, 10, 60)),
    ]

    out: list[Json] = []
    for name, scores, positives, ks in cases:
        result = sb.first_hit_under_ties(np.array(scores), np.array(positives), ks)
        out.append(
            {
                'name': name,
                'scores': jsonable(scores),
                'positives': positives,
                'ks': list(ks),
                'rank': jsonable(result.rank),
                'reciprocal': jsonable(result.reciprocal),
                'hit_at': {str(k): jsonable(v) for k, v in result.hit_at.items()},
            }
        )

    return call(
        'zte.evaluation.audit.scoreboard.first_hit_under_ties',
        'scores, positives, ks, tol=TIE_TOLERANCE (1e-6); a null score is NaN',
        cases=out,
    )


def binomial_cases(sb: Any) -> dict[str, Json]:
    """Scores a grid of `_binom_tail_p` arguments, edge cases included.

    Args:
        sb (Any): The imported scoreboard module.

    Returns:
        dict[str, Json]: The grid with `zte`'s output at each point.
    """
    hits = (-1, 0, 1, 2, 5, 10, 50, 100, 240, 700)
    sizes = (-1, 0, 1, 10, 100, 240, 700, 8400)
    rates = (-0.1, 0.0, 1e-6, 1.0 / 700, 0.01, 0.1, 0.5, 0.99, 1.0, 1.5, float('nan'))

    out: list[Json] = []
    for n in sizes:
        for h in hits:
            for p in rates:
                out.append({'hits': h, 'n': n, 'p': jsonable(p), 'expected': jsonable(sb._binom_tail_p(h, n, p))})

    return call(
        'zte.evaluation.audit.scoreboard._binom_tail_p',
        'hits, n, p_chance; a null p is NaN; hits is already rounded half to even by the caller',
        cases=out,
    )


def chance_cases(sb: Any) -> dict[str, Json]:
    """Scores a grid of `chance_rank_percentile` arguments.

    Args:
        sb (Any): The imported scoreboard module.

    Returns:
        dict[str, Json]: The grid with `zte`'s output at each point.
    """
    out: list[Json] = []
    for n in (0, 1, 2, 3, 10, 100, 700, 8400):
        for k in sorted({0, 1, 2, 5, 11, n // 2, n} & set(range(n + 1))):
            out.append({'n': n, 'k': k, 'expected': jsonable(sb.chance_rank_percentile(n, k))})

    return call('zte.evaluation.audit.scoreboard.chance_rank_percentile', 'n, k', cases=out)


def bootstrap_cases(sb: Any, seed: int) -> dict[str, Json]:
    """Runs `_bootstrap_ci` on fixed vectors; the Rust RNG differs, so these are compared within a tolerance.

    Args:
        sb (Any): The imported scoreboard module.
        seed (int): The base seed of the vectors.

    Returns:
        dict[str, Json]: Each vector with the `(mean, lo, hi)` `zte` returned for several seeds.
    """
    rng = np.random.default_rng(seed + 1)
    vectors = {
        'uniform_100': rng.random(100),
        'percentile_like_240': np.clip(rng.normal(0.8, 0.15, size=240), 0.0, 1.0),
        'binary_60': (rng.random(60) < BINARY_RATE).astype(np.float64),
        'single': np.array([0.7]),
        'constant_10': np.full(10, 0.25),
        'empty': np.zeros(0),
    }

    out: list[Json] = []
    for name, values in vectors.items():
        runs = {f'seed{s}': jsonable(sb._bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=s)) for s in (0, 7)}
        out.append({'name': name, 'values': jsonable(values), 'n_boot': 2000, 'alpha': 0.05, 'by_seed': runs})

    return call(
        'zte.evaluation.audit.scoreboard._bootstrap_ci',
        'values, n_boot=2000, alpha=0.05, seed=0|7; returns (mean, lo, hi); the mean is exact, lo and hi are '
        'numpy PCG64 resamples',
        cases=out,
    )


def specs(seed: int) -> list[Spec]:
    """The cases written: a realistic one and a small one made to tie heavily.

    Args:
        seed (int): The base seed.

    Returns:
        list[Spec]: The recipes.
    """
    return [
        Spec(name='main', n_subjects=6, n_texts=40, dim=16, seed=seed),
        Spec(name='ties', n_subjects=3, n_texts=14, dim=3, seed=seed + 1, quantise=True, missing=0.15),
    ]


def directory_bytes(path: Path) -> int:
    """Sums the size of the files directly inside a directory.

    Args:
        path (Path): The directory.

    Returns:
        int: Total bytes.
    """
    return sum(file.stat().st_size for file in path.iterdir() if file.is_file())


def main() -> None:
    """Generates the cases, runs the `zte` instruments on them and writes `expected.json`."""
    args = parse_arguments()
    root = zte_root(args.zte_root)
    sys.path.insert(0, str(root / 'src'))

    rb = importlib.import_module('zte.evaluation.audit.rebaseline')
    sb = importlib.import_module('zte.evaluation.audit.scoreboard')

    args.out.mkdir(parents=True, exist_ok=True)
    cases: dict[str, Json] = {}
    for spec in specs(args.seed):
        case = make_case(spec)
        file = f'case-{spec.name}.npz'
        save_case(case, args.out / file)

        # Score what was written, not what was in memory, so a dtype lost in the file shows up here.
        with np.load(args.out / file) as blob:
            assert np.array_equal(blob['embeddings'], case.embeddings)

        cases[spec.name] = case_block(case, file, sb, rb)

    expected: dict[str, Json] = {
        'meta': {
            'zte_root_name': root.name,
            'zte_git': git_state(root),
            'generator': 'tools/verdict-parity/generate.py',
            'seed': args.seed,
            'numpy': np.__version__,
            'ks': list(KS),
            'tolerance': {
                'deterministic': 'relative 1e-9',
                'bootstrap_ci': 'lo and hi differ with the RNG; compare within 0.03 absolute, the mean exactly',
            },
            'layout': 'zte-extract sentence .npz (embeddings, meta_columns, meta__<column>) plus content_id, '
            'word_pieces and the text_* tables; see the generator docstring',
        },
        'first_hit_under_ties': kernel_cases(sb),
        'binomial_tail': binomial_cases(sb),
        'chance_rank_percentile': chance_cases(sb),
        'bootstrap_ci': bootstrap_cases(sb, args.seed),
        'cases': cases,
    }
    (args.out / 'expected.json').write_text(json.dumps(expected, indent=1, allow_nan=False) + '\n', encoding='utf-8')

    total = directory_bytes(args.out)
    print(f'wrote {len(cases)} cases and expected.json to {args.out} ({total / 1024:.0f} KiB)')
    if total > MAX_FIXTURE_BYTES:
        raise SystemExit(f'fixtures are {total} bytes, over the {MAX_FIXTURE_BYTES} byte budget')


if __name__ == '__main__':
    main()
