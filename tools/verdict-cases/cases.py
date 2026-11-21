r"""The synthetic cases Verdict's tests score: their recipe, construction and `.npz` layout.

Each case is seeded text vectors plus a subject offset plus noise, with exact ties planted on purpose.

Note:
    Each `.npz` is the readings archive `the embed` writes (`embeddings` and the plain columns `subject`, `task`,
    `sentence_idx`, `n_words`, `content_id`), plus the word pieces and text table a case adds: `word_pieces` (one int16
    row per reading, the sub-word count per word of that reading's text, `0` padding) and the text-level tables
    `text_content_id`, `text_vectors`, `text_word_pieces` and `text_n_words_median`. `content_id` is never `0`,
    because `0` means "no stimulus" to Verdict's readings.

Example:
    >>> case = make_case(Spec(name='demo', n_subjects=3, n_texts=8, dim=4, seed=1))
    >>> case.embeddings.shape[1], int(case.content_id.min()) >= 1
    (4, True)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

type Duplicate = dict[str, str | int]
"""One planted exact duplicate: its kind, and the rows it was copied from and onto."""

SEED: Final[int] = 20261114
"""The base seed of every case; the second case uses the next one."""

MIN_WORDS: Final[int] = 3
"""The fewest words a synthetic text has."""

MAX_WORDS: Final[int] = 20
"""The most words a synthetic text has."""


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

    planted: list[Duplicate]
    """The exact duplicates planted among the readings, for the record."""

    text_word_pieces: np.ndarray
    """`(n_texts, MAX_WORDS)` int16 sub-word counts per text."""

    text_n_words_median: np.ndarray
    """`(n_texts,)` median over the readings of the text's word counts."""


def specs(seed: int = SEED) -> list[Spec]:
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
) -> list[Duplicate]:
    """Overwrites some readings with exact copies of others, so exact score ties exist on purpose.

    Args:
        embeddings (np.ndarray): `(n, dim)` embeddings, edited in place.
        subject (np.ndarray): `(n,)` subject row per reading.
        text (np.ndarray): `(n,)` text row per reading.
        rng (np.random.Generator): The case's generator.

    Returns:
        list[Duplicate]: Which row was copied onto which, and the kind of pair, for the record.
    """
    plan = [('cross_subject_other_text', 3), ('cross_subject_same_text', 2), ('same_subject_other_text', 2)]
    planted: list[Duplicate] = []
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

    Raises:
        SystemExit: If the seeded draw gave every text a distinct length.
    """
    rng = np.random.default_rng(spec.seed)
    n_texts, n_subjects = spec.n_texts, spec.n_subjects

    text_vec = rng.normal(size=(n_texts, spec.dim))
    offset = rng.normal(scale=0.6, size=(n_subjects, spec.dim))
    text_words = rng.integers(MIN_WORDS, MAX_WORDS + 1, size=n_texts)
    text_pieces = np.stack([piece_row(rng, int(w)) for w in text_words])

    # Texts 3 and 11 (and 5 and 8) are twins: the same vector, length and pieces, so the text gallery, the length floor
    # and the signature floors all see exact ties.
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
    if len(set(text_words.tolist())) >= n_texts:
        raise SystemExit(f'Case {spec.name!r}: no two texts share a length, so the length floor would go unexercised.')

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
    """Writes a case as the readings archive `the embed` writes, plus the word pieces and text table a case adds.

    Args:
        case (Case): The case.
        path (Path): The `.npz` file.
    """
    arrays: dict[str, np.ndarray] = {
        'embeddings': case.embeddings,
        'subject': case.subjects,
        'task': case.tasks,
        'sentence_idx': case.sentence_idx,
        'n_words': case.n_words,
        'content_id': case.content_id,
        'word_pieces': case.word_pieces,
        'text_content_id': case.text_content_id,
        'text_vectors': case.text_vectors,
        'text_word_pieces': case.text_word_pieces,
        'text_n_words_median': case.text_n_words_median,
    }
    # numpy types its keyword arrays loosely (`allow_pickle: bool` shares the `**` slot), which a dict of arrays trips.
    np.savez_compressed(path, **arrays)  # pyright: ignore[reportArgumentType]
