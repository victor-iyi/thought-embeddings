"""The feed choice: resident only when an upper bound of the arena is at most a quarter of the device's memory."""

import json
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np

import the

from .session import size

type Feed = Literal['resident', 'stream']
"""Where batches live: in a device arena, or streamed from the host."""

QUARTER: Final[int] = 4
"""The arena may take at most one part in this many of the device's memory."""

F32: Final[int] = 4
"""Bytes of one packed sample value: the arena holds f32."""

ROWS: Final[int] = 4
"""The column of `epochs.npy` that holds each epoch's sample rows (`recording group first count rows`)."""

LOOKUPS: Final[int] = 8
"""Artifacts looked up at once; a lookup may fetch from the tier."""


@dataclass(frozen=True, slots=True)
class Packed:
    """A view's epochs packed as the arena holds them: every row of every epoch, every neural channel, f32.

    Attributes:
        epochs: The `view.epochs` artifact's key.
        count: Its epochs.
        rows: Its sample rows, summed over the epochs.
        channels: The most neural channels any recording of the dataset has.
        bytes: `(rows + 1) x channels x 4`: an upper bound of the arena of any fold of that view.
        median: The median sample rows of one epoch.
        bills: The bills of inputs of the plan's runs that read this view.
    """

    epochs: str
    count: int
    rows: int
    channels: int
    bytes: int
    median: int | None
    bills: frozenset[str]


def epochs_key(store: the.Store, bill: str) -> str | None:
    """The `view.epochs` artifact a run's bill of inputs names, or None."""
    artifact = store.artifact(bill)
    if artifact is None:
        return None

    lines = json.loads(artifact.path('bill.json').read_text(encoding='utf-8'))['lines']
    for line in lines:
        named = store.artifact(line['key'])
        if named is not None and named.kind == 'view.epochs':
            return named.key

    return None


def built(store: the.Store, dataset: str) -> the.ir.Dataset | None:
    """The dataset pinned in the store; None when nothing is pinned under its id (an unknown id raises no error)."""
    if f'dataset.{dataset}' not in dict(store.pins()):
        return None

    return the.ir.dataset(store, dataset)


def channels(store: the.Store, dataset: str) -> int | None:
    """The most neural channels any recording of a dataset has; None when the dataset is not in the store."""
    found = built(store, dataset)
    if found is None:
        return None

    counts = (
        len(stream.channels)
        for index in range(len(found.recordings))
        for stream in found.recording(index).streams
        if stream.kind == 'neural'
    )

    return max(counts, default=None)


def packed(store: the.Store, plan: the.train.Plan, *, width: int | None = None) -> tuple[Packed, ...]:
    """Every distinct view the plan's runs read, packed; empty when the dataset or the views are not in the store.

    Note:
        Each bill is opened once and each view's epochs read once; `width` is the dataset's channel count when the
        caller has it already.
    """
    width = width if width is not None else channels(store, plan.dataset)
    if width is None:
        return ()

    bills = list(dict.fromkeys(planned.bill for planned in plan.runs))
    with ThreadPoolExecutor(max_workers=LOOKUPS) as pool:
        keys = dict(zip(bills, pool.map(lambda bill: epochs_key(store, bill), bills), strict=True))

    found: list[Packed] = []
    for key in sorted({key for key in keys.values() if key is not None}):
        artifact = store.artifact(key)
        if artifact is None:
            continue

        table = np.load(artifact.path('epochs.npy'))
        rows = int(table[:, ROWS].sum())
        found.append(
            Packed(
                epochs=key,
                count=len(table),
                rows=rows,
                channels=width,
                bytes=(rows + 1) * width * F32,
                median=int(np.median(table[:, ROWS])) if len(table) else None,
                bills=frozenset(bill for bill, named in keys.items() if named == key),
            )
        )

    return tuple(found)


def _largest(views: Iterable[Packed]) -> Packed | None:
    """The view with the largest packed size."""
    return max(views, key=lambda view: view.bytes, default=None)


def choose(
    store: the.Store,
    plan: the.train.Plan,
    device_memory_bytes: int | None,
) -> tuple[Feed, str]:
    """Picks `resident` when the largest packed view is at most a quarter of the device's memory, else `stream`.

    Note:
        The packed view is an upper bound of the arena: a fold packs only its own rows. The device's memory is the
        caller's (NVML's total); no backend of the system reports it.
    """
    if not device_memory_bytes:
        return 'stream', 'stream: the device memory is unknown (no backend reports it), so the arena cannot be bounded'

    view = _largest(packed(store, plan))
    if view is None:
        return 'stream', f'stream: the views of plan {plan.key[:12]} or the dataset are not in this store'

    limit = device_memory_bytes // QUARTER
    measure = (
        f'the view packs {view.rows} rows x {view.channels} channels as f32 = {size(view.bytes)}, '
        f'an upper bound of the arena; a quarter of the device memory ({size(device_memory_bytes)}) is {size(limit)}'
    )

    if view.bytes <= limit:
        return 'resident', f'resident: {measure}'

    return 'stream', f'stream: {measure}'
