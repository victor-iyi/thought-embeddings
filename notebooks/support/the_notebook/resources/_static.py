"""The costs a committed program states before any run, per arm of a plan."""

import contextlib
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from .. import session

if TYPE_CHECKING:
    import the


def _median_words(store: the.Store, dataset: str) -> int:
    """The median word count of a dataset's sentence texts; 1 when it has none (trials carry labels)."""
    from .. import feed  # noqa: PLC0415 - the feed imports the package, which reading a ledger never needs

    found = feed.built(store, dataset)
    texts = found.texts() if found is not None else {}
    counts = [len(text.split()) for level, text in texts.values() if level == 'sentence']

    return int(np.median(counts)) if counts else 1


def static(store: the.Store, plan: the.train.Plan, *, workspace: Path | None = None) -> pl.DataFrame:
    """The costs a committed program states before any run: per arm, parameters, multiply-adds and the plan's size.

    Note:
        The batch is stated, not measured: the recipe's batch size of windows of the view's median epoch, each
        reading of the dataset's median sentence word count. Time, memory and energy stay unknown until a ledger
        measures them.
    """
    import the  # noqa: PLC0415 - reading a ledger needs no package

    from .. import feed  # noqa: PLC0415 - the feed imports the package

    width = feed.channels(store, plan.dataset)
    views = {bill: view for view in feed.packed(store, plan, width=width) for bill in view.bills}
    words = _median_words(store, plan.dataset)
    rows: list[dict[str, object]] = []
    seen: set[str] = set()

    with contextlib.chdir(workspace or session.current().workspace):
        for planned in plan.runs:
            if planned.arm in seen:
                continue

            seen.add(planned.arm)
            recipe = planned.spec.recipe
            text_dim = the.models.entry(recipe.text_model).dim
            sampler = recipe.to_dict()['sampler']
            batch = int(str(sampler['batch'])) if isinstance(sampler, Mapping) else 1
            view = views.get(planned.bill)
            median = view.median if view else None
            row: dict[str, object] = {
                'experiment': plan.experiment,
                'dataset': plan.dataset,
                'plan': plan.key,
                'arm': planned.arm,
                'runs': sum(other.arm == planned.arm for other in plan.runs),
                'channels': width,
                'text_dim': text_dim,
                'epochs': view.count if view else None,
                'packed_bytes': view.bytes if view else None,
                'batch': f'{batch} windows of {median} samples, {batch} readings of {words} words',
                'params': None,
                'macs': None,
                'train_macs': None,
                'error': None,
            }
            try:
                if width is None or text_dim is None or median is None:
                    raise ValueError('the dataset or its views are not in this store')

                described = the.nn.describe(recipe, channels=width, text_dim=text_dim)
                cost = the.nn.cost(
                    recipe, samples=[median] * batch, words=[words] * batch, channels=width, text_dim=text_dim
                )
                row |= {'params': described.params, 'macs': cost.macs, 'train_macs': cost.train_macs}
            except (ValueError, the.nn.NnError) as error:
                row['error'] = str(error)

            rows.append(row)

    return pl.DataFrame(rows, infer_schema_length=None)
