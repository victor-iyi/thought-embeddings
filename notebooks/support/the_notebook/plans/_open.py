"""Opening a published plan by key, and the registry pins and fetches a plan needs."""

import contextlib
import json
import tomllib
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Final

import the

from .. import session
from ..session import size, stop
from ._common import Printer, first_seen, workspace_of
from ._tier import tier_bytes

SHOWN: Final[int] = 5
"""Missing inputs named in a stop line before the rest are counted."""


def missing_models(store: the.Store, names: Iterable[str], *, fetched: bool = True) -> list[str]:
    """The exact commands that would pin and fetch every named registry entry that is unpinned or unfetched.

    Note:
        A pin uses the registry's own revision, never `main`, so the entry and its keys do not move.
    """
    commands: list[str] = []

    for name in first_seen(names):
        entry = the.models.entry(name)
        if not entry.files or any(not file.sha256 for file in entry.files):
            commands.append(f'the models pin {name} --revision {entry.revision} --write')
            commands.append(f'the models fetch {name}')
        elif fetched and not the.models.status(store, name).complete:
            commands.append(f'the models fetch {name}')

    return commands


def require_models(
    store: the.Store,
    names: Iterable[str],
    *,
    fetched: bool = True,
    workspace: Path | None = None,
) -> None:
    """Stops with the exact pin and fetch commands when a named registry entry is unpinned or unfetched.

    Raises:
        Stop: An entry needs a pin or a fetch; nothing is changed here.
    """
    with contextlib.chdir(workspace_of(workspace)):
        commands = missing_models(store, names, fetched=fetched)

    if not commands:
        return

    lines = '\n  '.join(commands)
    if session.current().tier is not None:
        stop(
            "This workspace's registry is unpinned, and the plan was made with pins: use the commit or source bundle "
            f'that holds them (the registry pins must be in the tree this runtime gets). It lacks:\n  {lines}'
        )

    stop(f'The registry is not ready. Run these where the registry may change (an overlay):\n  {lines}')


def text_models(plan: the.train.Plan) -> list[str]:
    """The registry models the plan's recipes name, in plan order."""
    return first_seen(planned.spec.recipe.text_model for planned in plan.runs)


# Named as the contract names it; it shadows the builtin only inside this module, which never calls the builtin.
def open(
    store: the.Store,
    key: str,
    *,
    workspace: Path | None = None,
    out: Printer = print,
) -> the.train.Plan:
    """Opens a published plan by key with public calls: fetch it and its dataset, pin the dataset, plan it again.

    Raises:
        Stop: The plan or its dataset is neither here nor on the tier, the local dataset pin names another build, a
            registry entry is unpinned, or the plan made again has another key.
    """
    before = store.status()
    artifact = store.artifact(key)
    if artifact is None or artifact.kind != 'train.plan':
        stop(
            f'No plan {key[:12]} in this store or its tier. Plan it where the data lives: '
            '`the train plan EXPERIMENT --dataset ID --remote TIER --push-inputs` prints the key.'
        )

    published = json.loads(artifact.path('plan.json').read_text(encoding='utf-8'))
    dataset, index = str(published['dataset']), str(published['index'])
    pin = f'dataset.{dataset}'
    pinned = dict(store.pins()).get(pin)

    if pinned is not None and pinned != index:
        stop(f'This store pins {pin} to {pinned[:12]}, the plan was made on {index[:12]}: use a store of that build.')

    if pinned is None:
        if store.artifact(index) is None:
            stop(f'The dataset {dataset} ({index[:12]}) is neither here nor on the tier: push it with the plan.')

        store.pin(pin, index)

    runs = published['runs']
    folder = workspace_of(workspace)
    require_protocol(folder, str(published['experiment']), str(published['protocol']))
    require_inputs(store, first_seen(str(run['bill']) for run in runs))
    models = first_seen(str(run['spec']['recipe']['text']['model']) for run in runs)
    require_models(store, models, fetched=False, workspace=folder)

    with contextlib.chdir(folder):
        plan = the.train.plan(
            store,
            str(published['experiment']),
            dataset,
            arms=first_seen(str(run['arm']) for run in runs),
            folds=first_seen(str(run['held_out']) for run in runs),
            seeds=first_seen(int(run['seed']) for run in runs),
        )

    if plan.key != key:
        stop(f"The plan made again has key {plan.key[:12]}, not {key[:12]}: this workspace's catalogue differs.")

    after = store.status()
    out(
        f'opened plan {key[:12]}: {plan.experiment} on {dataset}, {len(plan)} runs; '
        f'fetched {after.artifacts - before.artifacts} artifacts, {size(after.bytes - before.bytes)}'
    )

    return plan


def require_protocol(workspace: Path, experiment: str, protocol: str) -> None:
    """Stops unless planning `experiment` here picks `protocol`: the catalogue entry's first protocol.

    Raises:
        Stop: The catalogue lacks the experiment, or its first protocol is another.
    """
    catalog = tomllib.loads((workspace / session.MARKER).read_text(encoding='utf-8'))
    entry = next((item for item in catalog.get('experiment', []) if item.get('name') == experiment), None)
    if entry is None:
        stop(f"This workspace's catalogue has no experiment {experiment}: use the tree the plan was made in.")

    named = [str(item) for item in entry.get('protocols', [])]
    if named[:1] != [protocol]:
        stop(
            f'The plan uses protocol {protocol}; planning {experiment} here would use {named[0] if named else "none"} '
            "(a plan by key is made again with the catalogue entry's first protocol): open it where they agree."
        )


def require_inputs(store: the.Store, bills: Sequence[str]) -> None:
    """Stops when an input a bill names is neither in the local store nor on the tier, so none is computed here.

    Raises:
        Stop: A bill or one of its inputs is missing; the line names them with the bytes the tier holds of the rest.
    """
    status = store.status()
    local = the.Store(status.root)
    tier = Path(status.remote) if status.remote is not None and Path(status.remote).is_dir() else None
    missing: list[str] = []
    on_tier = 0

    def present(key: str) -> bool:
        """Whether the store or the tier holds `key`, counting the tier's bytes."""
        nonlocal on_tier
        if local.artifact(key) is not None:
            return True

        found = tier_bytes(tier, key) if tier is not None else None
        on_tier += found or 0

        return found is not None or (tier is None and store.artifact(key) is not None)

    for bill in bills:
        if not present(bill) or (artifact := store.artifact(bill)) is None:
            missing.append(f'bill {bill[:12]}')
            continue

        for line in json.loads(artifact.path('bill.json').read_text(encoding='utf-8'))['lines']:
            if not present(str(line['key'])):
                missing.append(f'{line.get("named", "input")} {str(line["key"])[:12]}')

    if missing:
        named = ', '.join(first_seen(missing)[:SHOWN])
        more = len(set(missing)) - SHOWN
        stop(
            f'{len(set(missing))} input(s) of the plan are neither here nor on the tier ({named}'
            + (f' and {more} more' if more > 0 else '')
            + f'; the tier holds {size(on_tier)} of the others): plan with --push-inputs where the data lives.'
        )
