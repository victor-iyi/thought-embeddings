"""The session's runtime card and `session.json`: what `setup` made, said once on screen and once on disk."""

from __future__ import annotations

import os
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import asdict
from typing import TYPE_CHECKING, Final

from the_colab import drive, products, runtime, workspace
from the_colab.session import steps

if TYPE_CHECKING:
    from the_colab.session import Session, child

# A store on a slow disk is counted with a bound; a tier on Drive is not counted at all.
COUNT_TIMEOUT_SECONDS: Final[float] = 5.0
"""Longest the card waits for a store's or tier's artifact count."""


def _package_rows(package_facts: dict[str, object]) -> list[tuple[str, str]]:
    """The package's rows of the card, from what the child reported."""
    if 'error' in package_facts:
        return [('package', f'not importable: {package_facts["error"]}')]

    built = package_facts.get('built')
    backends = ', '.join(map(str, built)) if isinstance(built, list) else 'unknown'

    return [('package', f'{package_facts.get("version")} (backends: {backends})')]


def _counts(store: pathlib.Path, tier: pathlib.Path | None) -> tuple[str, str]:
    """The store's and the tier's counts as shown: 'N artifacts', '? artifacts' when unreadable, or 'not counted'."""
    pool = ThreadPoolExecutor(max_workers=2)
    # A tier on Drive is not counted: its listing is slow, loads the mount, and the card would only wait for it.
    on_drive = tier is not None and drive.MOUNT in tier.parents
    jobs = [pool.submit(steps.count, store), None if on_drive else pool.submit(steps.count, tier)]
    shown = []
    deadline = time.monotonic() + COUNT_TIMEOUT_SECONDS
    for job in jobs:
        if job is None:
            shown.append('on Drive, not counted')
            continue

        try:
            counted = job.result(timeout=max(deadline - time.monotonic(), 0.0))
        except FutureTimeout:
            shown.append('artifacts not counted')
            continue

        shown.append(f'{"?" if counted is None else counted} artifacts')

    # A count still running on a slow mount finishes on its own; nothing waits for it.
    pool.shutdown(wait=False)

    return shown[0], shown[1]


def rows(  # noqa: PLR0913, PLR0917 - one row source per argument
    plan: steps.Plan,
    place: child.Made,
    results: pathlib.Path,
    session_id: str,
    product_key: products.Key,
    tree: str,
    made: products.Products | None,
    package_facts: dict[str, object],
    cells: str,
) -> list[tuple[str, str]]:
    """The runtime card's rows, machine first."""
    found = runtime.describe(plan.found)
    commit = workspace.commit(plan.root)
    features = ', '.join(plan.features) or 'flex only'
    found += [
        ('workspace', f'{plan.place.kind}: {place.path}'),
        ('source', f'commit {commit}' if commit else 'source bundle (no git)'),
        ('tree id', tree[:16]),
        ('closure', (workspace.closure(plan.root) or 'unknown')[:16]),
        ('device', f'{plan.device} (features: {features})'),
        ('build key', product_key.id),
    ]
    if made is not None:
        found.append(('products', ', '.join(f'{name} {made.sources[name]}' for name in sorted(made.paths))))

    found += _package_rows(package_facts)
    store = place.store or plan.store
    store_count, tier_count = _counts(store, plan.tier)
    found.append(('store', f'{store} ({steps.store_label(store, plan)}; {store_count})'))
    if plan.tier is None:
        reason = f'{plan.place.kind} workspace' if plan.place.generated else 'none attached'
        found.append(('tier', f'none ({reason})'))
    else:
        found.append(('tier', f'{plan.tier} ({tier_count})'))

    if plan.layout is not None:
        found.append(('drive free', runtime.size(plan.layout.free())))
        if plan.layout.created:
            found.append(('drive created', ', '.join(plan.layout.created)))

    dotenv = 'off (THE_NO_DOTENV=1)'
    if plan.options.dotenv:
        copied = ', '.join(sorted(steps.dotenv_values(plan.root))) or 'nothing'
        dotenv = f'copied {copied} from .env; no child reads the file (THE_NO_DOTENV=1)'

    found += [
        ('results', str(results)),
        ('dotenv', dotenv),
        ('session', session_id),
        ('cells', cells),
    ]

    return found


def _relative(path: pathlib.Path | None, root: pathlib.Path) -> str | None:
    """A path as stored in `session.json`: relative to the workspace root when under it, else absolute."""
    if path is None:
        return None

    try:
        return path.resolve().relative_to(root.resolve()).as_posix() or '.'
    except ValueError:
        return str(path)


def _relative_text(text: str, root: pathlib.Path) -> str:
    """A card value with the workspace root's absolute path left out."""
    return text.replace(f'{root.resolve()}{os.sep}', '').replace(str(root.resolve()), '.')


def session_json(
    session: Session,
    found: runtime.Facts,
    product_key: products.Key,
    made: products.Products | None,
    package_facts: dict[str, object],
) -> dict[str, object]:
    """`session.json`: the session's paths (relative to the workspace root where under it), device, key and card."""
    root = session.root

    return {
        'schema': steps.SCHEMA,
        'id': session.id,
        'started_unix': time.time(),
        'root': '.',
        'workspace': _relative(session.workspace, root),
        'store': _relative(session.store, root),
        'tier': _relative(session.tier, root),
        'results': _relative(session.results, root),
        'device': session.device,
        'features': list(session.features),
        'key': session.key,
        'tree': session.tree,
        # A bundle's manifest names the source it was made from by these two: the full commit and the closure hash.
        'commit': workspace.commit(root),
        'closure': workspace.closure(root),
        'host': {
            **asdict(found),
            'key_fields': asdict(product_key),
            'products': {name: made.sources[name] for name in made.paths} if made else {},
            'package': package_facts,
            'card': {name: _relative_text(value, root) for name, value in session.card.items()},
        },
    }
