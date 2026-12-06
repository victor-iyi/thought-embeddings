"""The files of a results bundle: one run's export, rendered cards and embeddings, the summary and the snapshot."""

import contextlib
import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

import the

from . import session
from ._scrub import Scrubber
from ._swap import read_json, write_json

NO_ROLE: Final[int] = 255
"""The role code of a reading outside every role."""

# A fixation epoch is cut where the eye tracker saw a fixation, so its length is gaze: a view that may read one, or a
# gaze stream, has a gaze route, and a score on it is read beside the gaze floor.
GAZE_NEEDS: Final[frozenset[str]] = frozenset({'neural.fixation', 'gaze.stream', 'gaze.features'})
"""The capabilities whose data the eye tracker made."""

# The package has no public flag for synthetic data; every synthetic dataset (the demo's, `view.synthetic`'s) is
# lowered by this adapter, and its card says so whatever workspace or machine holds it.
SYNTHETIC_ADAPTER: Final[str] = 'the-view/testing'
"""The adapter a synthetic dataset's card names."""


def synthetic(store: the.Store, dataset: str) -> bool | None:
    """Whether the dataset pinned in `store` is synthetic, by its card; None when the store cannot say."""
    try:
        found = the.ir.dataset(store, dataset)
    except the.ir.IrError, the.ingest.IngestError:
        return None

    return None if found is None else found.card.get('adapter') == SYNTHETIC_ADAPTER


def route(card: Mapping[str, object]) -> tuple[list[str] | None, bool | None]:
    """What the run's recipe needs of a dataset, and whether any of it is gaze; both None without a recipe."""
    spec = card.get('spec')
    recipe = spec.get('recipe') if isinstance(spec, Mapping) else None
    if not isinstance(recipe, Mapping):
        return None, None

    try:
        requires = the.train.Recipe.from_dict(recipe).requires
    except the.train.TrainError, TypeError:
        return None, None

    return requires, any(need in GAZE_NEEDS for requirement in requires for need in requirement.split('|'))


def _embeddings(store: the.Store, run: the.runs.Run, path: Path, device: the.compute.DeviceName) -> str:
    """Writes a run's embeddings of every role with their labels as a `numpy.savez` archive; returns their key."""
    embedded = the.nn.embed(store, run.key, role='all', device=device)
    readings = embedded.readings
    subjects = np.asarray(readings.subjects, dtype=np.str_)
    tasks = np.asarray(readings.tasks, dtype=np.str_)
    roles = np.asarray(embedded.roles)
    names = np.asarray([*the.view.ROLES, ''], dtype=np.str_)

    # Float vectors barely compress, so the archive is stored, not deflated.
    np.savez(
        path,
        embeddings=np.asarray(embedded.vectors),
        subject=subjects[np.asarray(readings.subject)],
        task=tasks[np.asarray(readings.task)],
        content_id=np.asarray(readings.stimulus),
        n_words=np.asarray(readings.length),
        unit=np.asarray(embedded.units),
        role=names[np.where(roles == NO_ROLE, len(names) - 1, roles)],
    )

    return embedded.key


@dataclass(frozen=True, slots=True)
class Exported:
    """What exporting one run wrote."""

    entry: dict[str, object]
    card: Mapping[str, object]
    labels: tuple[str, ...]


def _reused(  # noqa: PLR0913 - the previous bundle, the run, and where its copy goes
    previous: Mapping[str, object] | None,
    old: Path,
    run: the.runs.Run,
    item: the.runs.RunSummary,
    target: Path,
    *,
    embeddings: bool,
) -> Exported | None:
    """The previous bundle's files of a finished run whose keys have not moved, copied; None when any moved."""
    if previous is None or run.state != 'finished':
        return None

    entries = previous.get('runs')
    entry = (
        next((found for found in entries if found.get('key') == run.key), None) if isinstance(entries, list) else None
    )
    sources = entry.get('sources') if isinstance(entry, Mapping) else None
    if not isinstance(entry, Mapping) or entry.get('state') != 'finished' or not isinstance(sources, Mapping):
        return None

    report = next((source.get('report') for source in sources.values() if 'report' in source), None)
    has_embeddings = any('embeddings' in source for source in sources.values())
    folder = old / 'runs' / str(entry.get('id'))
    card = read_json(folder / 'card.json')
    if report != item.report or has_embeddings != embeddings or not isinstance(card, Mapping):
        return None

    shutil.copytree(folder, target)
    labels = tuple(str(label) for label in entry.get('labels', ()))

    return Exported(entry=dict(entry), card=card, labels=labels)


def export_run(  # noqa: PLR0913 - one run's export, the options keyword-only
    store: the.Store,
    run: the.runs.Run,
    item: the.runs.RunSummary,
    folder: Path,
    scrub: Scrubber,
    *,
    embeddings: bool,
    device: the.compute.DeviceName,
    previous: Mapping[str, object] | None,
    old: Path,
) -> Exported:
    """Exports one run: its CSV, card, held-out report and rendered cards, and (optionally) embeddings, with keys."""
    target = folder / 'runs' / item.id
    found = _reused(previous, old, run, item, target, embeddings=embeddings)
    if found is not None:
        return found

    target.mkdir(parents=True, exist_ok=True)
    relative = target.relative_to(folder).as_posix()
    sources: dict[str, dict[str, object]] = {}

    run.export(target / 'export.csv', format='csv')
    scrub.csv(target / 'export.csv')
    sources[f'{relative}/export.csv'] = {'run': run.key}

    exported = run.export(target / 'export.json', format='json')
    raw = json.loads(exported.read_text(encoding='utf-8')).get('card')
    exported.unlink()
    card = scrub.json(raw)
    if not isinstance(card, Mapping):
        session.stop(f'The run {run.name} exported no card: export it again with `the runs export {run.key}`.')

    write_json(target / 'card.json', card)
    sources[f'{relative}/card.json'] = {'run': run.key}

    labels: tuple[str, ...] = ()
    with contextlib.suppress(the.runs.RunsError):
        report = run.report()
        labels = tuple(report)
        write_json(target / 'report.json', {label: scored.to_dict() for label, scored in report.items()})
        sources[f'{relative}/report.json'] = {'run': run.key, 'report': item.report}
        # The system's own rendering of each card, so an analysis notebook shows it without the package.
        for label, scored in report.items():
            for suffix, rendered in (('html', scored._repr_html_()), ('txt', str(scored))):
                (target / f'card.{label}.{suffix}').write_text(scrub.text(rendered), encoding='utf-8')
                sources[f'{relative}/card.{label}.{suffix}'] = {'run': run.key, 'report': item.report}

    if embeddings and run.state == 'finished':
        key = _embeddings(store, run, target / 'embeddings.npz', device)
        sources[f'{relative}/embeddings.npz'] = {'run': run.key, 'embeddings': key}

    requires, gaze = route(card)
    entry: dict[str, object] = {
        'key': run.key,
        'id': item.id,
        'name': run.name,
        'arm': item.arm,
        'seed': item.seed,
        'held_out': item.held_out,
        'scratch': item.scratch,
        'state': run.state,
        'labels': list(labels),
        'requires': requires,
        'gaze_route': gaze,
        'files': sorted(sources),
        'sources': sources,
    }

    return Exported(entry=entry, card=card, labels=labels)


def summaries(store: the.Store, plan: the.train.Plan, labels: Sequence[str]) -> dict[str, object]:
    """The system's held-out summary of the plan for every gallery label, as plain JSON."""
    found: dict[str, object] = {}

    for label in labels:
        try:
            summary = the.runs.summary(store, plan.key, label=label)
        except the.runs.RunsError as error:
            found[label] = {'error': str(error)}
            continue

        found[label] = {
            'complete': summary.complete,
            'unscored': summary.unscored,
            'pairs': [{'arm': arm, 'seed': seed, 'loso': loso.to_dict()} for (arm, seed), loso in summary.items()],
        }

    return found


def commands(plan: the.train.Plan, entries: Sequence[Mapping[str, object]], labels: Sequence[str]) -> list[str]:
    """The commands that write the same files from the store, so every file can be made again."""
    commands = [f'the runs summary --plan {plan.key} --label {label} --json' for label in labels]
    for entry in entries:
        run = entry['key']
        commands += [
            f'the runs export {run} --format csv --out export.csv',
            f'the runs export {run} --format json --out export.json',
            f'the embed {run} --role all --out embeddings.npz',
        ]

    commands.append(f'the dash snapshot --plan {plan.key} --out snapshot.html')

    return commands


def snapshot(  # noqa: PLR0913 - the snapshot's inputs, keyword-only
    store: the.Store,
    plan: the.train.Plan,
    staging: Path,
    scrub: Scrubber,
    *,
    previous: Mapping[str, object] | None,
    old: Path,
    wanted: bool,
    bound: int,
    keys: Sequence[str],
) -> dict[str, object]:
    """Writes the dashboard snapshot, or keeps the previous one when every run was copied from that bundle."""
    if not wanted:
        return {'written': False}

    record = previous.get('snapshot') if previous is not None else None
    entries = previous.get('runs') if previous is not None else None
    same = isinstance(entries, list) and sorted(str(entry.get('key')) for entry in entries) == sorted(keys)
    if same and isinstance(record, Mapping) and record.get('written') and (old / 'snapshot.html').is_file():
        shutil.copyfile(old / 'snapshot.html', staging / 'snapshot.html')
        return dict(record)

    try:
        written = the.dash.snapshot(store, staging / 'snapshot.html', plan=plan.key)
    except the.dash.DashError:
        # The dashboard finds a plan only through its pin, and the next plan of the same experiment, dataset and
        # protocol (another selection, another notebook on a shared store) moves that pin: the bundle's runs remain.
        written = the.dash.snapshot(store, staging / 'snapshot.html', runs=keys)

    bytes_ = written.stat().st_size
    if bytes_ <= bound:
        scrub.file(written)
    else:
        written.unlink()

    return {'written': bytes_ <= bound, 'bytes': bytes_, 'bound': bound}
