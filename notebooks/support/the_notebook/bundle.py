"""Results bundles: a plan's results exported to plain files a notebook reads with no store, wheel or dataset."""

import contextlib
import json
import os
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import polars as pl

from . import _swap, resources, session
from ._scrub import Scrubber
from .frames import _bundle
from .status import Status, StatusError

if TYPE_CHECKING:
    import the

    from .plans import Printer

SCHEMA: Final[str] = _bundle.BUNDLE_SCHEMA
"""The manifest's schema."""

# Bumped whenever a bundle holds other files or fields, so an older bundle is exported again rather than reused.
FORMAT: Final[int] = 3
"""The exporter's format."""

SNAPSHOT_BOUND: Final[int] = 16 * 1024 * 1024
"""The largest dashboard snapshot a bundle takes; a long run's snapshot reaches tens of MiB."""

EXPORTERS: Final[int] = 4
"""Runs exported at once; each export and embedding is native work that frees the interpreter."""

UNKNOWN: Final[str] = 'unknown'
"""What the manifest records for a fact the session did not record."""


def _ledgers(current: session.Session, plan: str, old: Path | None) -> dict[str, Path]:
    """Every session ledger of the plan, by session id: the previous bundle's, then the mirrored ones, then this one.

    Note:
        A later source replaces an earlier one of the same session, as ledgers only grow; the mirrored ledgers survive a
        lost VM, so they hold the sessions that never exported.
    """
    found: dict[str, Path] = {}
    if old is not None and (old / 'resources').is_dir():
        found |= {folder.name: folder for folder in sorted((old / 'resources').iterdir()) if folder.is_dir()}

    mirrored = current.results / resources.MIRRORED
    folders = sorted(mirrored.iterdir()) if mirrored.is_dir() else []
    if current.folder is not None:
        folders.append(current.folder)

    for folder in folders:
        marks = folder / resources.STAGES
        if marks.is_file() and plan in marks.read_text(encoding='utf-8'):
            found[folder.name] = folder

    return found


def _resources(folder: Path, ledgers: Mapping[str, Path], scrub: Scrubber) -> list[str]:
    """Copies each ledger into the bundle, scrubbed."""
    for name, source in ledgers.items():
        target = folder / 'resources' / name
        target.mkdir(parents=True, exist_ok=True)
        for file in resources.LEDGER:
            if (source / file).is_file():
                shutil.copyfile(source / file, target / file)

        card = target / 'session.json'
        if card.is_file():
            _swap.write_json(card, scrub.json(json.loads(card.read_text(encoding='utf-8'))))

        for file in (resources.STAGES, resources.SAMPLES):
            if (target / file).is_file():
                scrub.file(target / file)

    return sorted(ledgers)


def name_of(plan: the.train.Plan) -> str:
    """A plan's bundle folder name: `<experiment>-<dataset>-<plan key first 12>`."""
    return f'{plan.experiment}-{plan.dataset}-{plan.key[:12]}'


def _staging_root(current: session.Session) -> Path:
    """Local disk for staging: the session folder (on the VM's disk), else the notebooks' scratch folder."""
    root = current.folder if current.folder is not None else current.root / 'res' / 'notebooks' / 'tmp'
    root.mkdir(parents=True, exist_ok=True)

    return root


def _build_facts(current: session.Session, out: Printer) -> dict[str, object]:
    """The tree, commit and closure the session recorded; a missing one is `unknown`, and said."""
    facts = current.card()
    found = {name: facts.get(name) for name in ('tree', 'commit', 'closure')}
    missing = [name for name, value in found.items() if not isinstance(value, str) or not value]
    # A workspace unpacked from a source bundle has no git commit by construction; its tree id names the source.
    if missing == ['commit']:
        out(f'the source has no git commit (a source bundle): the manifest says commit {UNKNOWN} and names its tree')
    elif missing:
        out(f'the session recorded no {", ".join(missing)}: the manifest says {UNKNOWN} (run the setup cell)')

    return {name: value if name not in missing else UNKNOWN for name, value in found.items()}


def export(  # noqa: PLR0913, PLR0915 - the bundle's options, all keyword-only; one export, step by step
    store: the.Store,
    plan: the.train.Plan,
    runs: Sequence[the.runs.Run],
    dest: Path | None = None,
    *,
    embeddings: bool = True,
    snapshot: bool = True,
    snapshot_bound: int = SNAPSHOT_BOUND,
    fixture: bool | None = None,
    out: Printer = print,
) -> Path:
    """Exports a plan's results to the bundle folder `dest` (default `<results>/<experiment>-<dataset>-<key 12>/`).

    Note:
        A bundle holds no host name, user name or absolute path, and is checked for them before it is published. It
        is staged on local disk. A new bundle is swapped in by renames; over a bundle of this format only the files
        whose bytes moved are written, each by a rename, and the manifest last, so a new session's ledger adds its
        folder and the manifest and nothing else. A finished run whose keys have not moved is copied from the previous
        bundle, not exported again, and a bundle that would not change is left alone. Every session ledger of the plan
        is kept, also the mirrored ledgers of sessions that never exported. A plan on a synthetic dataset is always a
        fixture bundle; otherwise `fixture` is the session's mark (or its working workspace's) unless given.

    Raises:
        Stop: `dest` holds something other than this plan's bundle, a run is unknown to the store, or a file would
            name the machine or the person.
    """
    import the  # noqa: PLC0415 - reading a bundle needs no package

    from . import _export, status, workspaces  # noqa: PLC0415 - each imports the package

    current = session.current()
    # The data decides first: a plan on a synthetic dataset is a fixture bundle whatever workspace exports it.
    fixture = bool(_export.synthetic(store, plan.dataset)) or (
        fixture if fixture is not None else current.fixture or workspaces.is_fixture(current.workspace)
    )

    dest = dest or current.results / name_of(plan)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tag = f'{current.id or "local"}-{os.getpid()}'
    held = _swap.previous(dest, plan.key, tag, out)
    # A bundle of another format is exported afresh, but its ledgers are kept.
    previous = held if held is not None and held.get('format') == FORMAT else None

    scrub = Scrubber.of(current)
    listed = {item.key: item for item in the.runs.ls(store)}
    unknown = [run.name for run in runs if run.key not in listed]
    if unknown:
        session.stop(f'The store lists no run {", ".join(unknown)}: export runs of this store.')

    with tempfile.TemporaryDirectory(dir=_staging_root(current), prefix='bundle-') as scratch:
        staging = Path(scratch) / dest.name
        staging.mkdir()

        with ThreadPoolExecutor(max_workers=EXPORTERS) as pool:
            exported = list(
                pool.map(
                    lambda run: _export.export_run(
                        store,
                        run,
                        listed[run.key],
                        staging,
                        scrub,
                        embeddings=embeddings,
                        device=current.device_name(),
                        previous=previous,
                        old=dest,
                    ),
                    runs,
                )
            )

        labels = list(dict.fromkeys(label for item in exported for label in item.labels))
        _swap.write_json(staging / 'summary.json', _export.summaries(store, plan, labels))
        keys = [run.key for run in runs]
        snapshot_record = _export.snapshot(
            store, plan, staging, scrub, previous=previous, old=dest, wanted=snapshot, bound=snapshot_bound, keys=keys
        )

        sessions = _resources(staging, _ledgers(current, plan.key, dest if held is not None else None), scrub)
        strip = status.strip(cards=[item.card for item in exported], store=store, fixture=fixture)
        artifact = store.artifact(plan.key)
        numerics = json.loads(artifact.path('plan.json').read_text(encoding='utf-8')).get('epoch') if artifact else None
        entries = [item.entry for item in exported]
        manifest = {
            'schema': SCHEMA,
            'format': FORMAT,
            'plan': plan.key,
            'experiment': plan.experiment,
            'dataset': plan.dataset,
            'protocol': plan.protocol,
            **_build_facts(current, out),
            'numerics': numerics,
            'device': '; '.join(strip.devices) or UNKNOWN,
            'devices': list(strip.devices),
            'fixture': fixture,
            'status': strip.to_dict(),
            'created_unix': time.time(),
            'runs': entries,
            'snapshot': snapshot_record,
            'sessions': sessions,
            'sources': {'summary.json': {'plan': plan.key}, 'snapshot.html': {'plan': plan.key}},
            'commands': _export.commands(plan, entries, labels),
            _swap.CONTENTS: _swap.contents(staging),
        }
        _swap.write_json(staging / _swap.MANIFEST, scrub.json(manifest))
        scrub.verify(staging)
        summary = f'{session.counted(len(entries), "run")}, labels {", ".join(labels) or "none"}'

        if previous is None:
            _swap.publish(staging, dest, tag)
            out(f'bundle written: {dest.name} ({summary})')
            return dest

        if _swap.unchanged(staging, previous, dest):
            out(f'bundle unchanged: {dest.name} ({session.counted(len(entries), "run")})')
            return dest

        files, written = _swap.sync(staging, dest, tag, previous)

    out(f'bundle updated: {dest.name} ({files} files, {session.size(written)} written; {summary})')

    return dest


@dataclass(frozen=True, slots=True)
class Bundle:
    """A results bundle read back: its manifest, summary and runs.

    Attributes:
        path: The bundle's folder.
        manifest: `manifest.json`.
        summary: `summary.json`: per gallery label, the system's held-out summary of the plan.
        runs: The runs, in plan order, as the frames read them.
    """

    path: Path
    manifest: Mapping[str, object]
    summary: Mapping[str, object]
    runs: tuple[_bundle.RunInfo, ...]

    @property
    def plan(self) -> str:
        """The plan's key."""
        return str(self.manifest['plan'])

    @property
    def files(self) -> tuple[str, ...]:
        """The files the manifest lists, by path in the bundle; empty for a bundle written before it listed them."""
        return tuple(_swap._listed(self.manifest))

    @property
    def fixture(self) -> bool:
        """Whether the bundle came from synthetic data."""
        return self.manifest.get('fixture') is True

    def run(self, name: str) -> _bundle.RunInfo:
        """One run by key, a key prefix of eight digits or more, its id or its name.

        Raises:
            FrameError: No run, or more than one, matches.
        """
        return _bundle.find_run(self, name)

    def status(self) -> Status:
        """The status strip recorded when the bundle was exported: the gates, devices and parity of then, not now.

        Raises:
            Stop: The manifest holds no strip this exporter can read; export the bundle again.
        """
        recorded = self.manifest.get('status')
        try:
            if not isinstance(recorded, Mapping):
                raise StatusError('the manifest has no status strip')

            return Status.from_dict(recorded)
        except StatusError as error:
            session.stop(f'{self.path.name}: {error}; export it again with this exporter.')

    def report(self, name: str) -> dict[str, object]:
        """A run's held-out report as Verdict wrote it, per gallery label; empty when it has none."""
        path = self.run(name).folder / 'report.json'

        return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}

    def card(self, name: str, label: str) -> _bundle.Card:
        """A run's held-out card on one gallery label, as the system rendered it (HTML and text)."""
        return _bundle.card(self, name, label)

    def embeddings(self, name: str) -> the.verdict.Embeddings | None:
        """A run's embeddings of every role, as Verdict reads them (this one needs the package); None when absent."""
        import the  # noqa: PLC0415 - only this reader needs the package

        path = self.run(name).folder / 'embeddings.npz'

        return the.verdict.Embeddings.load(path, name=str(self.manifest['dataset'])) if path.is_file() else None

    def resources(self, *, rate: float | None = None) -> pl.DataFrame:
        """The cost table summed over every session ledger the bundle holds."""
        return resources.table(self.path, rate=rate)


def load(path: str | Path) -> Bundle:
    """Reads a results bundle; needs no package.

    Raises:
        Stop: The folder holds no bundle manifest of this schema, the manifest does not read, or a file it lists is
            missing or of another size (an export is writing it, or was cut).
    """
    folder = Path(path)
    if not (folder / _swap.MANIFEST).is_file():
        session.stop(f'No results bundle at {folder.name}: it has no manifest.json.')

    try:
        manifest = _bundle.manifest(folder)
        runs = tuple(_bundle.runs(folder))
    except _bundle.FrameError as error:
        session.stop(f'{folder.name} does not read as a bundle: {error}')

    differ = _swap.missing(folder, manifest)
    if differ:
        session.stop(
            f'{folder.name}: {len(differ)} file(s) are missing or differ from the manifest ({differ[0]}): an export is '
            'writing it or was cut; load it again, or export it again.'
        )

    summary = _swap.read_json(folder / 'summary.json')

    return Bundle(path=folder, manifest=manifest, summary=summary if isinstance(summary, dict) else {}, runs=runs)


def demo(*, out: Printer = print) -> Path:
    """The demo bundle: the demo experiment's base arm, seed 1, every fold, planned, run and exported (store hits).

    Note:
        Nothing is kept beside the store: every call plans and runs (hits once trained) and exports, which leaves an
        unchanged bundle alone and rewrites one made by another tree or exporter.
    """
    import the  # noqa: PLC0415 - reading a bundle needs no package

    from . import plans, workspaces  # noqa: PLC0415 - both import the package

    root = workspaces.demo()
    store_root = workspaces.store_of(root)
    if store_root is None:
        session.stop('The demo workspace has no store mark: remove res/notebooks/demo and run again.')

    store = the.Store(store_root)
    with contextlib.chdir(root):
        plan = the.train.plan(store, 'demo', 'demo', arms=['base'], seeds=[1])

    runs = plans.run(store, plan, devices=(session.current().device_name(),), workspace=root, out=out)

    return export(store, plan, runs, session.current().results / name_of(plan), fixture=True, out=out)
