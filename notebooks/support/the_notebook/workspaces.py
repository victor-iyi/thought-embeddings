"""Working workspaces under `res/notebooks/`: the demo, synthetic fixtures, and overlays with candidate text models."""

import hashlib
import json
import re
import shutil
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import the

from . import session
from .session import stop

type Base = Literal['workspace', 'demo']
"""What an overlay copies its catalogue and registry from: the repository's workspace or the demo."""

type SyntheticKind = Literal['cap_reading']
"""A synthetic dataset `the.view.synthetic` builds."""

MARK: Final[str] = '.the-notebook.json'
"""The file a working workspace's root holds: its kind, its store, its fixture mark."""

SCHEMA: Final[str] = 'the.notebooks.workspace/1'
"""The schema of that file."""

CANDIDATES: Final[str] = 'notebooks/models/candidates.toml'
"""Candidate registry entries, in the registry's own schema, relative to the repository's workspace."""

HEADER: Final[re.Pattern[str]] = re.compile(r'^\s*\[\[model\]\]\s*(#.*)?$')
"""A registry entry's opening line."""


@dataclass(frozen=True, slots=True)
class Fixture:
    """A synthetic dataset a fixture workspace adds to the demo, and the recipe it is read with.

    Attributes:
        kind: The synthetic kind built.
        changes: The demo recipe's fields changed for the fixture's scratch recipe, by dotted path.
        trains: Whether a run can train on it.
        note: What runs on it and what does not, in one line.
    """

    kind: SyntheticKind
    changes: Mapping[str, the.store.Json]
    trains: bool
    note: str


# `cap_reading` is the one synthetic kind with fixations and gaze (and channel positions, which the model needs). It
# has two readers, and a fold needs one held out, two validating and one training, so nothing trains on it.
FIXTURES: Final[Mapping[str, Fixture]] = {
    'readers': Fixture(
        kind='cap_reading',
        changes={
            'view.kind': 'fixation',
            'view.policy': 'largest',
            'view.window': {'onset_ms': [0, 100]},
            'view.unit': 'sentence',
            'eval.galleries': [{'kind': 'text_length_band', 'tol': 1}, {'kind': 'text'}],
        },
        trains=False,
        note=(
            'fixation epochs, a fixed window and the gaze stream read from the views; no run trains: the synthetic '
            'reading fixture has two readers and a fold needs four'
        ),
    ),
}
"""The fixture workspaces `ensure('fixture:<name>')` makes."""


def scratch() -> Path:
    """The notebooks' scratch folder of the repository's workspace: `res/notebooks`."""
    return session.find_root() / 'res' / 'notebooks'


def _read_mark(workspace: Path) -> dict[str, object] | None:
    """A working workspace's mark, or None when it has none yet."""
    path = workspace / MARK
    if not path.is_file():
        return None

    return json.loads(path.read_text(encoding='utf-8'))


def _write_mark(workspace: Path, record: Mapping[str, object]) -> None:
    """Writes a working workspace's mark, by a temporary name and a rename."""
    path = workspace / MARK
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps({'schema': SCHEMA, **record}, indent=1) + '\n', encoding='utf-8')
    temporary.replace(path)


def _source() -> dict[str, object]:
    """What a demo or fixture workspace is made from: the package's version and the session's source tree id."""
    tree = session.current().card().get('tree')

    return {'version': the.__version__, 'tree': tree if isinstance(tree, str) else None}


def _current(mark: Mapping[str, object] | None) -> bool:
    """Whether a made workspace's mark says it came from this package and tree (an unknown tree matches any)."""
    if mark is None:
        return False

    source = _source()

    return mark.get('version') == source['version'] and (source['tree'] is None or mark.get('tree') == source['tree'])


def _digest(path: Path) -> str:
    """The SHA-256 of a file's bytes, or empty when it is missing."""
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ''


def store_of(workspace: Path) -> Path | None:
    """The store a working workspace was made with; None when it reads the session's (the repository, its overlays)."""
    mark = _read_mark(workspace)
    if mark is None:
        return None

    if mark.get('store') is None:
        return None

    store = Path(str(mark['store']))

    return store if store.is_absolute() else workspace / store


def is_fixture(workspace: Path) -> bool:
    """Whether a working workspace holds synthetic data, so its outputs carry the fixture mark."""
    mark = _read_mark(workspace)

    return bool(mark and mark.get('fixture'))


def demo() -> Path:
    """The demo workspace `the.demo_workspace` writes under `res/notebooks/demo`, remade for another package or tree.

    Note:
        Making it again rewrites its catalogue, recipes and registry and finds its store's datasets (store hits).
    """
    root = scratch() / 'demo'
    if _current(_read_mark(root)):
        return root

    made = the.demo_workspace(root)
    _write_mark(
        root,
        {
            'kind': 'demo',
            'store': made.store.relative_to(root).as_posix(),
            'fixture': True,
            'datasets': [made.dataset, made.trials],
            'experiments': [made.experiment, made.trials],
            **_source(),
        },
    )

    return root


def fixture(name: str) -> Path:
    """A demo workspace plus one synthetic dataset and a scratch recipe for it, under `res/notebooks/fixtures/`.

    Raises:
        Stop: No fixture has that name.
    """
    spec = FIXTURES.get(name)
    if spec is None:
        stop(f'No fixture named {name!r}: the fixtures are {", ".join(sorted(FIXTURES))}.')

    root = scratch() / 'fixtures' / name
    if _current(_read_mark(root)):
        return root

    made = the.demo_workspace(root)
    store = the.Store(made.store)
    index = the.view.synthetic(store, spec.kind, name)
    recipe = the.train.Recipe.load(root / 'experiments' / 'recipes' / f'{made.experiment}.toml').replace(spec.changes)
    text = f'# A scratch recipe for the synthetic fixture `{name}`: {spec.note}.\n' + recipe.to_toml()
    (root / 'experiments' / 'recipes' / f'{name}.toml').write_text(text, encoding='utf-8')
    _write_mark(
        root,
        {
            'kind': 'fixture',
            'name': name,
            'synthetic': spec.kind,
            'index': index,
            'store': made.store.relative_to(root).as_posix(),
            'fixture': True,
            'recipe': f'experiments/recipes/{name}.toml',
            'trains': spec.trains,
            'note': spec.note,
            'datasets': [name, made.dataset, made.trials],
            **_source(),
        },
    )

    return root


def candidates(path: Path | None = None) -> dict[str, str]:
    """Each candidate entry's text, by name, as `notebooks/models/candidates.toml` writes it.

    Raises:
        Stop: The file is missing or an entry does not read.
    """
    source = path or session.find_root() / CANDIDATES
    if not source.is_file():
        stop(f'No candidate entries: {CANDIDATES} is missing from the workspace.')

    lines = source.read_text(encoding='utf-8').splitlines(keepends=True)
    heads = [index for index, line in enumerate(lines) if HEADER.match(line)]
    starts: list[int] = []
    for head in heads:
        # The comment lines right above an entry belong to it.
        start = head
        while start > 0 and lines[start - 1].lstrip().startswith('#') and start - 1 not in heads:
            start -= 1

        starts.append(start)

    blocks: dict[str, str] = {}
    for position, start in enumerate(starts):
        end = starts[position + 1] if position + 1 < len(starts) else len(lines)
        text = ''.join(lines[start:end]).rstrip() + '\n'
        try:
            entry = tomllib.loads(text)['model'][0]
        except (tomllib.TOMLDecodeError, KeyError, IndexError) as error:
            stop(f'A candidate entry in {CANDIDATES} does not read: {error}.')

        blocks[str(entry['name'])] = text

    return blocks


def _registered(registry: Path) -> set[str]:
    """The names of a registry file's entries."""
    entries = tomllib.loads(registry.read_text(encoding='utf-8')).get('model', [])

    return {str(entry['name']) for entry in entries}


def overlay(name: str, *, base: Base = 'workspace', candidates: Iterable[str] = ()) -> Path:
    """An overlay workspace: copies of a catalogue and a registry, plus candidate entries, beside a store with data.

    Note:
        The overlay is made once; asking again only appends candidates it lacks, so pins written into its registry
        (`the models pin NAME --revision COMMIT --write`) are never overwritten, and prints a line when the base's
        catalogue has moved since (its plan keys then differ from the base's). It plans against a store with the data:
        the session's for a repository overlay (none is recorded), the demo's own for a demo overlay.

    Raises:
        Stop: The base has no store, or a candidate is unknown.
    """
    root = scratch() / 'overlays' / name
    mark = _read_mark(root)

    if mark is None:
        source = session.find_root() if base == 'workspace' else demo()
        store = session.current().store_root if base == 'workspace' else store_of(source)
        if store is None:
            stop('The overlay needs a store that holds the dataset: run the setup cell first (it sets THE_STORE).')

        (root / 'models').mkdir(parents=True, exist_ok=True)
        shutil.copytree(source / 'experiments', root / 'experiments', dirs_exist_ok=True)
        shutil.copy2(source / 'models' / 'registry.toml', root / 'models' / 'registry.toml')
        # An overlay of the repository reads whatever store the session uses; recording one would move a later
        # session onto it.
        mark = {
            'kind': 'overlay',
            'base': base,
            'store': None if base == 'workspace' else str(store),
            'fixture': base == 'demo',
            'candidates': [],
            'catalog': _digest(source / session.MARKER),
        }
        _write_mark(root, mark)
    else:
        source = session.find_root() if mark.get('base') == 'workspace' else scratch() / 'demo'
        if mark.get('catalog') != _digest(source / session.MARKER):
            print(
                f'overlay {name}: its base catalogue has moved since it was made; plan keys differ from the base. '
                f'Remove res/notebooks/overlays/{name} to make it again (its registry pins go with it).'
            )

    wanted = list(dict.fromkeys(candidates))
    if not wanted:
        return root

    registry = root / 'models' / 'registry.toml'
    present = _registered(registry)
    blocks = _candidates_or_stop(wanted)
    added = [candidate for candidate in wanted if candidate not in present]

    if added:
        with registry.open('a', encoding='utf-8') as file:
            for candidate in added:
                file.write('\n' + blocks[candidate])

        listed = mark.get('candidates')
        listed = [str(item) for item in listed] if isinstance(listed, list) else []
        _write_mark(root, {**mark, 'candidates': [*listed, *added]})

    return root


def _candidates_or_stop(wanted: list[str]) -> dict[str, str]:
    """The candidate entries asked for; stops naming every unknown one."""
    blocks = candidates()
    unknown = [candidate for candidate in wanted if candidate not in blocks]
    if unknown:
        stop(f'Unknown candidate(s) {", ".join(unknown)}; {CANDIDATES} lists {", ".join(sorted(blocks))}.')

    return blocks


def ensure(kind: str) -> Path:
    """Creates (or finds) a working workspace: `demo`, `overlay:<name>` or `fixture:<name>`.

    Raises:
        Stop: The kind is none of these.
    """
    if kind == 'demo':
        return demo()

    prefix, _, name = kind.partition(':')
    if prefix == 'overlay' and name:
        return overlay(name)

    if prefix == 'fixture' and name:
        return fixture(name)

    stop(f'Unknown workspace {kind!r}: use demo, overlay:<name> or fixture:<name>.')
