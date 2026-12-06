"""The steps `setup` takes, each small enough to read alone: device, store, child environment, child code, sampler."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import pathlib
import signal
import subprocess
import sys
import time
import types
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final, NoReturn

from the_colab import drive, env, runtime, workspace

if TYPE_CHECKING:
    from the_colab.procs import Entry

SCHEMA: Final[str] = 'the.notebooks.session/1'
"""The schema of `session.json`."""

GPUS: Final[tuple[str, ...]] = ('auto', 'cuda', 'metal', 'vulkan', 'rocm', 'none')
"""The values `setup(gpu=...)` takes."""

ROUTES: Final[tuple[str, ...]] = ('auto', 'routed', 'explicit')
"""The values `setup(route=...)` takes: how plain cells reach the Python child."""

GPU_ENV: Final[str] = 'THE_NB_GPU'
"""Forces the `gpu` value for a whole session (used by tests)."""

DOTENV_NAMES: Final[tuple[str, ...]] = ('THE_DATA', 'THE_PARITY', 'THE_HF_ENDPOINT', 'THE_HF_TOKEN', 'THE_LOG')
"""The names `setup(dotenv=True)` copies from the workspace's `.env`; never a store or a tier."""

HOST_PREFIX: Final[str] = 'THE_'
"""The variables `setup` also sets in the host's own environment, so host cells and `!`/`%%bash` commands agree."""

CPU_ONLY: Final[str] = (
    "gpu='auto': this runtime has no GPU, so the CPU backend (flex) is used. For a GPU on Colab: "
    'Runtime -> Change runtime type -> a GPU, then run all again.'
)
"""The one line `setup` prints when `gpu='auto'` finds no GPU; it goes on with the CPU backend."""

# The backends whose presence the machine facts can tell; vulkan and rocm are not read, so they are never refused.
PRESENT: Final[dict[str, str]] = {'cuda': 'an NVIDIA GPU', 'metal': 'an Apple GPU'}
"""What each checked backend needs on the machine, as the stop line names it."""


class Stop(Exception):  # noqa: N818 - the name is what a reader sees if a front end shows the exception's type
    """Ends "Run all" with one plain line: IPython shows `_render_traceback_` instead of a traceback."""

    def _render_traceback_(self) -> list[str]:
        """The lines IPython 7.x and 9.x show for this exception: the message alone."""
        return [str(self)]


def stop(message: str) -> NoReturn:
    """Stop the notebook here with one plain line; the cells after this one do not run.

    Raises:
        Stop: Always.
    """
    raise Stop(message)


def part(name: str) -> types.ModuleType:
    """A module of the host package (`bridge`, `procs`), imported only when needed."""
    return importlib.import_module(f'the_colab.{name}')


def choose_gpu(gpu: str) -> str:
    """The gpu request after the `THE_NB_GPU` override, checked."""
    chosen = os.environ.get(GPU_ENV, '') or gpu
    if chosen not in GPUS:
        stop(f'gpu={chosen!r} is not one of {", ".join(GPUS)}')

    return chosen


def choose_device(gpu: str, found: runtime.Facts) -> tuple[tuple[str, ...], str, runtime.Cuda | None]:
    """The features to build, the backend children ask for ('flex' without a GPU), and the CUDA toolkit to read."""
    if gpu == 'none':
        return (), 'flex', None

    apple = any(item.vendor == 'apple' for item in found.gpus)
    features: tuple[str, ...] = (gpu,)
    if gpu == 'auto':
        features = ('cuda',) if found.nvidia else ('metal',) if apple else ()
        if not features:
            print(CPU_ONLY, flush=True)
    elif gpu in PRESENT and not {'cuda': found.nvidia, 'metal': apple}[gpu]:
        stop(f"gpu={gpu!r} needs {PRESENT[gpu]} and this runtime has none: pass gpu='auto' to use the CPU backend")

    cuda = found.cuda if 'cuda' in features else None
    if 'cuda' in features and cuda is None:
        detail = f' ({found.notes[0]})' if found.notes else ''
        if gpu == 'auto':
            print(
                f"gpu='auto': no CUDA toolkit version was found{detail}, so the CPU backend (flex) is used", flush=True
            )

            return (), 'flex', None

        stop(
            f'A CUDA build needs the toolkit version and none was found{detail}: install the CUDA toolkit (nvcc) or '
            f"set {runtime.CUDA_VERSION_ENV}='13.0' (the version the GPU runtime has)."
        )

    # Children get the backend by name, never 'auto': a program built without it then fails instead of using the CPU.
    return features, features[0] if features else 'flex', cuda


def choose_store(store: str, root: pathlib.Path, place: workspace.Working, colab: bool) -> tuple[pathlib.Path, str]:
    """The local store root and how it was chosen; stops before the real store is used without its opt-in."""
    real = root / 'res' / 'store'
    if store not in ('scratch', 'workspace') and not os.path.isabs(store):
        stop(f"store={store!r} is not 'scratch', 'workspace' or an absolute path")

    # A demo or fixture workspace carries its own store; an overlay reads the session's store, where the data is.
    own = place.kind in ('demo', 'fixture')
    if store == 'workspace' or (colab and store == 'scratch' and not own):
        return real, 'workspace'

    if store == 'scratch':
        if own:
            return place.path / 'res' / 'store', f'{place.kind} workspace'

        return root / workspace.SCRATCH / 'store', 'scratch'

    chosen = pathlib.Path(store).resolve()
    if chosen == real.resolve() and not colab:
        stop(f"{chosen} is the workspace's real store: pass store='workspace' to use it on purpose")

    return chosen, 'explicit'


@dataclass(frozen=True, slots=True)
class Options:
    """`setup`'s arguments, compared whole to tell a rerun from a changed call."""

    workspace: str
    gpu: str
    binary: bool
    rust: bool
    store: str
    drive: bool
    drive_root: str
    tier: str | None
    dotenv: bool
    analysis_gpu: bool
    route: str
    gpu_override: str


@dataclass(frozen=True, slots=True)
class Plan:
    """Everything `setup` resolved before it starts anything: where, which device, which store and tier."""

    options: Options
    root: pathlib.Path
    place: workspace.Working
    found: runtime.Facts
    manifest: dict[str, str]
    features: tuple[str, ...]
    device: str
    cuda: runtime.Cuda | None
    store: pathlib.Path
    store_how: str
    layout: drive.Layout | None
    tier: pathlib.Path | None

    @property
    def local(self) -> bool:
        """Whether the host runs the user's Python cells itself (it imports `the`)."""
        return local_package()

    @property
    def routed(self) -> bool:
        """Whether a Python 3.14 child with the package runs the user's Python cells."""
        return not self.local


def _tier(options: Options, place: workspace.Working, layout: drive.Layout | None) -> pathlib.Path | None:
    """The tier: the named folder, else Drive's store/ when attached; a generated workspace attaches none."""
    if options.tier is not None:
        if place.generated:
            stop(f'a {place.kind} workspace attaches no tier: drop tier=')

        chosen = pathlib.Path(options.tier).resolve()
        if not chosen.is_dir():
            stop(f'tier={chosen} does not exist; a tier is an existing folder')

        return chosen

    return layout.store if layout is not None and not place.generated else None


def plan(options: Options) -> Plan:
    """Resolve the session before anything starts; stop with one line when it cannot be made as asked."""
    root = workspace.find_root()
    if root is None:
        stop('No workspace found: run the bootstrap cell (the first code cell) first.')

    try:
        place = workspace.working(root, options.workspace)
    except workspace.WorkspaceError as error:
        stop(str(error))

    gpu = choose_gpu(options.gpu)
    if options.route not in ROUTES:
        stop(f'route={options.route!r} is not one of {", ".join(ROUTES)}')

    # The slow, independent reads happen at once: machine facts and the tree's manifest.
    with ThreadPoolExecutor(max_workers=2) as pool:
        facts_job = pool.submit(runtime.facts, root)
        manifest_job = pool.submit(workspace.manifest, root)
        found = facts_job.result()
        try:
            manifest = manifest_job.result()
        except workspace.WorkspaceError as error:
            stop(str(error))

    features, device, cuda = choose_device(gpu, found)
    store, store_how = choose_store(options.store, root, place, found.colab)
    layout = None
    if found.colab and options.drive:
        try:
            layout = drive.attach(options.drive_root)
        except drive.DriveError as error:
            stop(str(error))

    tier = _tier(options, place, layout)

    return Plan(options, root, place, found, manifest, features, device, cuda, store, store_how, layout, tier)


def with_rustc(plan: Plan) -> Plan:
    """The plan with the rustc a build step just installed, when there was none when the machine was read."""
    if plan.found.rustc is not None:
        return plan

    rustc = runtime.rustc_version(plan.root)
    if rustc is None:
        return plan

    return replace(plan, found=replace(plan.found, rustc=rustc))


def store_label(store: pathlib.Path, plan: Plan) -> str:
    """How the final store was chosen, said from the store itself, never from the request alone."""
    resolved = store.resolve()
    if resolved == (plan.root / 'res' / 'store').resolve():
        return 'workspace'

    if resolved == (plan.root / workspace.SCRATCH / 'store').resolve():
        return 'scratch'

    if plan.place.fixture and plan.place.path.resolve() in resolved.parents:
        return f'{plan.place.kind} workspace'

    return 'explicit'


def workspace_store(plan: Plan, recorded: pathlib.Path | None) -> pathlib.Path:
    """The store of a generated workspace: the session's, or the demo's or fixture's own when the request allows it.

    Raises:
        Stop: When the workspace's record names a store the request did not ask for.
    """
    if recorded is None or recorded.resolve() == plan.store.resolve():
        return plan.store

    real = (plan.root / 'res' / 'store').resolve()
    if plan.place.fixture and plan.options.store == 'scratch' and recorded.resolve() != real:
        return recorded

    stop(
        f'{plan.place.spec} was made with the store {recorded}, but this setup uses {plan.store} '
        f'(store={plan.options.store!r}): pass that store explicitly, or use a new workspace name'
    )


def count(store_root: pathlib.Path | None) -> int | None:
    """Artifacts in a store or tier (`objects/<shard>/<key>`), or `None` when it cannot be listed."""
    if store_root is None:
        return None

    objects = store_root / 'objects'
    try:
        shards = [entry for entry in os.scandir(objects) if entry.is_dir()]

        return sum(sum(1 for item in os.scandir(shard.path) if not item.name.startswith('.')) for shard in shards)
    except OSError:
        return 0 if not objects.exists() else None


def dotenv_values(root: pathlib.Path) -> dict[str, str]:
    """The `DOTENV_NAMES` the workspace's `.env` sets to a non-empty value (values are never printed)."""
    try:
        lines = (root / '.env').read_text(encoding='utf-8').splitlines()
    except OSError:
        return {}

    found: dict[str, str] = {}
    for line in lines:
        name, sep, value = line.strip().removeprefix('export ').partition('=')
        name, value = name.strip(), value.strip()
        if sep and name in DOTENV_NAMES:
            quoted = len(value) > 1 and value[0] == value[-1] and value[0] in '\'"'
            found[name] = value[1:-1] if quoted else value

    return {name: value for name, value in found.items() if value}


def drive_paths(layout: drive.Layout | None) -> dict[str, str]:
    """`THE_DATA` and, when the drive holds digests, `THE_PARITY`, at the drive root's folders; none without Drive."""
    if layout is None:
        return {}

    paths = {'THE_DATA': str(layout.data)}
    if layout.parity.is_dir():
        paths['THE_PARITY'] = str(layout.parity)

    return paths


def child_env(plan: Plan, folder: pathlib.Path, results: pathlib.Path, path: list[pathlib.Path]) -> dict[str, str]:
    """The environment every child gets.

    Note:
        Children never read `.env` themselves: with `dotenv=True` only the `DOTENV_NAMES` it sets are copied in here,
        so a tier or a store comes from `tier=` and `store=` alone. `THE_STORE_REMOTE` repeats `THE_NB_TIER` for the
        `the` binary: every `!the` command but training publishes to it (`the train` needs `--remote`); without a
        tier it is empty, which every reader takes as unset.
    """
    variables = {
        'THE_NB_ROOT': str(plan.root),
        'THE_NB_WORKSPACE': str(plan.place.path),
        'THE_NB_SESSION': str(folder),
        'THE_NB_PARAMS': str(folder / 'params.json'),
        'THE_NB_RESULTS': str(results),
        'THE_NB_TIER': str(plan.tier) if plan.tier is not None else '',
        'THE_NB_DEVICE': plan.device,
        'THE_STORE': str(plan.store),
        'THE_STORE_REMOTE': str(plan.tier) if plan.tier is not None else '',
        'THE_NO_DOTENV': '1',
        'PYTHONPATH': str(plan.root / workspace.SUPPORT),
    }
    if plan.place.fixture:
        variables['THE_NB_FIXTURE'] = '1'

    if plan.cuda is not None:
        # cudarc reads the toolkit at build time: a cargo build a cell starts uses the one the products were built with.
        variables['CUDARC_CUDA_VERSION'] = plan.cuda.code
        if plan.cuda.root is not None:
            variables['CUDA_PATH'] = str(plan.cuda.root)

    if plan.options.dotenv:
        # As the package does: a value the process already has wins over the file.
        variables.update({name: value for name, value in dotenv_values(plan.root).items() if not os.environ.get(name)})

    # With Drive, datasets and parity digests are read where they already sit, so nothing is downloaded twice; a value
    # the process already has still wins, and the drive's own folders win over the `.env` of another machine. A demo
    # or fixture workspace makes its own data, so it takes neither.
    if not plan.place.generated:
        variables.update({name: value for name, value in drive_paths(plan.layout).items() if not os.environ.get(name)})

    if path:
        variables['PATH'] = os.pathsep.join([*map(str, path), os.environ.get('PATH', '')])

    return variables


def python_env(variables: dict[str, str], environment: env.Environment, site: pathlib.Path | None) -> dict[str, str]:
    """The Python child's environment: the common one, its package folder, and its own interpreter for `!python`."""
    python = dict(variables)
    python['PYTHONPATH'] = os.pathsep.join(filter(None, [variables.get('PYTHONPATH', ''), str(site or '')]))
    python['PATH'] = os.pathsep.join([str(environment.bin), variables.get('PATH') or os.environ.get('PATH', '')])
    python['VIRTUAL_ENV'] = str(environment.folder)

    return python


def host_env(variables: dict[str, str]) -> dict[str, str]:
    """What the host's own environment takes from the children's: the `THE_*` names, plus the path's new folders."""
    exported = {name: value for name, value in variables.items() if name.startswith(HOST_PREFIX)}
    if 'PATH' in variables:
        exported['PATH'] = variables['PATH']

    return exported


def local_package() -> bool:
    """Whether the host itself is a 3.14 interpreter that imports `the` (a local 3.14 Jupyter)."""
    if sys.version_info < (3, 14):
        return False

    return importlib.util.find_spec('the') is not None


def start_sampler(root: pathlib.Path, folder: pathlib.Path) -> Entry | None:
    """Start the resource sampler for this session and record it in the pid registry (the entry is returned)."""
    variables = {**os.environ, 'PYTHONPATH': str(root / workspace.SUPPORT)}
    procs = part('procs')
    with (folder / 'sampler.log').open('ab') as log_file:
        process = subprocess.Popen(  # noqa: S603 - this interpreter running this package's sampler
            [sys.executable, '-m', 'the_colab.sampler', str(folder), '--parent', str(os.getpid()), '--disk', str(root)],
            env=variables,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=log_file,
            start_new_session=True,
            preexec_fn=procs.parent_death_hook(),  # noqa: PLW1509 - only the parent-death prctl, fork-safe
        )

    return procs.register(folder, process.pid, 'sampler')


def end_process(entry: Entry | None) -> None:
    """Send SIGTERM to a process this module started and registered, unless its pid now belongs to another process."""
    if entry is None:
        return

    part('procs').stop(entry.pid, entry.start, signal.SIGTERM)


def reap(sessions: pathlib.Path) -> None:
    """Let the pid registry end what earlier sessions left running whose kernel is gone (it reads every session)."""
    part('procs').reap(sessions)


def write_json(path: pathlib.Path, payload: object) -> None:
    """Write JSON through a temporary file and a rename, so a reader never meets half a file."""
    workspace.write_atomic(path, json.dumps(payload, indent=1, sort_keys=True, default=str))


def session_id() -> str:
    """A time-ordered session id (`uuid.uuid7` exists only from 3.14)."""
    return time.strftime('%Y%m%dT%H%M%S', time.gmtime()) + '-' + uuid.uuid4().hex[:8]
