"""The notebook session: `setup` readies the runtime, products and child kernel; `stop` ends "Run all" quietly.

Note:
    Off Colab the defaults never touch the owner's real state: the store is the scratch store under `res/notebooks/`
    (the real `res/store` needs `store='workspace'`), no tier is attached unless one is named, no child reads `.env`,
    and nothing is cloned. The host's own environment gets the same `THE_*` values as the children, so a `!the` or
    `%%bash` cell sees the session's store, and its tier when one is attached.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
from dataclasses import dataclass, field

from the_colab import drive as drive_module
from the_colab import env, runtime
from the_colab import products as products_module
from the_colab import workspace as workspace_module
from the_colab.session import card, child, steps
from the_colab.session.steps import Stop, stop

__all__ = ['Session', 'Stop', 'end', 'params', 'setup', 'stop']


@dataclass(frozen=True, slots=True)
class Session:
    """What `setup` made: paths, device, key and the runtime card it printed."""

    id: str
    root: pathlib.Path
    workspace: pathlib.Path
    store: pathlib.Path
    tier: pathlib.Path | None
    results: pathlib.Path
    folder: pathlib.Path
    device: str
    features: tuple[str, ...]
    key: str
    tree: str
    fixture: bool
    card: dict[str, str] = field(compare=False)


@dataclass(slots=True)
class _State:
    """The running session and what `setup` needs to answer a second call or to end it."""

    session: Session | None = None
    options: steps.Options | None = None
    params: dict[str, object] = field(default_factory=dict)
    sampler: steps.Entry | None = None
    drive: bool = False
    host: dict[str, str | None] = field(default_factory=dict)
    path: list[str] = field(default_factory=list)


_state = _State()


def _user_namespace() -> dict[str, object]:
    """The host notebook's globals, or `{}` outside IPython."""
    try:
        from IPython import get_ipython  # noqa: PLC0415 - IPython is optional for the functions that use this
    except ImportError:
        return {}

    shell = get_ipython()

    return shell.user_ns if shell is not None else {}


def _serialisable(value: object) -> bool:
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return False

    return True


def params() -> dict[str, object]:
    """The notebook's parameters with the host's current values (a form field the user changed since `setup`)."""
    values = dict(_state.params)
    namespace = _user_namespace()
    for name in values:
        if name in namespace and _serialisable(namespace[name]):
            values[name] = namespace[name]

    return values


def _push_params(folder: pathlib.Path, values: dict[str, object], routed: bool) -> None:
    """Write `params.json` and set the parameters as globals in the Python child."""
    steps.write_json(folder / 'params.json', values)
    if routed and values:
        steps.part('bridge').push(**values)


def setup(  # noqa: PLR0913 - the notebook-facing signature, every argument keyword-only
    *,
    workspace: str = 'clone',
    gpu: str = 'auto',
    binary: bool = False,
    rust: bool = False,
    store: str = 'scratch',
    drive: bool = True,
    drive_root: str = '',
    tier: str | os.PathLike[str] | None = None,
    dotenv: bool = False,
    analysis_gpu: bool = False,
    route: str = 'auto',
    params: dict[str, object] | None = None,
) -> Session:
    """Make the notebook's session: runtime card, products, child kernel, parameters; a rerun returns the same session.

    Args:
        workspace (str): 'clone' (the repository), 'demo', 'overlay:<name>' or 'fixture:<name>'.
        gpu (str): 'auto' (a GPU when the runtime has one, else the CPU backend), 'cuda', 'metal', 'vulkan', 'rocm'
            or 'none'; `THE_NB_GPU` overrides it. A named backend the runtime lacks stops.
        binary (bool): The `the` binary is on the path of the host's and the children's commands.
        rust (bool): cargo is on the path of the host's and the children's commands (rustup installs it on Colab).
        store (str): 'scratch', 'workspace' (the real `res/store`) or an absolute path.
        drive (bool): On Colab, mount Drive and use its tier, data, parity and builds folders.
        drive_root (str): The Drive folder holding store/, relative to the mount; '' reads `THE_DRIVE_ROOT`, else
            finds `MyDrive/thought-embeddings/res` or `MyDrive/<folder>/thought-embeddings/res`, else makes
            `MyDrive/Sharables/thought-embeddings/res`.
        tier (str | os.PathLike[str] | None): An explicit tier folder; `None` uses Drive's store/ when attached.
        dotenv (bool): Copy `THE_DATA`, `THE_PARITY` and the hub settings from the workspace's `.env` (never a store
            or a tier; children still never read the file). With Drive, its `data/` and `parity/` win over the file.
        analysis_gpu (bool): Install the GPU analysis extra (CuPy) into the child's environment.
        route (str): How plain cells reach the child, passed to the bridge.
        params (dict[str, object] | None): The notebook's parameters (JSON values).

    Raises:
        Stop: With one line saying what to do, when the session cannot be made as asked.
    """
    values = dict(params or {})
    bad = sorted(name for name, value in values.items() if not _serialisable(value))
    if bad:
        stop(f'parameters must be JSON values: {", ".join(bad)}')

    options = steps.Options(
        workspace=workspace,
        gpu=gpu,
        binary=binary,
        rust=rust,
        store=store,
        drive=drive,
        drive_root=drive_root,
        tier=os.fspath(tier) if tier is not None else None,
        dotenv=dotenv,
        analysis_gpu=analysis_gpu,
        route=route,
        gpu_override=os.environ.get(steps.GPU_ENV, ''),
    )
    if _state.session is not None and options == _state.options:
        _state.params = values
        routed = not steps.local_package()
        if routed:
            _heal_child(_state.session)

        _push_params(_state.session.folder, values, routed=routed)

        return _state.session

    return _make(options, values)


def _heal_child(session: Session) -> None:
    """Restart a Python child that died (out of memory, a crash) or was stopped, and say so in one line."""
    bridge = steps.part('bridge')
    kernel = bridge.kernel('the')
    if kernel.running:
        return

    try:
        kernel.restart()
        bridge.set_cwd(str(session.workspace))
    except Exception as error:  # noqa: BLE001 - whatever stopped the restart, the cell says it in one line
        stop(f'the Python child could not be restarted: {str(error).splitlines()[0] if str(error) else error!r}')

    print('the Python child had died and was restarted: its variables are gone', flush=True)


def _export(values: dict[str, str], path: list[pathlib.Path]) -> None:
    """Set `values` in the host's own environment and put `path` first on its PATH, remembering what was there."""
    for name, value in values.items():
        _state.host.setdefault(name, os.environ.get(name))
        os.environ[name] = value

    added = [str(folder) for folder in path if str(folder) not in _state.path]
    if added:
        kept = [entry for entry in os.environ.get('PATH', '').split(os.pathsep) if entry and entry not in added]
        os.environ['PATH'] = os.pathsep.join([*added, *kept])
        _state.path += added


def _unexport() -> None:
    """Give the host back the environment it had before `setup`: the names it set, and PATH without its folders."""
    for name, value in _state.host.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value

    if _state.path:
        entries = os.environ.get('PATH', '').split(os.pathsep)
        os.environ['PATH'] = os.pathsep.join(entry for entry in entries if entry not in _state.path)

    _state.host, _state.path = {}, []


def _close(*, unmount: bool) -> tuple[str | None, bool]:
    """End what the running session started: sampler, children, routing, the host's variables.

    Note:
        Returns the ended session's id and whether Drive was flushed and unmounted.
    """
    ended = _state.session.id if _state.session is not None else None
    flushed = False
    steps.end_process(_state.sampler)
    _state.sampler = None

    if ended is not None:
        # No child keeps the ended session's variables, and none starts again from its recipe: until the next setup a
        # plain cell says the session has ended.
        steps.part('bridge').end()

    _unexport()
    if unmount and _state.drive:
        try:
            flushed = drive_module.flush_and_unmount()
        except drive_module.DriveError as error:
            print(str(error), flush=True)

        _state.drive = False

    _state.session, _state.options, _state.params = None, None, {}

    return ended, flushed


def end() -> None:
    """End the session: stop the sampler and every child, flush Drive, print `session ended`.

    Note:
        In order: the sampler is stopped; every child kernel is shut down and its recipe dropped, so a plain cell then
        says the session has ended (host cells still run); the host's `THE_*` variables and PATH are put back as
        they were before `setup`; with Drive, it is flushed and unmounted. Nothing is deleted. Running it twice is
        harmless.
    """
    _, flushed = _close(unmount=True)
    print('session ended' + (': Drive flushed and unmounted' if flushed else ''), flush=True)


def _make(options: steps.Options, values: dict[str, object]) -> Session:
    """Every step of a first (or changed) `setup`, in order."""
    plan = steps.plan(options)
    previous, _ = _close(unmount=False)
    sessions = workspace_module.scratch(plan.root, 'sessions')
    session_id = steps.session_id()
    folder = sessions / session_id
    folder.mkdir(parents=True)
    results = plan.layout.results if plan.layout is not None else workspace_module.scratch(plan.root, 'results')
    results.mkdir(parents=True, exist_ok=True)
    steps.reap(sessions)
    if previous is not None:
        print(f'session {previous} ended; this is session {session_id}', flush=True)

    tree = workspace_module.tree_id(plan.manifest)
    product_key = products_module.key(
        tree, plan.features, plan.found, workspace_module.toolchain(plan.root), cuda=plan.cuda
    )
    environment, made, path, site = _provide(plan, product_key, folder)
    # On a fresh VM rustup arrives during the build, after the machine was read: the card names what was installed.
    plan = steps.with_rustc(plan)
    variables = steps.child_env(plan, folder, results, path)
    _export(steps.host_env(variables), path)
    mode, place = _attach(plan, folder, variables, environment, site, made)
    package_facts = child.facts(folder, plan.local)
    rows = card.rows(plan, place, results, session_id, product_key, tree, made, package_facts, mode)
    session = Session(
        id=session_id,
        root=plan.root,
        workspace=place.path,
        store=place.store or plan.store,
        tier=plan.tier,
        results=results,
        folder=folder,
        device=plan.device,
        features=plan.features,
        key=product_key.id,
        tree=tree,
        fixture=place.fixture,
        card=dict(rows),
    )
    _state.session, _state.options, _state.params = session, options, values
    _state.drive = plan.layout is not None
    _push_params(folder, values, plan.routed)
    _state.sampler = steps.start_sampler(plan.root, folder)

    steps.write_json(folder / 'session.json', card.session_json(session, plan.found, product_key, made, package_facts))
    runtime.show_card(rows)
    # The self-test prints its own one line, with the switch to explicit mode when it fails.
    if mode == 'routed':
        steps.part('bridge').selftest()

    return session


def _provide(
    plan: steps.Plan, product_key: products_module.Key, folder: pathlib.Path
) -> tuple[env.Environment | None, products_module.Products | None, list[pathlib.Path], pathlib.Path | None]:
    """The child's environment, the products, the folders the path gains, and the child's package folder."""
    options = plan.options
    environment = None
    if plan.routed:
        try:
            environment = env.ensure(plan.root, extras=(env.ANALYSIS_EXTRA,) if options.analysis_gpu else ())
        except env.EnvError as error:
            stop(str(error).splitlines()[0])

    names = frozenset(name for name, wanted in (('wheel', plan.routed), ('binary', options.binary)) if wanted)
    made, site = None, None
    path: list[pathlib.Path] = []
    if names:
        own = plan.layout.builds if plan.layout is not None else workspace_module.scratch(plan.root, 'pkg')
        staging = workspace_module.scratch(plan.root, 'pkg', product_key.id)
        _sweep(own)
        request = products_module.Request(
            root=plan.root,
            key=product_key,
            names=names,
            python=environment.python if environment is not None else pathlib.Path(sys.executable),
            own=own,
            staging=staging,
            target=plan.root / workspace_module.SCRATCH / 'target' / 'the',
            cuda=plan.cuda,
            install_rust=plan.found.colab,
            warm=plan.layout is not None,
            manifest=plan.manifest,
            registry=folder,
        )
        try:
            made = products_module.ensure(request, _builder())
            if made.wheel is not None and environment is not None:
                site = staging / 'site'
                env.install_wheel(environment, made.wheel, made.digests['wheel'], site)
        except (products_module.BuildError, products_module.ProductError, env.EnvError, OSError) as error:
            stop(f'building the products failed: {str(error).splitlines()[0]} (the output above has the details)')

        freed = products_module.prune_keys(own, product_key.id)
        if freed:
            print(f'removed {runtime.size(freed)} of older product keys from {own}', flush=True)

        if made.binary is not None:
            path.append(made.binary.parent)

    if options.rust:
        try:
            path.append(products_module.ensure_rust(plan.root, install=plan.found.colab))
        except products_module.BuildError as error:
            stop(str(error))

    return environment, made, path, site


def _sweep(own: pathlib.Path) -> None:
    """Remove what a lost VM left half-written in the builds folder long ago, and say how much."""
    freed = products_module.store.sweep(own)
    if freed:
        print(f'removed {runtime.size(freed)} of unfinished writes from {own}', flush=True)


def _builder() -> products_module.Builder | None:
    """The products builder: `None` means the real one; tests replace this function."""
    return None


def _attach(  # noqa: PLR0913, PLR0917 - the parts a child is started from
    plan: steps.Plan,
    folder: pathlib.Path,
    variables: dict[str, str],
    environment: env.Environment | None,
    site: pathlib.Path | None,
    made: products_module.Products | None,
) -> tuple[str, child.Made]:
    """Start the Python child (when one is needed), route cells to it, make the working workspace, align the cwd."""
    bridge = steps.part('bridge')
    route = plan.options.route
    if environment is not None:
        argv = [str(environment.python), '-m', 'ipykernel_launcher', '-f', '{connection_file}']
        python = steps.python_env(variables, environment, site)
        # Every start, the first and each restart, checks that the child imports this session's package.
        prelude = [(env.check_code(site, made.digests['wheel']), True)] if site is not None and made else []
        bridge.configure('the', argv, env=python, cwd=str(plan.root), prelude=prelude)

    mode = bridge.attach(route=route)

    place = child.Made(plan.place.path, plan.store, plan.place.fixture)
    if plan.place.generated:
        made_place = child.ensure_workspace(plan.place, folder, plan.local)
        place = child.Made(made_place.path, steps.workspace_store(plan, made_place.store), made_place.fixture)
        # The workspace's own record decides where it is and whether it is a fixture; the host and every child
        # started later inherit the corrected variables.
        changed = {
            'THE_NB_WORKSPACE': str(place.path),
            'THE_STORE': str(place.store),
            'THE_NB_FIXTURE': '1' if place.fixture else '',
        }
        changed = {name: value for name, value in changed.items() if variables.get(name, '') != value}
        if changed:
            variables.update(changed)
            _export(changed, [])
            if not plan.local:
                child.in_child(f'import os\nos.environ.update({changed!r})\n', plan.local)

            if plan.routed:
                # The recipe holds its own copy of the variables; the running child's copy is what a restart reuses.
                bridge.kernel('the').env.update(changed)

    bridge.set_cwd(str(place.path))

    return mode, place
