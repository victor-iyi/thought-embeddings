"""`the_colab.setup` with a fake bridge and a fake products builder: the local safety rules, idempotence, the env."""

import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import types
from collections.abc import Callable, Iterator
from typing import Final

import pytest
from the_colab import drive, env, products, runtime, session
from the_colab import procs as real_procs
from the_colab.session import steps

SUPPORT: Final[pathlib.Path] = pathlib.Path(__file__).resolve().parents[2] / 'support'

CONTRACT_ENV: Final[tuple[str, ...]] = (
    'THE_NB_ROOT',
    'THE_NB_WORKSPACE',
    'THE_NB_SESSION',
    'THE_NB_PARAMS',
    'THE_NB_RESULTS',
    'THE_NB_TIER',
    'THE_NB_DEVICE',
    'THE_STORE',
    'THE_NO_DOTENV',
)
"""The variables every child gets."""


class FakeKernel:
    """A child kernel's state as `setup` reads it: alive or not, its variables, how often it was restarted."""

    def __init__(self) -> None:
        """A running child."""
        self.env: dict[str, str] = {}
        self.running = True
        self.restarts = 0

    def restart(self) -> None:
        """A fresh child."""
        self.restarts += 1
        self.running = True


class FakeBridge(types.ModuleType):
    """Records what `setup` asks of the bridge; runs child code in-process against fake packages."""

    def __init__(self) -> None:
        """Nothing configured yet."""
        super().__init__('the_colab.bridge')
        self.configured: list[tuple[str, list[str], dict[str, str], str]] = []
        self.preludes: list[list[tuple[str, bool]]] = []
        self.pushed: list[dict[str, object]] = []
        self.cwd: list[str] = []
        self.ran: list[str] = []
        self.kernels: dict[str, FakeKernel] = {}
        self.shut_down = 0
        self.mode = 'off'
        self.ended = False

    def configure(
        self, name: str, argv: list[str], *, env: dict[str, str], cwd: str, prelude: list[tuple[str, bool]]
    ) -> None:
        """Record the child recipe."""
        self.configured.append((name, argv, env, cwd))
        self.preludes.append(prelude)

    def attach(self, route: str = 'auto', *, start: bool = True) -> str:
        """Routing starts, to the Python child."""
        self.mode = 'routed' if route == 'auto' else route

        return self.mode

    def detach(self) -> None:
        """Routing stops."""
        self.mode = 'off'

    def push(self, **values: object) -> None:
        """Record the parameters pushed."""
        self.pushed.append(values)

    def run(self, code: str) -> None:
        """Run setup code here, as the child would."""
        self.ran.append(code)
        exec(compile(code, '<child>', 'exec'), {})  # noqa: S102 - the code `setup` wrote

    def set_cwd(self, path: str) -> None:
        """Record the working directory."""
        self.cwd.append(path)

    def selftest(self) -> bool:
        """The self-test passes."""
        return True

    def kernel(self, name: str) -> FakeKernel:
        """The child's recipe as a running kernel holds it."""
        return self.kernels.setdefault(name, FakeKernel())

    def shutdown_all(self) -> None:
        """Count the shutdowns."""
        self.shut_down += 1

    def end(self) -> None:
        """Routing stops, every child stops and no recipe is kept."""
        self.mode = 'off'
        self.ended = True
        self.shutdown_all()

    def resume(self) -> None:
        """Host cells run again."""
        self.ended = False


class FakeBuilder:
    """Writes stand-in products and records each build."""

    def __init__(self) -> None:
        """No builds yet."""
        self.calls: list[frozenset[str]] = []

    def build(self, job: products.Job, names: frozenset[str], done: Callable[[str, pathlib.Path], None]) -> None:
        """One file per product; the binary prints the store and tier variables it was started with."""
        self.calls.append(names)
        job.out.mkdir(parents=True, exist_ok=True)
        for name in sorted(names):
            path = job.out / ('thought_embeddings-0.1.0-cp314-cp314-any.whl' if name == 'wheel' else 'the')
            path.write_bytes(BINARY if name == 'binary' else name.encode())
            done(name, path)


BINARY = b'#!/bin/sh\necho "store=[$THE_STORE] remote=[$THE_STORE_REMOTE] dotenv=[$THE_NO_DOTENV]"\n'
"""A stand-in `the` binary that says which store and tier it would open."""


def _module(name: str, **members: object) -> types.ModuleType:
    """A module with the given members."""
    module = types.ModuleType(name)
    module.__dict__.update(members)

    return module


@pytest.fixture
def root(tmp_path: pathlib.Path) -> pathlib.Path:
    """A workspace without git: its source-bundle manifest, a toolchain pin and the real host package."""
    root = tmp_path / 'ws'
    files = {
        'experiments/catalog.toml': 'experiments = []\n',
        'rust-toolchain.toml': '[toolchain]\nchannel = "1.99.1"\n',
        'crates/a/src/lib.rs': 'pub fn a() {}\n',
    }
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding='utf-8')

    (root / 'notebooks' / 'support').mkdir(parents=True)
    (root / 'notebooks' / 'support' / 'the_colab').symlink_to(SUPPORT / 'the_colab')
    (root / 'MANIFEST.json').write_text(json.dumps(dict.fromkeys(files, '')), encoding='utf-8')

    return root


@pytest.fixture
def fakes(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> Iterator[types.SimpleNamespace]:
    """A fake bridge, pid registry, builder, environment and card; a clean session state; `THE_NB_ROOT` set."""
    bridge = FakeBridge()
    registered: list[tuple[pathlib.Path, int, str]] = []
    builder = FakeBuilder()
    cards: list[list[tuple[str, str]]] = []
    installed: list[tuple[pathlib.Path, pathlib.Path]] = []
    made_workspaces: list[str] = []

    def ensure_workspace(spec: str) -> pathlib.Path:
        made_workspaces.append(spec)
        made = root / 'res' / 'notebooks' / ('demo' if spec == 'demo' else spec.replace(':', 's/'))
        made.mkdir(parents=True, exist_ok=True)

        return made

    # An overlay records no store (it reads the session's); a demo or fixture its own. A test sets a record.
    records: dict[str, pathlib.Path] = {}

    def store_of(made: pathlib.Path) -> pathlib.Path | None:
        if 'overlays' in made.parts:
            return records.get(made.name)

        return made / 'res' / 'store'

    def is_fixture(made: pathlib.Path) -> bool:
        return 'overlays' not in made.parts

    def register(folder: pathlib.Path, pid: int, kind: str) -> real_procs.Entry:
        registered.append((folder, pid, kind))

        return real_procs.Entry(pid, kind, os.getpid(), '', real_procs.start_token(pid))

    the = _module('the', __version__='0.1.0', compute=types.SimpleNamespace(BUILT=('flex',)))
    notebook = _module('the_notebook')
    notebook.workspaces = _module(  # type: ignore[attr-defined]
        'the_notebook.workspaces', ensure=ensure_workspace, store_of=store_of, is_fixture=is_fixture
    )
    for name, module in {
        'the_colab.bridge': bridge,
        'the_colab.procs': _module(
            'the_colab.procs',
            register=register,
            reap=lambda f: [],
            parent_death_hook=lambda: None,
            stop=real_procs.stop,
        ),
        'the': the,
        'the_notebook': notebook,
        'the_notebook.workspaces': notebook.workspaces,  # type: ignore[attr-defined]
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    environment = env.Environment(tmp_path / 'env', pathlib.Path(sys.executable), ())
    monkeypatch.setattr(env, 'ensure', lambda root, extras=(): environment)
    monkeypatch.setattr(
        env, 'install_wheel', lambda environment, wheel, digest, site: installed.append((wheel, site)) or True
    )
    monkeypatch.setattr(steps, 'local_package', lambda: False)
    monkeypatch.setattr(session, '_builder', lambda: builder)
    # `rust=True` never depends on this machine's cargo: a stand-in folder is the one rustup would give.
    cargo_bin = tmp_path / 'cargo-bin'
    monkeypatch.setattr(products, 'ensure_rust', lambda root, *, install: cargo_bin)
    monkeypatch.setattr(runtime, 'show_card', cards.append)
    monkeypatch.setattr(runtime, 'on_colab', lambda: False)
    monkeypatch.setenv('THE_NB_ROOT', str(root))
    monkeypatch.setenv(steps.GPU_ENV, 'none')
    monkeypatch.setattr(session, '_state', session._State())  # noqa: SLF001 - a clean session per test
    # Whatever setup writes into the host's environment is undone after the test, even when it fails.
    for name in [*steps.DOTENV_NAMES, 'THE_STORE', 'THE_STORE_REMOTE', 'THE_NO_DOTENV', 'PATH', *CONTRACT_ENV]:
        if name in os.environ:
            monkeypatch.setenv(name, os.environ[name])
        else:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('THE_NB_ROOT', str(root))

    yield types.SimpleNamespace(
        bridge=bridge,
        registered=registered,
        builder=builder,
        cards=cards,
        installed=installed,
        workspaces=made_workspaces,
        records=records,
        cargo_bin=cargo_bin,
    )

    session.end()


def test_setup_off_colab_uses_the_scratch_store_and_gives_children_the_contract_environment(
    root: pathlib.Path, fakes: types.SimpleNamespace
) -> None:
    """Scratch store, no tier, no dotenv; every contract variable is set and the tier cannot leak in from the host."""
    made = session.setup(params={'seed': 42})

    name, argv, variables, cwd = fakes.bridge.configured[0]
    assert made.store == root / 'res' / 'notebooks' / 'store'
    assert made.tier is None
    assert (made.device, made.features, made.fixture) == ('flex', (), False)
    assert name == 'the'
    assert argv[1:] == ['-m', 'ipykernel_launcher', '-f', '{connection_file}']
    assert cwd == str(root)
    assert set(CONTRACT_ENV) <= set(variables)
    assert variables['THE_NO_DOTENV'] == '1'
    assert variables['THE_STORE_REMOTE'] == ''
    assert variables['THE_NB_TIER'] == ''
    assert variables['THE_STORE'] == str(made.store)
    assert 'THE_NB_FIXTURE' not in variables
    assert fakes.bridge.cwd == [str(root)]


def test_setup_writes_the_session_files_and_pushes_the_parameters(
    root: pathlib.Path, fakes: types.SimpleNamespace
) -> None:
    """`session.json` and `params.json` follow the contract; the parameters reach the child as globals."""
    made = session.setup(params={'seed': 42, 'dataset': 'demo'})

    written = json.loads((made.folder / 'session.json').read_text(encoding='utf-8'))
    assert written['schema'] == 'the.notebooks.session/1'
    assert {
        'id',
        'started_unix',
        'root',
        'workspace',
        'store',
        'tier',
        'results',
        'device',
        'features',
        'key',
        'tree',
        'host',
    } <= set(written)
    assert written['key'] == made.key
    assert json.loads((made.folder / 'params.json').read_text(encoding='utf-8')) == {'seed': 42, 'dataset': 'demo'}
    assert fakes.bridge.pushed == [{'seed': 42, 'dataset': 'demo'}]
    assert made.folder.parent == root / 'res' / 'notebooks' / 'sessions'
    assert session._state.session is made


def test_setup_builds_the_wheel_once_and_prints_one_card(root: pathlib.Path, fakes: types.SimpleNamespace) -> None:
    """A first call builds and installs the wheel; the card shows store, tier and package."""
    made = session.setup()

    rows = dict(fakes.cards[0])
    assert fakes.builder.calls == [frozenset({'wheel'})]
    assert [wheel.name for wheel, _ in fakes.installed] == ['thought_embeddings-0.1.0-cp314-cp314-any.whl']
    assert fakes.installed[0][1] == root / 'res' / 'notebooks' / 'pkg' / made.key / 'site'
    assert len(fakes.cards) == 1
    assert rows['store'].startswith(str(made.store))
    assert rows['tier'] == 'none (none attached)'
    assert rows['package'] == '0.1.0 (backends: flex)'
    assert rows['dotenv'] == 'off (THE_NO_DOTENV=1)'
    assert rows['cells'] == 'routed'
    assert made.card == rows


def test_a_second_identical_setup_returns_the_same_session_and_builds_nothing(
    root: pathlib.Path, fakes: types.SimpleNamespace
) -> None:
    """Rerunning the setup cell (even with new form values) keeps the session; only the parameters move."""
    first = session.setup(params={'seed': 42})
    second = session.setup(params={'seed': 42})
    third = session.setup(params={'seed': 43})

    assert first is second is third
    assert fakes.builder.calls == [frozenset({'wheel'})]
    assert len(fakes.bridge.configured) == 1
    assert len(fakes.cards) == 1
    assert json.loads((first.folder / 'params.json').read_text(encoding='utf-8')) == {'seed': 43}
    assert fakes.bridge.pushed[-1] == {'seed': 43}


def test_params_reads_the_hosts_current_values(fakes: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """A form field changed on the host after `setup` is what `params()` reports (the Rust parameter file uses it)."""
    session.setup(params={'seed': 42, 'name': 'demo'})
    monkeypatch.setattr(session, '_user_namespace', lambda: {'seed': 7, 'name': object()})

    assert session.params() == {'seed': 7, 'name': 'demo'}


def test_the_real_store_needs_its_opt_in(root: pathlib.Path, fakes: types.SimpleNamespace) -> None:
    """Naming the real `res/store` by path stops; `store='workspace'` is the one way to use it."""
    real = root / 'res' / 'store'

    with pytest.raises(session.Stop, match="store='workspace'"):
        session.setup(store=str(real))

    assert session.setup(store='workspace').store == real
    assert fakes.cards[-1][[name for name, _ in fakes.cards[-1]].index('store')][1].startswith(f'{real} (workspace;')


def _nvidia_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """This machine reads as a runtime with one NVIDIA GPU."""
    monkeypatch.setattr(runtime, '_nvidia', lambda: ((runtime.gpu.Gpu(0, 'T4', 'nvidia'),), '550.0', '12.4'))


def _no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """This machine reads as a runtime with no GPU of any kind."""
    monkeypatch.setattr(runtime, '_nvidia', lambda: ((), None, None))
    monkeypatch.setattr(runtime, 'apple_gpu', lambda: None)


def test_auto_on_a_gpu_less_colab_runtime_uses_the_cpu_backend_and_says_so_once(
    root: pathlib.Path,
    fakes: types.SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """On Colab with `gpu='auto'` and no GPU, setup goes on with flex and one line says how to get a GPU."""
    monkeypatch.delenv(steps.GPU_ENV)
    monkeypatch.setattr(runtime, 'on_colab', lambda: True)
    _no_gpu(monkeypatch)

    made = session.setup(drive=False)

    printed = capsys.readouterr().out
    assert (made.device, made.features) == ('flex', ())
    assert printed.count(steps.CPU_ONLY) == 1
    assert fakes.builder.calls == [frozenset({'wheel'})]
    assert fakes.bridge.configured[0][2]['THE_NB_DEVICE'] == 'flex'


def test_auto_with_an_nvidia_gpu_but_no_toolkit_version_uses_the_cpu_backend(
    root: pathlib.Path,
    fakes: types.SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`gpu='auto'` never stops: a CUDA build it cannot make falls back to flex with one line saying why."""
    monkeypatch.setenv(steps.GPU_ENV, 'auto')
    _nvidia_gpu(monkeypatch)
    monkeypatch.setattr(runtime, 'cuda_toolkit', lambda: None)

    made = session.setup()

    assert made.device == 'flex'
    assert "gpu='auto': no CUDA toolkit version was found" in capsys.readouterr().out


@pytest.mark.parametrize(('gpu', 'needs'), [('cuda', 'an NVIDIA GPU'), ('metal', 'an Apple GPU')])
def test_a_named_backend_the_runtime_lacks_stops_before_any_build(
    root: pathlib.Path, fakes: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch, gpu: str, needs: str
) -> None:
    """Only an explicitly named backend that is absent stops, with one line pointing at 'auto'."""
    monkeypatch.setenv(steps.GPU_ENV, gpu)
    monkeypatch.setenv(runtime.CUDA_VERSION_ENV, '13.0')
    _no_gpu(monkeypatch)

    with pytest.raises(session.Stop) as stopped:
        session.setup()

    assert (
        str(stopped.value)
        == f"gpu={gpu!r} needs {needs} and this runtime has none: pass gpu='auto' to use the CPU backend"
    )
    assert fakes.builder.calls == []
    assert fakes.bridge.configured == []


def test_a_cuda_build_without_a_toolkit_version_stops(
    root: pathlib.Path, fakes: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`gpu='cuda'` with no nvcc and no named version stops before building rather than letting cudarc guess."""
    monkeypatch.setenv(steps.GPU_ENV, 'cuda')
    monkeypatch.setattr(runtime, 'cuda_toolkit', lambda: None)
    _nvidia_gpu(monkeypatch)

    with pytest.raises(session.Stop, match=runtime.CUDA_VERSION_ENV):
        session.setup()

    assert fakes.builder.calls == []


def test_the_gpu_override_reaches_the_key_and_the_device(
    root: pathlib.Path, fakes: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`THE_NB_GPU` forces the backend for the session: its feature is built and its device requested."""
    monkeypatch.setenv(steps.GPU_ENV, 'cuda')
    monkeypatch.setenv(runtime.CUDA_VERSION_ENV, '13.0')
    _nvidia_gpu(monkeypatch)

    made = session.setup()

    assert (made.device, made.features) == ('cuda', ('cuda',))
    assert fakes.bridge.configured[0][2]['THE_NB_DEVICE'] == 'cuda'
    assert fakes.bridge.configured[0][2]['CUDARC_CUDA_VERSION'] == '13000'


def test_children_ask_for_the_built_backend_by_name_never_auto(
    root: pathlib.Path, fakes: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `gpu='auto'` the child gets the backend the build holds ('flex' without one), and so does the host."""
    monkeypatch.setenv(steps.GPU_ENV, 'auto')
    monkeypatch.setattr(runtime, 'on_colab', lambda: False)

    made = session.setup()

    expected = made.features[0] if made.features else 'flex'
    assert made.device == expected
    assert fakes.bridge.configured[0][2]['THE_NB_DEVICE'] == expected
    assert os.environ['THE_NB_DEVICE'] == expected


def test_a_demo_workspace_is_made_in_the_child_attaches_no_tier_and_is_marked(
    root: pathlib.Path, fakes: types.SimpleNamespace
) -> None:
    """The child makes the demo workspace; every process stands in it; it carries the fixture mark and no tier."""
    made = session.setup(workspace='demo')

    variables = fakes.bridge.configured[0][2]
    assert fakes.workspaces == ['demo']
    assert made.workspace == root / 'res' / 'notebooks' / 'demo'
    assert made.tier is None
    assert made.fixture
    assert variables['THE_NB_FIXTURE'] == '1'
    assert made.store == made.workspace / 'res' / 'store'
    assert fakes.bridge.cwd == [str(made.workspace)]
    assert dict(fakes.cards[0])['tier'] == 'none (demo workspace)'


def test_an_overlay_reads_the_sessions_store(root: pathlib.Path, fakes: types.SimpleNamespace) -> None:
    """An overlay records no store of its own: the session's choice holds, here the scratch store."""
    made = session.setup(workspace='overlay:spaces')

    variables = fakes.bridge.configured[0][2]
    assert fakes.workspaces == ['overlay:spaces']
    assert made.workspace == root / 'res' / 'notebooks' / 'overlays' / 'spaces'
    assert made.store == root / 'res' / 'notebooks' / 'store'
    assert not made.fixture
    assert variables['THE_STORE'] == str(made.store)
    assert dict(fakes.cards[0])['store'].startswith(f'{made.store} (scratch;')


def test_an_overlays_record_never_moves_a_default_session_onto_the_real_store(
    root: pathlib.Path, fakes: types.SimpleNamespace
) -> None:
    """An overlay made with `store='workspace'` recorded the real store: a default setup stops, it never opens it."""
    real = root / 'res' / 'store'
    fakes.records['spaces'] = real

    with pytest.raises(session.Stop, match="store='scratch'"):
        session.setup(workspace='overlay:spaces')

    assert os.environ.get('THE_STORE') != str(real)
    assert session.setup(workspace='overlay:spaces', store='workspace').store == real
    assert dict(fakes.cards[-1])['store'].startswith(f'{real} (workspace;')


def test_a_generated_workspace_refuses_a_tier(
    root: pathlib.Path, fakes: types.SimpleNamespace, tmp_path: pathlib.Path
) -> None:
    """Demo, overlay and fixture workspaces never write to a tier, even one named explicitly."""
    (tmp_path / 'tier').mkdir()

    with pytest.raises(session.Stop, match='attaches no tier'):
        session.setup(workspace='overlay:spaces', tier=str(tmp_path / 'tier'))


def test_an_explicit_tier_off_colab_is_attached_and_counted(
    root: pathlib.Path, fakes: types.SimpleNamespace, tmp_path: pathlib.Path
) -> None:
    """Off Colab a tier is attached only when named, for the package and the binary alike; the card counts it."""
    tier = tmp_path / 'tier'
    (tier / 'objects' / 'ab').mkdir(parents=True)
    (tier / 'objects' / 'ab' / ('ab' + '0' * 62)).mkdir()

    made = session.setup(tier=str(tier))

    assert made.tier == tier.resolve()
    assert fakes.bridge.configured[0][2]['THE_NB_TIER'] == str(tier.resolve())
    assert fakes.bridge.configured[0][2]['THE_STORE_REMOTE'] == str(tier.resolve()), 'a `!the` command publishes too'
    assert dict(fakes.cards[0])['tier'] == f'{tier.resolve()} (1 artifacts)'


def test_the_binary_is_built_and_put_on_the_childrens_path(root: pathlib.Path, fakes: types.SimpleNamespace) -> None:
    """`binary=True` builds the wheel and the binary together and puts the binary's folder first on PATH."""
    session.setup(binary=True)

    variables = fakes.bridge.configured[0][2]
    first = pathlib.Path(variables['PATH'].split(os.pathsep)[1])
    assert fakes.builder.calls == [frozenset({'wheel', 'binary'})]
    assert (first / 'the').is_file()


def test_the_card_names_the_rustc_the_build_installed(
    root: pathlib.Path, fakes: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a fresh VM rustc is missing when the machine is read and present once the products are built."""
    installed: list[str] = []
    monkeypatch.setattr(runtime, 'rustc_version', lambda root: installed[0] if installed else None)
    monkeypatch.setattr(fakes.builder, 'build', _installing(fakes.builder.build, installed))

    session.setup(binary=True)

    rows = dict(fakes.cards[0])
    assert rows['rustc'] == 'rustc 1.99.1 (installed)'


def _installing(
    build: Callable[[products.Job, frozenset[str], Callable[[str, pathlib.Path], None]], None], installed: list[str]
) -> Callable[[products.Job, frozenset[str], Callable[[str, pathlib.Path], None]], None]:
    """A build that installs rustc first, as the real one does on a VM without cargo."""

    def wrapped(job: products.Job, names: frozenset[str], done: Callable[[str, pathlib.Path], None]) -> None:
        installed.append('rustc 1.99.1 (installed)')
        build(job, names, done)

    return wrapped


def test_end_stops_the_sampler_and_the_children(root: pathlib.Path, fakes: types.SimpleNamespace) -> None:
    """The sampler setup starts is registered, runs, and is gone after `end`; the bridge's children are shut down."""
    made = session.setup()
    sampler = fakes.registered[0]

    session.end()
    deadline = time.monotonic() + 10
    gone = False
    while not gone and time.monotonic() < deadline:
        # The sampler is this process's child: reaping it is what makes it gone (a zombie still answers a signal).
        # One `OSError` covers both "no such process" and "no such child" without a tuple the 3.13 host cannot parse.
        try:
            os.waitpid(sampler[1], os.WNOHANG)
            os.kill(sampler[1], 0)
            time.sleep(0.05)
        except OSError:
            gone = True

    assert sampler[0] == made.folder
    assert sampler[2] == 'sampler'
    assert gone
    assert fakes.bridge.shut_down == 1
    assert fakes.bridge.mode == 'off'
    assert session._state.session is None


def test_parameters_must_be_json(fakes: types.SimpleNamespace) -> None:
    """A parameter that `params.json` could not hold is refused by name."""
    with pytest.raises(session.Stop, match='when'):
        session.setup(params={'when': object()})


DOTENV = 'THE_STORE=/owner/res/store\nTHE_STORE_REMOTE=/owner/drive/tier\nexport THE_DATA="/owner/data"\nOTHER=1\n'
"""A workspace `.env` naming the owner's real store and tier, and a data folder."""


def _host_shell(command: str) -> str:
    """What a `!` or `%%bash` cell prints: a shell started from the host's own environment."""
    done = subprocess.run(['sh', '-c', command], capture_output=True, text=True, check=True, env=dict(os.environ))

    return done.stdout.strip()


def test_host_commands_see_the_sessions_store_no_tier_and_the_binary(
    root: pathlib.Path, fakes: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a `.env` naming a tier and a store, `!the` and `%%bash` in the host use the scratch store and no tier."""
    (root / '.env').write_text(DOTENV, encoding='utf-8')
    # As `import the` in a local 3.14 host would have done before setup: unset names filled from `.env`.
    monkeypatch.setenv('THE_STORE_REMOTE', '/owner/drive/tier')
    path_before = os.environ['PATH']

    made = session.setup(binary=True)
    printed = _host_shell('the')
    found = _host_shell('command -v the')

    assert printed == f'store=[{made.store}] remote=[] dotenv=[1]'
    assert pathlib.Path(found).parent == root / 'res' / 'notebooks' / 'pkg' / made.key
    assert os.environ['THE_NB_SESSION'] == str(made.folder)

    session.end()

    assert os.environ['THE_STORE_REMOTE'] == '/owner/drive/tier'
    assert 'THE_NB_SESSION' not in os.environ
    assert os.environ['PATH'] == path_before
    assert shutil.which('the') is None


def test_dotenv_copies_only_its_allowed_names_and_never_a_tier(
    root: pathlib.Path, fakes: types.SimpleNamespace
) -> None:
    """`dotenv=True` brings `THE_DATA` along; the store and tier in the file reach no process; no child reads it."""
    (root / '.env').write_text(DOTENV, encoding='utf-8')

    made = session.setup(dotenv=True)

    variables = fakes.bridge.configured[0][2]
    rows = dict(fakes.cards[0])
    assert variables['THE_DATA'] == '/owner/data'
    assert variables['THE_STORE'] == str(made.store)
    assert variables['THE_STORE_REMOTE'] == ''
    assert variables['THE_NO_DOTENV'] == '1'
    assert 'OTHER' not in variables
    assert os.environ['THE_DATA'] == '/owner/data'
    assert rows['dotenv'] == 'copied THE_DATA from .env; no child reads the file (THE_NO_DOTENV=1)'
    assert rows['tier'] == 'none (none attached)'


def test_the_python_child_runs_its_own_interpreter_and_package_and_host_commands_do_not(
    root: pathlib.Path, fakes: types.SimpleNamespace
) -> None:
    """`!python` and `!pip` in a routed cell are the child's, its package is this key's; the host gets neither."""
    environment_before = os.environ.get('VIRTUAL_ENV')

    made = session.setup()

    python = fakes.bridge.configured[0][2]
    site = root / 'res' / 'notebooks' / 'pkg' / made.key / 'site'
    prelude = fakes.bridge.preludes[0]
    assert python['PATH'].split(os.pathsep)[0] == str(pathlib.Path(sys.executable).parent)
    assert python['VIRTUAL_ENV']
    assert python['PYTHONPATH'].split(os.pathsep) == [str(root / 'notebooks' / 'support'), str(site)]
    assert len(prelude) == 1
    assert str(site) in prelude[0][0]
    assert os.environ.get('VIRTUAL_ENV') == environment_before
    assert str(site) not in os.environ.get('PYTHONPATH', '')


def test_rust_puts_cargo_first_on_the_path_of_host_commands_and_behind_the_childs_interpreter(
    fakes: types.SimpleNamespace,
) -> None:
    """`rust=True` is what lets a cell run `cargo`: its folder leads the host's PATH and follows the child's own."""
    session.setup(rust=True)

    python = fakes.bridge.configured[0][2]
    assert os.environ['PATH'].split(os.pathsep)[0] == str(fakes.cargo_bin)
    assert python['PATH'].split(os.pathsep)[:2] == [str(pathlib.Path(sys.executable).parent), str(fakes.cargo_bin)]


def test_without_rust_the_path_gains_no_cargo_folder(fakes: types.SimpleNamespace) -> None:
    """A notebook that asks for no toolchain gets none: the PATH of the host and of the child is left alone."""
    session.setup()

    assert str(fakes.cargo_bin) not in os.environ['PATH'].split(os.pathsep)
    assert str(fakes.cargo_bin) not in fakes.bridge.configured[0][2]['PATH'].split(os.pathsep)


def test_rerunning_setup_restarts_a_dead_child_in_one_line(
    root: pathlib.Path, fakes: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    """The child was killed (out of memory): the setup cell again restarts it, says so once, pushes the parameters."""
    made = session.setup(params={'seed': 1})
    fakes.bridge.kernel('the').running = False

    again = session.setup(params={'seed': 2})

    assert again is made
    assert fakes.bridge.kernel('the').restarts == 1
    assert 'the Python child had died and was restarted: its variables are gone' in capsys.readouterr().out
    assert fakes.bridge.cwd[-1] == str(made.workspace)
    assert fakes.bridge.pushed[-1] == {'seed': 2}


def test_a_changed_setup_ends_the_previous_session_and_names_the_new_one(
    root: pathlib.Path, fakes: types.SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    """Other arguments: the old children and sampler stop, the host's variables move, the new id is printed."""
    first = session.setup()
    second = session.setup(binary=True)

    assert second is not first
    assert fakes.bridge.shut_down == 1
    assert f'session {first.id} ended; this is session {second.id}' in capsys.readouterr().out
    assert os.environ['THE_NB_SESSION'] == str(second.folder)


def test_session_json_holds_paths_relative_to_the_workspace(root: pathlib.Path, fakes: types.SimpleNamespace) -> None:
    """A bundle carries `session.json`: paths under the workspace are relative, so no home path travels with it."""
    made = session.setup()

    written = json.loads((made.folder / 'session.json').read_text(encoding='utf-8'))

    assert (written['root'], written['workspace'], written['store']) == ('.', '.', 'res/notebooks/store')
    assert written['results'] == 'res/notebooks/results'
    assert str(root.resolve()) not in json.dumps(written)


def test_session_json_names_the_source_commit_and_closure_a_bundle_records(
    root: pathlib.Path, fakes: types.SimpleNamespace
) -> None:
    """The top-level `commit` and `closure` are the full values the bundle exporter reads; `None` when unknown."""
    (root / 'closures.lock').write_text('[closure.the]\nhash = "' + 'ab' * 32 + '"\n', encoding='utf-8')

    made = session.setup()

    written = json.loads((made.folder / 'session.json').read_text(encoding='utf-8'))
    assert written['closure'] == 'ab' * 32
    assert written['commit'] is None


def test_a_slow_tier_is_not_counted_rather_than_waited_for(
    root: pathlib.Path, fakes: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Listing a tier on Drive can take long; the card says 'not counted' after its short wait."""
    from the_colab.session import card  # noqa: PLC0415 - the module the card's wait lives in

    tier = tmp_path / 'tier'
    tier.mkdir()
    monkeypatch.setattr(card, 'COUNT_TIMEOUT_SECONDS', 0.2)
    monkeypatch.setattr(steps, 'count', lambda store: time.sleep(1) if store == tier.resolve() else 0)

    session.setup(tier=str(tier))

    assert dict(fakes.cards[0])['tier'] == f'{tier.resolve()} (artifacts not counted)'


def test_a_failed_product_write_stops_in_one_line(
    root: pathlib.Path, fakes: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Drive error while publishing is a stop with one line, not a traceback."""

    def failing(request: products.Request, builder: products.Builder | None = None) -> products.Products:
        raise OSError(5, 'Input/output error')

    monkeypatch.setattr(products, 'ensure', failing)

    with pytest.raises(session.Stop, match=r'building the products failed: \[Errno 5\] Input/output error'):
        session.setup()


def test_children_read_data_and_parity_from_the_drive_root(tmp_path: pathlib.Path) -> None:
    """With Drive, `THE_DATA` is its `data/` and `THE_PARITY` its `parity/` when there; without Drive, neither."""
    (tmp_path / 'store').mkdir()
    found = drive.layout(tmp_path)

    assert steps.drive_paths(found) == {'THE_DATA': str(tmp_path / 'data')}

    (tmp_path / 'parity').mkdir()

    assert steps.drive_paths(found)['THE_PARITY'] == str(tmp_path / 'parity')
    assert steps.drive_paths(None) == {}
