"""Products: the key, publishing a whole product folder once, the lookup order and how many keys are kept."""

import dataclasses
import os
import pathlib
import sys
import threading
import time
import zipfile
from collections.abc import Callable

import pytest
from the_colab import env, products, runtime, workspace
from the_colab.products import build, store

FACTS = runtime.Facts(
    colab=False,
    system='Linux',
    machine='x86_64',
    gpus=(),
    driver=None,
    driver_cuda=None,
    cuda=None,
    cores=2,
    ram_total=None,
    disk_free=1,
    glibc='2.39',
    python='3.13.16',
    rustc=None,
    triple='x86_64-unknown-linux-gnu',
)
"""A Colab-shaped machine, fixed so keys are comparable."""

CUDA_13 = runtime.Cuda('13.0', None, 'test')
"""A CUDA 13.0 toolkit."""


class FakeBuilder:
    """Writes stand-in products and records what it was asked to build."""

    def __init__(self) -> None:
        """No builds yet."""
        self.calls: list[frozenset[str]] = []

    def build(self, job: products.Job, names: frozenset[str], done: Callable[[str, pathlib.Path], None]) -> None:
        """Write one file per product into the job's output folder."""
        self.calls.append(names)
        job.out.mkdir(parents=True, exist_ok=True)
        for name in sorted(names):
            path = job.out / ('thought_embeddings-0.1.0-cp314-cp314-linux_x86_64.whl' if name == 'wheel' else 'the')
            path.write_bytes(f'{name} built from {job.features}'.encode())
            done(name, path)


def _request(tmp_path: pathlib.Path, **changes: object) -> products.Request:
    """A request for both products with the own folder, staging and target under `tmp_path`."""
    request = products.Request(
        root=tmp_path / 'root',
        key=products.key('0' * 64, ('cuda',), FACTS, '1.99.1', cuda=CUDA_13),
        names=frozenset({'wheel', 'binary'}),
        python=pathlib.Path('/usr/bin/python3'),
        own=tmp_path / 'own',
        staging=tmp_path / 'staging',
        target=tmp_path / 'target',
        cuda=CUDA_13,
        install_rust=False,
        warm=False,
    )

    return dataclasses.replace(request, **changes)


def test_the_key_changes_with_every_input() -> None:
    """Tree, features, profile, CUDA version, glibc, triple, rustc and maturin each re-key a product."""
    base = products.key('a' * 64, ('cuda',), FACTS, '1.99.1', cuda=CUDA_13)
    variants = [
        products.key('b' * 64, ('cuda',), FACTS, '1.99.1', cuda=CUDA_13),
        products.key('a' * 64, (), FACTS, '1.99.1', cuda=CUDA_13),
        dataclasses.replace(base, profile='release:stock'),
        products.key('a' * 64, ('cuda',), FACTS, '1.99.1', cuda=runtime.Cuda('13.3', None, 'test')),
        products.key('a' * 64, ('cuda',), dataclasses.replace(FACTS, glibc='2.35'), '1.99.1', cuda=CUDA_13),
        products.key(
            'a' * 64, ('cuda',), dataclasses.replace(FACTS, triple='aarch64-unknown-linux-gnu'), '1.99.1', cuda=CUDA_13
        ),
        products.key('a' * 64, ('cuda',), FACTS, '1.100.0', cuda=CUDA_13),
        dataclasses.replace(base, maturin='1.17.0'),
    ]

    ids = {variant.id for variant in variants}

    assert base.id not in ids
    assert len(ids) == len(variants)
    assert base.cuda == '13000'


def test_a_non_cuda_product_is_not_keyed_by_the_toolkit() -> None:
    """A Metal or CPU product does not read CUDA, so a toolkit's presence does not re-key it."""
    with_toolkit = products.key('a' * 64, ('metal',), FACTS, '1.99.1', cuda=CUDA_13)
    without = products.key('a' * 64, ('metal',), FACTS, '1.99.1', cuda=None)

    assert with_toolkit.id == without.id
    assert with_toolkit.cuda == 'none'


def test_the_warm_family_holds_the_workspace_path_but_not_the_tree() -> None:
    """A different absolute path is a different family; a new tree is the same family (restore, then rebuild)."""
    key = products.key('a' * 64, ('cuda',), FACTS, '1.99.1', cuda=CUDA_13)
    other_tree = dataclasses.replace(key, tree='b' * 64)

    here = products.family('the', key, pathlib.Path('/content/thought-embeddings'))

    assert here == products.family('the', other_tree, pathlib.Path('/content/thought-embeddings'))
    assert here != products.family('the', key, pathlib.Path('/elsewhere/thought-embeddings'))
    assert here != products.family('other', key, pathlib.Path('/content/thought-embeddings'))


def test_publish_then_fetch_verifies_the_checksum(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A published product is found with its sidecar and its local copy matches; the size is printed first."""
    source = tmp_path / 'the'
    source.write_bytes(b'binary' * 1000)

    published = store.publish_product(source, tmp_path / 'key', 'binary')
    local, digest = store.fetch(published, tmp_path / 'staging')

    assert 'writing 5.9 KiB to' in capsys.readouterr().out
    assert store.find(tmp_path / 'key', 'binary') == published == tmp_path / 'key' / 'binary' / 'the'
    assert local.read_bytes() == source.read_bytes()
    assert digest == workspace.sha256(source)
    assert [path.name for path in (tmp_path / 'key').iterdir()] == ['binary']


def test_a_tampered_product_is_refused(tmp_path: pathlib.Path) -> None:
    """A product whose bytes differ from its sidecar is never installed, and its bad copy is not left behind."""
    source = tmp_path / 'the'
    source.write_bytes(b'good')
    published = store.publish_product(source, tmp_path / 'key', 'binary')
    published.write_bytes(b'evil')

    with pytest.raises(store.ProductError, match='does not match'):
        store.fetch(published, tmp_path / 'staging')

    assert not (tmp_path / 'staging' / 'the').exists()


def test_a_product_without_its_sidecar_is_not_found(tmp_path: pathlib.Path) -> None:
    """A product folder whose file has no sidecar reads as missing."""
    for product, name in (('binary', 'the'), ('wheel', 'x.whl')):
        (tmp_path / product).mkdir()
        (tmp_path / product / name).write_bytes(b'half')

    assert store.find(tmp_path, 'binary') is None
    assert store.find(tmp_path, 'wheel') is None


def test_two_writers_of_one_key_leave_one_whole_product(tmp_path: pathlib.Path) -> None:
    """The second writer finds the first one's folder and uses it: a file never sits beside another's checksum."""
    first, second = tmp_path / 'a' / 'the', tmp_path / 'b' / 'the'
    for path, text in ((first, b'built on VM A'), (second, b'built on VM B')):
        path.parent.mkdir()
        path.write_bytes(text)

    one = store.publish_product(first, tmp_path / 'key', 'binary')
    two = store.publish_product(second, tmp_path / 'key', 'binary')
    local, digest = store.fetch(two, tmp_path / 'staging')

    assert one == two
    assert local.read_bytes() == b'built on VM A'
    assert digest == workspace.sha256(first)
    assert sorted(path.name for path in (tmp_path / 'key').iterdir()) == ['binary']


def test_a_verified_local_copy_is_not_read_from_the_builds_folder_again(tmp_path: pathlib.Path) -> None:
    """After a restart the staged copy is reused when its hash matches; the published file is not read."""
    source = tmp_path / 'the'
    source.write_bytes(b'binary')
    published = store.publish_product(source, tmp_path / 'key', 'binary')
    store.fetch(published, tmp_path / 'staging')
    published.chmod(0)

    try:
        local, digest = store.fetch(published, tmp_path / 'staging')
    finally:
        published.chmod(0o644)

    assert local.read_bytes() == b'binary'
    assert digest == workspace.sha256(source)


@pytest.mark.skipif(hasattr(os, 'geteuid') and os.geteuid() == 0, reason='root reads a file without permissions')
def test_an_unreadable_product_is_a_product_error(tmp_path: pathlib.Path) -> None:
    """A read error on the builds folder (a Drive hiccup) is the one error setup turns into one line."""
    source = tmp_path / 'the'
    source.write_bytes(b'binary')
    published = store.publish_product(source, tmp_path / 'key', 'binary')
    published.chmod(0)

    try:
        with pytest.raises(store.ProductError, match='could not read'):
            store.fetch(published, tmp_path / 'staging')
    finally:
        published.chmod(0o644)


def test_stale_temporary_writes_are_swept_and_fresh_ones_kept(tmp_path: pathlib.Path) -> None:
    """A lost VM's half-written file or archive folder goes after a day; another VM's write in progress stays."""
    old_file = tmp_path / 'key' / '.the.abc.tmp'
    old_folder = tmp_path / 'warm' / 'the-x' / '.20260101T000000.tmp'
    fresh = tmp_path / 'key' / '.binary.def.tmp'
    old_file.parent.mkdir(parents=True)
    old_file.write_bytes(b'x' * 10)
    old_folder.mkdir(parents=True)
    (old_folder / 'target.tar.zst').write_bytes(b'y' * 20)
    fresh.mkdir()
    day_ago = time.time() - store.STALE_SECONDS - 60
    for path in (old_file, old_folder):
        os.utime(path, (day_ago, day_ago))

    freed = store.sweep(tmp_path)

    assert freed == 30
    assert not old_file.exists()
    assert not old_folder.exists()
    assert fresh.exists()


def test_a_miss_builds_once_and_publishes_to_the_own_folder(tmp_path: pathlib.Path) -> None:
    """The first call builds both products and publishes them; the second finds them and builds nothing."""
    builder = FakeBuilder()
    request = _request(tmp_path)

    first = products.ensure(request, builder)
    second = products.ensure(request, builder)

    assert builder.calls == [frozenset({'wheel', 'binary'})]
    assert first.sources == {'wheel': 'built', 'binary': 'built'}
    assert second.sources == {'wheel': 'own', 'binary': 'own'}
    assert second.digests == first.digests
    assert (tmp_path / 'own' / request.key.id / 'key.json').is_file()
    assert second.binary is not None
    assert second.binary.stat().st_mode & 0o111


def test_each_build_writes_into_an_output_folder_of_its_own_removed_after(tmp_path: pathlib.Path) -> None:
    """Two builds of one key never share maturin's output folder, so neither publishes a file the other rewrites."""
    outs: list[pathlib.Path] = []

    class Recording(FakeBuilder):
        """Records each job's output folder."""

        def build(self, job: products.Job, names: frozenset[str], done: Callable[[str, pathlib.Path], None]) -> None:
            """Note the output folder, then build as the fake does."""
            outs.append(job.out)
            super().build(job, names, done)

    products.ensure(_request(tmp_path, own=tmp_path / 'own-a'), Recording())
    made = products.ensure(_request(tmp_path, own=tmp_path / 'own-b'), Recording())

    first, second = outs
    assert first != second
    assert first.parent == second.parent == tmp_path / 'staging'
    assert not first.exists()
    assert not second.exists()
    assert made.wheel is not None
    assert made.wheel.read_bytes() == b"wheel built from ('cuda',)"


def test_a_product_in_the_own_folder_is_used_and_only_the_missing_one_is_built(tmp_path: pathlib.Path) -> None:
    """A product already published in the own folder is used; only what it lacks is built."""
    request = _request(tmp_path)
    wheel = tmp_path / 'thought_embeddings-0.1.0-cp314-cp314-linux_x86_64.whl'
    wheel.write_bytes(b'published wheel')
    store.publish_product(wheel, tmp_path / 'own' / request.key.id, 'wheel')
    builder = FakeBuilder()

    made = products.ensure(request, builder)

    assert builder.calls == [frozenset({'binary'})]
    assert made.sources == {'wheel': 'own', 'binary': 'built'}
    assert made.wheel is not None
    assert made.wheel.read_bytes() == b'published wheel'


def test_a_bad_own_copy_falls_through_to_a_build(tmp_path: pathlib.Path) -> None:
    """A corrupted product in the own folder is reported and rebuilt, never installed."""
    request = _request(tmp_path, names=frozenset({'binary'}))
    products.ensure(request, FakeBuilder())
    (tmp_path / 'own' / request.key.id / 'binary' / 'the').write_bytes(b'corrupted')
    (tmp_path / 'staging' / 'the').unlink()
    builder = FakeBuilder()

    made = products.ensure(request, builder)

    assert builder.calls == [frozenset({'binary'})]
    assert made.sources == {'binary': 'built'}


PACK = """
import pathlib, sys, time, zipfile
target, out, mark = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
library = target / 'release' / 'libthe.so'
library.parent.mkdir(parents=True, exist_ok=True)
library.write_text(mark)
time.sleep(0.5)
out.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(out / 'thought_embeddings-0.1.0-cp314-cp314-linux_x86_64.whl', 'w') as wheel:
    wheel.write(library, 'the/libthe.so')
"""
"""A stand-in maturin: compiles the library into the shared target, then packs it after a pause."""


def test_two_builds_of_different_keys_on_one_target_both_publish_their_own_wheel(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two sessions share the target: the target lock queues the builds, so no wheel packs the other's library."""
    monkeypatch.setattr(build, 'ensure_rust', lambda root, *, install: tmp_path / 'cargo-bin')
    monkeypatch.setattr(env, 'uv', list)
    monkeypatch.setattr(
        build,
        'wheel_command',
        lambda job, uv: [sys.executable, '-c', PACK, str(job.target), str(job.out), job.features[0]],
    )
    (tmp_path / 'root').mkdir()
    made: dict[str, products.Products] = {}

    def session(feature: str) -> None:
        key = products.key('0' * 64, (feature,), FACTS, '1.99.1', cuda=CUDA_13)
        request = _request(tmp_path, key=key, names=frozenset({'wheel'}), staging=tmp_path / 'staging' / feature)
        made[feature] = products.ensure(request)

    threads = [threading.Thread(target=session, args=(feature,)) for feature in ('cuda', 'metal')]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert sorted(made) == ['cuda', 'metal']
    for feature, products_made in made.items():
        assert products_made.wheel is not None
        with zipfile.ZipFile(products_made.wheel) as wheel:
            assert wheel.read('the/libthe.so') == feature.encode()
    assert 'waiting for another build in target/target to finish' in capsys.readouterr().out


def test_the_build_commands_share_one_target_and_profile(tmp_path: pathlib.Path) -> None:
    """Both build steps get one target folder and profile; the binary step names the wheel's package too."""
    job = products.Job(
        root=tmp_path,
        features=('cuda',),
        python=pathlib.Path('/env/bin/python'),
        target=tmp_path / 'target',
        out=tmp_path / 'out',
        cuda=CUDA_13,
        install_rust=False,
        family=None,
        manifest={},
    )

    variables = products.build.environment(job, tmp_path / 'cargo-bin')
    wheel = products.build.wheel_command(job, ['uv'])
    binary = products.build.binary_command(job, with_wheel=True)

    assert variables['CARGO_TARGET_DIR'] == str(tmp_path / 'target')
    assert variables['CARGO_TERM_COLOR'] == 'never'
    assert variables['CUDARC_CUDA_VERSION'] == '13000'
    assert variables['PYO3_PYTHON'] == '/env/bin/python'
    assert {name: variables[name] for name in products.PROFILE_ENV} == products.PROFILE_ENV
    assert wheel[:5] == ['uv', 'tool', 'run', '--from', f'maturin=={products.MATURIN_VERSION}']
    assert wheel[wheel.index('-i') + 1] == '/env/bin/python'
    assert '--locked' in wheel
    assert binary == ['cargo', 'build', '--release', '--locked', '-p', 'the-cli', '-p', 'the-py', '--features', 'cuda']


def test_a_cuda_build_without_a_toolkit_version_is_refused(tmp_path: pathlib.Path) -> None:
    """Left alone cudarc would fall back to its newest version silently; the build stops instead."""
    job = products.Job(tmp_path, ('cuda',), pathlib.Path('python'), tmp_path, tmp_path, None, False, None, {})

    with pytest.raises(products.BuildError, match='THE_NB_CUDA_VERSION'):
        products.build.environment(job, tmp_path)


def test_the_profile_name_is_written_from_the_profile() -> None:
    """The profile the key names is the one the environment sets: the two cannot drift apart."""
    assert products.PROFILE_NAME == 'release:codegen-units=1:debug=0:lto=off'


def _key_folder(own: pathlib.Path, name: str, used: float) -> pathlib.Path:
    folder = own / name
    folder.mkdir(parents=True)
    (folder / 'binary').mkdir()
    (folder / 'binary' / 'the').write_bytes(b'x' * 100)
    (folder / products.USED).write_text('', encoding='utf-8')
    os.utime(folder / products.USED, (used, used))

    return folder


def test_an_own_folder_keeps_the_keys_used_last_and_never_a_recent_one(tmp_path: pathlib.Path) -> None:
    """Past three keys the oldest go, with their bytes counted; the current key, a recent one and `warm/` stay."""
    own = tmp_path / 'own'
    old = time.time() - products.RECENT_SECONDS - 3600
    names = [f'{index:032x}' for index in range(6)]
    for index, name in enumerate(names):
        _key_folder(own, name, old + index)

    recent = _key_folder(own, 'f' * 32, time.time() - 60)
    (own / 'warm' / 'the-1').mkdir(parents=True)

    freed = products.prune_keys(own, names[0])

    kept = sorted(path.name for path in own.iterdir())
    assert kept == sorted([names[0], names[4], names[5], recent.name, 'warm'])
    assert freed == 3 * 100
