"""Products: a published wheel whose checksum matches but whose members do not read is refused and replaced."""

import pathlib
import zipfile

import pytest
from the_colab.products import store

WHEEL = 'thought_embeddings-0.1.0-cp314-cp314-linux_x86_64.whl'
"""The wheel's file name, as maturin writes it."""


def _wheel(path: pathlib.Path, payload: bytes, *, broken: bool = False) -> pathlib.Path:
    """A wheel holding one library member; `broken` zeroes the member's stored bytes, as a raced packing leaves them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('thought_embeddings/_native.so', payload)

    if broken:
        data = bytearray(path.read_bytes())
        start = data.index(b'_native.so') + len(b'_native.so')
        data[start : start + 16] = bytes(16)
        path.write_bytes(bytes(data))

    return path


def test_a_wheel_with_a_member_that_does_not_read_is_not_whole(tmp_path: pathlib.Path) -> None:
    """The archive check reads every member; a binary or a file that is no archive is not judged."""
    good = _wheel(tmp_path / 'good' / WHEEL, b'library' * 1000)
    bad = _wheel(tmp_path / 'bad' / WHEEL, b'library' * 1000, broken=True)
    binary = tmp_path / 'the'
    binary.write_bytes(b'\x7fELF')

    assert store.whole(good)
    assert not store.whole(bad)
    assert store.whole(binary)


def test_a_broken_published_wheel_is_refused_and_its_copy_removed(tmp_path: pathlib.Path) -> None:
    """Its sidecar matches, so only the archive check catches it; the session then builds instead of installing."""
    published = store.publish_product(
        _wheel(tmp_path / 'src' / WHEEL, b'x' * 5000, broken=True), tmp_path / 'key', 'wheel'
    )

    with pytest.raises(store.ProductError, match='does not read as a wheel'):
        store.fetch(published, tmp_path / 'staging')

    assert not (tmp_path / 'staging' / WHEEL).exists()


def test_a_new_build_replaces_a_broken_published_wheel_and_keeps_it_aside(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The first writer wins only with a whole wheel; a broken one is set aside (never deleted) and ours is used."""
    store.publish_product(_wheel(tmp_path / 'a' / WHEEL, b'x' * 5000, broken=True), tmp_path / 'key', 'wheel')

    published = store.publish_product(_wheel(tmp_path / 'b' / WHEEL, b'y' * 5000), tmp_path / 'key', 'wheel')
    local, _ = store.fetch(published, tmp_path / 'staging')

    assert store.whole(local)
    assert 'set aside as .wheel.broken-' in capsys.readouterr().out
    assert sorted(path.name.split('-')[0] for path in (tmp_path / 'key').iterdir()) == ['.wheel.broken', 'wheel']


def test_a_whole_published_wheel_still_wins_over_a_later_writer(tmp_path: pathlib.Path) -> None:
    """Two writers of one key with whole wheels: the first folder stays, as before."""
    first = store.publish_product(_wheel(tmp_path / 'a' / WHEEL, b'first' * 1000), tmp_path / 'key', 'wheel')
    second = store.publish_product(_wheel(tmp_path / 'b' / WHEEL, b'second' * 1000), tmp_path / 'key', 'wheel')

    assert first == second
    with zipfile.ZipFile(second) as archive:
        assert archive.read('thought_embeddings/_native.so') == b'first' * 1000
