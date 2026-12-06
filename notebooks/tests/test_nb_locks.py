"""Tests for `nbtools.locks`: the semver-line rule, and the closure check over the facade's closure."""

import os
import re
import tomllib
from pathlib import Path

import pytest
from nbtools import locks
from nbtools.locks import CRATES_IO

ROOT_LOCK = Path(__file__).resolve().parents[2] / 'Cargo.lock'
HELPER_LOCK = ROOT_LOCK.parent / locks.HELPER_LOCK
# One vector of lock texts and the verdict each must get.
VECTOR = ROOT_LOCK.parent / 'notebooks' / 'tests' / 'fixtures' / 'locks'
CASES = tomllib.loads((VECTOR / 'expected.toml').read_text(encoding='utf-8'))


def _lock(path: Path, packages: list[tuple[str, str]]) -> Path:
    """A lock holding `packages`, beside an empty closure list so only the semver-line rule speaks."""
    blocks = [f'[[package]]\nname = "{name}"\nversion = "{version}"\n' for name, version in packages]
    path.write_text('version = 4\n\n' + '\n'.join(blocks), encoding='utf-8')
    (path.parent / locks.CLOSURES).write_text('[closure.the]\nlist = []\n', encoding='utf-8')

    return path


def _mismatches(root_lock: Path, other_lock: Path) -> list[str]:
    return list(locks.compare(root_lock, other_lock).mismatches)


def _versions(lock: Path) -> dict[str, frozenset[str]]:
    """Every package name in `lock` with the set of versions it locks."""
    found: dict[str, set[str]] = {}
    for name, version in locks.packages(lock):
        found.setdefault(name, set()).add(version)

    return {name: frozenset(versions) for name, versions in found.items()}


def _prefixes(lines: tuple[str, ...]) -> list[str]:
    return sorted({line.split(':', 1)[0] for line in lines})


def _block(text: str, name: str, version: str) -> str:
    pattern = (
        rf'\[\[package\]\]\nname = "{re.escape(name)}"\nversion = "{re.escape(version)}"\n.*?(?=\n\[\[package\]\]|\Z)'
    )
    found = re.search(pattern, text, re.S)
    assert found, (name, version)

    return found.group(0)


def _real_variant(tmp_path: Path, text: str) -> Path:
    """A copy of the real root lock changed to `text`, beside the real closure list."""
    (tmp_path / locks.CLOSURES).write_bytes((ROOT_LOCK.parent / locks.CLOSURES).read_bytes())
    (tmp_path / 'root.lock').write_bytes(ROOT_LOCK.read_bytes())
    path = tmp_path / 'other.lock'
    path.write_text(text, encoding='utf-8')

    return path


def _registry_member(text: str) -> tuple[str, str, str]:
    """A registry member of the real closure with a checksum: its name, version and `[[package]]` table."""
    for item in locks.closure(ROOT_LOCK) or []:
        name, _, version = item.partition(' ')
        if version:
            block = _block(text, name, version)
            if 'checksum = ' in block:
                return name, version, block

    raise AssertionError('the closure has no registry member')


@pytest.mark.parametrize('name', sorted(CASES))
def test_the_shared_vector(name):
    case = CASES[name]

    found = locks.compare(VECTOR / 'root.lock', VECTOR / f'{name}.lock')

    assert _prefixes(found.mismatches) == sorted({*case['closure'], *case['drift']})
    assert _prefixes(found.notes) == case['notes']


def test_every_lock_of_the_vector_has_its_case():
    names = {path.stem for path in VECTOR.glob('*.lock')} - {'root', 'closures'}

    assert names == set(CASES)


def test_compare_runs_both_checks():
    root = VECTOR / 'root.lock'

    assert _mismatches(root, VECTOR / 'same-line.lock')
    assert _mismatches(root, VECTOR / 'edge-swap.lock')


def test_a_root_lock_without_a_closure_list_is_a_mismatch_not_a_pass(tmp_path):
    root = tmp_path / 'Cargo.lock'
    root.write_bytes((VECTOR / 'root.lock').read_bytes())

    found = _mismatches(root, root)

    assert len(found) == 1
    assert found[0].startswith('closures.lock: no [closure.the] list')


def test_identical_locks_have_no_mismatch():
    found = locks.compare(ROOT_LOCK, ROOT_LOCK)

    assert found.mismatches == ()
    assert found.notes == ()


def test_the_committed_helper_lock_passes_both_checks_and_its_extra_edges_are_notes():
    found = locks.compare(ROOT_LOCK, HELPER_LOCK)

    assert found.mismatches == ()
    assert all(': gains ' in note or ': drops ' in note for note in found.notes)


def test_a_closure_member_from_another_source_in_the_real_lock_is_caught(tmp_path):
    text = ROOT_LOCK.read_text(encoding='utf-8')
    name, version, block = _registry_member(text)
    moved = re.sub(r'source = "[^"]+"\nchecksum = "[^"]+"\n', 'source = "git+https://example.invalid/x#0"\n', block)
    other = _real_variant(tmp_path, text.replace(block, moved))

    found = _mismatches(tmp_path / 'root.lock', other)

    assert f'{name} {version}: source git+https://example.invalid/x#0, the root lock has {CRATES_IO}' in found


def test_a_closure_member_with_another_checksum_in_the_real_lock_is_caught(tmp_path):
    text = ROOT_LOCK.read_text(encoding='utf-8')
    name, version, block = _registry_member(text)
    changed = re.sub(r'checksum = "[0-9a-f]+"', 'checksum = "' + '0' * 64 + '"', block)
    other = _real_variant(tmp_path, text.replace(block, changed))

    found = _mismatches(tmp_path / 'root.lock', other)

    assert found == [f'{name} {version}: checksum 000000000000, the root lock has {_short_checksum(block)}']


def _short_checksum(block: str) -> str:
    found = re.search(r'checksum = "([0-9a-f]+)"', block)
    assert found

    return found.group(1)[:12]


def test_a_closure_edge_swapped_to_another_held_version_in_the_real_lock_is_caught(tmp_path):
    text = ROOT_LOCK.read_text(encoding='utf-8')
    held = _versions(ROOT_LOCK)
    for item in locks.closure(ROOT_LOCK) or []:
        name, _, version = item.partition(' ')
        if not version:
            continue

        block = _block(text, name, version)
        for edge in re.findall(r'^ "([^" ]+) ([^" ]+)",$', block, re.M):
            others = sorted(held[edge[0]] - {edge[1]})
            if others:
                swapped = block.replace(f' "{edge[0]} {edge[1]}",', f' "{edge[0]} {others[0]}",')
                other = _real_variant(tmp_path, text.replace(block, swapped))

                found = _mismatches(tmp_path / 'root.lock', other)

                assert found == [
                    f'{name} {version}: its {edge[0]} is {edge[0]} {others[0]}, the root lock has {edge[0]} {edge[1]}'
                ]
                return

    pytest.skip('no closure member depends on a name the root lock holds at two versions')


def test_a_package_only_one_lock_has_is_not_a_mismatch(tmp_path):
    root = _lock(tmp_path / 'root.lock', [('serde', '1.0.0')])
    other = _lock(tmp_path / 'other.lock', [('serde', '1.0.0'), ('polars', '0.55.2')])

    found = _mismatches(root, other)

    assert found == []


def test_a_shared_package_moved_within_its_semver_line_is_reported(tmp_path):
    root = _lock(tmp_path / 'root.lock', [('rand', '0.10.3'), ('regex', '1.13.1')])
    other = _lock(tmp_path / 'other.lock', [('rand', '0.10.4'), ('regex', '1.13.1')])

    found = _mismatches(root, other)

    assert found == ['rand 0.10.4: the root lock has 0.10.3']


def test_a_second_semver_line_and_a_pruned_root_version_are_not_mismatches(tmp_path):
    root = _lock(tmp_path / 'root.lock', [('hashbrown', '0.15.0'), ('hashbrown', '0.16.1'), ('nix', '0.31.3')])
    other = _lock(tmp_path / 'other.lock', [('hashbrown', '0.16.1'), ('hashbrown', '0.12.3')])

    found = _mismatches(root, other)

    assert found == []


# The same vector as the helper crate's own drift test, so the two implementations agree.
def test_the_vector_shared_with_the_helper_crate_reports_only_the_drifted_patch(tmp_path):
    root = _lock(tmp_path / 'root.lock', [('hashbrown', '0.15.5'), ('indexmap', '2.14.2'), ('serde', '1.0.229')])
    other = _lock(
        tmp_path / 'other.lock',
        [('hashbrown', '0.15.6'), ('hashbrown', '0.12.3'), ('indexmap', '1.9.3'), ('indexmap', '2.14.2'),
         ('polars', '0.55.2')],
    )  # fmt: skip

    found = _mismatches(root, other)

    assert found == ['hashbrown 0.15.6: the root lock has 0.15.5']


def test_semver_lines_follow_cargo():
    assert [locks.line_of(version) for version in ('2.0.0+x', '0.11.2+zstd.1.5.2', '0.0.4', '1.0.0-rc.1')] == [
        '2',
        '0.11',
        '0.0.4',
        '1',
    ]


def test_one_changed_version_in_the_real_root_lock_is_caught_by_both_checks(tmp_path):
    text = ROOT_LOCK.read_text(encoding='utf-8')
    marker = '\nname = "serde"\nversion = "'
    start = text.index(marker) + len(marker)
    version = text[start : text.index('"', start)]
    moved = version.rsplit('.', 1)[0] + '.9999'
    changed = _real_variant(tmp_path, text[:start] + moved + text[start + len(version) :])

    found = _mismatches(tmp_path / 'root.lock', changed)

    assert found[0] == f'serde {moved}: the root lock has {version}'
    assert f'serde {version}: a member of the closure that this lock does not hold' in found


@pytest.mark.skipif(not os.environ.get('THE_COLAB_OTHER_LOCK'), reason='THE_COLAB_OTHER_LOCK names a lock to compare')
def test_a_lock_resolved_on_its_own_differs_from_the_root_lock():
    other = Path(os.environ['THE_COLAB_OTHER_LOCK'])

    found = _mismatches(ROOT_LOCK, other)

    assert found
