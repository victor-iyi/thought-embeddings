"""`models/candidates.toml`: it parses, follows the registry's schema and collides with nothing in the registry."""

import pathlib
import re
import tomllib
from typing import Final

import pytest

NOTEBOOKS: Final = pathlib.Path(__file__).resolve().parents[1]
CANDIDATES: Final = NOTEBOOKS / 'models' / 'candidates.toml'
REGISTRY: Final = NOTEBOOKS.parent / 'models' / 'registry.toml'

REQUIRED: Final = (
    'name',
    'status',
    'role',
    'family',
    'endpoint',
    'repo',
    'revision',
    'license',
    'license_class',
    'gated',
    'languages',
    'dim',
    'pooling',
    'file',
)
"""Fields every candidate carries."""

ROLES: Final = {'text-encoder', 'static-embedding', 'tokenizer', 'language-model'}
FAMILIES: Final = {'bert', 'xlm-roberta', 'static'}
LICENSE_CLASSES: Final = {'permissive', 'share_alike', 'non_commercial', 'unknown'}
POOLING_KINDS: Final = {'masked_mean', 'cls'}


@pytest.fixture(scope='module')
def candidates() -> list[dict]:
    return tomllib.loads(CANDIDATES.read_text(encoding='utf-8'))['model']


@pytest.fixture(scope='module')
def registry() -> list[dict]:
    return tomllib.loads(REGISTRY.read_text(encoding='utf-8'))['model']


def test_the_file_parses_with_the_registry_schema_version(candidates: list[dict]) -> None:
    document = tomllib.loads(CANDIDATES.read_text(encoding='utf-8'))

    assert document['schema'] == tomllib.loads(REGISTRY.read_text(encoding='utf-8'))['schema']
    assert len(candidates) >= 1


def test_every_entry_has_every_required_field(candidates: list[dict]) -> None:
    for entry in candidates:
        assert not [field for field in REQUIRED if field not in entry], entry['name']


def test_every_revision_is_a_forty_hex_commit(candidates: list[dict]) -> None:
    for entry in candidates:
        assert re.fullmatch(r'[0-9a-f]{40}', entry['revision']), entry['name']


def test_every_entry_is_a_candidate_with_unpinned_checksums_and_real_sizes(candidates: list[dict]) -> None:
    for entry in candidates:
        assert entry['status'] == 'candidate', entry['name']
        assert entry['file'], entry['name']
        for file in entry['file']:
            assert file['sha256'] == '', (entry['name'], file['path'])
            assert file['bytes'] > 0, (entry['name'], file['path'])
            assert file['path'], entry['name']


def test_every_entry_lists_the_weights_and_the_tokenizer(candidates: list[dict]) -> None:
    for entry in candidates:
        paths = {file['path'] for file in entry['file']}
        assert 'model.safetensors' in paths, entry['name']
        assert 'tokenizer.json' in paths, entry['name']


def test_every_entry_states_a_licence_in_the_registrys_vocabulary(candidates: list[dict]) -> None:
    for entry in candidates:
        assert entry['license'].strip(), entry['name']
        assert entry['license_class'] in LICENSE_CLASSES, entry['name']
        assert isinstance(entry['gated'], bool), entry['name']


def test_fields_stay_inside_the_registrys_vocabulary(candidates: list[dict]) -> None:
    for entry in candidates:
        assert entry['role'] in ROLES, entry['name']
        assert entry['family'] in FAMILIES, entry['name']
        assert entry['pooling']['kind'] in POOLING_KINDS, entry['name']
        assert isinstance(entry['pooling']['normalize'], bool), entry['name']
        assert entry['dim'] > 0, entry['name']
        assert entry['endpoint'].startswith('https://'), entry['name']


def test_a_prefix_use_names_a_prefix_that_exists(candidates: list[dict]) -> None:
    for entry in candidates:
        if 'use_prefix' in entry:
            assert entry['use_prefix'] in entry['prefixes'], entry['name']


def test_no_candidate_name_repeats_or_collides_with_the_workspace_registry(
    candidates: list[dict], registry: list[dict]
) -> None:
    names = [entry['name'] for entry in candidates]

    assert len(set(names)) == len(names)
    assert not set(names) & {entry['name'] for entry in registry}


def test_no_candidate_repeats_a_repository_and_revision_of_the_registry_or_itself(
    candidates: list[dict], registry: list[dict]
) -> None:
    pairs = [(entry['repo'], entry['revision']) for entry in candidates]

    assert len(set(pairs)) == len(pairs)
    assert not set(pairs) & {(entry['repo'], entry['revision']) for entry in registry}


def test_the_header_says_what_the_file_is_and_names_no_path_under_res_and_no_report() -> None:
    text = CANDIDATES.read_text(encoding='utf-8')
    header = text.split('schema =', 1)[0]

    assert 'single place a recipe resolves a model name' in header
    assert 'overlay' in header
    assert 'res/' not in text
    assert 'REPORT' not in text
    assert 'docs/' not in text
