"""The status strip: read from the crates' gates, run cards and the store's parity records, never from a claim."""

import contextlib
import pathlib

import numpy as np
import pytest

pytestmark = pytest.mark.needs_the

pytest.importorskip('the')

# After the skip: these import the package.
from the_notebook import status

import the

REFERENCE = pathlib.Path(__file__).resolve().parents[3] / 'crates' / 'the-text' / 'tests' / 'fixtures' / 'reference'
"""The tiny BERT's committed reference outputs, made with PyTorch."""

SENTS = (
    'how do brains read sentences?',
    'Café naïve résumé',
    'the quick brown fox jumps over the lazy dog and keeps running far away from here',
    'emoji 🍕',
)
"""The texts those outputs were made from."""

SDPA_F32 = 2.1457672119140625e-06
"""The reference's eager-against-SDPA difference, as the crate's own parity test states it."""

REVISION = '0' * 40
"""The tiny BERT's revision."""


def reference(path: pathlib.Path, *, scale: float = 1.0) -> pathlib.Path:
    """A parity reference for the tiny BERT from the committed outputs; `scale` doctors its pooled vectors."""

    def array(name: str) -> np.ndarray:
        return np.load(REFERENCE / f'bert_{name}.npy')

    ids, mask = array('b0_ids'), array('b0_mask')
    flat: list[int] = []
    offsets = [0]
    for row, real in zip(ids, mask, strict=True):
        flat.extend(int(token) for token, on in zip(row, real, strict=True) if on == 1)
        offsets.append(len(flat))

    arrays = {
        'texts': np.array(SENTS),
        'revision': np.array([REVISION]),
        'max_length': np.array([32], dtype=np.int64),
        'prefix_names': np.array(['query']),
        'prefix_values': np.array(['query: ']),
        'ids_query': np.array(flat, dtype=np.int64),
        'offsets_query': np.array(offsets, dtype=np.int64),
        'batch_offsets': np.array([0, 4, 5], dtype=np.int64),
        'batch_rows': np.array([0, 1, 2, 3, 1], dtype=np.int64),
        'sdpa_f32': np.array([SDPA_F32]),
    }
    for number, batch in ((0, 'b0'), (1, 'b3')):
        for part in ('ids', 'mask', 'hidden_f64', 'pooled_f64', 'hidden_f32', 'pooled_f32'):
            values = array(f'{batch}_{part}')
            arrays[f'b{number}_{part}'] = values * scale if part == 'pooled_f64' else values

    np.savez(path, **arrays)

    return path


@pytest.fixture(scope='module')
def demo(tmp_path_factory: pytest.TempPathFactory) -> the.DemoWorkspace:
    """A demo workspace whose store holds the tiny BERT."""
    return the.demo_workspace(tmp_path_factory.mktemp('status').resolve() / 'demo')


def card(device: str = 'flex:0', *, scratch: bool = False) -> dict[str, object]:
    """A run card's fields the strip reads."""
    return {
        'device': {'id': device},
        'text': {'name': 'tiny-bert', 'revision': REVISION, 'parity': None},
        'scratch': scratch,
    }


def test_the_strip_reads_the_systems_parity_record_passed_then_failed(
    demo: the.DemoWorkspace, tmp_path: pathlib.Path
) -> None:
    store = the.Store(demo.store)
    before = status.strip(cards=[card()], store=store, fixture=False)

    with contextlib.chdir(demo.root):
        good = the.models.parity(store, 'tiny-bert', reference(tmp_path / 'good.npz'))
        passed = status.strip(cards=[card()], store=store, fixture=False)
        bad = the.models.parity(store, 'tiny-bert', reference(tmp_path / 'bad.npz', scale=1.01))
    failed = status.strip(cards=[card()], store=store, fixture=False)

    assert (good.passed, bad.passed) == (True, False)
    assert [encoder.parity for encoder in (before, passed, failed) for encoder in encoder.encoders] == [
        'none',
        'passed',
        'failed',
    ]
    assert 'encoder parity: failed (tiny-bert)' in failed.marks()


def test_without_a_store_the_parity_is_not_looked_up_rather_than_none() -> None:
    strip = status.strip(cards=[card()], fixture=False)

    assert strip.encoders[0].parity == 'not looked up'


def test_every_card_counts_devices_scratch_and_first_runs() -> None:
    strip = status.strip(cards=[card('cuda:0', scratch=True), card('flex:0'), card('flex:0')], fixture=False)

    assert strip.devices == ('cuda:0', 'flex:0')
    assert strip.devices_checked is False
    assert strip.scratch
    assert 'device: cuda:0, first run (never checked by the reference tests); flex:0' in strip.marks()
    assert 'scratch: a recipe outside the catalogue' in strip.marks()


def test_a_checked_device_reads_first_and_the_fixture_mark_last() -> None:
    strip = status.strip(device='flex:0', fixture=True)

    assert strip.marks()[0] == 'device: flex:0'
    assert strip.devices_checked is True
    assert strip.marks()[-1] == 'fixture: synthetic data'


def test_a_strip_where_nothing_used_a_device_says_none_used_and_an_unresolved_one_says_unknown() -> None:
    idle = status.strip(fixture=False)
    unresolved = status.strip(device='auto', fixture=False)
    unnamed = status.strip(cards=[{'scratch': False}], fixture=False)

    assert idle.marks()[0] == 'device: none used'
    assert unresolved.marks()[0] == 'device: unknown'
    assert unnamed.marks()[0] == 'device: unknown'
    assert status.Status.from_dict(idle.to_dict()) == idle
    older = {key: value for key, value in unnamed.to_dict().items() if key != 'device_used'}
    assert status.Status.from_dict(older) == unnamed


def test_a_recorded_strip_reads_back_exactly_and_a_missing_field_is_an_error() -> None:
    strip = status.strip(cards=[card('cuda:0', scratch=True)], fixture=True)
    record = strip.to_dict()

    again = status.Status.from_dict(record)

    assert again == strip
    with pytest.raises(status.StatusError):
        status.Status.from_dict({key: value for key, value in record.items() if key != 'fixture'})
    with pytest.raises(status.StatusError):
        status.Status.from_dict(record | {'encoders': [{'name': 'x', 'revision': None, 'parity': 'maybe'}]})


def test_the_strip_renders_as_one_line_of_text_and_escaped_html() -> None:
    strip = status.strip(cards=[{'text': {'name': '<b>x</b>'}}], fixture=False)

    text, page = str(strip), strip._repr_html_()

    assert text.startswith('status | trainer:')
    assert '\n' not in text
    assert '&lt;b&gt;x&lt;/b&gt;' in page
    assert '<b>x</b>' not in page
    assert strip.to_dict()['marks'] == list(strip.marks())
