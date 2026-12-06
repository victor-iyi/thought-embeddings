"""Tests for `the.dash`: a served dashboard answers and stops, and a snapshot is one file.

The kit a notebook draws score bars with is the dashboard's own, byte for byte.
"""

import asyncio
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Final

import pytest
from conftest import inside

import the

ASSETS: Final[Path] = Path(__file__).resolve().parents[4] / 'crates' / 'the-dash' / 'assets'
"""The dashboard's assets, which the extension embeds."""


# Straight to the server: the tests' refusing proxy would answer every request through `HTTP_PROXY` itself.
DIRECT: Final = urllib.request.build_opener(urllib.request.ProxyHandler({}))
"""An opener that uses no proxy."""


def test_a_served_dashboard_answers_and_stops(store: the.Store) -> None:
    """`serve(port=0)` binds a free port and answers; after `stop` nothing answers, and a second stop does nothing."""
    served = the.dash.serve(store, port=0)

    assert served.running
    assert served.url.startswith('http://127.0.0.1:')

    with DIRECT.open(served.url, timeout=30) as page:
        assert page.status == 200
        assert b'<html' in page.read().lower()

    served.stop()

    assert not served.running

    with pytest.raises(urllib.error.URLError):
        DIRECT.open(served.url, timeout=5)

    served.stop()


def test_every_device_the_host_lists_carries_the_tuning_state_of_its_build(store: the.Store) -> None:
    """Each device in `/api/meta` has the build's tuning state, the same for all of them, since one folder holds it."""
    body = {}

    with the.dash.serve(store, port=0) as served:
        with DIRECT.open(served.url.rstrip('/') + '/api/meta', timeout=30) as answer:
            body = json.load(answer)

    devices = body['host']['devices']

    assert devices, 'the Flex backend is always built'

    for device in devices:
        tuning = device['tuning']

        assert isinstance(tuning['files'], int)
        assert isinstance(tuning['bytes'], int)
        assert tuning['folder']
        assert len(tuning['digest']) == 64
        assert tuning == devices[0]['tuning']


def test_every_part_the_host_lists_carries_the_capabilities_it_needs_under_the_name_the_page_reads(
    store: the.Store,
) -> None:
    """Each part in `/api/meta` is `name`, `version`, `fields`, `needs`, and `needs` is the library's `requires`."""
    body = {}

    with the.dash.serve(store, port=0) as served:
        with DIRECT.open(served.url.rstrip('/') + '/api/meta', timeout=30) as answer:
            body = json.load(answer)

    library = {(part.slot, part.kind): part for part in the.train.parts()}
    listed = [(slot['slot'], part) for slot in body['host']['parts']['slots'] for part in slot['parts']]

    assert len(listed) == len(library)
    assert any(part.requires for part in library.values()), 'some part needs a capability'

    for slot, part in listed:
        info = library[slot, part['name']]

        assert set(part) == {'name', 'version', 'fields', 'needs'}
        assert tuple(part['needs']) == info.requires
        assert part['version'] == info.version

        for field, written in zip(info.fields, part['fields'], strict=True):
            assert written['name'] == field.name
            assert ('default' in written) == bool(field.default)


def test_a_dashboard_is_a_context_manager_that_stops_on_exit(store: the.Store) -> None:
    """Leaving the `with` block stops the server, whether the block ends or raises."""
    with the.dash.serve(store, port=0) as served:
        assert served.running

    assert not served.running

    with pytest.raises(RuntimeError, match='inside'), the.dash.serve(store, port=0) as raised:
        raise RuntimeError('inside')

    assert not raised.running


def test_a_bad_address_is_refused_before_anything_binds(store: the.Store) -> None:
    """A bind that is not an IP address is a `ValueError`; options are keyword-only."""
    with pytest.raises(ValueError, match='not an IP address'):
        the.dash.serve(store, bind='nowhere', port=0)

    with pytest.raises(TypeError):
        the.dash.serve(store, '127.0.0.1')  # type: ignore[misc]


def test_an_awaited_serve_gives_a_running_dashboard(store: the.Store) -> None:
    """`the.aio.dash.serve` gives what `serve` gives: a dashboard that answers until it is stopped."""

    async def served() -> the.dash.Dashboard:
        return await the.aio.dash.serve(store, port=0)

    dashboard = asyncio.run(served())

    try:
        assert dashboard.running

        with DIRECT.open(dashboard.url.rstrip('/') + '/api/meta', timeout=30) as answer:
            assert answer.status == 200
    finally:
        dashboard.stop()

    assert not dashboard.running


def test_a_serve_given_a_fired_cancel_starts_nothing(store: the.Store) -> None:
    """A `cancel` fired before the call stops both forms with the store's cancellation, and nothing is served."""
    fired = the.Cancel()
    fired.cancel()

    with pytest.raises(the.StoreError, match='cancel'):
        the.dash.serve(store, port=0, cancel=fired)

    async def awaited() -> the.dash.Dashboard:
        return await the.aio.dash.serve(store, port=0, cancel=fired)

    with pytest.raises(the.StoreError, match='cancel'):
        asyncio.run(awaited())


def test_a_snapshot_of_a_run_is_one_html_file_kept_in_the_store(demo: the.DemoWorkspace, tmp_path: Path) -> None:
    """A snapshot writes one page holding the run's answers, and a second of the same answers is the stored file."""
    store = the.Store(demo.store)

    with inside(demo):
        plan = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=['S1'], seeds=[1])
        run = the.train.run(store, plan[0], device='flex')

    first = the.dash.snapshot(store, tmp_path / 'first.html', runs=[run.key])
    second = the.dash.snapshot(store, tmp_path / 'second.html', runs=[run.key[:12]])

    assert first == tmp_path / 'first.html'
    assert first.read_text().lstrip().lower().startswith('<!doctype html')
    assert second.read_bytes() == first.read_bytes()

    with pytest.raises(ValueError, match='not both'):
        the.dash.snapshot(store, tmp_path / 'both.html', plan=plan.key, runs=[run.key])

    with pytest.raises(the.dash.DashError):
        the.dash.snapshot(store, tmp_path / 'none.html', runs=['nothing-here'])


def test_a_dashboard_served_from_python_reads_the_workspaces_catalogue(demo: the.DemoWorkspace) -> None:
    """The launch forms offer the experiments of the store's workspace, as under the `the` binary."""
    with the.dash.serve(the.Store(demo.store), port=0) as served:
        with DIRECT.open(f'{served.url}api/ops/options?parts=experiments', timeout=30) as answer:
            options = json.load(answer)

        assert options['errors'] == []
        assert 'demo' in [experiment['name'] for experiment in options['experiments']]


def test_the_notebook_kit_is_the_dashboards_own_score_bar() -> None:
    """The modules a notebook draws with are the dashboard's files, and the stylesheet scopes its tokens to its box."""
    kit = the._native.dash._kit()
    modules, css = kit['modules'], kit['css']

    assert set(kit) == the.dash.KitRecord.__required_keys__

    assert list(modules) == ['dom.js', 'words.js', 'chips.js', 'scorebar.js']

    for name, source in modules.items():
        assert source == (ASSETS / 'parts' / name).read_text(), name

    assert ':root' not in css
    assert '.the-kit {' in css
