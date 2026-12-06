"""Tests for the bridge's routing rules: which cells stay on the host and which go to the child."""

import pytest
from the_colab.bridge import routing

ROUTED = ['%%the\n']


@pytest.mark.parametrize(
    'cell',
    [
        ['# the:bootstrap: find the workspace\n', 'import sys\n'],
        ['session = the_colab.setup(workspace="demo")\n'],
        ['import the_colab\n'],
        ['%%bash\n', 'ls\n'],
        ['%%sh\n', 'ls\n'],
        ['%%writefile notes.txt\n', 'hello\n'],
        ['%%html\n', '<b>x</b>\n'],
        ['%%javascript\n', 'console.log(1)\n'],
        ['%%markdown\n', '# x\n'],
        ['%bridge status\n'],
    ],
)
def test_host_cells_stay_on_the_host(cell):
    routed = routing.route(list(cell), 'routed', True)

    assert routed == cell


@pytest.mark.parametrize(
    'cell',
    [
        ['x = 1\n'],
        ['%%time\n', 'x = 1\n'],
        ['%%timeit\n', 'x = 1\n'],
        ['%%capture out\n', 'print(1)\n'],
        ['!ls\n', '%env A=1\n'],
        ['#@title Settings\n', 'n = 3 #@param {type:"integer"}\n'],
        ['from google.colab import drive\n'],
    ],
)
def test_every_other_user_cell_goes_to_the_child(cell):
    routed = routing.route(list(cell), 'routed', True)

    assert routed == [*ROUTED, *cell]


def test_host_magic_is_stripped_in_every_mode():
    for mode in ('off', 'routed', 'explicit', 'local'):
        assert routing.route(['%%host\n', 'print(1)\n'], mode, True) == ['print(1)\n']


def test_a_silent_or_history_free_request_passes_through_untouched():
    routed = routing.route(['x = 1\n'], 'routed', False)

    assert routed == ['x = 1\n']


def test_an_unreadable_request_counts_as_a_user_cell():
    routed = routing.route(['x = 1\n'], 'routed', None)

    assert routed == [*ROUTED, 'x = 1\n']


def test_explicit_mode_routes_only_cells_that_ask_for_it():
    plain = routing.route(['x = 1\n'], 'explicit', True)
    explicit = routing.route(['%%the\n', 'x = 1\n'], 'explicit', True)

    assert plain == ['x = 1\n']
    assert explicit == ['%%the\n', 'x = 1\n']


def test_local_mode_runs_the_cells_here_and_strips_the_route_magic():
    plain = routing.route(['x = 1\n'], 'local', True)
    explicit = routing.route(['%%the\n', 'x = 1\n'], 'local', True)

    assert plain == ['x = 1\n']
    assert explicit == ['x = 1\n']


def test_a_cell_already_behind_the_route_magic_is_not_routed_twice_and_a_host_cell_stays():
    marked = routing.route(['%%the\n', 'x = 1\n'], 'routed', True)
    host = routing.route(['import the_colab\n', 'the_colab.end()\n'], 'routed', True)

    assert marked == ['%%the\n', 'x = 1\n']
    assert host == ['import the_colab\n', 'the_colab.end()\n']


def test_blank_cells_are_left_alone():
    assert routing.route(['\n'], 'routed', True) == ['\n']
    assert routing.route([], 'routed', True) == []


class _Kernel:
    def __init__(self, parent: object) -> None:
        self.parent = parent

    def get_parent(self, channel: str = 'shell') -> object:
        return self.parent


class _Shell:
    def __init__(self, parent: object) -> None:
        self.kernel = _Kernel(parent)


def _request(silent: bool, store_history: bool) -> dict[str, object]:
    return {
        'header': {'msg_type': 'execute_request'},
        'content': {'code': 'x', 'silent': silent, 'store_history': store_history},
    }


@pytest.mark.parametrize(
    ('silent', 'store_history', 'expected'),
    [(False, True, True), (True, False, False), (False, False, False), (True, True, False)],
)
def test_the_kernel_request_decides_whether_a_cell_is_a_user_cell(silent, store_history, expected):
    shell = _Shell(_request(silent, store_history))

    found = routing.user_cell(shell)

    assert found is expected


def test_without_a_kernel_or_an_execute_request_the_answer_is_unknown():
    assert routing.user_cell(object()) is None
    assert routing.user_cell(_Shell({})) is None
    assert routing.user_cell(_Shell({'header': {'msg_type': 'complete_request'}, 'content': {}})) is None
