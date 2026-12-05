"""Which cells of a Rust notebook go to the Rust kernel, and which stay on the runtime's Python."""

import pytest
from the_colab import rust
from the_colab.bridge import ChildKernel


@pytest.mark.parametrize(
    'cell',
    [
        ['let x = 1;\n'],
        ['use the_notebook as nb;\n', '\n', 'let book = nb::must(nb::open());\n'],
        ['#[derive(Debug)]\n', 'struct Point {\n', '  x: i32,\n', '}\n'],
        ['// a comment, then Rust\n', 'x + 1\n'],
        ['# a comment, then Rust\n', 'x + 1\n'],
    ],
)
def test_a_rust_cell_goes_to_the_rust_kernel(cell: list[str]) -> None:
    assert rust.route(cell, True) == [f'{rust.MAGIC}\n', *cell]


@pytest.mark.parametrize(
    'cell',
    [
        ['!ls\n'],
        ['%%time\n', 'let x = 1;\n'],
        ['# the:rust-setup - the workspace\n', '# On Colab: clone it.\n', '!git clone x\n'],
        ['# the:rust-setup - the Rust kernel\n', '!bash setup.sh --install\n', '%run attach.py\n'],
        [],
        ['\n', '   \n'],
    ],
)
def test_a_cell_of_shell_lines_magics_and_comments_stays_on_the_host(cell: list[str]) -> None:
    assert rust.route(cell, True) == cell


def test_a_front_ends_own_silent_request_stays_on_the_host() -> None:
    assert rust.route(['let x = 1;\n'], False) == ['let x = 1;\n']


def test_an_unreadable_request_counts_as_a_user_cell() -> None:
    assert rust.route(['let x = 1;\n'], None) == [f'{rust.MAGIC}\n', 'let x = 1;\n']


def test_the_rust_child_is_no_ipykernel_so_it_runs_no_python_at_start() -> None:
    child = ChildKernel('rust', ['bash', 'launch.sh', '{connection_file}'], interrupt_mode='message')

    assert not child._isolated
    assert child.interrupt_mode == 'message'
