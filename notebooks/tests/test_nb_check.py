"""`nb.py check`: it passes a good notebook and names each violation of a deliberately broken one."""

import json
import pathlib
import sys
from collections.abc import Callable

import nb
import nbformat
import pytest
from nbtools import check, locks
from nbtools.cells import read_notebook

type NotebookFactory = Callable[..., pathlib.Path]


def findings(workspace: pathlib.Path, path: pathlib.Path) -> list[str]:
    """The finding lines `check` gives for one notebook of the temporary workspace."""
    return [str(finding) for finding in check.run_check([path], workspace).findings]


def edit(path: pathlib.Path, change: Callable[[nbformat.NotebookNode], None]) -> None:
    """Rewrite a notebook after `change`, without stamping it again."""
    notebook = read_notebook(path)
    change(notebook)
    nbformat.write(notebook, path, version=nbformat.NO_CONVERT)


def test_a_good_notebook_has_no_findings(workspace: pathlib.Path, make_notebook: NotebookFactory) -> None:
    path = make_notebook(workspace / 'notebooks' / 'good.ipynb')

    assert findings(workspace, path) == []


def test_the_command_exits_zero_for_a_good_notebook_and_one_for_a_broken_one(
    workspace: pathlib.Path, make_notebook: NotebookFactory, capsys: pytest.CaptureFixture[str]
) -> None:
    path = make_notebook(workspace / 'notebooks' / 'good.ipynb')

    assert nb.main(['--root', str(workspace), 'check', '--allow-skips']) == 0

    edit(path, lambda notebook: notebook.cells.pop(2))

    assert nb.main(['--root', str(workspace), 'check', '--allow-skips']) == 1
    line = next(line for line in capsys.readouterr().out.splitlines() if 'setup cell' in line)
    assert line.startswith('notebooks/good.ipynb: cell 3: ')
    assert 'Fix:' in line


def test_check_without_paths_covers_every_notebook_under_notebooks(
    workspace: pathlib.Path, make_notebook: NotebookFactory
) -> None:
    make_notebook(workspace / 'notebooks' / 'python' / 'a.ipynb')
    broken = make_notebook(workspace / 'notebooks' / 'rust' / 'deep' / 'b.ipynb')
    edit(broken, lambda notebook: notebook.cells[0].update(source='no title'))

    report = check.run_check([workspace / 'notebooks'], workspace)

    assert report.notebooks == 2
    assert all(finding.path == 'notebooks/rust/deep/b.ipynb' for finding in report.findings)
    assert report.findings


def test_a_notebook_that_does_not_parse_is_a_finding_not_a_crash(workspace: pathlib.Path) -> None:
    path = workspace / 'notebooks' / 'bad.ipynb'
    path.write_text('{not json', encoding='utf-8')

    lines = findings(workspace, path)

    assert len(lines) == 1
    assert 'does not parse' in lines[0]


def test_a_missing_header_table_row_is_named(workspace: pathlib.Path, make_notebook: NotebookFactory) -> None:
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb')
    edit(
        path,
        lambda notebook: notebook.cells[0].update(source=notebook.cells[0].source.replace('| Time | UNKNOWN |\n', '')),
    )

    lines = findings(workspace, path)

    assert any('cell 1' in line and 'lacks rows: Time' in line for line in lines)


def test_a_header_without_a_title_is_a_finding(workspace: pathlib.Path, make_notebook: NotebookFactory) -> None:
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb')
    edit(
        path,
        lambda notebook: notebook.cells[0].update(
            source=notebook.cells[0].source.replace('# A good notebook', 'Plain')
        ),
    )

    assert any('no H1 title' in line for line in findings(workspace, path))


def test_a_first_cell_that_is_not_markdown_is_a_finding(
    workspace: pathlib.Path, make_notebook: NotebookFactory
) -> None:
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb')
    edit(path, lambda notebook: notebook.cells.__setitem__(0, nbformat.v4.new_code_cell('print(1)')))

    assert any('cell 1' in line and 'not a markdown header' in line for line in findings(workspace, path))


def test_an_edited_bootstrap_cell_is_a_finding(workspace: pathlib.Path, make_notebook: NotebookFactory) -> None:
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb')
    edit(path, lambda notebook: notebook.cells[1].update(source=notebook.cells[1].source + '\nprint("extra")'))

    lines = findings(workspace, path)

    assert any('cell 2' in line and 'bootstrap cell differs' in line and 'nb.py stamp' in line for line in lines)


def test_a_missing_bootstrap_cell_is_a_finding(workspace: pathlib.Path, make_notebook: NotebookFactory) -> None:
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb')
    edit(path, lambda notebook: notebook.cells.pop(1))

    assert any('bootstrap cell is not the second cell' in line for line in findings(workspace, path))


def test_a_setup_cell_that_is_not_third_is_a_finding(workspace: pathlib.Path, make_notebook: NotebookFactory) -> None:
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb', extra=[('code', 'print(1)')])
    edit(path, lambda notebook: notebook.cells.__setitem__(2, nbformat.v4.new_code_cell('print(2)')))

    assert any('cell 3' in line and 'setup cell' in line for line in findings(workspace, path))


def test_outputs_and_execution_counts_are_findings(workspace: pathlib.Path, make_notebook: NotebookFactory) -> None:
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb', extra=[('code', 'print(1)')])

    def run_it(notebook: nbformat.NotebookNode) -> None:
        notebook.cells[3].outputs = [nbformat.v4.new_output('stream', name='stdout', text='1\n')]
        notebook.cells[3].execution_count = 4

    edit(path, run_it)

    assert any('cell 4' in line and 'outputs or an execution count' in line for line in findings(workspace, path))


@pytest.mark.parametrize(
    'home',
    [
        '/' + 'Users' + '/jane/dev/project',
        '/' + 'home' + '/jane/data',
        '/' + 'root' + '/.cache',
        'C:' + '\\' + 'Users' + '\\' + 'jane',
        '~' + '/dev',
    ],
)
def test_a_home_path_in_a_cell_is_a_finding(workspace: pathlib.Path, make_notebook: NotebookFactory, home: str) -> None:
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb', extra=[('code', f'root = {home!r}')])

    lines = findings(workspace, path)

    assert any('cell 4' in line and 'home path' in line for line in lines)


def test_a_home_path_in_the_metadata_is_a_finding(workspace: pathlib.Path, make_notebook: NotebookFactory) -> None:
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb')
    edit(path, lambda notebook: notebook.metadata.update(colab={'path': '/' + 'Users' + '/jane/x/'}))

    assert any('metadata names a home path' in line for line in findings(workspace, path))


def test_a_path_that_only_looks_like_a_home_path_is_not_a_finding(
    workspace: pathlib.Path, make_notebook: NotebookFactory
) -> None:
    path = make_notebook(
        workspace / 'notebooks' / 'a.ipynb', extra=[('code', "folder = '/content/thought-embeddings'")]
    )

    assert findings(workspace, path) == []


def test_a_wrong_kernelspec_is_a_finding(workspace: pathlib.Path, make_notebook: NotebookFactory) -> None:
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb')
    edit(path, lambda notebook: notebook.metadata.update(kernelspec={'name': 'julia', 'display_name': 'Julia'}))

    assert any("kernelspec name is 'julia'" in line for line in findings(workspace, path))


def test_a_missing_or_repeated_cell_id_is_a_finding(workspace: pathlib.Path, make_notebook: NotebookFactory) -> None:
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb', extra=[('code', 'print(1)')])
    raw = json.loads(path.read_text(encoding='utf-8'))
    raw['cells'][3]['id'] = raw['cells'][2]['id']
    path.write_text(json.dumps(raw, indent=1), encoding='utf-8')

    assert any('cell 4' in line and 'id is missing, invalid or repeated' in line for line in findings(workspace, path))


def test_an_old_format_minor_version_is_a_finding(workspace: pathlib.Path, make_notebook: NotebookFactory) -> None:
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb')
    path.write_text(
        path.read_text(encoding='utf-8').replace('"nbformat_minor": 5', '"nbformat_minor": 4'), encoding='utf-8'
    )

    assert any('not nbformat 4.5' in line for line in findings(workspace, path))


def test_a_notebook_that_only_differs_from_its_stamped_form_is_caught_by_the_catch_all(
    workspace: pathlib.Path, make_notebook: NotebookFactory
) -> None:
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb')
    edit(path, lambda notebook: notebook.metadata.update(language_info={'name': 'python', 'version': '3.9.1'}))

    assert any('is not in its stamped form' in line for line in findings(workspace, path))


@pytest.mark.parametrize('marker', ['#@title Setup', 'n = 3  #@param {type: "integer"}', '#@markdown Pick one.'])
def test_an_unspaced_colab_form_marker_is_a_finding(
    workspace: pathlib.Path, make_notebook: NotebookFactory, marker: str
) -> None:
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb', extra=[('code', marker)])

    assert any('without a space' in line for line in findings(workspace, path))


def test_a_spaced_colab_form_marker_passes(workspace: pathlib.Path, make_notebook: NotebookFactory) -> None:
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb', extra=[('code', '# @title Setup\nn = 3  # @param')])

    assert findings(workspace, path) == []


def test_markdown_that_looks_like_a_result_number_is_flagged_for_review(
    workspace: pathlib.Path, make_notebook: NotebookFactory
) -> None:
    for text in (
        'Top-1 reached 0.37 on the held-out subject.',
        'Accuracy was 37.5%.',
        'MRR is about 0.5 here',
        'p = 0.03',
    ):
        path = make_notebook(workspace / 'notebooks' / 'a.ipynb', extra=[('markdown', text)])

        lines = findings(workspace, path)

        assert any('cell 4' in line and 'result number' in line and 'flagged for review' in line for line in lines), (
            text
        )


def test_prose_numbers_that_are_not_results_pass(workspace: pathlib.Path, make_notebook: NotebookFactory) -> None:
    text = 'This notebook has 5 steps and needs 2 GPUs. See the 20 notebooks. Time: UNKNOWN. Python 3.14 is required.'
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb', extra=[('markdown', text)])

    assert findings(workspace, path) == []


def test_a_reviewed_markdown_cell_can_say_its_numbers_are_not_results(
    workspace: pathlib.Path, make_notebook: NotebookFactory
) -> None:
    text = 'Chance is 1 in 5.0 here.\n<!-- nb-check: numbers-ok -->'
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb', extra=[('markdown', text)])

    assert findings(workspace, path) == []


def test_numbers_inside_a_code_fence_are_not_flagged(workspace: pathlib.Path, make_notebook: NotebookFactory) -> None:
    text = 'Print it:\n\n```text\naccuracy 0.5\n```\n'
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb', extra=[('markdown', text)])

    assert findings(workspace, path) == []


def lock_files(workspace: pathlib.Path) -> None:
    """Give the temporary workspace a root lock and a helper lock."""
    (workspace / 'Cargo.lock').write_text('version = 4\n', encoding='utf-8')
    helper = workspace / 'notebooks' / 'rust' / 'the-notebook'
    helper.mkdir(parents=True)
    (helper / 'Cargo.lock').write_text('version = 4\n', encoding='utf-8')


def write_locks(
    workspace: pathlib.Path, monkeypatch: pytest.MonkeyPatch, answer: list[str], notes: list[str] | None = None
) -> None:
    """Give the temporary workspace both locks and a lock comparison whose answer is fixed."""
    lock_files(workspace)
    fixed = locks.Comparison(tuple(answer), tuple(notes or ()))
    monkeypatch.setattr(locks, 'compare', lambda root_lock, other_lock: fixed)


def test_closure_notes_are_printed_once_and_do_not_fail_the_command(
    workspace: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    write_locks(workspace, monkeypatch, [], notes=['serde 1.0.2: gains serde_derive 1.0.2'])

    assert nb.main(['--root', str(workspace), 'check', '--allow-skips']) == 0

    out = capsys.readouterr().out
    assert out.count('note: notebooks/rust/the-notebook/Cargo.lock: serde 1.0.2: gains serde_derive 1.0.2') == 1


def test_a_lock_mismatch_is_a_finding_with_the_lock_command_as_the_fix(
    workspace: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_locks(workspace, monkeypatch, ['serde: root 1.0.1, helper 1.0.2'])

    report = check.run_check([], workspace)

    assert [str(finding) for finding in report.findings] == [
        'notebooks/rust/the-notebook/Cargo.lock: serde: root 1.0.1, helper 1.0.2. Fix: run `notebooks/tools/nb.py lock`'
    ]


def test_matching_locks_are_clean(workspace: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_locks(workspace, monkeypatch, [])

    report = check.run_check([], workspace)

    assert report.findings == ()
    assert not any('lock check' in note for note in report.skipped)


def test_the_lock_check_is_skipped_with_a_message_when_there_is_no_root_lock(workspace: pathlib.Path) -> None:
    lock_files(workspace)
    (workspace / 'Cargo.lock').unlink()

    report = check.run_check([], workspace)

    assert report.findings == ()
    assert any(note.startswith('skipped: lock check') and 'Cargo.lock' in note for note in report.skipped)


def test_the_lock_check_is_skipped_when_there_is_no_helper_lock(workspace: pathlib.Path) -> None:
    report = check.run_check([], workspace)

    assert any(note.startswith('skipped: lock check') for note in report.skipped)


def test_checking_does_not_leave_support_modules_imported(
    workspace: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_locks(workspace, monkeypatch, [])
    before = {name for name in sys.modules if name.startswith('the_colab')}

    check.run_check([], workspace)

    assert {name for name in sys.modules if name.startswith('the_colab')} == before


def test_a_skipped_lock_check_fails_the_command_unless_skips_are_allowed(
    workspace: pathlib.Path, make_notebook: NotebookFactory, capsys: pytest.CaptureFixture[str]
) -> None:
    make_notebook(workspace / 'notebooks' / 'good.ipynb')

    assert nb.main(['--root', str(workspace), 'check']) == 1

    out = capsys.readouterr().out
    assert 'skipped: lock check' in out
    assert '--allow-skips' in out


def lock_text(packages: dict[str, str]) -> str:
    """A `Cargo.lock` holding one version of each package."""
    entries = ''.join(f'\n[[package]]\nname = "{name}"\nversion = "{version}"\n' for name, version in packages.items())

    return f'version = 4\n{entries}'


def real_locks(workspace: pathlib.Path, closure: list[str]) -> None:
    """Both locks as written and a closure record listing `closure` as the facade's."""
    lock_files(workspace)
    (workspace / 'closures.lock').write_text(f'[closure.the]\nlist = {closure!r}\n', encoding='utf-8')


def test_the_real_lock_check_fails_a_closure_member_from_another_source(workspace: pathlib.Path) -> None:
    real_locks(workspace, ['bytes 1.10.1'])
    (workspace / 'Cargo.lock').write_text(lock_text({'bytes': '1.10.1'}), encoding='utf-8')
    helper = workspace / 'notebooks' / 'rust' / 'the-notebook' / 'Cargo.lock'
    helper.write_text(
        lock_text({'bytes': '1.10.1'}) + 'source = "git+https://example.invalid/bytes"\n', encoding='utf-8'
    )

    report = check.run_check([], workspace)

    assert len(report.findings) == 1
    assert report.findings[0].what.startswith('bytes 1.10.1')


def test_the_real_lock_check_without_a_closure_record_fails_rather_than_skipping(workspace: pathlib.Path) -> None:
    real_locks(workspace, [])
    (workspace / 'closures.lock').unlink()

    report = check.run_check([], workspace)

    assert any('closures.lock' in finding.what for finding in report.findings)
    assert not any('lock check' in note for note in report.skipped)


def test_the_real_lock_check_names_a_package_moved_within_its_semver_line(workspace: pathlib.Path) -> None:
    real_locks(workspace, [])
    (workspace / 'Cargo.lock').write_text(lock_text({'serde': '1.0.2', 'rayon': '1.12.0'}), encoding='utf-8')
    helper = workspace / 'notebooks' / 'rust' / 'the-notebook' / 'Cargo.lock'
    helper.write_text(lock_text({'serde': '1.0.1', 'rayon': '1.12.0', 'polars': '0.55.2'}), encoding='utf-8')

    report = check.run_check([], workspace)

    assert [finding.what for finding in report.findings] == ['serde 1.0.1: the root lock has 1.0.2']
    assert not any('lock check' in note for note in report.skipped)


@pytest.mark.parametrize(
    ('source', 'what'),
    [
        ('import the\nthe_colab.stop("no data")', 'names `the_colab` and `the` or `the_notebook`'),
        ('from the_notebook import session\nthe_colab.setup()', 'names `the_colab` and `the` or `the_notebook`'),
        ('x = the.Store()\nthe_colab.stop("done")', 'names `the_colab` and `the` or `the_notebook`'),
        ('session.end()', 'calls `session.end()` in a cell the router sends to the child'),
    ],
)
def test_a_cell_with_names_from_the_wrong_side_is_a_finding(
    workspace: pathlib.Path, make_notebook: NotebookFactory, source: str, what: str
) -> None:
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb', extra=[('code', source)])

    assert any(what in line for line in findings(workspace, path))


@pytest.mark.parametrize('source', ['the_colab.end()', 'import the\nthe.Store()', 'the_colab.stop("no data")'])
def test_a_cell_that_stays_on_one_side_is_not_a_finding(
    workspace: pathlib.Path, make_notebook: NotebookFactory, source: str
) -> None:
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb', extra=[('code', source)])

    assert findings(workspace, path) == []


@pytest.mark.parametrize('source', ['\n%%bash\nls', '  x = 2\n  y = 3'])
def test_a_code_cell_that_starts_with_a_blank_line_or_an_indent_is_a_finding(
    workspace: pathlib.Path, make_notebook: NotebookFactory, source: str
) -> None:
    path = make_notebook(workspace / 'notebooks' / 'a.ipynb', extra=[('code', 'x = 1')])
    edit(path, lambda notebook: notebook.cells.insert(3, nbformat.v4.new_code_cell(source)))

    lines = findings(workspace, path)

    assert any('cell 4: starts with a blank line or an indent' in line for line in lines)
