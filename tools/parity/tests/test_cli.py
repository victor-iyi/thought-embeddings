"""The command line writes one digest per file, resumes on an unchanged source, and names its default folder."""

import json
import logging
import os
from pathlib import Path

import blake3
import numpy as np
import pytest
from scipy.io import savemat

from parity import digest_file, source_path, source_record, write_digest
from parity.__main__ import main, parse_arguments


def test_cli_writes_one_json_per_file_and_resumes(fixture: Path, tmp_path: Path) -> None:
    """The command line writes `<stem>.json` and, rerun on the same source, leaves it untouched."""
    out = tmp_path / 'digests'

    assert main([str(fixture), '--out', str(out)]) == 0

    written = out / 'resultsTST_SR.json'
    before = written.stat().st_mtime_ns

    assert main([str(fixture), '--out', str(out)]) == 0
    assert written.stat().st_mtime_ns == before
    assert json.loads(written.read_text()) == digest_file(fixture)


def test_cli_records_the_source_and_recomputes_when_it_changes(fixture: Path, tmp_path: Path) -> None:
    """The sidecar records the source's BLAKE3 and size; a changed file under the same name is digested again."""
    out = tmp_path / 'digests'

    assert main([str(fixture), '--out', str(out)]) == 0

    sidecar = source_path(out / 'resultsTST_SR.json')
    record = json.loads(sidecar.read_text())

    assert record['source_blake3'] == blake3.blake3(fixture.read_bytes()).hexdigest()
    assert record['source_bytes'] == fixture.stat().st_size

    # Same name, other content: the old digest must not be reused.
    savemat(fixture, {'sentenceData': np.array([[1.0, 2.0]])})

    assert main([str(fixture), '--out', str(out)]) == 0
    assert json.loads((out / 'resultsTST_SR.json').read_text()) == digest_file(fixture)
    assert json.loads(sidecar.read_text())['source_blake3'] == blake3.blake3(fixture.read_bytes()).hexdigest()


def test_cli_refuses_inputs_whose_digests_would_collide(fixture: Path, tmp_path: Path) -> None:
    """Two inputs with one file name would write one digest, so the command line refuses them."""
    other = tmp_path / 'elsewhere' / fixture.name
    other.parent.mkdir()
    other.write_bytes(fixture.read_bytes())

    with pytest.raises(SystemExit):
        main([str(fixture), str(other), '--out', str(tmp_path / 'digests')])


def test_an_interrupted_rewrite_never_leaves_a_sidecar_naming_another_source(
    fixture: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupted between the digest and its sidecar, a rewrite leaves no sidecar vouching for the wrong source."""
    out = tmp_path / 'digests'

    assert main([str(fixture), '--out', str(out)]) == 0

    digest = out / 'resultsTST_SR.json'
    sidecar = source_path(digest)
    savemat(fixture, {'sentenceData': np.array([[1.0, 2.0]])})

    # Stop the run after the new digest is written, before its source record is.
    def interrupted(content: dict[str, str | int], target: Path) -> None:
        if target == sidecar:
            raise KeyboardInterrupt

        write_digest(content, target)

    monkeypatch.setattr('parity.__main__.write_digest', interrupted)

    with pytest.raises(KeyboardInterrupt):
        main([str(fixture), '--out', str(out)])

    assert json.loads(digest.read_text()) == digest_file(fixture)
    assert not sidecar.exists(), 'a sidecar for the old source would vouch for the new digest'

    monkeypatch.undo()

    assert main([str(fixture), '--out', str(out)]) == 0
    assert json.loads(sidecar.read_text())['source_blake3'] == blake3.blake3(fixture.read_bytes()).hexdigest()


def test_out_defaults_to_an_absolute_the_parity_and_refuses_a_relative_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without `--out`, digests go where `the ingest verify` looks: `$THE_PARITY/zuco1`, which must be absolute."""
    monkeypatch.setenv('THE_PARITY', str(tmp_path))

    assert parse_arguments(['a.mat']).out == tmp_path / 'zuco1'

    monkeypatch.setenv('THE_PARITY', 'relative/parity')

    with pytest.raises(SystemExit):
        parse_arguments(['a.mat'])


def test_out_defaults_to_res_parity_in_the_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    """With nothing named, the default is `res/parity/zuco1` beside `experiments/catalog.toml` above the tool."""
    monkeypatch.delenv('THE_PARITY', raising=False)
    out = parse_arguments(['a.mat']).out

    assert out.parts[-3:] == ('res', 'parity', 'zuco1')
    assert (out.parents[2] / 'experiments' / 'catalog.toml').is_file()


def test_out_defaults_to_the_named_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`--dataset zuco2` sends the digests to `$THE_PARITY/zuco2`, where `the ingest verify --dataset zuco2` looks."""
    monkeypatch.setenv('THE_PARITY', str(tmp_path))

    assert parse_arguments(['a.mat', '--dataset', 'zuco2']).out == tmp_path / 'zuco2'

    with pytest.raises(SystemExit):
        parse_arguments(['a.mat', '--dataset', 'zuco9'])


def test_without_out_the_parity_or_a_workspace_the_cli_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no `--out`, no `$THE_PARITY` and no workspace above the tool, there is nowhere to write: an error."""
    monkeypatch.delenv('THE_PARITY', raising=False)
    monkeypatch.setattr('parity.__main__.WORKSPACE_MARKER', 'no/such/marker.toml')

    with pytest.raises(SystemExit):
        parse_arguments(['a.mat'])


def test_cli_logs_and_skips_files_it_cannot_digest_and_exits_1(
    fixture: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A missing file and a file without `sentenceData` each fail alone; the good file is still digested."""
    missing = tmp_path / 'resultsZZZ_NR.mat'
    wrong = tmp_path / 'resultsYYY_NR.mat'
    savemat(wrong, {'somethingElse': np.ones((1, 1))})
    out = tmp_path / 'digests'

    with caplog.at_level(logging.ERROR, logger='parity'):
        assert main([str(missing), str(wrong), str(fixture), '--out', str(out)]) == 1

    assert sorted(path.name for path in out.iterdir()) == ['resultsTST_SR.json', 'resultsTST_SR.source.json']

    errors = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]

    assert len(errors) == 2
    assert errors[0].startswith('resultsZZZ_NR.mat: ') and "no variable 'sentenceData'" in errors[1]

    # Each kind of failure alone sets the exit status.
    assert main([str(missing), str(fixture), '--out', str(out)]) == 1
    assert main([str(wrong), str(fixture), '--out', str(out)]) == 1


def test_cli_skips_a_truncated_or_malformed_file_and_still_digests_the_rest(
    fixture: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A truncated download or a file that is not a MAT file fails alone, with one ERROR line each; the run goes on."""
    truncated = tmp_path / 'resultsTRU_NR.mat'
    truncated.write_bytes(fixture.read_bytes()[: fixture.stat().st_size // 2])
    garbage = tmp_path / 'resultsGRB_NR.mat'
    garbage.write_bytes(b'MATLAB 5.0 MAT-file garbage')
    noise = tmp_path / 'resultsNOI_NR.mat'
    noise.write_bytes(bytes(range(256)) + bytes(44))
    out = tmp_path / 'digests'

    with caplog.at_level(logging.ERROR, logger='parity'):
        assert main([str(truncated), str(garbage), str(noise), str(fixture), '--out', str(out)]) == 1

    errors = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]

    assert [error.split(':')[0] for error in errors] == [truncated.name, garbage.name, noise.name]
    assert json.loads((out / 'resultsTST_SR.json').read_text()) == digest_file(fixture)
    assert not (out / 'resultsGRB_NR.json').exists()


def test_cli_recomputes_when_the_source_changes_but_keeps_its_size(tmp_path: Path) -> None:
    """The resume rule compares the source's BLAKE3, not just its size: a same-size edit gets a fresh digest."""
    source = tmp_path / 'resultsSAM_NR.mat'
    savemat(source, {'sentenceData': np.array([[1.0, 2.0]])})
    size = source.stat().st_size
    out = tmp_path / 'digests'

    assert main([str(source), '--out', str(out)]) == 0

    savemat(source, {'sentenceData': np.array([[1.0, 3.0]])})

    assert source.stat().st_size == size
    assert main([str(source), '--out', str(out)]) == 0

    assert json.loads((out / 'resultsSAM_NR.json').read_text()) == digest_file(source)


def test_cli_rewrites_a_deleted_digest_even_when_its_sidecar_still_matches(fixture: Path, tmp_path: Path) -> None:
    """A sidecar alone is not a digest: with `<stem>.json` gone, the next run writes it again."""
    out = tmp_path / 'digests'

    assert main([str(fixture), '--out', str(out)]) == 0

    written = out / 'resultsTST_SR.json'
    written.unlink()

    assert source_path(written).exists()

    assert main([str(fixture), '--out', str(out)]) == 0

    assert json.loads(written.read_text()) == digest_file(fixture)


def test_cli_force_recomputes_a_digest_of_an_unchanged_source(fixture: Path, tmp_path: Path) -> None:
    """`--force` rewrites a digest the resume rule would have kept, with the same content."""
    out = tmp_path / 'digests'

    assert main([str(fixture), '--out', str(out)]) == 0

    written = out / 'resultsTST_SR.json'
    content = written.read_bytes()
    os.utime(written, ns=(0, 0))

    assert main([str(fixture), '--out', str(out), '--force']) == 0

    assert written.stat().st_mtime_ns != 0
    assert written.read_bytes() == content


def test_cli_redigests_when_the_sidecar_is_missing_or_unreadable(fixture: Path, tmp_path: Path) -> None:
    """A digest without a readable sidecar object is not trusted: the next run recomputes it and writes the sidecar."""
    out = tmp_path / 'digests'

    assert main([str(fixture), '--out', str(out)]) == 0

    written = out / 'resultsTST_SR.json'
    sidecar = source_path(written)

    for damage in (sidecar.unlink, lambda: sidecar.write_text('{not json'), lambda: sidecar.write_text('[1]')):
        damage()
        os.utime(written, ns=(0, 0))

        assert main([str(fixture), '--out', str(out)]) == 0
        assert written.stat().st_mtime_ns != 0
        assert json.loads(sidecar.read_text())['source_blake3'] == source_record(fixture)['source_blake3']


@pytest.fixture
def sources(fixture: Path, tmp_path: Path) -> list[Path]:
    """Three results files with different contents: the ZuCo-shaped fixture and two small ones.

    Args:
        fixture (Path): The ZuCo-shaped file.
        tmp_path (Path): pytest's per-test scratch directory.

    Returns:
        list[Path]: The files, in the order a run is given them.
    """
    small = tmp_path / 'resultsSML_NR.mat'
    savemat(small, {'sentenceData': np.array([[1.0, 2.0]])})
    other = tmp_path / 'resultsOTH_NR.mat'
    savemat(other, {'sentenceData': np.array([[3.0, 4.0, 5.0]])})

    return [fixture, small, other]


def test_cli_with_jobs_writes_the_bytes_one_file_at_a_time_writes(sources: list[Path], tmp_path: Path) -> None:
    """`--jobs 2` digests in worker processes and writes every digest and sidecar byte for byte as `--jobs 1` does."""
    serial, parallel = tmp_path / 'serial', tmp_path / 'parallel'
    names = [str(source) for source in sources]

    assert main([*names, '--out', str(serial)]) == 0
    assert main([*names, '--out', str(parallel), '--jobs', '2']) == 0

    written = sorted(path.name for path in serial.iterdir())

    assert len(written) == 2 * len(sources)
    assert sorted(path.name for path in parallel.iterdir()) == written

    for name in written:
        assert (parallel / name).read_bytes() == (serial / name).read_bytes(), name


def test_cli_with_jobs_digests_in_worker_processes_not_in_the_caller(
    sources: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `--jobs 2` no digest is written by the calling process, so its memory never holds a loaded file."""

    def in_the_caller(content: dict[str, str | int], target: Path) -> None:
        pytest.fail(f'{target.name} was written by the calling process')

    # A worker process starts clean and imports the real function; only this process sees the stand-in.
    monkeypatch.setattr('parity.__main__.write_digest', in_the_caller)
    out = tmp_path / 'digests'

    assert main([*(str(source) for source in sources), '--out', str(out), '--jobs', '2']) == 0

    assert len(list(out.glob('*.source.json'))) == len(sources)


def test_cli_with_jobs_logs_in_the_order_given_and_exits_1_when_a_file_fails(
    sources: list[Path], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """With `--jobs`, each file is logged in input order whichever finished first, and a failed one sets the status."""
    missing = tmp_path / 'resultsZZZ_NR.mat'
    wrong = tmp_path / 'resultsYYY_NR.mat'
    savemat(wrong, {'somethingElse': np.ones((1, 1))})
    given = [missing, sources[0], wrong, *sources[1:]]
    out = tmp_path / 'digests'

    with caplog.at_level(logging.INFO, logger='parity'):
        assert main([*(str(path) for path in given), '--out', str(out), '--jobs', '3']) == 1

    lines = [record.getMessage() for record in caplog.records if record.name == 'parity']

    assert [line.split(':')[0] for line in lines[:-1]] == [path.name for path in given]
    assert lines[-1].startswith('5 file(s), 2 failed')

    errors = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]

    assert len(errors) == 2 and "no variable 'sentenceData'" in errors[1]
    assert sorted(path.stem for path in out.glob('*.source.json')) == sorted(f'{s.stem}.source' for s in sources)


def test_cli_with_jobs_resumes_on_unchanged_sources(sources: list[Path], tmp_path: Path) -> None:
    """A second parallel run finds every digest of the same source in place and rewrites none."""
    out = tmp_path / 'digests'
    names = [str(source) for source in sources]

    assert main([*names, '--out', str(out), '--jobs', '2']) == 0

    before = {path.name: path.stat().st_mtime_ns for path in out.iterdir()}

    assert main([*names, '--out', str(out), '--jobs', '2']) == 0

    assert {path.name: path.stat().st_mtime_ns for path in out.iterdir()} == before


def test_jobs_default_to_one_and_fewer_are_refused() -> None:
    """Without `--jobs` files are digested one at a time, the memory bound; zero or fewer jobs is an error."""
    assert parse_arguments(['a.mat', '--out', 'd']).jobs == 1
    assert parse_arguments(['a.mat', '--out', 'd', '--jobs', '4']).jobs == 4

    for jobs in ('0', '-2'):
        with pytest.raises(SystemExit):
            parse_arguments(['a.mat', '--out', 'd', '--jobs', jobs])
