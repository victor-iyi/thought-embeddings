"""Tests for `thought_embeddings.compute`: the devices a build can open, one resolved by name, and a device warmed."""

import dataclasses
import typing

import pytest
from conftest import Trained, inside, ticking

import thought_embeddings
from thought_embeddings import _native, compute


def test_each_closed_set_alias_equals_the_list_the_native_code_holds() -> None:
    """`Backend` and `Precision` name exactly the backends and precisions the Rust enums list, in the same order."""
    assert typing.get_args(compute.Backend.__value__) == compute.BACKENDS == tuple(_native.compute.BACKENDS)
    assert typing.get_args(compute.Precision.__value__) == compute.PRECISIONS == tuple(_native.compute.PRECISIONS)
    assert compute.BACKENDS == ('flex', 'metal', 'cuda', 'rocm', 'vulkan')
    assert compute.PRECISIONS == ('f32', 'f16', 'bf16')


def test_a_device_record_has_exactly_the_keys_its_typed_dict_declares() -> None:
    """`DeviceRecord` names every key the native record holds, so `Device` reads it without a cast."""
    record = _native.compute.resolve('flex')

    assert set(record) == compute.DeviceRecord.__required_keys__
    assert set(record['floats']) <= set(typing.get_args(compute.FloatKind.__value__))


def test_a_device_is_named_by_its_parts_or_by_a_resolved_device() -> None:
    """A `(backend, index)` pair and a resolved `Device` name the device its name does, with no free string."""
    flex = compute.resolve('flex')

    assert compute.resolve(('flex', 0)) == compute.resolve(flex) == flex
    assert _native.compute.resolve(('flex', 0))['id'] == 'flex:0'


def test_a_device_pair_with_an_unknown_backend_names_the_backends() -> None:
    """A pair whose backend is no backend raises `ValueError` listing every backend; a bad index type raises too."""
    with pytest.raises(ValueError, match='choose one of flex, metal, cuda, rocm, vulkan'):
        compute.resolve(('tpu', 0))  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        compute.resolve(('flex', 'zero'))  # type: ignore[arg-type]


def test_the_backends_a_wheel_holds_are_listed_and_flex_is_always_there() -> None:
    """`BUILT` is a subset of `BACKENDS` that always holds the portable CPU backend, last, where `auto` ends."""
    assert set(compute.BUILT) <= set(compute.BACKENDS)
    assert compute.BUILT[-1] == 'flex'


def test_devices_lists_the_cpu_and_each_device_says_what_it_is() -> None:
    """Every compiled-in backend that reports a device is listed, and `flex:0` is among them."""
    found = compute.devices()
    flex = [device for device in found if device.backend == 'flex']

    assert flex, 'the CPU backend reports one device'
    assert flex[0].id == 'flex:0'
    assert flex[0].index == 0
    assert flex[0].unified_memory
    assert 'f32' in flex[0].floats
    assert len(flex[0].fingerprint) == 64
    assert {device.backend for device in found} <= set(compute.BUILT)


def test_a_device_is_a_frozen_value() -> None:
    """A `Device` compares by value and refuses assignment."""
    device = compute.resolve('flex')

    assert device == compute.resolve('flex')

    with pytest.raises(dataclasses.FrozenInstanceError):
        device.id = 'cuda:0'  # type: ignore[misc]


def test_resolve_takes_a_backend_an_index_or_auto() -> None:
    """`flex`, `flex:0` and `auto` name the same device on a build that holds only the CPU backend."""
    assert compute.resolve('flex') == compute.resolve(('flex', 0)) == compute.resolve('flex:0')  # type: ignore[arg-type]

    if compute.BUILT == ('flex',):
        assert compute.resolve('auto') == compute.resolve('flex')

    assert compute.resolve().id == compute.resolve('auto').id


def test_a_name_that_does_not_parse_lists_the_choices() -> None:
    """A device name the parser refuses raises `ComputeError` whose message names every choice."""
    with pytest.raises(compute.ComputeError, match='choose one of') as refused:
        compute.resolve('tpu')  # type: ignore[arg-type]

    for backend in compute.BACKENDS:
        assert backend in str(refused.value)

    with pytest.raises(compute.ComputeError, match='choose one of'):
        compute.resolve('flex:first')  # type: ignore[arg-type]


def test_a_backend_this_build_lacks_is_refused_and_never_falls_back_to_the_cpu() -> None:
    """Asking for a backend that is not compiled in raises, and so does an index the machine does not have."""
    absent: list[compute.Backend] = [backend for backend in compute.BACKENDS if backend not in compute.BUILT]

    for backend in absent:
        with pytest.raises(compute.ComputeError):
            compute.resolve(backend)

    with pytest.raises(compute.ComputeError):
        compute.resolve(('flex', 7))


def test_the_error_is_a_compute_error_by_its_public_path() -> None:
    """`ComputeError` reports the module users import it from, and is reachable from the package root."""
    assert compute.ComputeError.__module__ == 'thought_embeddings.compute'
    assert thought_embeddings.compute is compute
    assert str(compute.ComputeError('no device')) == 'no device'


def test_there_is_no_check_function() -> None:
    """A device is trusted by running a model on it, not by a separate check, so the module has none."""
    assert not hasattr(compute, 'check')


def test_warm_runs_one_pass_per_distinct_shape_and_adds_no_artifact_once_planned_and_trained(trained: Trained) -> None:
    """Each run warmed lists each distinct shape once, the first is the run trained; a trained plan gains nothing."""
    before = trained.store.keys()

    with inside(trained.demo), ticking() as ticks:
        report = compute.warm(trained.store, trained.demo.experiment, trained.demo.dataset, device='flex')
        counted = ticks()

    assert trained.store.keys() == before
    assert counted > 0, 'the interpreter was free while the device warmed'
    assert report.runs[0].key == trained.run, 'the first run of the plan is the one the fixture trained'
    assert report.count == sum(run.count for run in report.runs)
    assert report.total_ms == pytest.approx(sum(run.total_ms for run in report.runs))

    for run in report.runs:
        signatures = {(shape.tiles, shape.words, shape.rows, shape.texts) for shape in run.shapes}

        assert run.count == len(run.shapes) == len(signatures), 'one row per distinct shape'
        assert 1 <= run.count <= run.steps
        assert all(shape.first_ms > 0 for shape in run.shapes)

    assert len({run.key for run in report.runs}) == len(report.runs), 'one run per distinct recipe'


def test_warm_refuses_a_device_or_an_experiment_it_cannot_use(trained: Trained) -> None:
    """A device name that does not parse and an experiment the catalogue lacks raise `ComputeError`, storing nothing."""
    before = trained.store.keys()

    with inside(trained.demo):
        with pytest.raises(compute.ComputeError, match='choose one of'):
            compute.warm(trained.store, trained.demo.experiment, trained.demo.dataset, device='tpu')  # type: ignore[arg-type]

        with pytest.raises(compute.ComputeError, match='no-such-experiment'):
            compute.warm(trained.store, 'no-such-experiment', trained.demo.dataset, device='flex')

    assert trained.store.keys() == before


def test_warm_raises_the_views_own_class_for_a_dataset_that_is_not_built(trained: Trained) -> None:
    """A view's refusal inside `warm` keeps its own class, as `train.run` raises it, rather than `ComputeError`."""
    with inside(trained.demo), pytest.raises(thought_embeddings.view.ViewError, match='no-such-dataset'):
        compute.warm(trained.store, trained.demo.experiment, 'no-such-dataset', device='flex')
