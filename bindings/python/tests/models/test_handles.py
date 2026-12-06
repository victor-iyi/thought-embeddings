"""Tests for the handles, the zero-copy forms and the awaitable forms of `text`, `weights` and `nn`.

`Encoder` and `Tokenizer`, a `View` for a dataset id, `PieceTable`, `Weights.tensors`, `Embedded.embeddings`, and the
`cancel=`, `start_` and `the.aio` forms of the long calls of the three areas.
"""

import asyncio
import dataclasses
import gc
import json
import os
import shutil
import struct
import subprocess
import sys
import types
import typing
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from conftest import Trained, inside, ticking

import the
import thought_embeddings
from thought_embeddings import _native, nn, text, verdict, view, weights

MANY_TEXTS: Final[int] = 600
"""Texts one call embeds at once."""

ONE_TEXT_CALLS: Final[int] = 100
"""One-text calls made on one handle."""

MODEL: Final[str] = 'tiny-bert'
"""The demo workspace's one model, which is also its tokeniser."""

BIG_TENSOR: Final[int] = 1 << 22
"""Elements of each `float16` tensor of the file whose decoding must release the interpreter."""

BIG_TENSORS: Final[int] = 8
"""Tensors of that file."""


def demo_texts(demo: thought_embeddings.DemoWorkspace, count: int) -> list[str]:
    """`count` texts of the demo dataset, its texts coming round again when it has fewer.

    Args:
        demo (thought_embeddings.DemoWorkspace): The workspace.
        count (int): How many texts.

    Returns:
        list[str]: The texts.
    """
    store = thought_embeddings.Store(demo.store)

    with inside(demo):
        targets = text.targets(store, demo.dataset, model=MODEL)

    reader = view.View(store, demo.dataset)
    found = [found for found in (reader.text(int(content)) for content in targets.ids) if found is not None]

    return [found[at % len(found)] for at in range(count)]


# The session's trained run, copied: what these tests embed goes to the copy's store, so a later module that checks
# the session's first embedding of a role is computed, not found, still sees it computed.
@pytest.fixture(scope='module')
def copied(trained: Trained, tmp_path_factory: pytest.TempPathFactory) -> Trained:
    """A copy of the session's trained workspace, its store holding the same finished run.

    Args:
        trained (Trained): The session's trained workspace.
        tmp_path_factory (pytest.TempPathFactory): pytest's session-wide scratch directories.

    Returns:
        Trained: The copy, its store and the run's key.
    """
    root = tmp_path_factory.mktemp('trained-copy') / 'demo'
    shutil.copytree(trained.demo.root, root)
    store_path = root / Path(trained.demo.store).relative_to(trained.demo.root)
    demo = dataclasses.replace(trained.demo, root=root, store=store_path)

    return Trained(demo=demo, store=thought_embeddings.Store(store_path), run=trained.run)


# -- Encoder and Tokenizer ---------------------------------------------------------------------------------------------


def test_an_encoder_gives_what_encode_gives(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """An `Encoder` gives arrays bit-equal to `text.encode` for 0, 1 and many texts, and for many one-text calls."""
    store = thought_embeddings.Store(shared_demo.store)
    texts = demo_texts(shared_demo, MANY_TEXTS)

    with inside(shared_demo):
        encoder = text.open_encoder(store, MODEL)

        for batch in ([], texts[:1], texts):
            handled = encoder.encode(batch)
            plain = text.encode(store, batch, model=MODEL)

            assert handled.dtype == plain.dtype == np.float32
            assert handled.shape == plain.shape
            assert handled.tobytes() == plain.tobytes()

        for one in texts[:ONE_TEXT_CALLS]:
            assert encoder.encode([one]).tobytes() == text.encode(store, [one], model=MODEL).tobytes()

    assert (encoder.model, encoder.device, encoder.dim) == (MODEL, 'flex:0', 64)


def test_an_encoder_keeps_its_model_when_the_store_loses_it(
    shared_demo: thought_embeddings.DemoWorkspace, tmp_path: Path
) -> None:
    """Handles opened on a copy of the store answer after the copy is deleted, while `text.encode` on it raises."""
    copy = tmp_path / 'copy'
    shutil.copytree(shared_demo.store, copy)
    store = thought_embeddings.Store(copy)

    with inside(shared_demo):
        encoder = text.open_encoder(store, MODEL)
        tokenizer = text.open_tokenizer(store, MODEL)
        expected = text.encode(store, ['a cat'], model=MODEL)
        ids = text.tokenize(store, ['a cat'], tokenizer=MODEL)

        shutil.rmtree(copy)

        assert encoder.encode(['a cat']).tobytes() == expected.tobytes()
        assert tokenizer.tokenize(['a cat']) == ids

        with pytest.raises((thought_embeddings.StoreError, text.TextError)):
            text.encode(store, ['a cat'], model=MODEL)

        with pytest.raises((thought_embeddings.StoreError, text.TextError)):
            text.tokenize(store, ['a cat'], tokenizer=MODEL)


def test_a_tokenizer_gives_what_tokenize_gives(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """A `Tokenizer` gives the ids `text.tokenize` gives, for 0, 1 and many texts."""
    store = thought_embeddings.Store(shared_demo.store)
    texts = demo_texts(shared_demo, MANY_TEXTS)

    with inside(shared_demo):
        tokenizer = text.open_tokenizer(store, MODEL)

        for batch in ([], texts[:1], texts):
            assert tokenizer.tokenize(batch) == text.tokenize(store, batch, tokenizer=MODEL)

    assert tokenizer.name == MODEL


def test_handles_release_the_interpreter(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """A thread keeps counting while a handle embeds or tokenises many texts."""
    store = thought_embeddings.Store(shared_demo.store)
    texts = demo_texts(shared_demo, MANY_TEXTS)

    with inside(shared_demo):
        encoder = text.open_encoder(store, MODEL)
        tokenizer = text.open_tokenizer(store, MODEL)

    for call in (lambda: encoder.encode(texts), lambda: tokenizer.tokenize(texts)):
        with ticking() as ticks:
            before = ticks()
            call()
            counted = ticks() - before

        assert counted > 0, 'the interpreter was free while the handle worked'


def test_handles_have_no_python_constructor() -> None:
    """`Encoder` and `Tokenizer` are opened by `open_encoder` and `open_tokenizer` alone."""
    for cls in (text.Encoder, text.Tokenizer, text.PieceTable):
        with pytest.raises(TypeError):
            cls()


# -- a View for a dataset id -------------------------------------------------------------------------------------------


def test_a_view_gives_the_targets_and_pieces_its_id_gives(demo: thought_embeddings.DemoWorkspace) -> None:
    """A `View` gives the keys, ids, vectors and counts its id gives; so does a view narrowed to one task."""
    store = thought_embeddings.Store(demo.store)
    opened = view.View(store, demo.dataset)
    task = sorted({str(typing.cast('dict[str, object]', recording['id'])['task']) for recording in opened.recordings})[
        0
    ]
    narrowed = view.View(store, demo.dataset, tasks=[task])

    with inside(demo):
        by_id = text.targets(store, demo.dataset, model=MODEL)
        pieces_by_id = text.pieces(store, demo.dataset, tokenizer=MODEL)

        for given in (opened, narrowed):
            by_view = text.targets(store, given, model=MODEL)
            pieces_by_view = text.pieces(store, given, tokenizer=MODEL)
            table = text.piece_table(store, given, tokenizer=MODEL)

            assert by_view.key == by_id.key
            assert np.array_equal(by_view.ids, by_id.ids)
            assert by_view.vectors.tobytes() == by_id.vectors.tobytes()
            assert pieces_by_view.key == pieces_by_id.key == table.key
            assert pieces_by_view.counts == pieces_by_id.counts


def test_a_view_with_tasks_is_refused(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """`tasks=` narrows an id; with a `View`, which is never narrowed again, `targets` raises `ValueError`."""
    store = thought_embeddings.Store(shared_demo.store)
    opened = view.View(store, shared_demo.dataset)

    with inside(shared_demo), pytest.raises(ValueError, match='narrow the View instead'):
        text.targets(store, opened, model=MODEL, tasks=['NR'])

    async def started() -> None:
        """Starts the Task form."""
        _native.text.start_targets(store, opened, model=MODEL, tasks=['NR'])

    with inside(shared_demo), pytest.raises(ValueError, match='narrow the View instead'):
        asyncio.run(started())

    # `pieces` and `piece_table` take no `tasks`: a view is the one way to narrow what they read.
    for call in (text.pieces, text.piece_table):
        with pytest.raises(TypeError):
            call(store, opened, tokenizer=MODEL, tasks=['NR'])  # type: ignore[call-arg]


# -- piece counts as arrays --------------------------------------------------------------------------------------------


def test_piece_counts_equal_the_record_the_old_path_gives(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """Every id's counts from the table equal the record's; the two are equal as mappings, of Python `int`s."""
    store = thought_embeddings.Store(shared_demo.store)

    with inside(shared_demo):
        new = text.pieces(store, shared_demo.dataset, tokenizer=MODEL)
        old = text.Pieces._from(_native.text.pieces(store, shared_demo.dataset, tokenizer=MODEL))

    assert isinstance(new.counts, text.PieceCounts)
    assert new.key == old.key
    assert len(new.counts) == len(old.counts) > 0

    for content_id, counts in old.counts.items():
        assert new.counts[content_id] == counts
        assert all(isinstance(count, int) for count in new.counts[content_id])

    assert new.counts == old.counts
    assert dict(new.counts) == dict(old.counts)
    assert all(isinstance(content_id, int) for content_id in new.counts)

    with pytest.raises(KeyError):
        new.counts[max(old.counts) + 1]


def test_piece_arrays_are_read_only_and_ids_share_the_stored_file(
    shared_demo: thought_embeddings.DemoWorkspace,
) -> None:
    """`ids`, `offsets` and `counts` are read-only `uint64`, `uint64`, `uint16`; two reads of `ids` share memory."""
    store = thought_embeddings.Store(shared_demo.store)

    with inside(shared_demo):
        first = text.piece_table(store, shared_demo.dataset, tokenizer=MODEL)
        again = text.piece_table(store, shared_demo.dataset, tokenizer=MODEL)

    # Each read of `ids` is a view of the one mapping the table holds, so no read copies the stored file.
    assert np.shares_memory(first.ids, first.ids)
    assert np.shares_memory(first.counts, first.counts)
    assert np.array_equal(first.ids, again.ids)
    assert (first.ids.dtype, first.offsets.dtype, first.counts.dtype) == (np.uint64, np.uint64, np.uint16)
    assert len(first.offsets) == len(first.ids) + 1 == len(first) + 1
    assert int(first.offsets[-1]) == len(first.counts)

    for array in (first.ids, first.offsets, first.counts):
        assert not array.flags.writeable

        with pytest.raises(ValueError, match='read-only'):
            array[0] = 0


# -- Weights.tensors ---------------------------------------------------------------------------------------------------


def write_raw(path: Path, tensors: list[tuple[str, str, list[int], bytes]]) -> Path:
    """Writes a safetensors file of raw tensors in the order given, the data starting at a multiple of 8.

    Args:
        path (Path): The file to write.
        tensors (list[tuple[str, str, list[int], bytes]]): Each tensor's name, safetensors dtype, shape and bytes.

    Returns:
        Path: `path`.
    """
    header: dict[str, object] = {}
    body = b''

    for name, code, shape, data in tensors:
        header[name] = {'dtype': code, 'shape': shape, 'data_offsets': [len(body), len(body) + len(data)]}
        body += data

    encoded = json.dumps(header).encode()
    encoded += b' ' * (-(len(encoded) + 8) % 8)
    path.write_bytes(struct.pack('<Q', len(encoded)) + encoded + body)

    return path


def every_dtype(path: Path) -> Path:
    """A file with a tensor of every dtype, a scalar, a `[5, 0]` tensor and an `f32` after a one-byte `u8`.

    The data starts at a multiple of eight, and every tensor before the one-byte `u8` ends at one, the scalar's four
    bytes evened out by a one-element `pad`; the `f32` after the odd byte lies at an odd address.

    Args:
        path (Path): The file to write.

    Returns:
        Path: `path`.
    """
    rng = np.random.default_rng(7)
    bfloat = (rng.standard_normal(4).astype('<f4').view('<u4') >> 16).astype('<u2')

    return write_raw(
        path,
        [
            ('f32', 'F32', [2, 4], rng.standard_normal(8).astype('<f4').tobytes()),
            ('f64', 'F64', [4], rng.standard_normal(4).astype('<f8').tobytes()),
            ('i64', 'I64', [2, 2], rng.integers(-9, 9, 4).astype('<i8').tobytes()),
            ('u8', 'U8', [8], rng.integers(0, 255, 8).astype('u1').tobytes()),
            ('bool', 'BOOL', [8], (rng.integers(0, 2, 8) == 1).tobytes()),
            ('scalar', 'F32', [], np.array([2.5], dtype='<f4').tobytes()),
            ('pad', 'F32', [1], np.array([0.0], dtype='<f4').tobytes()),
            ('empty', 'F32', [5, 0], b''),
            ('f16', 'F16', [8], rng.standard_normal(8).astype('<f2').tobytes()),
            ('bf16', 'BF16', [4], bfloat.tobytes()),
            ('i32', 'I32', [2], rng.integers(-9, 9, 2).astype('<i4').tobytes()),
            ('i16', 'I16', [4], rng.integers(-9, 9, 4).astype('<i2').tobytes()),
            ('i8', 'I8', [8], rng.integers(-9, 9, 8).astype('i1').tobytes()),
            ('odd', 'U8', [1], b'\x07'),
            ('unaligned', 'F32', [3], rng.standard_normal(3).astype('<f4').tobytes()),
        ],
    )


IN_PLACE: Final[tuple[str, ...]] = ('f32', 'f64', 'i64', 'u8', 'bool', 'scalar', 'pad')
"""The tensors of `every_dtype` whose bytes are their values, aligned: viewed without a copy."""

DECODED: Final[tuple[str, ...]] = ('f16', 'bf16', 'i32', 'i16', 'i8', 'unaligned')
"""The tensors of `every_dtype` that are decoded into memory of their own."""


def test_tensors_equal_tensor_for_every_dtype_and_shape(tmp_path: Path) -> None:
    """Each array `tensors` gives has the dtype, shape and bytes `tensor(name)` gives; the names follow the file."""
    loaded = weights.load(every_dtype(tmp_path / 'every.safetensors'))
    every = loaded.tensors()

    assert list(every) == loaded.names
    assert every['scalar'].shape == (1,)
    assert every['empty'].shape == (5, 0)
    assert every['bool'].dtype == np.uint8

    for name, array in every.items():
        alone = loaded.tensor(name)

        assert (array.dtype, array.shape) == (alone.dtype, alone.shape), name
        assert array.tobytes() == alone.tobytes(), name

    picked = loaded.tensors(['i8', 'f32'])

    assert list(picked) == ['i8', 'f32']

    with pytest.raises(KeyError, match='no-such'):
        loaded.tensors(['f32', 'no-such'])


def test_aligned_tensors_share_the_files_bytes_and_the_rest_are_copied(tmp_path: Path) -> None:
    """Two calls share an aligned tensor's memory and never a decoded one's; all are read-only and outlive `Weights`."""
    loaded = weights.load(every_dtype(tmp_path / 'every.safetensors'))
    first, second = loaded.tensors(), loaded.tensors()
    expected = {name: loaded.tensor(name).tobytes() for name in loaded.names}

    for name in IN_PLACE:
        assert np.shares_memory(first[name], second[name]), name

    for name in DECODED:
        assert not np.shares_memory(first[name], second[name]), name

    del loaded, second
    gc.collect()

    for name, array in first.items():
        assert not array.flags.writeable, name
        assert array.tobytes() == expected[name], name


ONE_THREAD_SCRIPT: Final[str] = """
import hashlib, json, sys
from thought_embeddings import weights
tensors = weights.load(sys.argv[1]).tensors()
digest = lambda a: [str(a.dtype), list(a.shape), hashlib.sha256(a.tobytes()).hexdigest()]
print(json.dumps({name: digest(array) for name, array in tensors.items()}))
"""
"""Prints each tensor's dtype, shape and a digest of its bytes, as `tensors` gives them, for a file."""


def test_tensors_are_equal_at_one_thread_and_many(tmp_path: Path) -> None:
    """`tensors` gives the same bytes with one rayon thread as with the default pool."""
    path = every_dtype(tmp_path / 'every.safetensors')
    outputs = []

    for threads in ('1', None):
        environment = {key: value for key, value in os.environ.items() if key != 'RAYON_NUM_THREADS'}

        if threads is not None:
            environment['RAYON_NUM_THREADS'] = threads

        done = subprocess.run(
            [sys.executable, '-c', ONE_THREAD_SCRIPT, str(path)],
            capture_output=True,
            text=True,
            check=True,
            env={**environment, 'THE_NO_DOTENV': '1'},
        )
        outputs.append(json.loads(done.stdout))

    assert outputs[0] == outputs[1]
    assert set(outputs[0]) == set(weights.load(path).names)


def test_tensors_release_the_interpreter(tmp_path: Path) -> None:
    """A thread keeps counting while `tensors` decodes a file of large `float16` tensors."""
    data = np.arange(BIG_TENSOR, dtype='<f2').tobytes()
    path = write_raw(tmp_path / 'big.safetensors', [(f'h{at}', 'F16', [BIG_TENSOR], data) for at in range(BIG_TENSORS)])
    loaded = weights.load(path)

    with ticking() as ticks:
        before = ticks()
        decoded = loaded.tensors()
        counted = ticks() - before

    assert len(decoded) == BIG_TENSORS
    assert counted > 0, 'the interpreter was free while the tensors decoded'


def test_to_torch_hands_torch_one_owned_writable_copy_per_tensor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`to_torch` hands `from_numpy` one writable array per tensor, owning its memory, equal to `tensor`."""
    path = every_dtype(tmp_path / 'every.safetensors')
    received: list[np.ndarray] = []
    stand_in = types.ModuleType('torch')

    def from_numpy(array: np.ndarray) -> np.ndarray:
        """Records the array and hands it back."""
        received.append(array)

        return array

    stand_in.from_numpy = from_numpy  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, 'torch', stand_in)

    converted = weights.to_torch(path)
    loaded = weights.load(path)
    shared = loaded.tensors()

    assert list(converted) == loaded.names
    assert len(received) == len(loaded)

    for name, array in zip(loaded.names, received, strict=True):
        assert array.flags.writeable, name
        assert array.flags.owndata, name
        assert not np.shares_memory(array, shared[name]), name
        assert array.dtype == loaded.tensor(name).dtype, name
        assert array.tobytes() == loaded.tensor(name).tobytes(), name


# -- Embedded.embeddings -----------------------------------------------------------------------------------------------


def test_embeddings_equal_what_the_two_argument_constructor_makes(copied: Trained) -> None:
    """`embedded.embeddings()` holds the vectors, readings and name the constructor gives, and scores the same."""
    embedded = nn.embed(copied.store, copied.run, role='all', device='flex')
    made = embedded.embeddings()
    named = embedded.embeddings(name='demo')
    built = verdict.Embeddings(embedded.vectors, embedded.readings)

    assert made.vectors.tobytes() == built.vectors.tobytes()
    assert made.vectors.dtype == np.float64
    assert made.readings == built.readings
    assert (made.name, named.name) == (built.name, 'demo')
    assert len(made) == len(built) == len(embedded)

    scored = [verdict.score(each, trained_on='undeclared', floors=[], resamples=50) for each in (made, built)]

    assert scored[0] == scored[1]
    assert scored[0].to_json() == scored[1].to_json()


# -- cancel=, start_ and the.aio ---------------------------------------------------------------------------------------


def test_every_start_form_returns_what_the_sync_form_returns(copied: Trained, tmp_path: Path) -> None:
    """Each `the.aio` name of `text`, `nn` and `weights` gives what its sync call gives."""
    demo, store = copied.demo, copied.store

    async def awaited() -> dict[str, object]:
        """Awaits every form."""
        encoder = await the.aio.text.open_encoder(store, MODEL)
        tokenizer = await the.aio.text.open_tokenizer(store, MODEL)

        return {
            'encode': await the.aio.text.encode(store, ['a cat', 'a dog'], model=MODEL),
            'tokenize': await the.aio.text.tokenize(store, ['a cat'], tokenizer=MODEL),
            'pieces': await the.aio.text.pieces(store, demo.dataset, tokenizer=MODEL),
            'piece_table': await the.aio.text.piece_table(store, demo.dataset, tokenizer=MODEL),
            'targets': await the.aio.text.targets(store, demo.dataset, model=MODEL),
            'encoder': encoder,
            'tokenizer': tokenizer,
            'encode_with': await the.aio.text.encode_with(encoder, ['a cat']),
            'tokenize_with': await the.aio.text.tokenize_with(tokenizer, ['a cat']),
            'embed': await the.aio.nn.embed(store, copied.run, role='test', device='flex'),
            'export': await the.aio.weights.export(store, copied.run, tmp_path / 'a' / 'model.safetensors'),
        }

    with inside(demo):
        got = asyncio.run(awaited())
        encoder = text.open_encoder(store, MODEL)
        tokenizer = text.open_tokenizer(store, MODEL)
        pieces = text.pieces(store, demo.dataset, tokenizer=MODEL)
        table = text.piece_table(store, demo.dataset, tokenizer=MODEL)
        targets = text.targets(store, demo.dataset, model=MODEL)

        assert got['encode'].tobytes() == text.encode(store, ['a cat', 'a dog'], model=MODEL).tobytes()  # type: ignore[union-attr]
        assert got['tokenize'] == text.tokenize(store, ['a cat'], tokenizer=MODEL)

    assert got['pieces'] == pieces
    assert isinstance(got['piece_table'], text.PieceTable)
    assert got['piece_table'].key == table.key  # type: ignore[union-attr]
    assert np.array_equal(got['piece_table'].counts, table.counts)  # type: ignore[union-attr]
    assert got['targets'].key == targets.key  # type: ignore[union-attr]
    assert isinstance(got['encoder'], text.Encoder)
    assert isinstance(got['tokenizer'], text.Tokenizer)
    assert got['encode_with'].tobytes() == encoder.encode(['a cat']).tobytes()  # type: ignore[union-attr]
    assert got['tokenize_with'] == tokenizer.tokenize(['a cat'])

    embedded = nn.embed(store, copied.run, role='test', device='flex')

    assert got['embed'].key == embedded.key  # type: ignore[union-attr]
    assert got['embed'].vectors.tobytes() == embedded.vectors.tobytes()  # type: ignore[union-attr]

    exported = weights.export(store, copied.run, tmp_path / 'b' / 'model.safetensors')

    assert weights.load(got['export']).digest == weights.load(exported).digest  # type: ignore[arg-type]


def fired() -> thought_embeddings.Cancel:
    """A `Cancel` that has fired.

    Returns:
        thought_embeddings.Cancel: The flag.
    """
    cancel = thought_embeddings.Cancel()
    cancel.cancel()

    return cancel


def test_a_fired_cancel_stops_encode(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """`encode`, `Encoder.encode` and their awaitable forms given a fired `Cancel` raise the store's cancellation."""
    store = thought_embeddings.Store(shared_demo.store)

    with inside(shared_demo):
        encoder = text.open_encoder(store, MODEL)

        with pytest.raises(thought_embeddings.StoreError, match='cancel'):
            text.encode(store, ['a cat'], model=MODEL, cancel=fired())

        with pytest.raises(thought_embeddings.StoreError, match='cancel'):
            encoder.encode(['a cat'], cancel=fired())

        with pytest.raises(thought_embeddings.StoreError, match='cancel'):
            asyncio.run(the.aio.text.encode(store, ['a cat'], model=MODEL, cancel=fired()))

        with pytest.raises(thought_embeddings.StoreError, match='cancel'):
            asyncio.run(the.aio.text.encode_with(encoder, ['a cat'], cancel=fired()))


def test_a_fired_cancel_stops_open_encoder(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """`open_encoder`, `open_tokenizer` and their awaitable forms given a fired `Cancel` open nothing and raise."""
    store = thought_embeddings.Store(shared_demo.store)

    with inside(shared_demo):
        for call in (
            lambda: text.open_encoder(store, MODEL, cancel=fired()),
            lambda: text.open_tokenizer(store, MODEL, cancel=fired()),
            lambda: asyncio.run(the.aio.text.open_encoder(store, MODEL, cancel=fired())),
            lambda: asyncio.run(the.aio.text.open_tokenizer(store, MODEL, cancel=fired())),
        ):
            with pytest.raises(thought_embeddings.StoreError, match='cancel'):
                call()


def test_one_cancelled_await_leaves_a_shared_cancel_unfired(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """Two awaited encodes share a `Cancel`; cancelling one's task stops it alone and never fires the shared flag."""
    store = thought_embeddings.Store(shared_demo.store)
    texts = demo_texts(shared_demo, MANY_TEXTS)
    shared = thought_embeddings.Cancel()

    async def both() -> tuple[bool, np.ndarray]:
        """Starts two encodes, cancels the first, and awaits the second."""
        first = asyncio.ensure_future(the.aio.text.encode(store, texts, model=MODEL, cancel=shared))
        second = asyncio.ensure_future(the.aio.text.encode(store, texts[:2], model=MODEL, cancel=shared))
        await asyncio.sleep(0)
        first.cancel()

        try:
            await first
            stopped = False
        except asyncio.CancelledError:
            stopped = True

        return stopped, await second

    with inside(shared_demo):
        stopped, vectors = asyncio.run(both())
        expected = text.encode(store, texts[:2], model=MODEL)

    assert stopped
    assert not shared.cancelled
    assert vectors.tobytes() == expected.tobytes()


def test_every_long_call_here_has_an_aio_name() -> None:
    """Every `start_` form of `text`, `nn` and `weights`, the two handle methods included, is listed for `the.aio`."""
    listed = {(module, sync.rpartition('.')[0], native) for module, _, sync, native, _ in _native.AWAITABLES}
    found = set()

    for module in ('text', 'nn', 'weights'):
        holder = getattr(_native, module)

        found |= {(module, '', name.removeprefix('start_')) for name in dir(holder) if name.startswith('start_')}

    for owner in (_native.text.Encoder, _native.text.Tokenizer):
        found |= {
            ('text', owner.__name__, name.removeprefix('start_')) for name in dir(owner) if name.startswith('start_')
        }

    assert found
    assert found <= listed, f'start_ forms with no the.aio entry: {sorted(found - listed)}'

    names = {(module, name) for module, name, *_ in _native.AWAITABLES}
    expected = {('text', name) for name in ('encode', 'tokenize', 'pieces', 'piece_table', 'targets')} | {
        ('text', name) for name in ('open_encoder', 'open_tokenizer', 'encode_with', 'tokenize_with')
    }

    assert expected | {('nn', 'embed'), ('weights', 'export')} <= names
