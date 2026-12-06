"""The model registry and the Hub files of each model, as store artifacts.

The registry (`models/registry.toml`) lists every model a recipe may name, with its commit, its files' sizes and
checksums, its licence and what a loader builds from it. It is found from the working directory, as on the command
line: the workspace that encloses it, else the one this package was built in. A model's files are `hub.file`
artifacts of the store, found by key with no network.

- `registry()`, `entry(name)`: the registry's models, each a `ModelEntry`.
- `status(store, name)`: which of a model's files the store holds, as a `ModelState`; `status_many(store, names)` for
  several models in one call, finding the registry once.
- `fetch(store, *names)`: the one call that downloads; `add(store, name, source)` imports the same files from a
  folder; `verify(store, name)` hashes them again.
- `pin(name)`: asks the Hub which commit a revision is and what it holds, and prints the registry entry.
- `parity(store, name, reference)`: runs a text encoder against reference outputs.

Example:
    >>> import contextlib, tempfile
    >>> import the
    >>> demo = the.demo_workspace(tempfile.mkdtemp())
    >>> store = the.Store(demo.store)
    >>> with contextlib.chdir(demo.root):
    ...     the.models.status(store, 'tiny-bert').complete
    True
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from os import PathLike
from types import MappingProxyType
from typing import Final, Literal, TypedDict, cast

from .._native import Cancel
from .._native import models as _native
from ..store import Json, Outcome, Store
from ..text import LoadReportRecord

LicenseClass = _native.LicenseClass
ModelRole = _native.ModelRole
ModelStatus = _native.ModelStatus


class ModelFileRecord(TypedDict):
    """One file of a model as the registry lists it: what `ModelFile` is read from.

    Attributes:
        path (str): The file's path inside the repository.
        bytes (int): Its size in bytes; 0 while the entry is a candidate.
        sha256 (str): Its SHA-256 as lowercase hex; empty while the entry is a candidate.

    Example:
        >>> from thought_embeddings.models import ModelFileRecord
        >>> file: ModelFileRecord = {'path': 'vocab.txt', 'bytes': 12, 'sha256': ''}
        >>> file['bytes']
        12
    """

    path: str
    bytes: int
    sha256: str


class ModelSourceRecord(TypedDict):
    """Where a model's files are: the Hub, the repository, the commit and the files.

    Attributes:
        endpoint (str): The Hub the files come from.
        repo (str): The repository, `owner/name`.
        revision (str): The commit, as 40 lowercase hex digits.
        files (list[ModelFileRecord]): The files a loader reads.

    Example:
        >>> from thought_embeddings.models import ModelSourceRecord
        >>> sorted(ModelSourceRecord.__required_keys__)
        ['endpoint', 'files', 'repo', 'revision']
    """

    endpoint: str
    repo: str
    revision: str
    files: list[ModelFileRecord]


class PoolingRecord(TypedDict):
    """How a text encoder's token vectors become one vector.

    Attributes:
        kind (Literal['masked_mean', 'cls', 'max']): How the tokens are combined.
        normalize (bool): Whether the vector is scaled to unit length.

    Example:
        >>> from thought_embeddings.models import PoolingRecord
        >>> pooling: PoolingRecord = {'kind': 'masked_mean', 'normalize': True}
        >>> pooling['kind']
        'masked_mean'
    """

    kind: Literal['masked_mean', 'cls', 'max']
    normalize: bool


class PrefixesRecord(TypedDict):
    """The text a model expects in front of its input, by use.

    Attributes:
        query (str): Before a query; empty for none.
        passage (str): Before a passage; empty for none.

    Example:
        >>> from thought_embeddings.models import PrefixesRecord
        >>> prefixes: PrefixesRecord = {'query': 'query: ', 'passage': 'passage: '}
        >>> prefixes['query']
        'query: '
    """

    query: str
    passage: str


class TextEncoderSpecRecord(TypedDict):
    """What a loader builds a transformer text encoder from.

    Attributes:
        family (Literal['bert', 'xlm-roberta', 'static']): The architecture.
        pooling (PoolingRecord): How tokens become one vector.
        prefixes (PrefixesRecord): What goes before the input.
        use_prefix (Literal['query', 'passage'] | None): Which prefix a run uses, if any.
        max_length (int): The longest input in tokens; 0 for a candidate.
        dim (int): The width of the output vector; 0 for a candidate.

    Example:
        >>> from thought_embeddings.models import TextEncoderSpecRecord
        >>> sorted(TextEncoderSpecRecord.__required_keys__)[:3]
        ['dim', 'family', 'max_length']
    """

    family: Literal['bert', 'xlm-roberta', 'static']
    pooling: PoolingRecord
    prefixes: PrefixesRecord
    use_prefix: Literal['query', 'passage'] | None
    max_length: int
    dim: int


class StaticEmbeddingSpecRecord(TypedDict):
    """What a loader builds a static table of word-piece vectors from.

    Attributes:
        normalize (bool): Whether the averaged vector is scaled to unit length.
        dim (int): The width of the vectors.

    Example:
        >>> from thought_embeddings.models import StaticEmbeddingSpecRecord
        >>> spec: StaticEmbeddingSpecRecord = {'normalize': True, 'dim': 256}
        >>> spec['dim']
        256
    """

    normalize: bool
    dim: int


# The spec is externally tagged, as serde writes an enum: a one-key object naming the variant, or a bare name for a
# variant without fields.
class TextEncoderSpec(TypedDict):
    """A text encoder's spec under its variant's name, as an entry's `spec` holds it.

    Attributes:
        TextEncoder (TextEncoderSpecRecord): The spec.

    Example:
        >>> from thought_embeddings.models import TextEncoderSpec
        >>> list(TextEncoderSpec.__required_keys__)
        ['TextEncoder']
    """

    TextEncoder: TextEncoderSpecRecord


class StaticEmbeddingSpec(TypedDict):
    """A static table's spec under its variant's name, as an entry's `spec` holds it.

    Attributes:
        StaticEmbedding (StaticEmbeddingSpecRecord): The spec.

    Example:
        >>> from thought_embeddings.models import StaticEmbeddingSpec
        >>> list(StaticEmbeddingSpec.__required_keys__)
        ['StaticEmbedding']
    """

    StaticEmbedding: StaticEmbeddingSpecRecord


type ModelSpecRecord = TextEncoderSpec | StaticEmbeddingSpec | Literal['Tokenizer', 'LanguageModel']
"""What a loader builds from an entry's files: a tagged spec, or the bare name of a kind that has no fields.

Example:
    >>> from thought_embeddings.models import ModelSpecRecord
    >>> spec: ModelSpecRecord = 'Tokenizer'
    >>> spec
    'Tokenizer'
"""


class ModelCardRecord(TypedDict):
    """An entry's licence and gate.

    Attributes:
        license (str): The licence's identifier.
        license_class (LicenseClass): Whether the licence is permissive, restricted or not accepted.
        gated (bool): Whether the repository asks for a token.
        languages (list[str]): The languages the model covers; empty when the registry records none.

    Example:
        >>> from thought_embeddings.models import ModelCardRecord
        >>> sorted(ModelCardRecord.__required_keys__)
        ['gated', 'languages', 'license', 'license_class']
    """

    license: str
    license_class: LicenseClass
    gated: bool
    languages: list[str]


class ModelEntryRecord(TypedDict):
    """One registry entry as the native `registry` and `entry` return it: what `ModelEntry` is read from.

    Attributes:
        name (str): What a recipe writes.
        status (ModelStatus): How far the entry has been checked.
        role (ModelRole): What it is used for.
        source (ModelSourceRecord): Where its files are.
        spec (ModelSpecRecord): What a loader builds from them.
        card (ModelCardRecord): Its licence and gate.

    Example:
        >>> from thought_embeddings.models import ModelEntryRecord
        >>> sorted(ModelEntryRecord.__required_keys__)
        ['card', 'name', 'role', 'source', 'spec', 'status']
    """

    name: str
    status: ModelStatus
    role: ModelRole
    source: ModelSourceRecord
    spec: ModelSpecRecord
    card: ModelCardRecord


class FileStateRecord(TypedDict):
    """One file of a model and whether the store holds it: what `FileState` is read from.

    Attributes:
        path (str): The file's path inside the repository.
        bytes (int): Its size in bytes, as the registry says.
        key (str | None): Its artifact's key, or None while the registry records no checksum for it.
        present (bool): Whether the store holds it.

    Example:
        >>> from thought_embeddings.models import FileStateRecord
        >>> file: FileStateRecord = {'path': 'vocab.txt', 'bytes': 12, 'key': None, 'present': False}
        >>> file['present']
        False
    """

    path: str
    bytes: int
    key: str | None
    present: bool


class ModelStateRecord(TypedDict):
    """What the store holds of one model, as `status`, `fetch`, `add` and `verify` return it.

    Attributes:
        name (str): The model's name.
        files (list[FileStateRecord]): Each file, in the registry's order.

    Example:
        >>> from thought_embeddings.models import ModelStateRecord
        >>> state: ModelStateRecord = {'name': 'tiny-bert', 'files': []}
        >>> state['name']
        'tiny-bert'
    """

    name: str
    files: list[FileStateRecord]


class TolerancesRecord(TypedDict):
    """The bounds a parity gate holds an encoder to.

    Attributes:
        hidden_f64 (float): The largest f64 hidden-state difference.
        pooled_f64 (float): The largest f64 pooled difference.
        pooled_f32 (float): The largest f32 pooled difference.
        hidden_f32_over_sdpa (float): The f32 hidden-state difference allowed, as a multiple of the reference's own.
        control_factor (float): How many times the f64 hidden tolerance each negative control must miss by.

    Example:
        >>> from thought_embeddings.models import TolerancesRecord
        >>> 'control_factor' in TolerancesRecord.__required_keys__
        True
    """

    hidden_f64: float
    pooled_f64: float
    pooled_f32: float
    hidden_f32_over_sdpa: float
    control_factor: float


class BatchDiffRecord(TypedDict):
    """One reference batch's differences, as a parity report lists them.

    Attributes:
        batch (int): The batch's index.
        shape (list[int]): Its `[texts, tokens]`.
        padded (bool): Whether it holds padding.
        longest (int): Its longest text in tokens.
        ids_equal (bool): Whether the token ids agree with the reference.
        hidden_f64 (float | None): The largest f64 hidden-state difference; None when not finite.
        pooled_f64 (float | None): The largest f64 pooled difference; None when not finite.
        hidden_f32 (float | None): The largest f32 hidden-state difference; None when not finite.
        pooled_f32 (float | None): The largest f32 pooled difference; None when not finite.

    Example:
        >>> from thought_embeddings.models import BatchDiffRecord
        >>> 'ids_equal' in BatchDiffRecord.__required_keys__
        True
    """

    batch: int
    shape: list[int]
    padded: bool
    longest: int
    ids_equal: bool
    hidden_f64: float | None
    pooled_f64: float | None
    hidden_f32: float | None
    pooled_f32: float | None


class ControlRecord(TypedDict):
    """One negative control of a parity gate: an encoder with a known defect, which must miss the reference.

    Attributes:
        defect (Literal['none', 'tanh_gelu', 'swapped_epsilon', 'inverted_mask', 'no_mask']): The defect.
        hidden_f64 (float | None): Its largest f64 hidden-state difference; None when not finite.
        passed (bool): Whether it missed by the factor the gate asks.

    Example:
        >>> from thought_embeddings.models import ControlRecord
        >>> control: ControlRecord = {'defect': 'no_mask', 'hidden_f64': 0.5, 'passed': True}
        >>> control['defect']
        'no_mask'
    """

    defect: Literal['none', 'tanh_gelu', 'swapped_epsilon', 'inverted_mask', 'no_mask']
    hidden_f64: float | None
    passed: bool


class ParityReportRecord(TypedDict):
    """Everything a parity gate measured, as a parity record's `report` holds it.

    Attributes:
        model (str): The entry.
        revision (str): The commit the reference and the files are.
        tolerances (TolerancesRecord): The bounds applied.
        files_verified (int): The files whose size and SHA-256 were checked.
        load_f64 (LoadReportRecord): The load in f64.
        load_f32 (LoadReportRecord): The load in f32.
        texts (int): The texts whose ids were compared, per prefix.
        token_mismatches (list[list[int | str]]): Each text whose ids differ, as `[index, prefix name]`.
        batches (list[BatchDiffRecord]): Each batch's differences.
        sdpa_f32 (float | None): The reference's eager-against-SDPA difference in f32; None when not finite.
        controls (list[ControlRecord]): The negative controls.
        failures (list[str]): What failed; empty when the gate passed.

    Example:
        >>> from thought_embeddings.models import ParityReportRecord
        >>> len(ParityReportRecord.__required_keys__)
        12
    """

    model: str
    revision: str
    tolerances: TolerancesRecord
    files_verified: int
    load_f64: LoadReportRecord
    load_f32: LoadReportRecord
    texts: int
    token_mismatches: list[list[int | str]]
    batches: list[BatchDiffRecord]
    sdpa_f32: float | None
    controls: list[ControlRecord]
    failures: list[str]


class ParityRecord(TypedDict):
    """A parity gate's published record, as the native `parity` returns it: what `Parity` is read from.

    Attributes:
        key (str): The record's key in the store.
        outcome (Outcome): Whether the record was `created` now or found (`hit`).
        passed (bool): Whether every check held.
        report (ParityReportRecord): Everything the gate measured.

    Example:
        >>> from thought_embeddings.models import ParityRecord
        >>> sorted(ParityRecord.__required_keys__)
        ['key', 'outcome', 'passed', 'report']
    """

    key: str
    outcome: Outcome
    passed: bool
    report: ParityReportRecord


STATUSES: Final = tuple(_native.STATUSES)
"""The statuses an entry has."""

ROLES: Final = tuple(_native.ROLES)
"""The roles an entry has."""

ModelError = _native.ModelError
"""Raised for an unknown model, a file the store lacks, a size or checksum that differs, or a licence not accepted."""


@dataclass(frozen=True, slots=True)
class ModelFile:
    """One file of a model, as the registry records it.

    Attributes:
        path: The file's path inside the repository.
        bytes: Its size in bytes; 0 while the entry is a candidate.
        sha256: Its SHA-256 as hex; empty while the entry is a candidate.
    """

    path: str
    bytes: int
    sha256: str

    @staticmethod
    def _from(record: ModelFileRecord) -> ModelFile:
        """Reads one file record."""
        return ModelFile(path=record['path'], bytes=record['bytes'], sha256=record['sha256'])


@dataclass(frozen=True, slots=True)
class ModelEntry:
    """One model of the registry.

    Attributes:
        name: What a recipe writes.
        status: How far the entry has been checked.
        role: What it is used for.
        endpoint: The Hub the files come from.
        repo: The repository.
        revision: The commit the files are pinned to.
        files: The files, with their sizes and checksums.
        spec: What a loader builds from them: the width (`dim`), the longest input (`max_length`), the pooling and
            the prefixes of a text encoder, and so on; empty for a tokeniser alone.
        license: The licence's identifier.
        license_class: Whether the licence is `permissive`, restricted or not accepted.
        gated: Whether the repository asks for a token.
        languages: The languages the model covers; empty when the registry records none.
    """

    name: str
    status: ModelStatus
    role: ModelRole
    endpoint: str
    repo: str
    revision: str
    files: tuple[ModelFile, ...]
    # The spec's fields depend on the model's role (a width, a pooling, prefixes), so it stays a JSON mapping.
    spec: Mapping[str, Json] = field(hash=False)
    license: str
    license_class: LicenseClass
    gated: bool
    languages: tuple[str, ...]

    @property
    def dim(self) -> int | None:
        """The width of the vectors the model makes, or None for a model that embeds nothing."""
        width = self.spec.get('dim')

        return width if isinstance(width, int) else None

    @staticmethod
    def _from(record: ModelEntryRecord) -> ModelEntry:
        """Reads one entry record, every key once."""
        source, card, spec = record['source'], record['card'], record['spec']
        # The one variant's fields, untagged; a kind without fields has none. Every field is a JSON value.
        fields = {} if isinstance(spec, str) else cast('dict[str, Json]', next(iter(spec.values())))

        return ModelEntry(
            name=record['name'],
            status=record['status'],
            role=record['role'],
            endpoint=source['endpoint'],
            repo=source['repo'],
            revision=source['revision'],
            files=tuple(ModelFile._from(file) for file in source['files']),
            spec=MappingProxyType(dict(fields)),
            license=card['license'],
            license_class=card['license_class'],
            gated=card['gated'],
            languages=tuple(card['languages']),
        )


@dataclass(frozen=True, slots=True)
class FileState:
    """One file of a model, and whether the store holds it.

    Attributes:
        path: The file's path inside the repository.
        bytes: Its size in bytes.
        key: Its artifact's key, or None while the registry records no checksum for it.
        present: Whether the store holds it.
    """

    path: str
    bytes: int
    key: str | None
    present: bool

    @staticmethod
    def _from(record: FileStateRecord) -> FileState:
        """Reads one file state record."""
        return FileState(path=record['path'], bytes=record['bytes'], key=record['key'], present=record['present'])


@dataclass(frozen=True, slots=True)
class ModelState:
    """What the store holds of one model's files.

    Attributes:
        name: The model's name.
        files: Each file with whether it is present.
    """

    name: str
    files: tuple[FileState, ...]

    @property
    def complete(self) -> bool:
        """Whether the model has files and the store holds every one."""
        return bool(self.files) and all(file.present for file in self.files)

    @property
    def missing(self) -> int:
        """How many files the store lacks."""
        return sum(not file.present for file in self.files)

    @property
    def missing_bytes(self) -> int:
        """How many bytes of files the store lacks."""
        return sum(file.bytes for file in self.files if not file.present)

    @staticmethod
    def _from(record: ModelStateRecord) -> ModelState:
        """Reads one model state record."""
        return ModelState(name=record['name'], files=tuple(FileState._from(file) for file in record['files']))


@dataclass(frozen=True, slots=True)
class Parity:
    """A text encoder's parity record: every difference from the reference, and whether the gate passed.

    Attributes:
        model: The model's name.
        revision: The commit the reference and the files are.
        passed: Whether every check held.
        failures: What failed; empty when the gate passed.
        key: The record's key in the store.
        outcome: Whether the record was `created` now or found.
        report: The whole record: bounds, loads, batches, controls.
    """

    model: str
    revision: str
    passed: bool
    failures: tuple[str, ...]
    key: str
    outcome: Outcome
    report: ParityReportRecord = field(hash=False)

    @staticmethod
    def _from(record: ParityRecord) -> Parity:
        """Reads one parity record."""
        report = record['report']

        return Parity(
            model=report['model'],
            revision=report['revision'],
            passed=record['passed'],
            failures=tuple(report['failures']),
            key=record['key'],
            outcome=record['outcome'],
            report=report,
        )


def registry() -> tuple[ModelEntry, ...]:
    """Lists every model of the registry.

    Returns:
        tuple[ModelEntry, ...]: One `ModelEntry` per model, in the registry's order.

    Raises:
        ModelError: No workspace encloses the working directory, or the registry does not read.

    Example:
        >>> import contextlib, tempfile
        >>> import the
        >>> demo = the.demo_workspace(tempfile.mkdtemp())
        >>> with contextlib.chdir(demo.root):
        ...     [entry.name for entry in the.models.registry()]
        ['tiny-bert']
    """
    return tuple(ModelEntry._from(record) for record in _native.registry())


def entry(name: str) -> ModelEntry:
    """Reads one model of the registry.

    Args:
        name (str): The model's name, as a recipe writes it.

    Returns:
        ModelEntry: The model.

    Raises:
        ModelError: The registry has no model of that name (the message lists the names).

    Example:
        >>> import contextlib, tempfile
        >>> import the
        >>> demo = the.demo_workspace(tempfile.mkdtemp())
        >>> with contextlib.chdir(demo.root):
        ...     the.models.entry('tiny-bert').dim
        64
    """
    return ModelEntry._from(_native.entry(name))


def status(store: Store, name: str) -> ModelState:
    """Says which of a model's files the store holds, with no network.

    Args:
        store (Store): The store the model's files are artifacts of.
        name (str): The model's name.

    Returns:
        ModelState: The model's files and whether each is present.

    Raises:
        ModelError: The registry has no such model.

    Example:
        >>> import contextlib, tempfile
        >>> import the
        >>> demo = the.demo_workspace(tempfile.mkdtemp())
        >>> store = the.Store(demo.store)
        >>> with contextlib.chdir(demo.root):
        ...     the.models.status(store, 'tiny-bert').missing
        0
    """
    return ModelState._from(_native.status(store, name))


def status_many(store: Store, names: Iterable[str]) -> tuple[ModelState, ...]:
    """Says which of several models' files the store holds, with no network, finding the registry once.

    Args:
        store (Store): The store the models' files are artifacts of.
        names (Iterable[str]): The models' names.

    Returns:
        tuple[ModelState, ...]: Each model's state, in the order of `names`.

    Raises:
        ModelError: The registry has no model of one of the names; nothing is read then.

    Example:
        >>> import contextlib, tempfile
        >>> import the
        >>> demo = the.demo_workspace(tempfile.mkdtemp())
        >>> store = the.Store(demo.store)
        >>> with contextlib.chdir(demo.root):
        ...     [state.name for state in the.models.status_many(store, ['tiny-bert'])]
        ['tiny-bert']
    """
    return tuple(ModelState._from(record) for record in _native.status_many(store, list(names)))


def pin(
    name: str, *, revision: str = 'main', token: str | None = None, write: bool = False, cancel: Cancel | None = None
) -> str:
    """Asks the Hub which commit a revision is and what it holds, and returns the registry entry for it.

    The owner runs this: it makes a few small requests and writes nothing unless `write` is true.

    Args:
        name (str): The model's name.
        revision (str): The branch, tag or commit to pin; the entry records the commit it resolves to.
        token (str | None): A Hub access token for a gated model; `THE_HF_TOKEN` when None.
        write (bool): Replace the model's table in `models/registry.toml` with the result.
        cancel (Cancel | None): Stops the requests when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        str: The entry's `[[model]]` table as TOML text, with every size and SHA-256 filled in.

    Raises:
        ModelError: The model is unknown, the Hub's answer lacks what is needed, a header fails the shape check, or
            the registry cannot be rewritten.
        KeyboardInterrupt: The requests were interrupted.

    Example:
        >>> the.models.pin('e5-base-v2')  # doctest: +SKIP
        '[[model]]...'
    """
    return _native.pin(name, revision=revision, token=token, write=write, cancel=cancel)


def fetch(store: Store, *names: str, token: str | None = None, cancel: Cancel | None = None) -> tuple[ModelState, ...]:
    """Downloads the files of some models that the store lacks: the one call that uses the network.

    Downloads resume a partial file and are checked against the registry's size and checksum as the bytes arrive; each
    file becomes an artifact. Ctrl-C stops the call with the finished files kept, and a rerun resumes after them.

    Args:
        store (Store): The store the files become artifacts of.
        *names (str): The models to fetch.
        token (str | None): A Hub access token for a gated model; `THE_HF_TOKEN` when None.
        cancel (Cancel | None): Stops the fetch when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        tuple[ModelState, ...]: One state per model, as `status` returns it, after the fetch.

    Raises:
        ModelError: A model is unknown, unpinned or of a licence that is not accepted, or a file differs from the
            registry's size or checksum.
        KeyboardInterrupt: The fetch was interrupted.

    Example:
        >>> the.models.fetch(the.Store(), 'e5-base-v2')  # doctest: +SKIP
        (ModelState(name='e5-base-v2', files=(...)),)
    """
    return tuple(ModelState._from(record) for record in _native.fetch(store, *names, token=token, cancel=cancel))


def add(store: Store, name: str, source: str | PathLike[str], *, cancel: Cancel | None = None) -> ModelState:
    """Imports a model's files from a folder, under the keys a fetch would give them.

    Every file is read once and checked against the registry's size and checksum before anything is published, so a
    wrong file publishes nothing. The folder's files are copied, never moved.

    Args:
        store (Store): The store the files become artifacts of.
        name (str): The model's name.
        source (str | PathLike[str]): The folder that holds the files, at the paths the registry lists.
        cancel (Cancel | None): Stops the import when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        ModelState: The model's state after the import.

    Raises:
        ModelError: The model is unknown, a file is missing from the folder, or differs from the registry's.

    Example:
        >>> the.models.add(the.Store(), 'e5-base-v2', 'downloads/e5-base-v2')  # doctest: +SKIP
        ModelState(name='e5-base-v2', files=(...))
    """
    return ModelState._from(_native.add(store, name, source, cancel=cancel))


def verify(store: Store, name: str, *, cancel: Cancel | None = None) -> ModelState:
    """Hashes a model's stored files again and compares them with the registry.

    Args:
        store (Store): The store the files are artifacts of.
        name (str): The model's name.
        cancel (Cancel | None): Stops the check when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        ModelState: The model's state after the check.

    Raises:
        ModelError: The model is unknown, or a stored file differs from the registry's size or checksum.
        KeyboardInterrupt: The check was interrupted.

    Example:
        >>> import contextlib, tempfile
        >>> import the
        >>> demo = the.demo_workspace(tempfile.mkdtemp())
        >>> store = the.Store(demo.store)
        >>> with contextlib.chdir(demo.root):
        ...     the.models.verify(store, 'tiny-bert').complete
        True
    """
    return ModelState._from(_native.verify(store, name, cancel=cancel))


def parity(store: Store, name: str, reference: str | PathLike[str], *, cancel: Cancel | None = None) -> Parity:
    """Runs a BERT-family encoder against reference outputs and records the result, or finds the record.

    The gate checks every stored file, the token ids, and the hidden states and pooled vectors in `f64` and `f32`
    against the reference. A gate that fails is recorded too: `failures` says why.

    Args:
        store (Store): The store the model's files and the record live in.
        name (str): The model's name.
        reference (str | PathLike[str]): The reference file (`.npz`) made by the reference implementation.
        cancel (Cancel | None): Stops the gate when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Parity: The record.

    Raises:
        TextError: A file is not in the store, the reference is malformed or names another revision, or the entry is
            not a BERT-family encoder.
        KeyboardInterrupt: The gate was interrupted.

    Example:
        >>> the.models.parity(the.Store(), 'tiny-bert', 'reference.npz')  # doctest: +SKIP
        Parity(model='tiny-bert', ...)
    """
    return Parity._from(_native.parity(store, name, reference, cancel=cancel))


__all__ = [
    'ROLES',
    'STATUSES',
    'BatchDiffRecord',
    'ControlRecord',
    'FileState',
    'FileStateRecord',
    'LicenseClass',
    'ModelCardRecord',
    'ModelEntry',
    'ModelEntryRecord',
    'ModelError',
    'ModelFile',
    'ModelFileRecord',
    'ModelRole',
    'ModelSourceRecord',
    'ModelSpecRecord',
    'ModelState',
    'ModelStateRecord',
    'ModelStatus',
    'Parity',
    'ParityRecord',
    'ParityReportRecord',
    'PoolingRecord',
    'PrefixesRecord',
    'StaticEmbeddingSpec',
    'StaticEmbeddingSpecRecord',
    'TextEncoderSpec',
    'TextEncoderSpecRecord',
    'TolerancesRecord',
    'add',
    'entry',
    'fetch',
    'parity',
    'pin',
    'registry',
    'status',
    'status_many',
    'verify',
]
