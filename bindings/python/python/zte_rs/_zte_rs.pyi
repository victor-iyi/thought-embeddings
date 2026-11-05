"""Type stubs for the native module `zte_rs._zte_rs`."""

from os import PathLike
from pathlib import Path
from typing import Literal, TypedDict

__version__: str

type Outcome = Literal['created', 'hit', 'fetched', 'raced']
type Verification = Literal['hashed', 'stamped']

class CrateStatus(TypedDict):
    """Where one crate stands against the implementation plan."""

    name: str
    phase: int
    built: bool
    summary: str

class StoreStatus(TypedDict):
    """Counts reported by `Store.status`."""

    root: Path
    artifacts: int
    bytes: int
    pins: int
    stale_staging: int
    quarantined: int
    remote: str | None

class StoreError(Exception):
    """An error raised by the zte-rs store."""

class Store:
    """The content-addressed store."""

    def __init__(self, root: str | PathLike[str], remote: str | PathLike[str] | None = None) -> None: ...
    def status(self) -> StoreStatus: ...
    def keys(self) -> list[str]: ...
    def put_bytes(self, kind: str, name: str, data: bytes, params_json: str = '{}') -> tuple[str, Outcome]: ...
    def path(self, key: str, name: str) -> Path | None: ...
    def verify(self, key: str, force: bool = False) -> Verification: ...
    def pin(self, name: str, key: str) -> None: ...
    def pins(self) -> list[tuple[str, str]]: ...

def crates() -> list[CrateStatus]: ...
