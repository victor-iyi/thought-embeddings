"""The content-addressed store: every expensive result is an artifact, produced once and found by its key.

An artifact's key is a BLAKE3 hash of what made it (its kind, producer, inputs and parameters), so the same recipe
always lands on the same key and is never computed twice. `Store()` opens the store the `the` command line uses;
`Store(root, remote)` opens any other, optionally backed by a shared remote tier.

Example:
    >>> import tempfile
    >>> from thought_embeddings.store import Store
    >>> store = Store(tempfile.mkdtemp())
    >>> key, outcome = store.put_bytes('demo.note', 'note.txt', b'hello')
    >>> outcome, store.put_bytes('demo.note', 'note.txt', b'hello')[1]
    ('created', 'hit')
"""

from .._native import store as _native

# Recipes, cards and metadata nest values whose keys are the dataset's or the user's, not a fixed set: the one open
# shape of the package, named once so no signature falls back to `object`.
type Json = None | bool | int | float | str | list[Json] | dict[str, Json]
"""A JSON value: `None`, a bool, a number, a string, a list of values, or an object of values by key.

Example:
    >>> from thought_embeddings.store import Json
    >>> value: Json = {'name': 'demo', 'sizes': [1, 2.5, None]}
    >>> Json.__value__
    None | bool | int | float | str | list[Json] | dict[str, Json]
"""

Key = _native.Key
Outcome = _native.Outcome
Verification = _native.Verification

Store = _native.Store
"""A content-addressed store on disk, optionally backed by a remote tier."""

Artifact = _native.Artifact
"""One published artifact, verified when `Store.artifact` found it: its key, kind, files and directory."""

StoreError = _native.StoreError
"""Raised by every store failure: a bad key or name, an I/O error, a corrupt artifact."""

StoreStatus = _native.StoreStatus
"""What `Store.status()` reports: artifacts, bytes, pins, quarantine and staging counts."""

__all__ = ['Artifact', 'Json', 'Key', 'Outcome', 'Store', 'StoreError', 'StoreStatus', 'Verification']
