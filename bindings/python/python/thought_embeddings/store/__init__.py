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

__all__ = ['Artifact', 'Key', 'Outcome', 'Store', 'StoreError', 'StoreStatus', 'Verification']
