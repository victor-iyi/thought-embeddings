"""The content-addressed store: every expensive result is an artifact, produced once and found by its key.

An artifact's key is a BLAKE3 hash of what made it (its kind, producer, inputs and parameters), so the same recipe
always lands on the same key and is never computed twice. `Store()` opens the store the `zte-rs` command line uses;
`Store(root, remote)` opens any other, optionally backed by a shared remote tier.

Example:
    >>> import tempfile
    >>> from zte.store import Store
    >>> store = Store(tempfile.mkdtemp())
    >>> key, outcome = store.put_bytes('demo.note', 'note.txt', b'hello')
    >>> outcome, store.put_bytes('demo.note', 'note.txt', b'hello')[1]
    ('created', 'hit')
"""

from ..zte import store as _native

Store = _native.Store
StoreError = _native.StoreError
StoreStatus = _native.StoreStatus

__all__ = ['Store', 'StoreError', 'StoreStatus']
