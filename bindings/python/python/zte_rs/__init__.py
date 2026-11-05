"""zte-rs: thought embeddings from EEG, built natively in Rust.

The heavy lifting lives in the Rust crates; this package is a thin, typed layer over them, so the Python API and the
`zte-rs` command line never diverge.

Example:
    >>> import tempfile
    >>> import zte_rs
    >>> store = zte_rs.Store(tempfile.mkdtemp())
    >>> key, outcome = store.put_bytes('demo.note', 'note.txt', b'hello')
    >>> outcome, store.put_bytes('demo.note', 'note.txt', b'hello') == (key, 'hit')
    ('created', True)

"""

from zte_rs._zte_rs import Store, StoreError, __version__, crates

__all__ = ['Store', 'StoreError', '__version__', 'crates']
