"""zte: thought embeddings from EEG, built natively in Rust.

The heavy lifting lives in the Rust crates; this package re-exports the extension module `zte.zte`, so everything is
imported from `zte` directly and the Python API and the `zte-rs` command line never diverge.
"""

from .zte import CrateStatus, Store, StoreError, StoreStatus, __version__, crates

__all__ = ['CrateStatus', 'Store', 'StoreError', 'StoreStatus', '__version__', 'crates']
