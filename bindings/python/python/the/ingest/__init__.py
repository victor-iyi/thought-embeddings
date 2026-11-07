"""`the.ingest`: the same module as `thought_embeddings.ingest` (a typing shell).

At run time `import the` aliases this name to the real module, so this file never executes.
"""

from thought_embeddings.ingest import *
from thought_embeddings.ingest import __all__ as __all__
