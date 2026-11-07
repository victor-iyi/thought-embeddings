"""`the.store`: the same module as `thought_embeddings.store` (a typing shell).

At run time `import the` aliases this name to the real module, so this file never executes.
"""

from thought_embeddings.store import *
from thought_embeddings.store import __all__ as __all__
