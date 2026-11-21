"""`the.aio`: the same module as `thought_embeddings.aio` (a typing shell).

At run time `import the` aliases this name to the real module, so this file never executes.
"""

from thought_embeddings.aio import *
from thought_embeddings.aio import __all__ as __all__
