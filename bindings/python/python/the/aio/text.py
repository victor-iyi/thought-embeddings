"""`the.aio.text`: the same module as `thought_embeddings.aio.text` (a typing shell).

At run time `import the` aliases this name to the real module, so this file never executes.
"""

from thought_embeddings.aio.text import *
from thought_embeddings.aio.text import __all__ as __all__
