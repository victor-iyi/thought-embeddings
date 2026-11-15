"""`the.view`: the same module as `thought_embeddings.view` (a typing shell).

At run time `import the` aliases this name to the real module, so this file never executes.
"""

from thought_embeddings.view import *
from thought_embeddings.view import __all__ as __all__
