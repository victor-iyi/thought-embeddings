"""`the.models`: the same module as `thought_embeddings.models` (a typing shell).

At run time `import the` aliases this name to the real module, so this file never executes.
"""

from thought_embeddings.models import *
from thought_embeddings.models import __all__ as __all__
