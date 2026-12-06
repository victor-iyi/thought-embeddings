"""`the.text`: the same module as `thought_embeddings.text` (a typing shell).

At run time `import the` aliases this name to the real module, so this file never executes.
"""

from thought_embeddings.text import *
from thought_embeddings.text import __all__ as __all__
