"""Colab's notebook secrets."""

class SecretNotFoundError(Exception):
    """No secret has that name."""

class NotebookAccessError(Exception):
    """The notebook was not granted access to the secret."""

def get(key: str) -> str:
    """The value of the Colab secret `key`."""
