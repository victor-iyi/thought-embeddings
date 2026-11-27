"""Colab's Drive mount."""

def mount(mountpoint: str, force_remount: bool = ..., timeout_ms: int = ..., readonly: bool = ...) -> None:
    """Mounts the user's Google Drive at `mountpoint`, asking for consent in the front end."""

def flush_and_unmount(timeout_ms: int = ...) -> None:
    """Writes pending changes to Drive and unmounts it."""
