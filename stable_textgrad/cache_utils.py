"""Central place that decides where TextGrad stores its on-disk caches.

Historically TextGrad used the OS level user cache directory
(e.g. ``~/.cache/textgrad`` on Linux or
``%LOCALAPPDATA%\\textgrad\\Cache`` on Windows).  For this project we keep the
cache next to the code so that it is easy to inspect/clear per experiment and
easy to exclude from git.

Default: ``<cwd>/logs/cache_textgrad`` (scripts are launched from the project
root, see ``bash_scripts/*.sh``).  Override with the ``TEXTGRAD_CACHE_DIR`` env
var.

This directory is also the default destination of the per-run ``<timestamp>.jsonl``
logs (see ``stable_textgrad/__init__.py``), so a run's cache and logs stay together.
"""

import os
import re
import threading
from contextlib import contextmanager

DEFAULT_CACHE_DIR_NAME = os.path.join("logs", "cache_textgrad")
CACHE_DIR_ENV_VAR = "TEXTGRAD_CACHE_DIR"
# Characters Windows does not allow in file names; model aliases such as ``qwen3:32B`` contain ``:``.
_WINDOWS_INVALID_FILE_CHARS = re.compile(r'[<>:"|?*]')

# Set ``TEXTGRAD_DISABLE_CACHE=1`` (e.g. via ``--disable_cache`` in the
# experiment scripts) to bypass the on-disk cache entirely: engines then
# neither read nor write cached responses.  This mirrors DSPy's
# ``dspy.configure_cache(enable_disk_cache=False)``.
CACHE_DISABLED_ENV_VAR = "TEXTGRAD_DISABLE_CACHE"
_FALSY = {"", "0", "false", "no", "off"}


def is_cache_enabled() -> bool:
    """Return ``False`` when the on-disk cache is disabled via the env var."""
    value = os.getenv(CACHE_DISABLED_ENV_VAR)
    if value is None:
        return True
    return value.strip().lower() in _FALSY


# ``bypass_cache()`` turns the cache off for the *calling thread only* and only
# for the duration of a ``with`` block.  Sampling-based optimizers such as
# TSGD-M need it: the same (system prompt, user prompt) pair is sent to the
# optimizer LLM many times (whenever the same historical prompt is picked again)
# and, with the cache enabled, every repeat would return the very first sample,
# i.e. the "stochastic" update would silently become deterministic.
_bypass_state = threading.local()


def is_cache_bypassed() -> bool:
    """Whether the calling thread is currently inside :func:`bypass_cache`."""
    return getattr(_bypass_state, "depth", 0) > 0


@contextmanager
def bypass_cache():
    """Neither read from nor write to the LM cache inside the ``with`` block."""
    _bypass_state.depth = getattr(_bypass_state, "depth", 0) + 1
    try:
        yield
    finally:
        _bypass_state.depth -= 1


def get_cache_dir(*subpaths: str, create: bool = True) -> str:
    """Return the TextGrad cache directory (optionally a sub-directory of it).

    :param subpaths: Optional path components appended to the cache root.
    :param create: Create the resulting directory if it does not exist yet.
    :return: Absolute path to the cache directory.
    """
    root = os.getenv(CACHE_DIR_ENV_VAR) or os.path.join(os.getcwd(), DEFAULT_CACHE_DIR_NAME)
    path = os.path.abspath(os.path.join(root, *subpaths) if subpaths else root)

    if create:
        os.makedirs(path, exist_ok=True)

    return path


def safe_file_name(name: str) -> str:
    """``name`` with the characters Windows rejects replaced by ``_`` (on Windows only).

    Elsewhere ``name`` is returned unchanged, so existing cache files keep their names.
    """
    if os.name == "nt":
        return _WINDOWS_INVALID_FILE_CHARS.sub("_", name)
    return name
