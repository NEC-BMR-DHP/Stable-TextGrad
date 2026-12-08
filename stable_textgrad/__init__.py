"""Stable TextGrad (STextGrad) extensions of TextGrad (https://github.com/zou-group/textgrad).

The upstream package is used unmodified; this package subclasses / wraps it and
exposes the same top-level API, so code can use ``import stable_textgrad as tg``
in place of ``import textgrad as tg``.  :func:`optimize_prompt` runs the whole
STextGrad loop in one call.
"""
import os
import sys

from .cache_utils import get_cache_dir

# TextGrad opens its per-run ``<timestamp>.jsonl`` log at import time, in
# ``$TEXTGRAD_LOG_DIR`` (default ``./logs/``).  Keep it next to the on-disk cache
# (``<cwd>/logs/cache_textgrad`` or ``$TEXTGRAD_CACHE_DIR``) unless the variable is set.
_LOG_DIR_VAR = "TEXTGRAD_LOG_DIR"
if "textgrad" not in sys.modules and not os.getenv(_LOG_DIR_VAR):
    _saved_log_dir = os.environ.get(_LOG_DIR_VAR)
    os.environ[_LOG_DIR_VAR] = get_cache_dir(create=False)
    try:
        import textgrad  # noqa: F401
    finally:
        if _saved_log_dir is None:
            os.environ.pop(_LOG_DIR_VAR, None)
        else:
            os.environ[_LOG_DIR_VAR] = _saved_log_dir

from textgrad import (  # noqa: E402,F401
    DISABLE_LOGGING,
    LOG_DIR,
    SingletonBackwardEngine,
    Variable,
    __version__,
    logger,
    singleton_backward_engine,
)

from .autograd import aggregate, aggregate_proposal, sum  # noqa: E402,F401
from .config import set_backward_engine  # noqa: E402,F401
from .engine import EngineLM, get_engine  # noqa: E402,F401
from .loss import TextLoss  # noqa: E402,F401
from .model import BlackboxLLM  # noqa: E402,F401
from .optimizer import TGD, TSGDM, TextualGradientDescent, TSGDMOptimizer  # noqa: E402,F401
from .optimize import optimize_prompt  # noqa: E402,F401
