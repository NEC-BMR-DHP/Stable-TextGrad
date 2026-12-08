import math
from typing import List

import diskcache as dc
from textgrad.engine.base import CachedEngine as _UpstreamCachedEngine
from textgrad.engine.base import EngineLM as _UpstreamEngineLM

from ..cache_utils import is_cache_bypassed, is_cache_enabled

# TextGrad's historical sampling setting: deterministic decoding.
DEFAULT_TEMPERATURE = 0


def validate_temperature(temperature):
    """Return ``temperature`` as a float, or ``None`` when it is not set.

    ``None`` means "no engine-level default", i.e. every call falls back to
    :data:`DEFAULT_TEMPERATURE` unless it passes its own value.
    """
    if temperature is None:
        return None
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError(
            f"temperature must be a finite, non-negative number, got {temperature!r}"
        )
    return temperature


class EngineLM(_UpstreamEngineLM):
    # Sampling temperature used when a call does not specify one. Engines set
    # this from the ``temperature`` keyword of their constructor
    # (i.e. ``get_engine(engine_name, temperature=...)``), so that TextGrad's
    # internal calls (forward pass, backward engine, optimizer, evaluator),
    # which never pass a temperature, share the same setting.
    default_temperature: float = DEFAULT_TEMPERATURE

    def _resolve_temperature(self, temperature=None):
        """Per-call temperature wins; otherwise use the engine default."""
        if temperature is not None:
            return temperature
        default = getattr(self, "default_temperature", DEFAULT_TEMPERATURE)
        return DEFAULT_TEMPERATURE if default is None else default

    def batch_generate(self, prompts: List[str], system_prompt=None, **kwargs) -> List[str]:
        """
        Optional batch interface.
        Engines that support batched requests (e.g. litellm.batch_completion) can
        override this to send many prompts at once. Engines that do not support
        batching can rely on callers to use the synchronous generate().

        :param prompts: A list of prompt strings to process in one batch.
        :param system_prompt: Optional shared system prompt applied to every prompt.
        :return: A list of response strings, in the same order/length as `prompts`.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not implement batch_generate().")


class CachedEngine(_UpstreamCachedEngine):
    """Disk-cached engine mixin.

    Caching can be turned off globally with ``TEXTGRAD_DISABLE_CACHE=1``
    (``--disable_cache`` in the experiment scripts): no cache database is
    created and every lookup misses.
    """

    def __init__(self, cache_path):
        # No super().__init__(): the upstream initialiser opens the cache
        # unconditionally, and in this package's engines the next class in the MRO
        # is the upstream engine whose constructor must not run.
        self.cache_path = cache_path
        self.cache_enabled = is_cache_enabled()
        self.cache = dc.Cache(cache_path) if self.cache_enabled else None

    def _cache_key(self, prompt: str, temperature=None) -> str:
        """Namespace cached responses by sampling temperature.

        Deterministic decoding (``temperature`` 0 or ``None``) keeps the
        historical key so existing cache databases stay valid; sampled runs get
        their own entry per temperature instead of reusing greedy responses.
        """
        if not temperature:
            return prompt
        return f"[temperature={temperature}]\n{prompt}"

    def _check_cache(self, prompt: str):
        if not self.cache_enabled or is_cache_bypassed():
            return None
        if prompt in self.cache:
            return self.cache[prompt]
        else:
            return None

    def _save_cache(self, prompt: str, response: str):
        if not self.cache_enabled or is_cache_bypassed():
            return
        self.cache[prompt] = response

    def __getstate__(self):
        # Remove the cache from the state before pickling
        state = self.__dict__.copy()
        state.pop('cache', None)
        return state

    def __setstate__(self, state):
        # Restore the cache after unpickling
        self.__dict__.update(state)
        self.cache_enabled = state.get('cache_enabled', is_cache_enabled())
        self.cache = dc.Cache(self.cache_path) if self.cache_enabled else None
