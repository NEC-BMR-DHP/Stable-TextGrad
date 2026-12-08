from typing import Union

from textgrad.config import SingletonBackwardEngine

from .engine import EngineLM, get_engine


def resolve_engine(engine):
    """Turn an engine name into an engine with the :func:`get_engine` of this package; anything else is returned as is.

    Upstream constructors resolve engine names with ``textgrad.get_engine``, which
    would build the upstream engines, so the classes of this package resolve names first.
    """
    if isinstance(engine, str):
        return get_engine(engine)
    return engine


def set_backward_engine(engine: Union[EngineLM, str], override: bool = False, **kwargs):
    singleton_backward_engine = SingletonBackwardEngine()
    if isinstance(engine, str):
        engine = get_engine(engine, **kwargs)
    singleton_backward_engine.set_engine(engine, override=override)


def validate_engine_or_get_default(engine):
    if (engine is None) and (SingletonBackwardEngine().get_engine() is None):
        raise Exception(
            "No engine provided. Either provide an engine as the argument to this call, or use `textgrad.set_backward_engine(engine)` to set the backward engine.")
    elif engine is None:
        engine = SingletonBackwardEngine().get_engine()
    if isinstance(engine, str):
        engine = get_engine(engine)
    return engine
