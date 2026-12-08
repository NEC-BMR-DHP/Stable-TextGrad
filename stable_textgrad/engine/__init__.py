from textgrad.engine import _check_if_multimodal, validate_multimodal_engine  # noqa: F401
from textgrad.engine import __ENGINE_NAME_SHORTCUTS__, __MULTIMODAL_ENGINES__  # noqa: F401
from textgrad.engine_experimental.litellm import LiteLLMEngine

from .base import CachedEngine, EngineLM  # noqa: F401


def _supports_temperature(engine_name: str) -> bool:
    """Whether the engine selected by ``engine_name`` accepts ``temperature``.

    Mirrors the dispatch order of :func:`get_engine`: only the engines that
    store a default sampling temperature (OpenAI/Azure/Ollama, Bedrock,
    LiteLLM-vLLM, vLLM) can honour it; the others would silently ignore the
    keyword and keep decoding greedily.
    """
    if engine_name.startswith("experimental:"):
        return False
    if engine_name.startswith("azure") or engine_name.startswith("bedrock-"):
        return True
    if ("gpt-4" in engine_name) or ("gpt-3.5" in engine_name):
        return True
    if any(key in engine_name for key in ("claude", "gemini", "together")):
        return False
    if engine_name in ["command-r-plus", "command-r", "command", "command-light"]:
        return False
    if engine_name.startswith("ollama") or "litellm" in engine_name or "vllm" in engine_name:
        return True
    return False


def get_engine(engine_name: str, **kwargs) -> EngineLM:
    """Same dispatch as ``textgrad.get_engine``, plus Bedrock and LiteLLM-vLLM and a
    ``temperature`` keyword; the engines that honour it are the subclasses in this package."""
    if engine_name in __ENGINE_NAME_SHORTCUTS__:
        engine_name = __ENGINE_NAME_SHORTCUTS__[engine_name]

    if "seed" in kwargs and "gpt-4" not in engine_name and "gpt-3.5" not in engine_name and "gpt-35" not in engine_name:
        raise ValueError(f"Seed is currently supported only for OpenAI engines, not {engine_name}")

    if "cache" in kwargs and "experimental" not in engine_name:
        raise ValueError(f"Cache is currently supported only for LiteLLM engines, not {engine_name}")

    if kwargs.get("temperature") is not None and not _supports_temperature(engine_name):
        raise ValueError(
            f"temperature is currently supported only for the OpenAI/Azure/Ollama, "
            f"Bedrock and (Lite)vLLM engines, not {engine_name}"
        )
    if "temperature" in kwargs and kwargs["temperature"] is None:
        # None means "keep the engine default" (deterministic decoding).
        kwargs.pop("temperature")

    # check if engine_name starts with "experimental:"
    if engine_name.startswith("experimental:"):
        engine_name = engine_name.split("experimental:")[1]
        return LiteLLMEngine(model_string=engine_name, **kwargs)
    elif engine_name.startswith("azure"):
        from .openai import AzureChatOpenAI
        # remove engine_name "azure-" prefix
        engine_name = engine_name[6:]
        return AzureChatOpenAI(model_string=engine_name, **kwargs)
    elif engine_name.startswith("bedrock-"):
        from .bedrock import ChatBedrockEngine
        engine_name = engine_name.replace("bedrock-", "")
        return ChatBedrockEngine(model_string=engine_name, **kwargs)
    elif (("gpt-4" in engine_name) or ("gpt-3.5" in engine_name)):
        from .openai import ChatOpenAI
        return ChatOpenAI(model_string=engine_name, is_multimodal=_check_if_multimodal(engine_name), **kwargs)
    elif "claude" in engine_name:
        from textgrad.engine.anthropic import ChatAnthropic
        return ChatAnthropic(model_string=engine_name, is_multimodal=_check_if_multimodal(engine_name), **kwargs)
    elif "gemini" in engine_name:
        from textgrad.engine.gemini import ChatGemini
        return ChatGemini(model_string=engine_name, **kwargs)
    elif "together" in engine_name:
        from textgrad.engine.together import ChatTogether
        engine_name = engine_name.replace("together-", "")
        return ChatTogether(model_string=engine_name, **kwargs)
    elif engine_name in ["command-r-plus", "command-r", "command", "command-light"]:
        from textgrad.engine.cohere import ChatCohere
        return ChatCohere(model_string=engine_name, **kwargs)
    elif engine_name.startswith("ollama"):
        from .openai import ChatOpenAI, OLLAMA_BASE_URL
        model_string = engine_name.replace("ollama-", "")
        return ChatOpenAI(
            model_string=model_string,
            base_url=OLLAMA_BASE_URL,
            **kwargs
        )
    elif "litellm" in engine_name:
        if "async-litellm" in engine_name:
            from .litellm import ChatLiteLLMVLLM
            engine_name = engine_name.replace("async-litellm-vllm-", "")
            return ChatLiteLLMVLLM(model_string=engine_name, **kwargs)
        elif "litellm-vllm" in engine_name:
            from .litellm import ChatLiteLLMVLLM
            engine_name = engine_name.replace("litellm-vllm-", "")
            return ChatLiteLLMVLLM(model_string=engine_name, **kwargs)
    elif "vllm" in engine_name:
        from .vllm import ChatVLLM
        engine_name = engine_name.replace("vllm-", "")
        return ChatVLLM(model_string=engine_name, **kwargs)
    elif "groq" in engine_name:
        from textgrad.engine.groq import ChatGroq
        engine_name = engine_name.replace("groq-", "")
        return ChatGroq(model_string=engine_name, **kwargs)
    else:
        raise ValueError(f"Engine {engine_name} not supported")
