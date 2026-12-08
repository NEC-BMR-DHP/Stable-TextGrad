r"""Chat clients of the LLM APIs configured in ``.env`` -- without TextGrad or DSPy.

A :class:`ChatClient` sends one request -- a system prompt and one user
message -- to one model of one provider and retries the transient errors.  It
is shared by

* ``evaluation/evaluation.py``: the final evaluation of an optimized prompt on
  the test split (the prompt is the system message, every test input a user
  message);
* ``experiment_py/textgrad_vanilla_w-revert-judge.py``: the LLM-as-a-judge of
  the validation / test evaluations (``metrics_common.LLMJudge``), so that the
  judge does not go through TextGrad's engines.

The providers (their settings come from ``.env``, see ``api_config.py``):

``litellm``
    vLLM behind LiteLLM (OpenAI-compatible): ``LITELLM_BASE_URL`` /
    ``LITELLM_API_KEY``.  ``chat_template_kwargs.enable_thinking`` is set to
    ``false`` as in TextGrad's LiteLLM engine, and the LiteLLM host is put on
    ``NO_PROXY`` (``LITELLM_BYPASS_PROXY=0`` keeps the proxy).
``ngs``
    NGS API (Azure OpenAI-compatible; the model is the deployment):
    ``AZURE_OPENAI_API_BASE`` / ``AZURE_OPENAI_API_KEY`` /
    ``AZURE_OPENAI_API_VERSION``.  By default the requests are spaced by 1 s
    (:data:`DEFAULT_MIN_INTERVAL`).
``ollama``
    Ollama (OpenAI-compatible): ``OLLAMA_BASE_URL``.
``bedrock``
    AWS Bedrock (Converse API, needs ``boto3``): ``AWS_ACCESS_KEY_ID`` /
    ``AWS_SECRET_ACCESS_KEY`` [/ ``AWS_SESSION_TOKEN``] / ``region_name`` /
    ``service_name``.

:func:`split_model_name` tells the provider, and the model name the API
expects, from a TextGrad engine name (``async-litellm-vllm-<model>``,
``litellm-vllm-<model>``, ``azure-<model>``, ``ollama-<model>``,
``bedrock-<model>``) or from a LiteLLM model name of the DSPy scripts
(``openai/<model>``, ``azure/<model>``, ``ollama_chat/<model>``, ...).

Every request sends the temperature and ``max_tokens`` (default 2000, as
TextGrad's engines).  Unlike TextGrad's engines, no ``top_p`` is sent and
nothing is cached.  The SDKs' own retries are turned off:
:meth:`ChatClient.complete` retries the transient errors (connection errors /
timeouts, 408 / 409 / 429 / 5xx, Bedrock throttling, an answer without any
choice) ``max_retries`` times, waiting :data:`RETRY_WAIT_MIN` seconds, then
twice as long each time up to :data:`RETRY_WAIT_MAX`, and then raises the last
error.  A setup problem (unknown provider, missing package or ``.env``
setting) raises :class:`LLMClientError` before anything is sent.  API keys are
neither printed nor written.

The code was moved here from ``evaluation/evaluation.py`` (which imports it
back) without changing what is sent; the setup errors are now
:class:`LLMClientError` instead of the ``EvaluationError`` of that script, and
:attr:`ChatClient.min_interval` tells the spacing of a client.

This is a helper module, not an experiment: it has no runner in
``bash_scripts/``.  It imports neither ``dspy`` nor ``textgrad``; ``openai`` /
``boto3`` are imported only when a client of their provider is built.
"""

from __future__ import annotations

import os
import random
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

# ``api_config`` / ``result_logging`` live next to this file (the project root).
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from api_config import (  # noqa: E402
    bedrock_api_config,
    litellm_vllm_api_config,
    ngs_api_config,
    ollama_api_config,
)
from result_logging import describe_error, get_logger  # noqa: E402

__all__ = [
    "BEDROCK_TRANSIENT_CODES",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_MIN_INTERVAL",
    "DEFAULT_NUM_THREADS",
    "DEFAULT_TIMEOUT",
    "LITELLM_EXTRA_BODY",
    "MODEL_NAME_PREFIXES",
    "NGS_DEFAULT_API_VERSION",
    "PROVIDERS",
    "RETRY_WAIT_MAX",
    "RETRY_WAIT_MIN",
    "ChatClient",
    "Completion",
    "EmptyResponseError",
    "LLMClientError",
    "ModelChoice",
    "RequestPacer",
    "SendFunction",
    "build_client",
    "split_model_name",
]


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
# The APIs configured in .env (see api_config.py).
PROVIDERS: Tuple[str, ...] = ("litellm", "ngs", "ollama", "bedrock")

# Name prefix -> provider.  The prefix is removed to get the model name the API expects.
MODEL_NAME_PREFIXES: Tuple[Tuple[str, str], ...] = (
    # TextGrad engine names (tg.get_engine, stable_textgrad/engine/__init__.py)
    ("async-litellm-vllm-", "litellm"),
    ("litellm-vllm-", "litellm"),
    ("azure-", "ngs"),
    ("ollama-", "ollama"),
    ("bedrock-", "bedrock"),
    # LiteLLM model names of the DSPy scripts (dspy.LM(model="<prefix>/<model>"))
    ("openai/", "litellm"),
    ("hosted_vllm/", "litellm"),
    ("litellm_proxy/", "litellm"),
    ("azure/", "ngs"),
    ("ollama_chat/", "ollama"),
    ("ollama/", "ollama"),
    ("bedrock/", "bedrock"),
)

DEFAULT_MAX_TOKENS = 2000  # max_tokens of TextGrad's engines
DEFAULT_MAX_RETRIES = 5
DEFAULT_TIMEOUT = 1800.0  # seconds per request (LITELLM_TIMEOUT of TextGrad's LiteLLM engine)
# Concurrent requests (--num_threads of evaluation/evaluation.py) and the minimum seconds between the
# starts of two requests of one client, per provider.
DEFAULT_NUM_THREADS: Dict[str, int] = {"litellm": 8, "ollama": 4, "ngs": 1, "bedrock": 2}
DEFAULT_MIN_INTERVAL: Dict[str, float] = {"litellm": 0.0, "ollama": 0.0, "ngs": 1.0, "bedrock": 0.0}
# Wait before the first retry, doubled for every further one up to RETRY_WAIT_MAX (LiteLLM's
# router cooldown_time), plus up to 1 s of jitter: 5 retries span more than a minute.
RETRY_WAIT_MIN = 2.0
RETRY_WAIT_MAX = 60.0
NGS_DEFAULT_API_VERSION = "2023-07-01-preview"  # default of TextGrad's AzureChatOpenAI
# Sent with every LiteLLM request, as TextGrad's LiteLLM engine does (no thinking block, e.g. Qwen3).
LITELLM_EXTRA_BODY: Dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}}
# Error codes of Bedrock that are worth a retry.
BEDROCK_TRANSIENT_CODES = frozenset({
    "ThrottlingException", "TooManyRequestsException", "ServiceUnavailableException", "ServiceUnavailable",
    "InternalServerException", "InternalFailure", "ModelNotReadyException", "ModelTimeoutException",
    "RequestTimeout", "RequestTimeoutException",
})

_log = get_logger("llm_client")


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class LLMClientError(Exception):
    """A problem of the client setup (provider, package, ``.env`` setting): nothing has been sent."""


class EmptyResponseError(RuntimeError):
    """The API answered without any choice (retried like a transient error)."""


# --------------------------------------------------------------------------- #
# LLM choice
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelChoice:
    """The LLM of a client and where its settings come from."""

    provider: str             # litellm / ngs / ollama / bedrock
    model: str                # the model name of the API (LiteLLM model / NGS deployment / Ollama model / Bedrock id)
    temperature: float
    logged_name: str          # the name as given (run_start.models, --model, --evaluation_engine, ...)
    source: str               # where the name comes from, e.g. "run_start.models.<role>" or "--model"
    temperature_source: str   # where the temperature comes from, e.g. "--temperature" or a default


def split_model_name(name: str, provider: Optional[str] = None) -> Tuple[str, str]:
    """``(provider, model name of the API)`` of a TextGrad engine name, a DSPy model name or a bare name.

    The prefix of a TextGrad engine name (``async-litellm-vllm-``, ``azure-``, ...)
    or of a LiteLLM model name (``openai/``, ``azure/``, ``ollama_chat/``, ...)
    tells the provider and is removed; ``provider`` (e.g. ``--provider`` of
    ``evaluation/evaluation.py``) wins over the one of the prefix.  A bare name
    needs ``provider``.

    :raises LLMClientError: ``name`` has none of :data:`MODEL_NAME_PREFIXES` and
        no ``provider`` is given (e.g. TextGrad engines such as ``gpt-4o``).
    """
    for prefix, prefix_provider in MODEL_NAME_PREFIXES:
        if name.startswith(prefix) and len(name) > len(prefix):
            return provider or prefix_provider, name[len(prefix):]
    if provider is None:
        prefixes = ", ".join(prefix for prefix, _ in MODEL_NAME_PREFIXES)
        raise LLMClientError(f"cannot tell the provider of the model {name!r}: it has none of the prefixes "
                             f"{prefixes}; give the provider ({' / '.join(PROVIDERS)}), e.g. with --provider "
                             "of evaluation/evaluation.py")
    return provider, name


# --------------------------------------------------------------------------- #
# API clients
# --------------------------------------------------------------------------- #
# send(system_prompt, user_text) -> (response text, finish reason)
SendFunction = Callable[[str, str], Tuple[str, Optional[str]]]


@dataclass(frozen=True)
class Completion:
    """The response to one input."""

    text: str
    finish_reason: Optional[str]
    attempts: int
    seconds: float


class RequestPacer:
    """Spaces the starts of the requests (of all threads together) by at least ``min_interval`` seconds."""

    def __init__(self, min_interval: float):
        self.min_interval = max(0.0, float(min_interval))
        self._lock = threading.Lock()
        self._next_start = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            if self._next_start > now:
                time.sleep(self._next_start - now)
                now = self._next_start
            self._next_start = now + self.min_interval


class ChatClient:
    """One LLM of one provider: sends (system prompt, input) and retries the transient errors.

    Thread-safe: several threads may call :meth:`complete` at once (the
    :class:`RequestPacer` spaces their requests).
    """

    def __init__(self, *, provider: str, model: str, endpoint: str, send: SendFunction,
                 is_transient: Callable[[BaseException], bool], request_options: Dict[str, Any],
                 max_retries: int, min_interval: float):
        self.provider = provider
        self.model = model
        self.endpoint = endpoint                # for the console only (never written)
        self.request_options = request_options  # sent with every request besides the model and the messages
        self.max_retries = max_retries
        self._send = send
        self._is_transient = is_transient
        self._pacer = RequestPacer(min_interval)

    @property
    def min_interval(self) -> float:
        """Minimum seconds between the starts of two requests of this client."""
        return self._pacer.min_interval

    def complete(self, system_prompt: str, user_text: str) -> Completion:
        """The response to ``user_text``; the last error once the retries are used up (or a permanent error)."""
        started = time.perf_counter()
        attempts = self.max_retries + 1
        for attempt in range(1, attempts + 1):
            self._pacer.wait()
            try:
                text, finish_reason = self._send(system_prompt, user_text)
            except Exception as error:
                if attempt >= attempts or not self._is_transient(error):
                    raise
                delay = min(RETRY_WAIT_MAX, RETRY_WAIT_MIN * 2 ** (attempt - 1)) + random.uniform(0.0, 1.0)
                _log.warning("%s / %s: %s -- retry %d/%d in %.1fs", self.provider, self.model,
                             describe_error(error), attempt, self.max_retries, delay)
                time.sleep(delay)
                continue
            return Completion(text=text, finish_reason=finish_reason, attempts=attempt,
                              seconds=time.perf_counter() - started)
        raise AssertionError("unreachable")  # the loop returns or raises


def _load_env(loader: Callable[..., str], env_file: Optional[str]) -> str:
    """Load ``.env`` with an ``api_config`` loader (``display=False``: no key is printed); return its path."""
    try:
        return loader(env_file, display=False)
    except FileNotFoundError as error:
        raise LLMClientError(str(error)) from error


def _require_env(name: str, provider: str, env_path: str) -> str:
    value = os.getenv(name)
    if not value:
        raise LLMClientError(f"{name} is not set (needed by the {provider} provider; env file: {env_path})")
    return value


def _import_openai():
    try:
        import openai
    except ImportError as error:
        raise LLMClientError("the litellm / ngs / ollama providers need the openai package "
                             "(pip install openai)") from error
    return openai


def _openai_is_transient(error: BaseException) -> bool:
    """Connection errors / timeouts, 408, 409, 429 and 5xx (e.g. LiteLLM's 504 while a worker cools down)."""
    import openai

    if isinstance(error, (openai.APIConnectionError, EmptyResponseError)):  # incl. APITimeoutError
        return True
    if isinstance(error, openai.APIStatusError):
        return error.status_code in (408, 409, 429) or error.status_code >= 500
    return False


def _openai_sender(client: Any, model: str, *, temperature: float, max_tokens: int,
                   extra_body: Optional[Dict[str, Any]] = None) -> Tuple[SendFunction, Dict[str, Any]]:
    """``send`` for an OpenAI-compatible chat completions API, and the options it sends."""
    options: Dict[str, Any] = {"temperature": temperature, "max_tokens": max_tokens}
    if extra_body:
        options["extra_body"] = extra_body

    def send(system_prompt: str, user_text: str) -> Tuple[str, Optional[str]]:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}],
            **options,
        )
        choices = getattr(response, "choices", None) or []
        if not choices:
            raise EmptyResponseError("the API returned no choices")
        choice = choices[0]
        content = choice.message.content if choice.message is not None else None
        return ("" if content is None else str(content)), choice.finish_reason

    return send, options


def _bedrock_is_transient(error: BaseException) -> bool:
    """Connection errors / timeouts, throttling and 5xx of Bedrock."""
    from botocore.exceptions import ClientError, ConnectionError as BotoConnectionError, HTTPClientError

    if isinstance(error, (BotoConnectionError, HTTPClientError)):  # incl. read / connect timeouts
        return True
    if isinstance(error, ClientError):
        code = (error.response.get("Error") or {}).get("Code")
        status = (error.response.get("ResponseMetadata") or {}).get("HTTPStatusCode")
        return code in BEDROCK_TRANSIENT_CODES or status == 429 or (isinstance(status, int) and status >= 500)
    return False


def build_client(choice: ModelChoice, *, max_tokens: int, timeout: float, max_retries: int,
                 min_interval: float, env_file: Optional[str]) -> ChatClient:
    """The :class:`ChatClient` of ``choice``, configured from ``.env``.

    The SDKs' own retries are turned off: :meth:`ChatClient.complete` retries
    the transient errors itself (with waits long enough for LiteLLM's cooldown).

    :param env_file: the API settings (``None``: ``.env`` of the project root).
    :raises LLMClientError: unknown provider, missing package or ``.env`` setting.
    """
    provider, model = choice.provider, choice.model
    extra_body: Optional[Dict[str, Any]] = None

    if provider == "litellm":
        env_path = _load_env(litellm_vllm_api_config, env_file)  # also puts the LiteLLM host on NO_PROXY
        endpoint = _require_env("LITELLM_BASE_URL", provider, env_path)
        openai = _import_openai()
        client = openai.OpenAI(base_url=endpoint, api_key=os.getenv("LITELLM_API_KEY") or "dummy",
                               timeout=timeout, max_retries=0)
        extra_body = LITELLM_EXTRA_BODY
    elif provider == "ngs":
        env_path = _load_env(ngs_api_config, env_file)
        endpoint = _require_env("AZURE_OPENAI_API_BASE", provider, env_path)
        openai = _import_openai()
        client = openai.AzureOpenAI(
            api_version=os.getenv("AZURE_OPENAI_API_VERSION") or NGS_DEFAULT_API_VERSION,
            api_key=_require_env("AZURE_OPENAI_API_KEY", provider, env_path),
            azure_endpoint=endpoint,
            azure_deployment=model,
            timeout=timeout,
            max_retries=0,
        )
    elif provider == "ollama":
        env_path = _load_env(ollama_api_config, env_file)
        endpoint = _require_env("OLLAMA_BASE_URL", provider, env_path)
        openai = _import_openai()
        client = openai.OpenAI(base_url=endpoint, api_key="ollama", timeout=timeout, max_retries=0)
    elif provider == "bedrock":
        return _build_bedrock_client(choice, max_tokens=max_tokens, timeout=timeout, max_retries=max_retries,
                                     min_interval=min_interval, env_file=env_file)
    else:
        raise LLMClientError(f"unknown provider {provider!r} (choose from {', '.join(PROVIDERS)})")

    send, options = _openai_sender(client, model, temperature=choice.temperature, max_tokens=max_tokens,
                                   extra_body=extra_body)
    return ChatClient(provider=provider, model=model, endpoint=endpoint, send=send,
                      is_transient=_openai_is_transient, request_options=options, max_retries=max_retries,
                      min_interval=min_interval)


def _build_bedrock_client(choice: ModelChoice, *, max_tokens: int, timeout: float, max_retries: int,
                          min_interval: float, env_file: Optional[str]) -> ChatClient:
    """Bedrock's Converse API (the system prompt as ``system``, the input as the user message)."""
    env_path = _load_env(bedrock_api_config, env_file)
    try:
        import boto3
        from botocore.config import Config
    except ImportError as error:
        raise LLMClientError("the bedrock provider needs boto3 (pip install boto3)") from error
    region = os.getenv("region_name") or "ap-northeast-1"
    service = os.getenv("service_name") or "bedrock-runtime"
    client = boto3.client(
        service_name=service,
        region_name=region,
        aws_access_key_id=_require_env("AWS_ACCESS_KEY_ID", "bedrock", env_path),
        aws_secret_access_key=_require_env("AWS_SECRET_ACCESS_KEY", "bedrock", env_path),
        aws_session_token=os.getenv("AWS_SESSION_TOKEN") or None,
        config=Config(connect_timeout=60, read_timeout=timeout, retries={"max_attempts": 0, "mode": "standard"}),
    )
    inference = {"maxTokens": max_tokens, "temperature": choice.temperature}

    def send(system_prompt: str, user_text: str) -> Tuple[str, Optional[str]]:
        response = client.converse(
            modelId=choice.model,
            system=[{"text": system_prompt}],
            messages=[{"role": "user", "content": [{"text": user_text}]}],
            inferenceConfig=inference,
        )
        blocks = ((response.get("output") or {}).get("message") or {}).get("content") or []
        text = "".join(block.get("text", "") for block in blocks if isinstance(block, dict))
        return text, response.get("stopReason")

    return ChatClient(provider="bedrock", model=choice.model, endpoint=f"{service} ({region})", send=send,
                      is_transient=_bedrock_is_transient, request_options={"inferenceConfig": inference},
                      max_retries=max_retries, min_interval=min_interval)


