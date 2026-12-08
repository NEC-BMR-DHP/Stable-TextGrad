try:
    from openai import (
        OpenAI,
        AsyncOpenAI,
        APIConnectionError,
        APITimeoutError,
        InternalServerError,
        RateLimitError,
    )
except ImportError:
    raise ImportError(
        "If you'd like to use LiteLLM models, please install the openai package by running `pip install openai`."
    )

import os
import json
import socket
import threading
import litellm
import urllib.error
import urllib.request
from typing import Optional, Tuple
from urllib.parse import urlparse

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from ..cache_utils import get_cache_dir, safe_file_name
from .base import EngineLM, CachedEngine, validate_temperature

# LiteLLM prints a generic "Give Feedback / Get Help" message for each mapped
# exception but omits the cause. Suppress it as DSPy does: batch_completion
# returns exceptions, and batch_generate() summarizes their causes.
litellm.suppress_debug_info = True


# Default LiteLLM proxy URL; the environment can override it.
LITELLM_BASE_URL = os.getenv("LITELLM_BASE_URL", "http://localhost:4000/v1")

# If http_proxy or https_proxy is set, httpx and LiteLLM may try to reach the
# internal LiteLLM host (for example, 10.x or 192.168.x) through a proxy that
# cannot reach it and returns 504 Gateway Timeout. Retries do not fix that.
# Add the host to NO_PROXY to connect directly; set LITELLM_BYPASS_PROXY=0
# to use the proxy explicitly.
LITELLM_BYPASS_PROXY = os.getenv("LITELLM_BYPASS_PROXY", "1") not in ("0", "false", "False")

# Long findings (MIMIC-III / MIMIC-CXR) with max_tokens=2000 can take minutes
# per generation, so allow longer than the OpenAI SDK default.
LITELLM_TIMEOUT = float(os.getenv("LITELLM_TIMEOUT", "1800"))
LITELLM_MAX_RETRIES = int(os.getenv("LITELLM_MAX_RETRIES", "5"))

# Tenacity retry count and delays. A 60-second maximum wait lets retries span
# LiteLLM's router_settings.cooldown_time (60 seconds by default).
LITELLM_RETRY_ATTEMPTS = int(os.getenv("LITELLM_RETRY_ATTEMPTS", "5"))
LITELLM_RETRY_WAIT_MIN = float(os.getenv("LITELLM_RETRY_WAIT_MIN", "2"))
LITELLM_RETRY_WAIT_MAX = float(os.getenv("LITELLM_RETRY_WAIT_MAX", "60"))

# Check LiteLLM reachability once when creating the engine. A down server
# can cost up to five waits of up to 60 seconds per request, or hours per batch.
#   "warn"   : Warn and continue if unreachable (default).
#   "strict" : Raise immediately if unreachable to stop the experiment.
#   "off"    : Skip the preflight check.
LITELLM_PREFLIGHT = os.getenv("LITELLM_PREFLIGHT", "warn").lower()
LITELLM_PREFLIGHT_TIMEOUT = float(os.getenv("LITELLM_PREFLIGHT_TIMEOUT", "5"))

# Retry transient failures only. Persistent client errors such as context
# length violations or malformed requests should surface immediately.
_TRANSIENT_ERRORS = (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)


class CallStats:
    """Process-wide LLM call counters shared by all ChatLiteLLMVLLM engines.

    Each processed prompt counts toward exactly one of these four counters.
    Prompts for which generate() raises are not counted because the error
    propagates to the caller.
      cache_hits      : Served from the disk cache.
      sent_one_by_one : Received a response via generate() or continue_generate().
      sent_in_batch   : Received a response via litellm.batch_completion.
      failed          : Returned an empty string after the batch_generate() fallback also failed.
    Additional counters:
      batch_calls     : Calls to litellm.batch_completion.
      fallbacks       : Prompts retried individually with generate() after a batch failure.
                        Their outcomes also count toward sent_one_by_one, cache_hits, or failed.

    Counters only increase, so compare snapshot() before and after an operation
    (as StepTimer in experiment_py/textgrad_common.py does for its timing logs).
    A lock protects concurrent updates from TSGD-M and LLM-as-a-judge evaluation.
    """

    FIELDS = ("cache_hits", "sent_one_by_one", "sent_in_batch", "failed", "batch_calls", "fallbacks")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts = dict.fromkeys(self.FIELDS, 0)

    def add(self, field: str, count: int = 1) -> None:
        with self._lock:
            self._counts[field] += count

    def snapshot(self) -> dict:
        """Return a copy of the current counters."""
        with self._lock:
            return dict(self._counts)


# Counters shared by all ChatLiteLLMVLLM instances in the process.
CALL_STATS = CallStats()


def _bypass_proxy_for(url: str) -> Optional[str]:
    """Add the host in ``url`` to NO_PROXY and no_proxy, and return the hostname.

    The OpenAI SDK's httpx client and ``litellm.batch_completion`` create
    separate clients. Both read os.environ at creation, so updating it here
    configures both.
    """
    host = urlparse(url).hostname
    if not host:
        return None
    for var in ("NO_PROXY", "no_proxy"):
        entries = [e.strip() for e in os.environ.get(var, "").split(",") if e.strip()]
        if host not in entries:
            entries.append(host)
            os.environ[var] = ",".join(entries)
    return host


def _describe_root_cause(error: BaseException) -> str:
    """Follow the exception chain to find the cause hidden by the OpenAI SDK.

    ``APIConnectionError`` always renders as "Connection error." Follow
    __cause__ / __context__ to distinguish refused connections, timeouts,
    and DNS failures.
    """
    seen: set[int] = set()
    chain: list[str] = []
    cur: Optional[BaseException] = error
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        text = str(cur).strip()
        chain.append(f"{type(cur).__name__}: {text}" if text else type(cur).__name__)
        cur = cur.__cause__ or cur.__context__
    return " <- ".join(chain)


def _summarize_errors(errors: list[BaseException], max_kinds: int = 3, max_chars: int = 200) -> str:
    """Group similar exceptions as "22x Timeout: ...", up to the max_kinds most common."""
    counts: dict[str, int] = {}
    for error in errors:
        text = " ".join(str(error).split())
        if len(text) > max_chars:
            text = text[:max_chars] + "..."
        key = f"{type(error).__name__}: {text}" if text else type(error).__name__
        counts[key] = counts.get(key, 0) + 1
    ranked = sorted(counts.items(), key=lambda item: -item[1])
    parts = [f"{n}x {key}" for key, n in ranked[:max_kinds]]
    if len(ranked) > max_kinds:
        parts.append(f"+{len(ranked) - max_kinds} other kinds")
    return "; ".join(parts)


def _split_host_port(base_url: str) -> tuple[str, int]:
    """Extract (host, port) from base_url, defaulting to the scheme's port."""
    parsed = urlparse(base_url)
    host = parsed.hostname or ""
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return host, port


def _probe_tcp(host: str, port: int, timeout: float = LITELLM_PREFLIGHT_TIMEOUT) -> str:
    """Try a plain TCP connection and return a one-line result.

    This bypasses HTTP proxies and TLS, distinguishing a refused connection
    from an unreachable or blocked route (timeout) or a DNS failure.
    """
    if not host:
        return "no host in base_url"
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        return f"DNS lookup for '{host}' failed ({e}) -> check LITELLM_BASE_URL"

    family, socktype, proto, _, sockaddr = infos[0]
    sock = socket.socket(family, socktype, proto)
    sock.settimeout(timeout)
    try:
        sock.connect(sockaddr)
        return f"{host}:{port} is OPEN (something is listening)"
    except ConnectionRefusedError:
        return (
            f"{host}:{port} REFUSED -> the host is up but nothing is listening; "
            f"the litellm container is almost certainly not running"
        )
    except (socket.timeout, TimeoutError):
        return (
            f"{host}:{port} TIMED OUT after {timeout:g}s -> packets are dropped; "
            f"suspect a firewall or a host that is down"
        )
    except OSError as e:
        return f"{host}:{port} failed ({type(e).__name__}: {e})"
    finally:
        sock.close()


def _get_models(base_url: str, api_key: str, timeout: float) -> tuple[bool, str]:
    """Check reachability by requesting ``{base_url}/models`` without a proxy."""
    url = base_url.rstrip("/") + "/models"
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
    # Ignore proxy environment variables to test the direct route.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            status = response.status
            body = response.read(8192).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        # A response confirms reachability even if authentication failed.
        return False, f"HTTP {e.code} from {url} -> server answered but rejected the request"
    except urllib.error.URLError as e:
        return False, f"no HTTP response from {url} ({_describe_root_cause(e)})"
    except Exception as e:  # noqa: BLE001 - A failed probe need not abort the experiment.
        return False, f"probe failed ({type(e).__name__}: {e})"

    try:
        names = [m.get("id", "?") for m in json.loads(body).get("data", [])]
    except (ValueError, AttributeError, TypeError):
        names = []
    listed = ", ".join(names) if names else "(could not parse model list)"
    return True, f"HTTP {status} from {url}; models = {listed}"


# Run the preflight check once per base_url.
_PREFLIGHT_DONE: set[str] = set()


def _preflight_check(base_url: str, api_key: str, base_url_is_default: bool = False) -> None:
    """Check LiteLLM at engine creation and report the cause and next steps if it is unreachable."""
    if base_url in _PREFLIGHT_DONE:
        return
    _PREFLIGHT_DONE.add(base_url)

    reachable, detail = _get_models(base_url, api_key, LITELLM_PREFLIGHT_TIMEOUT)
    if reachable:
        print(f"[LiteLLM] preflight OK: {detail}")
        return

    host, port = _split_host_port(base_url)
    # The package does not read .env, so an unexported LITELLM_BASE_URL silently
    # selects the localhost default; report that before the server-side checks.
    default_url_hint = (
        [
            f"[LiteLLM]   cause: LITELLM_BASE_URL is not set, so the engine used its default {base_url}.",
            f"[LiteLLM]          Export LITELLM_BASE_URL (and LITELLM_API_KEY), for example from .env with",
            f"[LiteLLM]          'set -a; source .env; set +a', or pass base_url= to the engine.",
        ]
        if base_url_is_default
        else []
    )
    message = "\n".join(
        [
            "",
            f"[LiteLLM] PREFLIGHT FAILED: {base_url} is not answering.",
            *default_url_hint,
            f"[LiteLLM]   http = {detail}",
            f"[LiteLLM]   tcp  = {_probe_tcp(host, port)}",
            f"[LiteLLM]   note : docker-compose.yml starts litellm only once vllm-worker-0",
            f"[LiteLLM]          reports healthy (depends_on.condition=service_healthy), so a",
            f"[LiteLLM]          worker that OOMs or is still loading leaves port {port} closed.",
            f"[LiteLLM]   check: ssh {host} 'cd <compose-dir> && docker compose ps'",
            f"[LiteLLM]          ssh {host} 'cd <compose-dir> && docker compose logs --tail 100 litellm vllm-worker-0'",
            f"[LiteLLM]          ssh {host} 'nvidia-smi'",
            f"[LiteLLM]   set LITELLM_PREFLIGHT=strict to abort instead of continuing.",
            "",
        ]
    )
    if LITELLM_PREFLIGHT == "strict":
        raise RuntimeError(message)
    print(message)


# Avoid logging the same diagnostic on each retry.
_UNREACHABLE_WARNED = False


def _warn_unreachable_once(base_url: str, error: Exception) -> None:
    """Show troubleshooting steps once when LiteLLM is unreachable."""
    global _UNREACHABLE_WARNED
    if _UNREACHABLE_WARNED:
        return
    _UNREACHABLE_WARNED = True

    host, port = _split_host_port(base_url)
    proxies = {
        var: os.environ[var]
        for var in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")
        if os.environ.get(var)
    }
    no_proxy_entries = [e.strip() for e in os.environ.get("NO_PROXY", "").split(",") if e.strip()]

    print(f"\n[LiteLLM] cannot reach {base_url}")
    print(f"[LiteLLM]   cause = {_describe_root_cause(error)}")
    print(f"[LiteLLM]   tcp   = {_probe_tcp(host, port)}")
    print(f"[LiteLLM]   NO_PROXY = {os.environ.get('NO_PROXY', '(unset)')}")
    if proxies:
        print(f"[LiteLLM]   proxy env = {proxies}")
        if host in no_proxy_entries:
            # Do not suggest a proxy-generated 504 when NO_PROXY already bypasses it.
            print(f"[LiteLLM]   -> '{host}' is already in NO_PROXY, so the corporate proxy is bypassed.")
            print(f"[LiteLLM]      This is a genuine connection failure, not a proxy problem.")
        else:
            print(f"[LiteLLM]   -> '{host}' is NOT in NO_PROXY; requests may be going via the proxy.")
            print(f"[LiteLLM]      Set LITELLM_BYPASS_PROXY=1 (default) or add the host to NO_PROXY.")
    print(f"[LiteLLM]   check:")
    print(f"[LiteLLM]      curl -s --noproxy '*' {base_url}/models")
    print(f"[LiteLLM]      ssh {host} 'cd <compose-dir> && docker compose ps'")
    print(f"[LiteLLM]      ssh {host} 'cd <compose-dir> && docker compose logs --tail 100 litellm vllm-worker-0'\n")




class ChatLiteLLMVLLM(EngineLM, CachedEngine):
    """
    Engine modeled on ChatVLLM in vllm.py.
    Instead of using the vLLM package's LLM and SamplingParams, it connects
    to the vLLM server through the LiteLLM proxy's OpenAI-compatible API.
    """

    DEFAULT_SYSTEM_PROMPT = ""

    def __init__(
        self,
        model_string: str = "qwen3:32B",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        base_url: str = None,
        api_key: Optional[str] = None,
        temperature: Optional[float] = None,
        **kwargs,
    ):
        """
        :param model_string: LiteLLM model name; must match model_name in litellm_config.yaml.
        :param system_prompt: Default system prompt.
        :param base_url: LiteLLM proxy URL (for example, http://<server-ip>:4000/v1).
                         If None, use the LITELLM_BASE_URL environment variable.
        :param api_key: LiteLLM API key. If None, use the LITELLM_API_KEY environment
                        variable, or "dummy" when it is not set (fine when authentication
                        is not required).
        :param temperature: Default temperature for calls that omit it.
                            None uses TextGrad's default of 0 (deterministic decoding).

        Example:
            engine = ChatLiteLLMVLLM(
                model_string="qwen3:32B",
                base_url="http://192.168.1.10:4000/v1",
                api_key="dummy",
                temperature=0.5,
            )
        """
        # Follow the same cache path naming convention as vllm.py.
        root = get_cache_dir()
        cache_path = os.path.join(root, safe_file_name(f"cache_litellm_vllm_{model_string}.db"))
        super().__init__(cache_path=cache_path)

        # Prefix with "openai/" to select the OpenAI-compatible provider in LiteLLM.
        self.model_string = "openai/" + model_string
        self.system_prompt = system_prompt
        self.default_temperature = validate_temperature(temperature)

        # Prefer the current LITELLM_BASE_URL: some callers load .env after importing this module.
        self.base_url_is_default = not (base_url or os.getenv("LITELLM_BASE_URL"))
        resolved_base_url = base_url or os.getenv("LITELLM_BASE_URL") or LITELLM_BASE_URL
        api_key = api_key or os.getenv("LITELLM_API_KEY") or "dummy"

        # Set NO_PROXY before creating the httpx client so it can reach
        # internal LiteLLM hosts directly rather than getting a proxy 504.
        if LITELLM_BYPASS_PROXY:
            bypassed = _bypass_proxy_for(resolved_base_url)
            if bypassed:
                proxies = {
                    var: os.environ[var]
                    for var in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy")
                    if os.environ.get(var)
                }
                if proxies:
                    print(
                        f"[LiteLLM] proxy detected ({', '.join(sorted(set(proxies.values())))}); "
                        f"added '{bypassed}' to NO_PROXY so requests go direct."
                    )

        self.base_url = resolved_base_url
        self.api_key = api_key

        # The OpenAI SDK defaults (600 seconds and two retries) can cut off
        # long-running prompts. Allow environment overrides.
        self.timeout = LITELLM_TIMEOUT
        self.max_retries = LITELLM_MAX_RETRIES

        self.client = OpenAI(
            base_url=resolved_base_url,
            api_key=api_key,
            timeout=LITELLM_TIMEOUT,
            max_retries=LITELLM_MAX_RETRIES,
        )

        # Check reachability once to avoid hours of retry waits across a batch
        # when the server is down (up to LITELLM_RETRY_ATTEMPTS waits of up to
        # LITELLM_RETRY_WAIT_MAX seconds per request).
        if LITELLM_PREFLIGHT != "off":
            _preflight_check(resolved_base_url, api_key, self.base_url_is_default)

    @retry(
        wait=wait_random_exponential(min=LITELLM_RETRY_WAIT_MIN, max=LITELLM_RETRY_WAIT_MAX),
        stop=stop_after_attempt(LITELLM_RETRY_ATTEMPTS),
        retry=retry_if_exception_type(_TRANSIENT_ERRORS),
        reraise=True,
    )
    def generate(
        self,
        prompt: str,
        system_prompt: str = None,
        temperature: Optional[float] = None,
        max_tokens: int = 2000,
        top_p: float = 0.99,
    ) -> str:
        """
        Mirror generate() in vllm.py, replacing SamplingParams and
        tokenizer.apply_chat_template with OpenAI chat.completions.create.

        The LiteLLM proxy can return 504 while a worker is cooling down.
        Tenacity retries transient failures with exponential backoff.
        Retries repeat the idempotent cache lookup.
        """
        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt
        temperature = self._resolve_temperature(temperature)

        # Check the cache as in vllm.py.
        cache_key = self._cache_key(sys_prompt_arg + prompt, temperature)
        cache_or_none = self._check_cache(cache_key)
        if cache_or_none is not None:
            CALL_STATS.add("cache_hits")
            return cache_or_none

        # Use the same message structure as the conversation in vllm.py.
        messages = []
        if sys_prompt_arg:
            messages.append({"role": "system", "content": sys_prompt_arg})
        messages.append({"role": "user", "content": prompt})

        # Equivalent to SamplingParams and client.generate() in vllm.py.
        try:
            response = self.client.chat.completions.create(
                model=self.model_string,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                extra_body={
                    "chat_template_kwargs": {
                        "enable_thinking": False
                    }
                },
            )
        except _TRANSIENT_ERRORS as e:
            _warn_unreachable_once(self.base_url, e)
            raise

        # Equivalent to response[0].outputs[0].text in vllm.py.
        result = response.choices[0].message.content
        # Even with retries, this runs only once a response is received.
        CALL_STATS.add("sent_one_by_one")

        self._save_cache(cache_key, result)
        return result

    @retry(
        wait=wait_random_exponential(min=LITELLM_RETRY_WAIT_MIN, max=LITELLM_RETRY_WAIT_MAX),
        stop=stop_after_attempt(LITELLM_RETRY_ATTEMPTS),
        retry=retry_if_exception_type(_TRANSIENT_ERRORS),
        reraise=True,
    )
    def continue_generate(
        self,
        prompt: str,
        assistant_prefix: str,
        system_prompt: str = None,
        temperature: Optional[float] = None,
        max_tokens: int = 50,
        top_p: float = 0.99,
    ) -> Tuple[str, Optional[str]]:
        """Continue an assistant message that has already been partially written.

        Used by TSGD-M's *blockwise* generation, which writes the new prompt in
        blocks of ``max_tokens`` tokens and may switch the source of the
        conversation (``prompt``) between two blocks while the text written so
        far (``assistant_prefix``) stays the same.

        The partial answer is sent as the last, *unterminated* assistant message
        (vLLM's ``continue_final_message``; ``add_generation_prompt`` has to be
        off in that case), so the model continues it instead of starting a new
        turn.  The parameters travel through the LiteLLM proxy in ``extra_body``
        like ``chat_template_kwargs`` in :meth:`generate`.

        The result is never cached: it depends on the prefix and on a random
        block schedule, and a cache hit would defeat the sampling.

        :param prompt: user message of the conversation.
        :param assistant_prefix: text the assistant has written so far.  Trailing
            whitespace is removed by the chat template, so pass it stripped.
        :param max_tokens: block size, i.e. the maximum number of new tokens.
        :return: ``(continuation, finish_reason)``; ``finish_reason == "length"``
            means that the block was cut by ``max_tokens`` (the model may go on).
        """
        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt
        temperature = self._resolve_temperature(temperature)

        messages = []
        if sys_prompt_arg:
            messages.append({"role": "system", "content": sys_prompt_arg})
        messages.append({"role": "user", "content": prompt})
        messages.append({"role": "assistant", "content": assistant_prefix})

        try:
            response = self.client.chat.completions.create(
                model=self.model_string,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                extra_body={
                    "add_generation_prompt": False,
                    "continue_final_message": True,
                    "chat_template_kwargs": {
                        "enable_thinking": False
                    },
                },
            )
        except _TRANSIENT_ERRORS as e:
            _warn_unreachable_once(self.base_url, e)
            raise

        choice = response.choices[0]
        CALL_STATS.add("sent_one_by_one")
        return choice.message.content or "", choice.finish_reason

    def batch_generate(
            self,
            prompts: list[str],
            system_prompt: str = None,
            temperature: Optional[float] = None,
            max_tokens: int = 2000,
            top_p: float = 0.99,
    ) -> list[str]:
        """
        Process multiple prompts with litellm.batch_completion.
        Send only uncached prompts in the batch. The returned list has the
        same length and order as prompts.
        """
        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt
        temperature = self._resolve_temperature(temperature)

        results: list[str | None] = [None] * len(prompts)
        pending_indices: list[int] = []
        pending_messages: list[list[dict]] = []

        # 1) Check the cache and queue only misses.
        for i, prompt in enumerate(prompts):
            cached = self._check_cache(self._cache_key(sys_prompt_arg + prompt, temperature))
            if cached is not None:
                results[i] = cached
                CALL_STATS.add("cache_hits")
                continue
            messages = []
            if sys_prompt_arg:
                messages.append({"role": "system", "content": sys_prompt_arg})
            messages.append({"role": "user", "content": prompt})
            pending_indices.append(i)
            pending_messages.append(messages)

        # 2) Send uncached prompts as a batch.
        if pending_messages:
            CALL_STATS.add("batch_calls")
            # batch_completion bypasses the OpenAI client, so pass timeout and
            # num_retries explicitly. If the call itself fails, retry each prompt separately.
            try:
                responses = litellm.batch_completion(
                    model=self.model_string,  # "openai/xxx"
                    messages=pending_messages,  # Pass a separate message list for each prompt.
                    api_base=self.base_url,  # LiteLLM proxy URL
                    api_key=self.api_key,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=top_p,
                    timeout=LITELLM_TIMEOUT,
                    num_retries=LITELLM_MAX_RETRIES,
                    extra_body={
                        "chat_template_kwargs": {"enable_thinking": False}
                    },
                )
            except Exception as e:
                print(
                    f"[batch_generate] batch_completion failed "
                    f"({type(e).__name__}: {e}); falling back to sequential generate()"
                )
                responses = [e] * len(pending_messages)
            else:
                # batch_completion returns individual exceptions rather than raising
                # them, so log their causes (timeouts, 429s, 400s, and so on) here.
                request_errors = [r for r in responses if isinstance(r, Exception)]
                if request_errors:
                    print(
                        f"[batch_generate] {len(request_errors)}/{len(pending_messages)} requests failed in "
                        f"batch_completion ({_summarize_errors(request_errors)}); "
                        f"retrying them one by one with generate()"
                    )

            # 3) Put results back in their original positions and cache them.
            # for idx, resp in zip(pending_indices, responses):
            #     content = resp.choices[0].message.content
            #     results[idx] = content
            #     self._save_cache(sys_prompt_arg + prompts[idx], content)
            retry_idx = []
            for idx, resp in zip(pending_indices, responses):
                content = None
                if isinstance(resp, Exception) or not hasattr(resp, "choices"):
                    retry_idx.append(idx)
                    continue
                try:
                    content = resp.choices[0].message.content
                except (AttributeError, IndexError, TypeError):
                    retry_idx.append(idx)
                    continue
                results[idx] = content
                CALL_STATS.add("sent_in_batch")
                self._save_cache(
                    self._cache_key(sys_prompt_arg + prompts[idx], temperature), content
                )

            # Retry failed prompts individually with generate(). If the whole batch
            # failed, check first that the server answers: each generate() retries
            # for a minute or more, so a stopped or misaddressed server would
            # otherwise stall the run for (prompts x minutes) before the abort below.
            if retry_idx and len(retry_idx) == len(pending_indices):
                reachable, detail = _get_models(self.base_url, self.api_key, LITELLM_PREFLIGHT_TIMEOUT)
                if not reachable:
                    host, port = _split_host_port(self.base_url)
                    batch_errors = [r for r in responses if isinstance(r, Exception)]
                    default_note = (
                        " LITELLM_BASE_URL is not set, so this is the built-in default; export it or pass base_url=."
                        if self.base_url_is_default
                        else ""
                    )
                    raise RuntimeError(
                        f"[batch_generate] all {len(pending_indices)} requests failed "
                        f"({_summarize_errors(batch_errors) or 'no usable choices'}) and {self.base_url} "
                        f"is not answering ({detail}; tcp: {_probe_tcp(host, port)}). "
                        f"Aborting instead of retrying each prompt.{default_note}"
                    )
            if retry_idx:
                CALL_STATS.add("fallbacks", len(retry_idx))
            fallback_errors: list[Exception] = []
            for idx in retry_idx:
                try:
                    results[idx] = self.generate(
                        prompts[idx],
                        system_prompt=sys_prompt_arg,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        top_p=top_p,
                    )
                except Exception as e:
                    print(f"[batch_generate] index {idx} failed: {type(e).__name__}: {e}")
                    CALL_STATS.add("failed")
                    fallback_errors.append(e)
                    results[idx] = ""  # Let downstream processing continue.

            # Connection errors for every uncached prompt indicate a LiteLLM outage,
            # not a prompt issue. Stop rather than spending hours producing empty results.
            if (
                pending_indices
                and len(fallback_errors) == len(pending_indices)
                and all(isinstance(e, _TRANSIENT_ERRORS) for e in fallback_errors)
            ):
                raise RuntimeError(
                    f"[batch_generate] all {len(pending_indices)} requests failed to reach "
                    f"{self.base_url} ({_describe_root_cause(fallback_errors[0])}). "
                    f"Aborting instead of returning empty strings - see the [LiteLLM] diagnostics above."
                )

        return results

    def __call__(self, prompt: str, **kwargs) -> str:
        return self.generate(prompt, **kwargs)
