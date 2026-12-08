"""Input-token accounting and the token budget of the experiments (matched compute).

Besides the one-epoch results, the methods are compared at the same compute:
the same number of **input tokens sent to the LLM**.  The budget ``B`` is the
number of input tokens a reference run (Smooth-TextGrad) used; every other run
gets ``B`` as its maximum.  A request that would take a run above ``B`` is not
sent: the run stops, and its run log keeps every line written until then.  This
module holds the parts shared by the TextGrad and the DSPy scripts.

What is counted (:data:`COUNTING_RULE`)
---------------------------------------

The unit is the input tokens of one LLM request: its chat messages (system
prompt, user message [, the assistant prefix of TSGD-M's blockwise
generation]) as the model receives them.  A request is charged once, when it is
made -- *before* the response cache is looked up, so that a cached answer
counts like a fresh one (a re-run costs what the first run cost) -- and a batch
of requests is charged as a whole.  The retries of a transient error and the
one-by-one fallback of a failed batch are not charged again.  The output tokens
of every response are recorded as well; they do not count against the budget.

Requests made inside :func:`excluded` / :meth:`TokenMeter.excluded` -- the
test-set evaluations, which measure a prompt but are no part of the method --
are recorded separately (``excluded``) and never refused.  Everything else the
method does is charged: the training forward pass, the loss, the backward pass,
the reduce, the optimizer, and the validation evaluations it selects or reverts
prompts with.

Every request is also filed under a split (``by_split`` of the usage,
:data:`SPLITS`): ``val`` -- the validation evaluations a method selects or
reverts prompts with (the phases of :data:`VALIDATION_PHASES`, or a caller's
``split="val"``, e.g. a DSPy candidate evaluation on the validation set) --,
``test`` -- the excluded requests -- and ``train`` -- every other charged
request.  ``train`` + ``val`` are the charged requests; ``total_tokens`` (input
+ output) is their sum, ``total_with_test_tokens`` adds the test requests.

Counters (:class:`TokenCounter`, ``--token_counter`` / ``$TOKEN_COUNTER``)
---------------------------------------------------------------------------

``hf:<tokenizer name or path>`` (:class:`HFTokenCounter`)
    The tokenizer of the served model with its chat template
    (``apply_chat_template``), i.e. the prompt tokens vLLM processes, e.g.
    ``hf:Qwen/Qwen3-32B`` or the directory of the model.  Exact; needs
    ``transformers`` and the tokenizer files.
``tiktoken[:<encoding>]`` (:class:`TiktokenCounter`, the default ``tiktoken:o200k_base``)
    A fixed BPE for every model, with OpenAI's rule for chat messages
    (:data:`MESSAGE_OVERHEAD_TOKENS` per message, :data:`REPLY_PRIMING_TOKENS`
    for the reply).  A model-independent proxy; needs ``tiktoken`` (installed
    with LiteLLM).
``chars[:<characters per token>]`` (:class:`CharTokenCounter`, 4 by default)
    ``ceil(characters / characters per token)`` with the same chat rule; needs
    nothing (smoke tests).

A budget is only meaningful with the counter it was counted with: the counter
is recorded with the budget, and a run told to count with another one is
refused (:func:`resolve_counter_spec`).

The meter (:class:`TokenMeter`)
-------------------------------

One meter per process (:func:`install_meter` / :func:`get_meter`), thread-safe
(DSPy evaluates in worker threads, TSGD-M generates in a thread pool).
:meth:`TokenMeter.charge` / :meth:`TokenMeter.charge_batch` count a request
before it is sent; with a budget, a request whose input tokens would take the
total above it is refused with :class:`TokenBudgetExceeded`, and so is every
later request: the budget is exhausted and the run is to stop.  Every charge is
attributed to a ``role`` (the engine / LM that sends it, given by the caller,
e.g. ``task`` / ``optimizer``) and to the current ``phase``
(:meth:`TokenMeter.phase` / :func:`meter_phase`, e.g. the phases of
``textgrad_common.StepTimer``).  :meth:`TokenMeter.snapshot` holds the totals,
per role and per phase (``run_end.extra.token_usage`` of a run log,
:data:`TOKEN_USAGE_KEY`), :func:`usage_delta` the increment between two
snapshots (e.g. the tokens of one round).

:class:`TokenBudgetExceeded` derives from ``BaseException`` (like
``KeyboardInterrupt``), not ``Exception``, because the frameworks would
otherwise swallow it: DSPy's ``ParallelExecutor`` turns an ``Exception`` of an
example into a failed example and its callback wrapper only logs an
``Exception`` raised by a callback; the one-by-one fallback of TextGrad's
``ChatLiteLLMVLLM.batch_generate`` returns an empty answer for a prompt whose
request raises an ``Exception``; ``dspy_common.eval_dataset`` scores a failed
prediction as an empty response.  ``concurrent.futures`` re-raises it from
``Future.result()`` like any error.  Its ``RUN_STATUS``
(:data:`STATUS_BUDGET_EXCEEDED`) is the ``run_end.status`` of a run it stops.

Where the requests are charged
------------------------------

TextGrad
    :func:`meter_engine` wraps the ``generate`` / ``batch_generate`` /
    ``continue_generate`` of an engine (``tg.get_engine``) in place, so that
    every call -- forward pass, loss, backward pass, reduce, optimizer,
    evaluations -- is charged with the messages the engine sends
    (``textgrad_common.create_engine`` meters every engine of the scripts).
DSPy (and any other client)
    :func:`charge_messages` with the ``messages`` (or the ``prompt``) of a call,
    e.g. from the ``on_lm_start`` of a DSPy callback (every ``dspy.LM`` call goes
    through it, cached or not, from every thread), then :func:`record_output`
    with its outputs (``dspy_common.make_token_meter_callback``).

Run logs (:class:`MeteredRunLog`)
---------------------------------

The scripts open their run with :class:`MeteredRunLog` (a
``result_logging.RunLog``), which records the meter in
``run_start.config.token_budget`` and the usage of the whole run in
``run_end.extra.token_usage`` -- for an aborted run too --; the scripts add
the usage of every round as ``round.extra.tokens`` (:data:`ROUND_TOKENS_KEY`)
and keep in ``final`` the prompt a run stopped by its budget reports.  A
:class:`TokenBudgetExceeded` leaving the ``with`` block of the run is a
controlled stop (``result_logging.RunLog.stop_at_budget``): ``run_end`` gets
``status: budget_exceeded`` and ``stopped_at`` (the round / epoch / step /
phase where the run stopped) in ``extra.token_usage``, and the exception is
suppressed -- the script exits normally, so a sweep goes on with its next run.

The budget (``--token_budget`` / ``--token_budget_from``)
---------------------------------------------------------

``--token_budget N`` gives ``B`` directly.  ``--token_budget_from FILE`` takes
it from a reference run (:func:`load_token_budget`):

a token budget file (``*_tokens.json``, :data:`BUDGET_FILE_TYPE`)
    One JSON object: ``type`` (``token_budget``), ``schema_version``,
    ``input_tokens`` (= ``B``), ``counter`` (the counter it was counted with),
    ``source`` (the reference run: its run log, method, dataset, models, batch
    size, seed, ...) and any details (:meth:`TokenBudget.to_record`,
    :func:`save_token_budget`).
a run log, or a result of ``evaluation/evaluation.py`` (``.jsonl``)
    A finished run whose ``run_end.extra.token_usage`` holds its usage (a run
    made with a token meter): its ``input_tokens`` / ``counter``.

:func:`add_token_budget_arguments`, :func:`validate_token_budget_args` and
:func:`configure_token_meter` are the CLI side: a script adds the arguments,
validates them before any API call and installs the meter of the run.

Measuring the budget of a Smooth-TextGrad run (``measure``)
-----------------------------------------------------------

The reference runs were made without a meter.  ``python
experiment_py/token_budget.py measure <stem>_res.jsonl`` measures ``B`` from
the result of ``evaluation/evaluation.py`` of a finished
``textgrad_smooth_wo-revert`` run (or from its run log): every round is
replayed with the training code on an engine that sends nothing and answers
every request with the output the run recorded, metered as a run is metered
online, and the token budget file ``<stem>_tokens.json`` is written next to the
input (:func:`budget_file_path`).  Only the inputs of the later levels of the
hierarchical reduce are approximate (their intermediate summaries are not
recorded); the file reports them, the usage per round and phase and the
consistency checks of the replay.  See ``token_budget_measure.py``.

The module imports neither DSPy nor TextGrad (at import time only the standard
library and ``result_logging``); ``transformers`` / ``tiktoken`` are imported
when a counter needs them, ``token_budget_measure`` (TextGrad) when ``measure``
runs.

This is a helper module, not an experiment: it has no runner in
``bash_scripts/``.  Its CLI measures budgets (``python
experiment_py/token_budget.py measure --help``) and reports the evaluation
budgets of finished runs from their run logs -- rollouts on the training /
validation splits, labelled examples, tokens (``python
experiment_py/token_budget.py report --help``, see ``token_budget_report.py``).
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import inspect
import itertools
import json
import math
import os
import sys
import threading
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

# ``result_logging`` lives in the project root (the parent of experiment_py/).
_SCRIPT_DIR: str = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT: str = os.path.dirname(_SCRIPT_DIR)
for _path in (PROJECT_ROOT, _SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from result_logging import (  # noqa: E402
    ROUND_TOKENS_KEY,
    RUN_LOG_EXTENSION,
    STATUS_BUDGET_EXCEEDED,
    STATUS_FINISHED,
    TOKEN_BUDGET_CONFIG_KEY,
    TOKEN_USAGE_KEY,
    RunLog,
    get_logger,
    now_iso,
    read_run_log,
    save_results,
    setup_console_logging,
    to_jsonable,
)

__all__ = [
    # constants
    "BUDGET_FILE_SCHEMA_VERSION",
    "BUDGET_FILE_SUFFIX",
    "BUDGET_FILE_TYPE",
    "COUNTER_CHARS",
    "COUNTER_HF",
    "COUNTER_KINDS",
    "COUNTER_TIKTOKEN",
    "COUNTING_RULE",
    "DEFAULT_COUNTER_SPEC",
    "DEFAULT_ROLE",
    "EVALUATION_RESULT_SUFFIX",
    "MEASURE_COMMAND",
    "MESSAGE_OVERHEAD_TOKENS",
    "REPLY_PRIMING_TOKENS",
    "REPORT_COMMAND",
    "ROUND_TOKENS_KEY",
    "SPLITS",
    "SPLIT_TEST",
    "SPLIT_TRAIN",
    "SPLIT_VAL",
    "STATUS_BUDGET_EXCEEDED",
    "TOKEN_BUDGET_CONFIG_KEY",
    "TOKEN_COUNTER_ENV_VAR",
    "TOKEN_USAGE_KEY",
    "UNSPECIFIED_PHASE",
    "VALIDATION_PHASES",
    # errors
    "TokenBudgetError",
    "TokenBudgetExceeded",
    "TokenCounterError",
    # messages
    "chat_messages",
    "normalize_messages",
    # counters
    "CharTokenCounter",
    "HFTokenCounter",
    "TiktokenCounter",
    "TokenCounter",
    "build_counter",
    "canonical_counter_spec",
    "parse_counter_spec",
    # meter
    "Charge",
    "TokenMeter",
    "charge_messages",
    "excluded",
    "format_tokens",
    "get_meter",
    "install_meter",
    "meter_phase",
    "record_output",
    "usage_delta",
    # run logs
    "MeteredRunLog",
    # TextGrad engines
    "is_metered",
    "meter_engine",
    # budget
    "TokenBudget",
    "budget_file_path",
    "budget_source",
    "load_token_budget",
    "resolve_budget_path",
    "save_token_budget",
    # CLI
    "add_token_budget_arguments",
    "build_parser",
    "configure_token_meter",
    "explicit_counter_spec",
    "main",
    "resolve_counter_spec",
    "resolve_token_budget",
    "validate_token_budget_args",
]

log = get_logger("token_budget")


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
# The run-log format (result_logging, imported above and re-exported here):
# STATUS_BUDGET_EXCEEDED -- ``run_end.status`` of a run stopped by its token budget
# (TokenBudgetExceeded.RUN_STATUS, see result_logging.RunLog.stop_at_budget);
# TOKEN_USAGE_KEY -- the token usage (TokenMeter.snapshot) in ``run_end.extra``;
# TOKEN_BUDGET_CONFIG_KEY -- the configuration of the meter (TokenMeter.config: budget, source,
# counter) in ``run_start.config``;
# ROUND_TOKENS_KEY -- the token usage of one round (usage_delta: its increment and the running
# total) in ``round.extra``; ``token_budget_measure.py`` writes the same for every replayed round.
# Environment variable of the counter (the same as --token_counter, which wins).
TOKEN_COUNTER_ENV_VAR = "TOKEN_COUNTER"

# Counter kinds: the part of a counter specification before the first ":".
COUNTER_HF = "hf"
COUNTER_TIKTOKEN = "tiktoken"
COUNTER_CHARS = "chars"
COUNTER_KINDS: Tuple[str, ...] = (COUNTER_HF, COUNTER_TIKTOKEN, COUNTER_CHARS)
DEFAULT_TIKTOKEN_ENCODING = "o200k_base"
DEFAULT_CHARS_PER_TOKEN = 4.0
DEFAULT_COUNTER_SPEC = f"{COUNTER_TIKTOKEN}:{DEFAULT_TIKTOKEN_ENCODING}"
# OpenAI's rule for the chat messages of a request (tiktoken / chars counters, and the hf counter
# when the chat template cannot be applied): every message costs its role and its content plus
# MESSAGE_OVERHEAD_TOKENS; the reply is primed with REPLY_PRIMING_TOKENS.
MESSAGE_OVERHEAD_TOKENS = 3
REPLY_PRIMING_TOKENS = 3

# Role / phase of a charge when the caller gives none.
DEFAULT_ROLE = "default"
UNSPECIFIED_PHASE = "unspecified"

# Splits of the token usage (``by_split``): the data a request works on.  ``val``: the validation
# evaluations a method selects / reverts prompts with; ``test``: the excluded requests (they only
# measure a prompt); ``train``: every other charged request (training steps, optimizer, proposals).
SPLIT_TRAIN = "train"
SPLIT_VAL = "val"
SPLIT_TEST = "test"
SPLITS: Tuple[str, ...] = (SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST)
# Meter phases filed under ``val`` when the caller gives no split: the initial and per-step validation of
# the TextGrad w-revert scripts (textgrad_common.StepTimer, INITIAL_VALIDATION_PHASE of the judge script)
# and TSGD-M's minibatch / full validations (textgrad_tsgd-m.METER_PHASE_*).  The innermost phase counts:
# TSGD-M's minibatch_validation runs inside its optimizer phase.
VALIDATION_PHASES: Tuple[str, ...] = ("initial_validation", "validation", "minibatch_validation", "full_validation")

# Token budget files (load_token_budget / save_token_budget).
BUDGET_FILE_TYPE = "token_budget"
BUDGET_FILE_SCHEMA_VERSION = 1
BUDGET_FILE_SUFFIX = "_tokens.json"
# Suffix of the stem of the results of evaluation/evaluation.py (``<run log stem>_res.jsonl``),
# dropped from the name of their budget file (budget_file_path).
EVALUATION_RESULT_SUFFIX = "_res"
# ``run_start.args`` copied into the source of a budget taken from a run.
_SOURCE_ARGS: Tuple[str, ...] = ("batch_size", "seed", "max_epochs", "max_steps", "temperature", "metric")
# The CLI command that measures the budget of a Smooth-TextGrad run (token_budget_measure.py).
MEASURE_COMMAND = "measure"
# The CLI command that reports the evaluation budgets of runs from their run logs (token_budget_report.py).
REPORT_COMMAND = "report"

COUNTING_RULE = (
    "input tokens of every LLM request (its chat messages as the model receives them), charged once when the "
    "request is made -- before the response cache is looked up, so cached answers count too; a batch is charged "
    "as a whole, and neither the retries nor the one-by-one fallback of a failed batch are charged again; requests "
    "made inside excluded() (test-set evaluations) are recorded separately and never refused; with a budget, the "
    "request that would take the input tokens above it is not sent and the run stops; every request is also filed "
    "under a split: val (validation evaluations the method selects / reverts prompts with), test (excluded), "
    "train (the other charged requests)"
)

# Shares of the budget announced once on the console.
_MILESTONES: Tuple[float, ...] = (0.5, 0.9)
# The counts of every usage entry (TokenMeter.snapshot / usage_delta).
_COUNT_KEYS: Tuple[str, ...] = ("input_tokens", "output_tokens", "requests")


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class TokenBudgetError(ValueError):
    """An invalid token budget, budget file or counter specification (detected before any request)."""


class TokenCounterError(RuntimeError):
    """The token counter cannot be built: its package or its tokenizer is missing."""


class TokenBudgetExceeded(BaseException):
    """A request would take the input tokens of the run above its budget: it was not sent.

    A ``BaseException`` on purpose (see the module docstring): the
    ``except Exception`` handlers of DSPy / TextGrad / the scripts let it through,
    so it ends the run wherever the request was made -- catch it explicitly
    (``except TokenBudgetExceeded``) where the run is to be closed.

    :ivar details: the refused request -- ``budget``, ``used`` (the input tokens
        charged before it), ``requested`` (its input tokens), ``requests`` (the
        number of prompts of the refused batch), ``role``, ``phase``,
        ``source``, ``model``, ``time``.
    :ivar usage: :meth:`TokenMeter.snapshot` when the request was refused.
    """

    #: ``run_end.status`` of a run stopped by its token budget; ``result_logging`` can read it
    #: from the error without importing this module.
    RUN_STATUS = STATUS_BUDGET_EXCEEDED

    def __init__(self, message: str, details: Optional[Mapping[str, Any]] = None,
                 usage: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: Dict[str, Any] = dict(details or {})
        self.usage: Dict[str, Any] = dict(usage or {})

    def __str__(self) -> str:
        return self.message

    def __reduce__(self):
        return type(self), (self.message, self.details, self.usage)

    @property
    def budget(self) -> Optional[int]:
        return self.details.get("budget")

    @property
    def used(self) -> Optional[int]:
        return self.details.get("used")

    @property
    def requested(self) -> Optional[int]:
        return self.details.get("requested")


# --------------------------------------------------------------------------- #
# Chat messages
# --------------------------------------------------------------------------- #
# One chat message: {"role": ..., "content": <text>}.
Message = Dict[str, str]


def _as_text(value: Any) -> str:
    """The text of a prompt, a message content or a response.

    A list of content parts (``str`` or ``{"type": "text", "text": ...}``) is
    joined with newlines; images (``bytes``, ``image_url`` parts) have no text;
    a TextGrad ``Variable`` gives its ``value``; ``None`` is empty.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return ""
    if isinstance(value, Mapping):
        return _as_text(value.get("text")) if "text" in value else ""
    if isinstance(value, (list, tuple)):
        return "\n".join(text for text in (_as_text(item) for item in value) if text)
    inner = getattr(value, "value", None)  # TextGrad Variable
    if isinstance(inner, str):
        return inner
    return str(value)


def _output_text(output: Any) -> str:
    """The text of a response: a string, ``(text, finish_reason)`` (``continue_generate``) or a DSPy output dict."""
    if isinstance(output, tuple):
        return _as_text(output[0]) if output else ""
    return _as_text(output)


def chat_messages(prompt: Any, system_prompt: Any = None, *, assistant_prefix: Any = None) -> List[Message]:
    """The messages of a request as TextGrad's engines build them.

    A system message only when ``system_prompt`` is not empty, then the user
    message ``prompt``, then -- for a continued answer (``continue_generate``)
    -- the assistant message written so far.
    """
    messages: List[Message] = []
    system_text = _as_text(system_prompt)
    if system_text:
        messages.append({"role": "system", "content": system_text})
    messages.append({"role": "user", "content": _as_text(prompt)})
    if assistant_prefix is not None:
        messages.append({"role": "assistant", "content": _as_text(assistant_prefix)})
    return messages


def normalize_messages(messages: Any) -> List[Message]:
    """``messages`` as a list of ``{"role", "content"}`` with text contents.

    Accepts chat messages (dicts whose content may be a list of parts), a single
    message, or a plain prompt (sent as the user message, like the ``prompt`` of a
    ``dspy.LM`` call).  ``None`` is no message.
    """
    if messages is None:
        return []
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    if isinstance(messages, Mapping):
        messages = [messages]
    normalized: List[Message] = []
    for message in messages:
        if isinstance(message, Mapping):
            normalized.append({"role": str(message.get("role") or "user"),
                               "content": _as_text(message.get("content"))})
        else:
            normalized.append({"role": "user", "content": _as_text(message)})
    return normalized


# --------------------------------------------------------------------------- #
# Token counters
# --------------------------------------------------------------------------- #
def _package_version(name: str) -> Optional[str]:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


class TokenCounter:
    """Counts the tokens of texts and of the chat messages of requests.

    Subclasses implement :meth:`count_text`; :meth:`count_messages` applies
    OpenAI's rule for chat messages to it (:data:`MESSAGE_OVERHEAD_TOKENS` per
    message, :data:`REPLY_PRIMING_TOKENS` for the reply -- none for a continued
    assistant message, which is already counted).

    :ivar spec: the canonical specification (``kind:value``), recorded with every budget.
    :ivar fallbacks: requests counted with a fallback rule (:class:`HFTokenCounter`).
    """

    kind: str = ""

    def __init__(self, spec: str) -> None:
        self.spec = spec
        self.fallbacks = 0
        self._lock = threading.Lock()

    def count_text(self, text: Any) -> int:
        """Tokens of ``text`` alone (no special tokens)."""
        raise NotImplementedError

    def count_messages(self, messages: Any, *, continue_final_message: bool = False,
                       template_kwargs: Optional[Mapping[str, Any]] = None) -> int:
        """Input tokens of one request with ``messages`` (see :func:`normalize_messages`).

        :param continue_final_message: the last message is an assistant message
            the model continues (no reply is primed).
        :param template_kwargs: the ``chat_template_kwargs`` of the request (used
            by :class:`HFTokenCounter` only).
        """
        return self._count_by_rule(normalize_messages(messages), continue_final_message)

    def _count_by_rule(self, messages: Sequence[Message], continue_final_message: bool) -> int:
        """OpenAI's rule for chat messages on the tokens of :meth:`count_text`."""
        if not messages:
            return 0
        total = sum(MESSAGE_OVERHEAD_TOKENS + self.count_text(message["role"]) + self.count_text(message["content"])
                    for message in messages)
        return total if continue_final_message else total + REPLY_PRIMING_TOKENS

    def describe(self) -> Dict[str, Any]:
        """``counter_info`` of ``run_start.config.token_budget``."""
        return {"spec": self.spec, "kind": self.kind, "fallbacks": self.fallbacks}


class CharTokenCounter(TokenCounter):
    """``ceil(characters / chars_per_token)`` per text, with OpenAI's chat rule; needs no package."""

    kind = COUNTER_CHARS

    def __init__(self, spec: str, chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> None:
        super().__init__(spec)
        self.chars_per_token = float(chars_per_token)

    def count_text(self, text: Any) -> int:
        text = _as_text(text)
        return math.ceil(len(text) / self.chars_per_token) if text else 0

    def describe(self) -> Dict[str, Any]:
        return {**super().describe(), "chars_per_token": self.chars_per_token, "chat_rule": "openai"}


class TiktokenCounter(TokenCounter):
    """A tiktoken encoding (e.g. ``o200k_base``; a model name tiktoken knows works too), with OpenAI's chat rule.

    Special tokens written in a text (e.g. ``<|endoftext|>``) are counted as
    ordinary text.  tiktoken downloads an encoding once; without network, point
    ``TIKTOKEN_CACHE_DIR`` at a directory that holds it.
    """

    kind = COUNTER_TIKTOKEN

    def __init__(self, spec: str, encoding_name: str) -> None:
        super().__init__(spec)
        try:
            import tiktoken
        except ImportError as error:
            raise TokenCounterError(f"the token counter {spec} needs tiktoken ({error})") from error
        try:
            try:
                encoding = tiktoken.get_encoding(encoding_name)
            except ValueError:  # not an encoding name: maybe a model name (e.g. gpt-4o)
                encoding = tiktoken.encoding_for_model(encoding_name)
        except KeyError as error:
            raise TokenCounterError(f"the token counter {spec}: {encoding_name!r} is neither a tiktoken encoding "
                                    "nor a model tiktoken knows") from error
        except Exception as error:  # e.g. the encoding cannot be downloaded
            raise TokenCounterError(f"the token counter {spec} cannot load the encoding {encoding_name!r} "
                                    f"({type(error).__name__}: {error}); without network, set TIKTOKEN_CACHE_DIR "
                                    "to a directory holding it") from error
        self.encoding = encoding
        self.encoding_name = str(getattr(encoding, "name", encoding_name))

    def count_text(self, text: Any) -> int:
        text = _as_text(text)
        return len(self.encoding.encode(text, disallowed_special=())) if text else 0

    def describe(self) -> Dict[str, Any]:
        return {**super().describe(), "encoding": self.encoding_name, "chat_rule": "openai",
                "tiktoken": _package_version("tiktoken")}


def _encoded_length(encoded: Any) -> int:
    """Number of tokens of what ``apply_chat_template(tokenize=True)`` returns (ids, a batch of one or a dict)."""
    if hasattr(encoded, "keys") and "input_ids" in encoded:  # BatchEncoding / dict (return_dict=True)
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):  # tensor / array
        encoded = encoded.tolist()
    if isinstance(encoded, (list, tuple)) and encoded and isinstance(encoded[0], (list, tuple)):
        encoded = encoded[0]
    return len(encoded)


class HFTokenCounter(TokenCounter):
    """The tokenizer of the served model (``transformers.AutoTokenizer``) with its chat template.

    A request is ``len(apply_chat_template(messages, tokenize=True,
    add_generation_prompt=True, **template_kwargs))`` -- its prompt tokens on
    vLLM's side; a continued assistant message is left open
    (``continue_final_message``).  ``template_kwargs`` are the
    ``chat_template_kwargs`` the request is sent with (e.g. ``enable_thinking``,
    which TextGrad's LiteLLM engine turns off for Qwen3).  When the template
    cannot be applied (no chat template, roles it rejects), the request is
    counted with OpenAI's rule on the tokenizer's tokens instead and
    :attr:`fallbacks` is incremented (a warning is logged once).  The calls of the
    tokenizer are serialized: a fast tokenizer must not be used by several
    threads at once.
    """

    kind = COUNTER_HF
    _RESERVED_TEMPLATE_KWARGS: Tuple[str, ...] = ("tokenize", "add_generation_prompt", "continue_final_message")

    def __init__(self, spec: str, name_or_path: str) -> None:
        super().__init__(spec)
        try:
            from transformers import AutoTokenizer
        except ImportError as error:
            raise TokenCounterError(f"the token counter {spec} needs transformers ({error})") from error
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(name_or_path)
        except Exception as error:  # unknown / gated model, no network, missing files, ...
            raise TokenCounterError(f"the token counter {spec} cannot load the tokenizer {name_or_path!r} "
                                    f"({type(error).__name__}: {error})") from error
        self.name_or_path = name_or_path
        self.has_chat_template = bool(getattr(self.tokenizer, "chat_template", None))
        self._warned = False

    def count_text(self, text: Any) -> int:
        text = _as_text(text)
        if not text:
            return 0
        with self._lock:
            return len(self.tokenizer.encode(text, add_special_tokens=False))

    def count_messages(self, messages: Any, *, continue_final_message: bool = False,
                       template_kwargs: Optional[Mapping[str, Any]] = None) -> int:
        normalized = normalize_messages(messages)
        if not normalized:
            return 0
        if self.has_chat_template:
            try:
                with self._lock:
                    encoded = self._apply_chat_template(normalized, continue_final_message, template_kwargs)
                return _encoded_length(encoded)
            except Exception as error:  # the template rejects these messages
                self._fallback(error)
        else:
            self._fallback(None)
        return self._count_by_rule(normalized, continue_final_message)

    def _apply_chat_template(self, messages: List[Message], continue_final_message: bool,
                             template_kwargs: Optional[Mapping[str, Any]]) -> Any:
        options: Dict[str, Any] = {key: value for key, value in (template_kwargs or {}).items()
                                   if key not in self._RESERVED_TEMPLATE_KWARGS}
        if not continue_final_message:
            return self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **options)
        try:
            return self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False,
                                                      continue_final_message=True, **options)
        except TypeError:  # a transformers without continue_final_message: the open turn gets closed
            return self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False,
                                                      **options)

    def _fallback(self, error: Optional[BaseException]) -> None:
        with self._lock:
            self.fallbacks += 1
            warn = not self._warned
            self._warned = True
        if warn:
            reason = "the tokenizer has no chat template" if error is None else f"{type(error).__name__}: {error}"
            log.warning("token counter %s: the chat template cannot be applied (%s); such requests are counted with "
                        "OpenAI's rule for chat messages instead (counter_fallbacks of the token usage)",
                        self.spec, reason)

    def describe(self) -> Dict[str, Any]:
        return {**super().describe(), "tokenizer": self.name_or_path, "chat_template": self.has_chat_template,
                "transformers": _package_version("transformers")}


def parse_counter_spec(spec: Optional[str]) -> Tuple[str, str]:
    """``(kind, value)`` of a counter specification (``None`` / empty: :data:`DEFAULT_COUNTER_SPEC`).

    ``hf:<tokenizer name or path>`` (the value is required), ``tiktoken[:<encoding>]``
    (default :data:`DEFAULT_TIKTOKEN_ENCODING`), ``chars[:<characters per token>]``
    (default :data:`DEFAULT_CHARS_PER_TOKEN`).  Only the first ``:`` separates
    the kind, so a Windows path stays whole (``hf:C:\\models\\qwen``).

    :raises TokenBudgetError: an unknown kind or an invalid value.
    """
    text = (spec or "").strip() or DEFAULT_COUNTER_SPEC
    kind, _, value = text.partition(":")
    kind, value = kind.strip().lower(), value.strip()
    if kind == COUNTER_HF:
        if not value:
            raise TokenBudgetError("the hf token counter needs a tokenizer: hf:<model name or tokenizer path>, "
                                   "e.g. hf:Qwen/Qwen3-32B")
        return kind, value
    if kind == COUNTER_TIKTOKEN:
        return kind, value or DEFAULT_TIKTOKEN_ENCODING
    if kind == COUNTER_CHARS:
        try:
            number = float(value) if value else DEFAULT_CHARS_PER_TOKEN
        except ValueError:
            number = float("nan")
        if not math.isfinite(number) or number <= 0:
            raise TokenBudgetError(f"chars:<characters per token> needs a positive number (got {value!r})")
        return kind, f"{number:g}"
    raise TokenBudgetError(f"unknown token counter {text!r}: use hf:<tokenizer name or path>, tiktoken[:<encoding>] "
                           "or chars[:<characters per token>]")


def canonical_counter_spec(spec: Optional[str]) -> str:
    """``kind:value`` of a counter specification, e.g. ``tiktoken`` -> ``tiktoken:o200k_base``, ``chars:4.0`` -> ``chars:4``."""
    kind, value = parse_counter_spec(spec)
    return f"{kind}:{value}"


_COUNTERS: Dict[str, TokenCounter] = {}
_COUNTERS_LOCK = threading.Lock()


def build_counter(spec: Optional[str] = None) -> TokenCounter:
    """The counter of ``spec`` (built once per process: a tokenizer is loaded only once).

    :raises TokenBudgetError: an invalid specification.
    :raises TokenCounterError: the package or the tokenizer of the counter is missing.
    """
    kind, value = parse_counter_spec(spec)
    canonical = f"{kind}:{value}"
    with _COUNTERS_LOCK:
        counter = _COUNTERS.get(canonical)
        if counter is None:
            if kind == COUNTER_HF:
                counter = HFTokenCounter(canonical, value)
            elif kind == COUNTER_TIKTOKEN:
                counter = TiktokenCounter(canonical, value)
            else:
                counter = CharTokenCounter(canonical, float(value))
            _COUNTERS[canonical] = counter
    return counter


# --------------------------------------------------------------------------- #
# The meter
# --------------------------------------------------------------------------- #
def format_tokens(value: Optional[int]) -> str:
    """``1234567`` -> ``'1,234,567'`` (``None`` -> ``'?'``)."""
    return "?" if value is None else f"{int(value):,}"


class _Usage:
    """Input / output tokens and requests of one entry of the token usage (the keys of :data:`_COUNT_KEYS`)."""

    __slots__ = ("input_tokens", "output_tokens", "requests")

    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self.requests = 0

    def add(self, *, input_tokens: int = 0, output_tokens: int = 0, requests: int = 0) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.requests += requests

    def as_dict(self) -> Dict[str, int]:
        return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "total_tokens": self.input_tokens + self.output_tokens, "requests": self.requests}


@dataclass(frozen=True)
class Charge:
    """What :meth:`TokenMeter.charge` / :meth:`TokenMeter.charge_batch` charged; :meth:`TokenMeter.record_output`
    attributes the output tokens of the responses to the same role / phase / split."""

    input_tokens: int
    requests: int
    role: str
    phase: str
    excluded: bool
    split: str = SPLIT_TRAIN


class TokenMeter:
    """The input tokens of every request of a run, against an optional budget (thread-safe).

    :param counter: how the tokens are counted (:func:`build_counter`).
    :param budget: the maximum number of input tokens (``None``: only record the usage).
    :param source: where the budget comes from (:attr:`TokenBudget.source`), for the run log.
    """

    def __init__(self, counter: TokenCounter, budget: Optional[int] = None, *,
                 source: Optional[Mapping[str, Any]] = None) -> None:
        if budget is not None:
            if isinstance(budget, bool) or int(budget) < 1:
                raise TokenBudgetError(f"a token budget must be a positive number of input tokens (got {budget!r})")
            budget = int(budget)
        self.counter = counter
        self.budget: Optional[int] = budget
        self.source: Dict[str, Any] = dict(source or {})
        self._lock = threading.RLock()
        self._total = _Usage()
        self._excluded = _Usage()
        self._by_role: Dict[str, _Usage] = {}
        self._by_phase: Dict[str, _Usage] = {}
        self._by_split: Dict[str, _Usage] = {split: _Usage() for split in SPLITS}
        self._phases: List[Tuple[int, str]] = []
        self._phase_ids = itertools.count()
        self._excluded_depth = 0
        self._refused: Optional[Dict[str, Any]] = None
        self._num_refused = 0
        self._milestones: List[float] = list(_MILESTONES)

    # ------------------------------------------------------------------ state
    @property
    def used(self) -> int:
        """Input tokens charged so far (the excluded requests are not part of it)."""
        with self._lock:
            return self._total.input_tokens

    @property
    def remaining(self) -> Optional[int]:
        """Input tokens left (``None`` without a budget)."""
        with self._lock:
            return None if self.budget is None else max(0, self.budget - self._total.input_tokens)

    @property
    def exhausted(self) -> bool:
        """Whether a request has been refused: every later request is refused too."""
        with self._lock:
            return self._refused is not None

    @property
    def current_phase(self) -> str:
        """The phase new charges are attributed to (:meth:`phase`)."""
        with self._lock:
            return self._current_phase()

    # --------------------------------------------------------------- charging
    def charge(self, messages: Any, *, role: str = DEFAULT_ROLE, phase: Optional[str] = None,
               source: Optional[str] = None, model: Optional[str] = None, continue_final_message: bool = False,
               template_kwargs: Optional[Mapping[str, Any]] = None, split: Optional[str] = None) -> Charge:
        """Charge one request -- ``messages``, or a plain prompt sent as the user message -- before it is sent.

        :param role: the engine / LM that sends it (e.g. ``task``, ``optimizer``).
        :param phase: the phase it belongs to (default: the current :meth:`phase`).
        :param source: what sends it (e.g. ``ChatLiteLLMVLLM.generate``), for the refusal message.
        :param model: the model it is sent to, for the refusal message.
        :param continue_final_message: the last message is an assistant message the model continues.
        :param template_kwargs: the ``chat_template_kwargs`` the request is sent with.
        :param split: ``train`` / ``val`` (:data:`SPLITS`) the request is filed under; default: ``val`` in
            the phases of :data:`VALIDATION_PHASES`, else ``train``.  A request inside :meth:`excluded` is
            always ``test``.
        :raises TokenBudgetExceeded: the request would take the input tokens above the budget, or the
            budget is already exhausted (not for a request made inside :meth:`excluded`).
        """
        return self.charge_batch([messages], role=role, phase=phase, source=source, model=model,
                                 continue_final_message=continue_final_message, template_kwargs=template_kwargs,
                                 split=split)

    def charge_batch(self, requests: Sequence[Any], *, role: str = DEFAULT_ROLE, phase: Optional[str] = None,
                     source: Optional[str] = None, model: Optional[str] = None,
                     continue_final_message: bool = False,
                     template_kwargs: Optional[Mapping[str, Any]] = None, split: Optional[str] = None) -> Charge:
        """Charge the requests of one batch (each: messages or a plain prompt) as a whole: all of them or none.

        The tokens are counted before the lock is taken (a tokenizer can be
        slow); the budget is checked and the tokens are added atomically.  See
        :meth:`charge` for the parameters.
        """
        if split is not None and split not in SPLITS:
            raise ValueError(f"unknown split {split!r} (expected one of {', '.join(SPLITS)})")
        counts = [self.counter.count_messages(request, continue_final_message=continue_final_message,
                                              template_kwargs=template_kwargs) for request in requests]
        tokens, number = sum(counts), len(counts)
        role = role or DEFAULT_ROLE
        with self._lock:
            phase = phase or self._current_phase()
            if self._excluded_depth > 0:
                self._excluded.add(input_tokens=tokens, requests=number)
                self._by_split[SPLIT_TEST].add(input_tokens=tokens, requests=number)
                return Charge(tokens, number, role, phase, True, SPLIT_TEST)
            split = split or (SPLIT_VAL if phase in VALIDATION_PHASES else SPLIT_TRAIN)
            if number == 0:
                return Charge(0, 0, role, phase, False, split)
            over_budget = self.budget is not None and self._total.input_tokens + tokens > self.budget
            if self._refused is None and not over_budget:
                for usage in self._charged_entries(role, phase, split):
                    usage.add(input_tokens=tokens, requests=number)
                self._announce_milestones()
                return Charge(tokens, number, role, phase, False, split)
            error = self._refuse(tokens, number, role, phase, source, model)
        raise error

    def record_output(self, charge: Optional[Charge], outputs: Optional[Iterable[Any]]) -> int:
        """Add the output tokens of the responses to a request / batch to the entries of its ``charge``.

        ``outputs``: strings, ``(text, finish_reason)`` pairs or DSPy output
        dicts (``None`` / failed answers count 0).  Returns the output tokens.
        """
        if charge is None:
            return 0
        tokens = sum(self.counter.count_text(_output_text(output)) for output in (outputs or ()))
        with self._lock:
            if charge.excluded:
                self._excluded.add(output_tokens=tokens)
                self._by_split[SPLIT_TEST].add(output_tokens=tokens)
            else:
                for usage in self._charged_entries(charge.role, charge.phase, charge.split):
                    usage.add(output_tokens=tokens)
        return tokens

    def _charged_entries(self, role: str, phase: str, split: str) -> Tuple[_Usage, ...]:
        """The usage entries a charged request adds to (the lock is held)."""
        return (self._total, self._bucket(self._by_role, role), self._bucket(self._by_phase, phase),
                self._by_split[split])

    def _refuse(self, tokens: int, number: int, role: str, phase: str, source: Optional[str],
                model: Optional[str]) -> TokenBudgetExceeded:
        """Record a refused request (the lock is held) and return the error to raise."""
        used = self._total.input_tokens
        details: Dict[str, Any] = {
            "budget": self.budget,
            "used": used,
            "requested": tokens,
            "requests": number,
            "role": role,
            "phase": phase,
            "source": source,
            "model": model,
            "time": now_iso(),
        }
        first = self._refused is None
        if first:
            self._refused = dict(details)
        self._num_refused += 1
        what = source or "a request"
        message = (f"token budget exceeded: {what} (role {role}, phase {phase}) asked for {format_tokens(tokens)} "
                   f"input tokens in {number} request{'s' if number != 1 else ''} with {format_tokens(used)} of "
                   f"{format_tokens(self.budget)} used; not sent")
        if first:
            log.warning("%s -- the run stops", message)
        else:
            message += " (the budget is already exhausted)"
        return TokenBudgetExceeded(message, details, self._snapshot_locked())

    def _announce_milestones(self) -> None:
        """Log once when the input tokens pass a share of the budget (the lock is held)."""
        if self.budget is None:
            return
        used = self._total.input_tokens
        while self._milestones and used >= self._milestones[0] * self.budget:
            share = self._milestones.pop(0)
            log.info("token budget: %d%% used (%s of %s input tokens)", round(share * 100), format_tokens(used),
                     format_tokens(self.budget))

    @staticmethod
    def _bucket(table: Dict[str, _Usage], name: str) -> _Usage:
        usage = table.get(name)
        if usage is None:
            usage = table[name] = _Usage()
        return usage

    # --------------------------------------------------------- phases / scope
    @contextlib.contextmanager
    def phase(self, name: Optional[str]) -> Iterator["TokenMeter"]:
        """Attribute the charges made inside the ``with`` block to phase ``name`` (``None``: unchanged).

        The phase is global to the process (not per thread), so that the requests
        DSPy / TSGD-M send from worker threads get the phase of the main thread;
        nested phases restore the outer one.
        """
        token = self._push_phase(name) if name else None
        try:
            yield self
        finally:
            if token is not None:
                self._pop_phase(token)

    @contextlib.contextmanager
    def excluded(self) -> Iterator["TokenMeter"]:
        """Record the requests made inside the ``with`` block as ``excluded`` (test-set evaluations).

        They are counted separately, never refused -- not even when the budget
        is exhausted -- and are not part of :attr:`used`.  The scope is global
        to the process (an evaluation may send its requests from worker threads):
        do not run anything that is to be charged at the same time.
        """
        with self._lock:
            self._excluded_depth += 1
        try:
            yield self
        finally:
            with self._lock:
                self._excluded_depth -= 1

    def _push_phase(self, name: str) -> int:
        with self._lock:
            token = next(self._phase_ids)
            self._phases.append((token, str(name)))
        return token

    def _pop_phase(self, token: int) -> None:
        with self._lock:
            for index in range(len(self._phases) - 1, -1, -1):
                if self._phases[index][0] == token:
                    del self._phases[index]
                    return

    def _current_phase(self) -> str:
        return self._phases[-1][1] if self._phases else UNSPECIFIED_PHASE

    # -------------------------------------------------------------- reporting
    def snapshot(self) -> Dict[str, Any]:
        """The token usage so far (``run_end.extra.token_usage``, :data:`TOKEN_USAGE_KEY`).

        ``counter``, ``budget``, ``input_tokens`` / ``output_tokens`` /
        ``total_tokens`` / ``requests`` (the charged requests),
        ``total_with_test_tokens`` (``total_tokens`` plus the input and output
        tokens of the excluded requests), ``remaining``, ``exhausted``,
        ``refused`` (the first refused request, see
        :attr:`TokenBudgetExceeded.details`) and ``num_refused``, ``by_split``
        (the counts per split, :data:`SPLITS`: ``train`` + ``val`` = the charged
        requests, ``test`` = the excluded ones), ``by_role`` / ``by_phase`` (the
        same counts per role / phase, in order of appearance), ``excluded`` (the
        counts of the excluded requests) and ``counter_fallbacks``.  Every entry
        holds ``input_tokens`` / ``output_tokens`` / ``total_tokens`` / ``requests``.
        """
        with self._lock:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> Dict[str, Any]:
        total = self._total
        total_tokens = total.input_tokens + total.output_tokens
        excluded_usage = self._excluded
        return {
            "counter": self.counter.spec,
            "budget": self.budget,
            "input_tokens": total.input_tokens,
            "output_tokens": total.output_tokens,
            "total_tokens": total_tokens,
            "total_with_test_tokens": total_tokens + excluded_usage.input_tokens + excluded_usage.output_tokens,
            "requests": total.requests,
            "remaining": None if self.budget is None else max(0, self.budget - total.input_tokens),
            "exhausted": self._refused is not None,
            "refused": None if self._refused is None else dict(self._refused),
            "num_refused": self._num_refused,
            "by_split": {name: usage.as_dict() for name, usage in self._by_split.items()},
            "by_role": {name: usage.as_dict() for name, usage in self._by_role.items()},
            "by_phase": {name: usage.as_dict() for name, usage in self._by_phase.items()},
            "excluded": excluded_usage.as_dict(),
            "counter_fallbacks": self.counter.fallbacks,
        }

    def config(self) -> Dict[str, Any]:
        """``run_start.config.token_budget``: the budget, where it comes from, the counter and the counting rule."""
        return {
            "budget": self.budget,
            "source": dict(self.source) or None,
            "counter": self.counter.spec,
            "counter_info": self.counter.describe(),
            "rule": COUNTING_RULE,
        }

    def describe(self) -> str:
        """One line, e.g. ``input 1,234,567 / 2,000,000 tokens (61.7%), output 345,678, 1,234 request(s) [tiktoken:o200k_base]``."""
        snap = self.snapshot()
        used = format_tokens(snap["input_tokens"])
        if self.budget is not None:
            share = 100.0 * float(snap["input_tokens"]) / float(self.budget)
            used = f"{used} / {format_tokens(self.budget)} ({share:.1f}%)"
        text = f"input {used} tokens, output {format_tokens(snap['output_tokens'])}, {snap['requests']} request(s)"
        splits = snap["by_split"]
        text += (f"; total {format_tokens(snap['total_tokens'])} tokens (train "
                 f"{format_tokens(splits[SPLIT_TRAIN]['total_tokens'])}, val "
                 f"{format_tokens(splits[SPLIT_VAL]['total_tokens'])})")
        excluded_usage = snap["excluded"]
        if excluded_usage["requests"]:
            text += (f"; excluded: input {format_tokens(excluded_usage['input_tokens'])} tokens in "
                     f"{excluded_usage['requests']} request(s), test total "
                     f"{format_tokens(splits[SPLIT_TEST]['total_tokens'])}")
        if snap["exhausted"]:
            text += "; budget exhausted"
        return f"{text} [{self.counter.spec}]"

    def describe_config(self) -> str:
        """One line: the budget and where it comes from, and the counter."""
        if self.budget is None:
            return f"no budget (the token usage is recorded), counter {self.counter.spec}"
        origin = _budget_origin(self.source)
        origin_text = f" from {origin}" if origin else ""
        return f"budget {format_tokens(self.budget)} input tokens{origin_text}, counter {self.counter.spec}"


# The meter of the process (install_meter / get_meter).
_ACTIVE_METER: Optional[TokenMeter] = None
_ACTIVE_LOCK = threading.Lock()


def install_meter(meter: Optional[TokenMeter]) -> Optional[TokenMeter]:
    """Make ``meter`` the meter of the process (``None`` removes it); returns the previous one."""
    global _ACTIVE_METER
    with _ACTIVE_LOCK:
        previous, _ACTIVE_METER = _ACTIVE_METER, meter
    return previous


def get_meter() -> Optional[TokenMeter]:
    """The meter of the process, ``None`` when there is none (nothing is counted then)."""
    return _ACTIVE_METER


def charge_messages(messages: Any, **kwargs: Any) -> Optional[Charge]:
    """:meth:`TokenMeter.charge` on the meter of the process; ``None`` (nothing charged) without a meter."""
    meter = get_meter()
    return None if meter is None else meter.charge(messages, **kwargs)


def record_output(charge: Optional[Charge], outputs: Optional[Iterable[Any]]) -> int:
    """:meth:`TokenMeter.record_output` on the meter of the process (0 without a meter or a charge)."""
    meter = get_meter()
    return 0 if meter is None or charge is None else meter.record_output(charge, outputs)


@contextlib.contextmanager
def excluded() -> Iterator[Optional[TokenMeter]]:
    """:meth:`TokenMeter.excluded` of the meter of the process (does nothing without a meter)."""
    meter = get_meter()
    if meter is None:
        yield None
        return
    with meter.excluded():
        yield meter


@contextlib.contextmanager
def meter_phase(name: Optional[str]) -> Iterator[Optional[TokenMeter]]:
    """:meth:`TokenMeter.phase` of the meter of the process (does nothing without a meter)."""
    meter = get_meter()
    if meter is None:
        yield None
        return
    with meter.phase(name):
        yield meter


def usage_delta(before: Optional[Mapping[str, Any]], after: Mapping[str, Any]) -> Dict[str, Any]:
    """What was charged between two :meth:`TokenMeter.snapshot` (e.g. by one round), plus the running total.

    ``input_tokens`` / ``output_tokens`` / ``total_tokens`` / ``requests``;
    ``by_split`` with the same counts for every split (:data:`SPLITS`, the
    ``test`` requests included); ``by_role`` / ``by_phase`` with the same counts
    for the entries that changed; ``excluded`` when excluded requests were
    made; ``cumulative_input_tokens``, the input tokens of ``after``.
    ``before`` ``None`` counts from zero.
    """
    before = before or {}

    def counts(new: Optional[Mapping[str, Any]], old: Optional[Mapping[str, Any]]) -> Dict[str, int]:
        new, old = new or {}, old or {}
        change = {key: int(new.get(key) or 0) - int(old.get(key) or 0) for key in _COUNT_KEYS}
        change["total_tokens"] = change["input_tokens"] + change["output_tokens"]
        return change

    delta: Dict[str, Any] = counts(after, before)
    old_splits = before.get("by_split") or {}
    delta["by_split"] = {name: counts(row, old_splits.get(name)) for name, row in (after.get("by_split") or {}).items()}
    for group in ("by_role", "by_phase"):
        old_rows = before.get(group) or {}
        rows: Dict[str, Dict[str, int]] = {}
        for name, row in (after.get(group) or {}).items():
            change = counts(row, old_rows.get(name))
            if any(change.values()):
                rows[name] = change
        delta[group] = rows
    excluded_change = counts(after.get("excluded"), before.get("excluded"))
    if any(excluded_change.values()):
        delta["excluded"] = excluded_change
    delta["cumulative_input_tokens"] = int(after.get("input_tokens") or 0)
    return delta


# --------------------------------------------------------------------------- #
# Run logs
# --------------------------------------------------------------------------- #
# ``before_end(error)`` hook of a RunLog.
_BeforeEnd = Callable[[Optional[BaseException]], None]


class MeteredRunLog(RunLog):
    """A :class:`result_logging.RunLog` that records the token usage of its run.

    The meter of the run is the meter of the process when the run log is
    created (:func:`get_meter`: install it with :func:`configure_token_meter`
    first); :attr:`token_meter` is ``None`` when the usage is not recorded.  The
    TextGrad scripts (``textgrad_common.ExperimentRun``) and the DSPy scripts
    open their runs with it:

    ``run_start.config.token_budget`` (:data:`TOKEN_BUDGET_CONFIG_KEY`)
        :meth:`TokenMeter.config`: the budget, where it comes from, the counter
        and the counting rule (``null`` without a meter).
    ``round.extra.tokens`` (:data:`ROUND_TOKENS_KEY`, written by the scripts)
        :meth:`round_tokens` -- the usage since a snapshot taken when the round
        started (:meth:`token_snapshot`, e.g. a TextGrad training step) -- or
        :meth:`next_round_tokens` -- the usage since the previous round, for
        optimizers whose rounds follow one another (the DSPy candidate
        evaluations, with the proposals before them); both with the running
        total (``cumulative_input_tokens``).
    ``run_end.extra.token_usage`` (:data:`TOKEN_USAGE_KEY`)
        :meth:`TokenMeter.snapshot` when the run ends -- finished, aborted or
        stopped by :class:`TokenBudgetExceeded` (``status: budget_exceeded``;
        ``result_logging.RunLog.stop_at_budget`` adds ``stopped_at``) --
        unless the run recorded it itself.  It is added after the
        ``before_end`` hook, which may replace ``final["extra"]``.

    From :meth:`start` on, :attr:`final` holds the starting prompt
    (``baseline_instructions``) as ``optimized_instructions``: a run that ends
    before :meth:`finish` -- at its token budget -- reports what the script
    keeps there, the starting prompt until the script replaces it (e.g. with
    the prompt of the last completed round, or the best one so far).
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.token_meter: Optional[TokenMeter] = get_meter()
        self._token_mark: Optional[Dict[str, Any]] = None

    def __enter__(self) -> "MeteredRunLog":
        # Typed for ``with MeteredRunLog(...) as run`` (RunLog.__enter__ returns a RunLog).
        return self

    def start(self, *, config: Optional[Mapping[str, Any]] = None, **fields: Any) -> Dict[str, Any]:
        """:meth:`RunLog.start` with :meth:`TokenMeter.config` in ``config.token_budget``.

        The starting prompt (``baseline_instructions``) becomes the
        ``optimized_instructions`` of :attr:`final`, and the usage so far the
        mark of :meth:`next_round_tokens`.
        """
        config = dict(config or {})
        config.setdefault(TOKEN_BUDGET_CONFIG_KEY,
                          None if self.token_meter is None else self.token_meter.config())
        line = super().start(config=config, **fields)
        self.final.setdefault("optimized_instructions", fields.get("baseline_instructions"))
        self._token_mark = self.token_snapshot()
        return line

    def token_snapshot(self) -> Optional[Dict[str, Any]]:
        """:meth:`TokenMeter.snapshot` of the meter of the run (``None`` without one): take it when a round starts."""
        return None if self.token_meter is None else self.token_meter.snapshot()

    def round_tokens(self, before: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
        """``round.extra.tokens``: the usage since ``before`` (:meth:`token_snapshot` at the start of the round).

        :func:`usage_delta`: the input / output / total tokens and requests of
        the round, per split, per role and per phase, its excluded requests and
        the running total (``cumulative_input_tokens``).  ``None`` without a meter.
        """
        if self.token_meter is None:
            return None
        return usage_delta(before, self.token_meter.snapshot())

    def next_round_tokens(self) -> Optional[Dict[str, Any]]:
        """``round.extra.tokens`` of consecutive rounds: the usage since the previous call (the first: since :meth:`start`).

        The same fields as :meth:`round_tokens`.  ``None`` without a meter.
        Call it from one thread, once per round.
        """
        if self.token_meter is None:
            return None
        after = self.token_meter.snapshot()
        delta = usage_delta(self._token_mark, after)
        self._token_mark = after
        return delta

    def _end(self, status: str, error: Optional[BaseException] = None) -> Dict[str, Any]:
        # The token usage of the whole run goes to run_end.extra.token_usage, also when the run is
        # aborted.  It is added after the before_end hook (TSGD-M writes its final selection there
        # and replaces final["extra"]), so that the hook can neither drop it nor be left out of it.
        if not self.ended and self.token_meter is not None:
            self.before_end = self._with_token_usage(self.before_end)
        return super()._end(status, error)

    def _with_token_usage(self, hook: Optional[_BeforeEnd]) -> _BeforeEnd:
        """``hook`` (``before_end``, may be ``None``), then the token usage of the run into ``final["extra"]``."""
        meter = self.token_meter

        def before_end(error: Optional[BaseException]) -> None:
            try:
                if callable(hook):
                    hook(error)
            finally:
                if meter is not None:
                    extra = dict(self.final.get("extra") or {})
                    extra.setdefault(TOKEN_USAGE_KEY, meter.snapshot())  # unless the run recorded it itself
                    self.final["extra"] = extra

        return before_end


# --------------------------------------------------------------------------- #
# TextGrad engines
# --------------------------------------------------------------------------- #
# Instance attribute that marks a metered engine: {"role", "model", "methods"}.
_METERED_ATTRIBUTE = "_token_meter"
# The methods meter_engine wraps, with the kind of request they send.
_SINGLE, _BATCH, _CONTINUE = "single", "batch", "continue"
_ENGINE_METHODS: Tuple[Tuple[str, str], ...] = (
    ("generate", _SINGLE),
    ("batch_generate", _BATCH),
    ("continue_generate", _CONTINUE),
)
# Positional parameters assumed when a method's signature cannot be read.
_FALLBACK_PARAMETERS: Dict[str, Tuple[str, ...]] = {
    _SINGLE: ("prompt", "system_prompt"),
    _BATCH: ("prompts", "system_prompt"),
    _CONTINUE: ("prompt", "assistant_prefix", "system_prompt"),
}
# Engines whose batch call is running in the current thread: the one-by-one fallback of a failed
# batch calls ``generate`` again, which must not be charged twice.
_BATCH_SCOPE = threading.local()


@contextlib.contextmanager
def _batch_scope(engine_id: int) -> Iterator[None]:
    active = getattr(_BATCH_SCOPE, "engines", None)
    if active is None:
        active = _BATCH_SCOPE.engines = set()
    added = engine_id not in active
    active.add(engine_id)
    try:
        yield
    finally:
        if added:
            active.discard(engine_id)


def _in_batch_scope(engine_id: int) -> bool:
    return engine_id in (getattr(_BATCH_SCOPE, "engines", None) or ())


def _is_implemented(engine: Any, name: str) -> bool:
    """Whether ``engine`` really implements method ``name``.

    The abstract ``EngineLM`` of ``stable_textgrad`` defines ``batch_generate`` only to raise
    ``NotImplementedError``; such a method is left alone (charging a request that
    is never sent would be wrong).
    """
    if name in getattr(engine, "__dict__", {}):
        return True
    for klass in type(engine).__mro__:
        if name in vars(klass):
            return not (klass.__name__ == "EngineLM" and klass.__module__.startswith(("textgrad.", "stable_textgrad.")))
    return False


def _positional_names(method: Any, kind: str) -> Tuple[str, ...]:
    """Names of the positional parameters of a (bound) engine method, to read its arguments by name."""
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        return _FALLBACK_PARAMETERS[kind]
    names = tuple(parameter.name for parameter in signature.parameters.values()
                  if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD))
    return names or _FALLBACK_PARAMETERS[kind]


def _effective_system_prompt(engine: Any, system_prompt: Any) -> Optional[str]:
    """The system prompt the engine sends: the given one, else its own default (TextGrad's rule)."""
    text = _as_text(system_prompt if system_prompt else getattr(engine, "system_prompt", None))
    return text or None


def _metered_method(engine: Any, name: str, original: Any, kind: str, *, role: str, model: str,
                    template_kwargs: Optional[Mapping[str, Any]], meter: Optional[TokenMeter]) -> Any:
    """``original`` (a bound method of ``engine``) charging its requests before it runs."""
    names = _positional_names(original, kind)
    engine_id = id(engine)
    source = f"{type(engine).__name__}.{name}"

    @functools.wraps(original)
    def metered(*args: Any, **kwargs: Any) -> Any:
        active = meter if meter is not None else get_meter()
        if active is None or _in_batch_scope(engine_id):
            return original(*args, **kwargs)
        arguments: Dict[str, Any] = dict(zip(names, args))
        arguments.update(kwargs)
        target = arguments.get(names[0])
        system_prompt = _effective_system_prompt(engine, arguments.get("system_prompt"))
        options: Dict[str, Any] = {"role": role, "source": source, "model": model,
                                   "template_kwargs": template_kwargs}
        if kind == _BATCH:
            prompts = list(target or [])
            charge = active.charge_batch([chat_messages(prompt, system_prompt) for prompt in prompts], **options)
            with _batch_scope(engine_id):
                results = original(*args, **kwargs)
            active.record_output(charge, results)
            return results
        if kind == _CONTINUE:
            prefix = arguments.get("assistant_prefix")
            messages = chat_messages(target, system_prompt, assistant_prefix="" if prefix is None else prefix)
            charge = active.charge(messages, continue_final_message=True, **options)
        else:
            charge = active.charge(chat_messages(target, system_prompt), **options)
        result = original(*args, **kwargs)
        active.record_output(charge, [result])
        return result

    return metered


def meter_engine(engine: Any, *, role: str = DEFAULT_ROLE, model: Optional[str] = None,
                 template_kwargs: Optional[Mapping[str, Any]] = None, meter: Optional[TokenMeter] = None) -> Any:
    """Charge every request of a TextGrad engine to the token meter; ``engine`` is changed in place and returned.

    Its ``generate``, ``batch_generate`` and ``continue_generate`` (those it
    implements) are replaced on the instance by wrappers that build the messages
    the engine sends (:func:`chat_messages`: the given system prompt, else the
    engine's own; the prompt; the assistant prefix of ``continue_generate``),
    charge them -- a batch as a whole -- and then call the original method, so
    that a refused request is never sent (:class:`TokenBudgetExceeded`).  The
    engine's ``__call__`` goes through ``generate``, so every TextGrad call is
    charged; the one-by-one fallback inside a batch is not charged again.  Wrap
    an engine once, right after it is created; a metered engine is returned
    unchanged.

    :param role: the role of the engine in the run (e.g. ``task`` / ``optimizer``).
    :param model: the model name recorded with a refusal (default: the engine's ``model_string``).
    :param template_kwargs: the ``chat_template_kwargs`` the engine sends (e.g.
        ``{"enable_thinking": False}`` for the LiteLLM engines), for :class:`HFTokenCounter`.
    :param meter: the meter to charge (default: the meter of the process at the time of each call;
        without one the calls are not counted).
    :raises TypeError: ``engine`` has no ``generate`` method.
    """
    if getattr(engine, _METERED_ATTRIBUTE, None) is not None:
        return engine
    if not callable(getattr(engine, "generate", None)):
        raise TypeError(f"{type(engine).__name__} has no generate() method to meter")
    label = model or getattr(engine, "model_string", None) or type(engine).__name__
    options = dict(template_kwargs) if template_kwargs else None
    methods: List[str] = []
    for name, kind in _ENGINE_METHODS:
        original = getattr(engine, name, None)
        if not callable(original) or not _is_implemented(engine, name):
            continue
        setattr(engine, name, _metered_method(engine, name, original, kind, role=role, model=str(label),
                                              template_kwargs=options, meter=meter))
        methods.append(name)
    setattr(engine, _METERED_ATTRIBUTE, {"role": role, "model": str(label), "methods": methods})
    return engine


def is_metered(engine: Any) -> bool:
    """Whether :func:`meter_engine` has wrapped ``engine``."""
    return getattr(engine, _METERED_ATTRIBUTE, None) is not None


# --------------------------------------------------------------------------- #
# The budget
# --------------------------------------------------------------------------- #
def _budget_origin(source: Mapping[str, Any]) -> Optional[str]:
    """Where a budget comes from: its budget file, run log or CLI argument."""
    for key in ("budget_file", "run_log", "argument"):
        if source.get(key):
            return str(source[key])
    return None


def _positive_token_count(value: Any) -> int:
    """``value`` as a positive number of input tokens (an integral JSON float is accepted).

    :raises TokenBudgetError: anything else (``None``, a bool, a fraction, zero, a negative number, ...).
    """
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise TokenBudgetError(f"a token budget must be a positive integer number of input tokens (got {value!r})")
    return value


def _counter_of(value: Any) -> Optional[str]:
    """The ``counter`` recorded with a budget: a string or ``None``.

    :raises TokenBudgetError: another type.
    """
    if value is None or isinstance(value, str):
        return value
    raise TokenBudgetError(f"the counter of a token budget must be a string (got {value!r})")


@dataclass(frozen=True)
class TokenBudget:
    """The budget of a run: ``input_tokens`` (``B``), the ``counter`` it was counted with and its ``source``.

    ``counter`` is ``None`` when it is not known (``--token_budget N``): the
    run's own counter is then used.
    """

    input_tokens: int
    counter: Optional[str] = None
    source: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.input_tokens, float):  # the loaders convert integral JSON floats; keep the field an int
            raise TokenBudgetError(f"a token budget must be an integer number of input tokens "
                                   f"(got {self.input_tokens!r})")
        _positive_token_count(self.input_tokens)
        _counter_of(self.counter)

    def to_record(self, **extra: Any) -> Dict[str, Any]:
        """The token budget file: ``type``, ``schema_version``, ``input_tokens``, ``counter``, ``source`` + ``extra``."""
        record: Dict[str, Any] = {
            "type": BUDGET_FILE_TYPE,
            "schema_version": BUDGET_FILE_SCHEMA_VERSION,
            "input_tokens": self.input_tokens,
            "counter": self.counter,
            "source": dict(self.source),
        }
        record.update(extra)
        return record

    def describe(self) -> str:
        """E.g. ``2,000,000 input tokens (tiktoken:o200k_base) from .../results_..._tokens.json``."""
        origin = _budget_origin(self.source)
        return (f"{format_tokens(self.input_tokens)} input tokens ({self.counter or 'counter not recorded'})"
                + (f" from {origin}" if origin else ""))


def resolve_budget_path(path: str) -> str:
    """Absolute path of a budget source: as given (relative to the current directory), else relative to the project root.

    :raises TokenBudgetError: no such file.
    """
    candidates = [path]
    if not os.path.isabs(path):
        candidates.append(os.path.join(PROJECT_ROOT, path))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    raise TokenBudgetError(f"token budget file not found: {path} (current directory: {os.getcwd()}, "
                           f"project root: {PROJECT_ROOT})")


def _budget_from_record(record: Any, path: str) -> TokenBudget:
    """The budget of a token budget file (``path`` is recorded as ``source.budget_file``)."""
    if not isinstance(record, dict):
        raise TokenBudgetError(f"{path}: a token budget file holds one JSON object")
    kind = record.get("type")
    if kind is not None and kind != BUDGET_FILE_TYPE:
        raise TokenBudgetError(f"{path}: not a token budget file (type {kind!r}, expected {BUDGET_FILE_TYPE!r})")
    source = record.get("source")
    source = dict(source) if isinstance(source, dict) else {}
    source["budget_file"] = path
    try:
        return TokenBudget(input_tokens=_positive_token_count(record.get("input_tokens")),
                           counter=_counter_of(record.get("counter")), source=source)
    except TokenBudgetError as error:
        raise TokenBudgetError(f"{path}: {error}") from None


def _budget_from_run_log(path: str) -> TokenBudget:
    """The budget of a finished run log / evaluation result: the ``input_tokens`` of its ``run_end.extra.token_usage``."""
    try:
        lines = read_run_log(path, ("run_start", "run_end"))
    except (OSError, ValueError) as error:
        raise TokenBudgetError(f"cannot read the run log {path}: {error}") from error
    run_start = next((line for line in lines if line.get("type") == "run_start"), None) or {}
    run_end = next((line for line in reversed(lines) if line.get("type") == "run_end"), None)
    if run_end is None:
        raise TokenBudgetError(f"{path}: no run_end line -- the reference run is still going on or was killed")
    if run_end.get("status") != STATUS_FINISHED:
        raise TokenBudgetError(f"{path}: the reference run did not finish (run_end.status: {run_end.get('status')})")
    usage = (run_end.get("extra") or {}).get(TOKEN_USAGE_KEY)
    if not isinstance(usage, dict) or usage.get("input_tokens") is None:
        raise TokenBudgetError(f"{path}: run_end.extra.{TOKEN_USAGE_KEY} is missing -- the run did not record its "
                               f"token usage; pass a token budget file (*{BUDGET_FILE_SUFFIX}) measured from it "
                               f"(python experiment_py/token_budget.py {MEASURE_COMMAND} {path})")
    source = budget_source(run_start, path)
    try:
        return TokenBudget(input_tokens=_positive_token_count(usage.get("input_tokens")),
                           counter=_counter_of(usage.get("counter")), source=source)
    except TokenBudgetError as error:
        raise TokenBudgetError(f"{path}: run_end.extra.{TOKEN_USAGE_KEY}: {error}") from None


def budget_source(run_start: Mapping[str, Any], run_log: Optional[str]) -> Dict[str, Any]:
    """The ``source`` of a budget counted from a run (:attr:`TokenBudget.source`).

    ``run_log`` (its path), ``framework``, ``method``, ``dataset`` / ``task`` /
    ``region``, ``models`` (from ``run_start``) and the main settings of
    ``run_start.args`` (``batch_size``, ``seed``, ``max_epochs``, ``max_steps``,
    ``temperature``, ``metric``), so that the run a budget comes from can be
    told from its file.
    """
    source: Dict[str, Any] = {
        "run_log": run_log,
        "framework": run_start.get("framework"),
        "method": run_start.get("method"),
        "dataset": run_start.get("dataset"),
        "task": run_start.get("task"),
        "region": run_start.get("region"),
        "models": run_start.get("models"),
    }
    args = run_start.get("args")
    if isinstance(args, Mapping):
        source.update({key: args[key] for key in _SOURCE_ARGS if key in args})
    return source


def budget_file_path(path: str) -> str:
    """The token budget file of a run log / evaluation result: ``<stem>_tokens.json`` next to it.

    The ``_res`` of an evaluation result (``<run log stem>_res.jsonl`` of
    ``evaluation/evaluation.py``, :data:`EVALUATION_RESULT_SUFFIX`) is dropped,
    so the budget of a run is ``<run log stem>_tokens.json`` either way, e.g.
    ``evaluation/results/<...>/results_<...>_without_eval_metric-new_tokens.json``.
    """
    directory, filename = os.path.split(os.path.abspath(path))
    stem = os.path.splitext(filename)[0]
    if stem.endswith(EVALUATION_RESULT_SUFFIX):
        stem = stem[:-len(EVALUATION_RESULT_SUFFIX)]
    return os.path.join(directory, f"{stem}{BUDGET_FILE_SUFFIX}")


def load_token_budget(path: str) -> TokenBudget:
    """The budget of ``--token_budget_from``: a token budget file (``.json``) or a run log / evaluation result (``.jsonl``).

    :raises TokenBudgetError: the file is missing, unreadable or holds no valid budget.
    """
    resolved = resolve_budget_path(path)
    if os.path.splitext(resolved)[1].lower() == RUN_LOG_EXTENSION:
        return _budget_from_run_log(resolved)
    try:
        with open(resolved, encoding="utf-8") as f:
            record = json.load(f)
    except (OSError, ValueError) as error:
        raise TokenBudgetError(f"cannot read the token budget file {resolved}: {error}") from error
    return _budget_from_record(record, resolved)


def save_token_budget(path: str, budget: TokenBudget, **extra: Any) -> str:
    """Write ``budget`` (+ ``extra``) as a token budget file (atomically); returns its absolute path."""
    return save_results(to_jsonable(budget.to_record(**extra)), path)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def add_token_budget_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """``--token_budget`` / ``--token_budget_from`` (mutually exclusive) and ``--token_counter``."""
    group = parser.add_argument_group(
        "token budget (matched compute, see experiment_py/token_budget.py)",
        "Every LLM request of the run is counted in input tokens, cached answers included; the requests of the "
        "test-set evaluations are recorded separately. With a budget, the request that would exceed it is not sent "
        f"and the run stops: its run log ends with status {STATUS_BUDGET_EXCEEDED} and keeps every line written "
        "until then.")
    budget = group.add_mutually_exclusive_group()
    budget.add_argument("--token_budget", type=int, default=None, metavar="N",
                        help="Maximum number of input tokens the run may send to the LLMs (every request of the "
                             "optimization, the validation evaluations included). Without a budget the token usage "
                             "is only recorded.")
    budget.add_argument("--token_budget_from", type=str, default=None, metavar="FILE",
                        help=f"Take the budget from a reference run: a token budget file (*{BUDGET_FILE_SUFFIX}) or "
                             f"a finished run log / evaluation result (.jsonl) whose run_end.extra.{TOKEN_USAGE_KEY} "
                             "holds the input tokens it used. Relative paths are taken from the current directory, "
                             "then from the project root.")
    group.add_argument("--token_counter", type=str, default=None, metavar="SPEC",
                       help="How the tokens are counted: hf:<tokenizer name or path> (the served model's tokenizer "
                            "and chat template; exact), tiktoken[:<encoding>] or "
                            f"chars[:<characters per token>]. Default: ${TOKEN_COUNTER_ENV_VAR}, else "
                            f"{DEFAULT_COUNTER_SPEC}. The budget is recorded with it: the runs it limits must "
                            "count with the same counter.")
    return parser


def explicit_counter_spec(args: Any) -> Optional[str]:
    """The counter the run is told to use: ``--token_counter``, else ``$TOKEN_COUNTER``; ``None`` when neither is set."""
    for value in (getattr(args, "token_counter", None), os.environ.get(TOKEN_COUNTER_ENV_VAR)):
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def resolve_token_budget(args: Any) -> Optional[TokenBudget]:
    """The budget of ``--token_budget`` / ``--token_budget_from`` (``None`` without either).

    :raises TokenBudgetError: an invalid budget or budget file.
    """
    value: Optional[int] = getattr(args, "token_budget", None)
    if value is not None:
        return TokenBudget(input_tokens=_positive_token_count(value), counter=None,
                           source={"argument": "--token_budget"})
    path: Optional[str] = getattr(args, "token_budget_from", None)
    return load_token_budget(path) if path else None


def resolve_counter_spec(args: Any, budget: Optional[TokenBudget] = None) -> str:
    """The canonical counter of the run.

    ``--token_counter`` / ``$TOKEN_COUNTER`` when given -- it must then be the
    counter ``budget`` was counted with, if that is known --, else the counter of
    ``budget``, else :data:`DEFAULT_COUNTER_SPEC`.

    :raises TokenBudgetError: an invalid specification, or a counter other than the budget's.
    """
    explicit = explicit_counter_spec(args)
    recorded = None if budget is None or budget.counter is None else canonical_counter_spec(budget.counter)
    if explicit is not None:
        spec = canonical_counter_spec(explicit)
        if recorded is not None and recorded != spec:
            raise TokenBudgetError(
                f"the token budget ({budget.describe()}) was counted with {recorded}, but this run is told to count "
                f"with {spec} (--token_counter / ${TOKEN_COUNTER_ENV_VAR}); budgets only compare with the same "
                "counter")
        return spec
    return recorded if recorded is not None else canonical_counter_spec(DEFAULT_COUNTER_SPEC)


def validate_token_budget_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    """Reject an invalid budget, budget file or counter before any API call (``parser.error``).

    ``--token_budget_from`` is replaced by its absolute path (recorded in
    ``run_start.args``).  The counter itself is built (its tokenizer loaded) by
    :func:`configure_token_meter`.
    """
    value: Optional[int] = getattr(args, "token_budget", None)
    if value is not None and value < 1:
        parser.error(f"--token_budget must be at least 1 input token (got {value})")
    try:
        explicit = explicit_counter_spec(args)
        if explicit is not None:
            parse_counter_spec(explicit)
        path: Optional[str] = getattr(args, "token_budget_from", None)
        if path:
            args.token_budget_from = resolve_budget_path(path)
            resolve_counter_spec(args, load_token_budget(args.token_budget_from))
    except TokenBudgetError as error:
        parser.error(str(error))
    return args


def configure_token_meter(args: Any, *, install: bool = True) -> Optional[TokenMeter]:
    """Build the meter of the run from ``args`` (and install it as the meter of the process).

    Call it before the first request: the tokenizer of the counter is loaded
    here.  A counter that cannot be built stops the run, with or without a
    budget, so that no run leaves a run log without its token usage.

    :raises TokenBudgetError: an invalid budget / budget file / counter.
    :raises TokenCounterError: the counter cannot be built (e.g. tiktoken cannot load its encoding offline).
    """
    budget = resolve_token_budget(args)
    spec = resolve_counter_spec(args, budget)
    try:
        counter = build_counter(spec)
    except TokenCounterError as error:
        raise TokenCounterError(
            f"{error}. The run is stopped before its first LLM request, so that its run log does not lack the token "
            "usage: make the counter available (tiktoken: network access, or TIKTOKEN_CACHE_DIR pointing at a "
            f"directory holding the encoding) or choose another one with --token_counter / ${TOKEN_COUNTER_ENV_VAR} "
            "(the runs compared must share one counter)") from error
    meter = TokenMeter(counter, None if budget is None else budget.input_tokens,
                       source=None if budget is None else budget.source)
    if install:
        install_meter(meter)
    log.info("token meter: %s", meter.describe_config())
    return meter


# --------------------------------------------------------------------------- #
# Command line: python experiment_py/token_budget.py measure|report ...
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """The CLI of this module: ``measure`` (:data:`MEASURE_COMMAND`) and ``report`` (:data:`REPORT_COMMAND`)."""
    # Standard library and result_logging only, like this module.
    from token_budget_report import add_report_arguments

    parser = argparse.ArgumentParser(
        prog="token_budget.py",
        description="Token budgets of the matched-compute comparison (see experiment_py/token_budget.py).")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    commands.required = True
    measure = commands.add_parser(
        MEASURE_COMMAND,
        help="measure the budget B of finished Smooth-TextGrad runs by replaying them (no LLM call)",
        description=(
            "Measure the token budget B of a finished Smooth-TextGrad run (textgrad_smooth_wo-revert with batched "
            "loss / backward calls, run log schema version 3): every round of its run log is replayed with the "
            "training code on an engine that sends nothing and answers with the recorded outputs, and the input "
            "tokens of every LLM request are counted as a metered run counts them. Writes the token budget file "
            f"<stem>{BUDGET_FILE_SUFFIX} next to every input (read by --token_budget_from). Run it from the project "
            "root with TextGrad installed and the datasets of the runs available (load_task rebuilds their loss). "
            "See experiment_py/token_budget_measure.py."))
    measure.add_argument("paths", nargs="+", metavar="RESULT",
                         help="<stem>_res.jsonl written by evaluation/evaluation.py (the run log followed by its "
                              "evaluation_res line), or the run log itself. Relative paths are taken from the "
                              "current directory, then from the project root.")
    measure.add_argument("--token_counter", type=str, default=None, metavar="SPEC",
                         help="How the tokens are counted: hf:<tokenizer name or path> (the served model's "
                              "tokenizer and chat template; exact), tiktoken[:<encoding>] or "
                              f"chars[:<characters per token>]. Default: ${TOKEN_COUNTER_ENV_VAR}, else "
                              f"{DEFAULT_COUNTER_SPEC}. The budget is recorded with it: the runs it limits must "
                              "count with the same counter.")
    measure.add_argument("--output", type=str, default=None, metavar="FILE",
                         help=f"Budget file, only with a single input (default: <stem>{BUDGET_FILE_SUFFIX} next to "
                              "the input, without the _res of an evaluation result). Relative paths are taken from "
                              "the project root.")
    measure.add_argument("--force", action="store_true",
                         help="Write the budget file even when a consistency check of the replay fails (the "
                              "failures are recorded in its checks); by default nothing is written then.")
    measure.add_argument("--verbose", action="store_true", help="Also log the tokens of every replayed round.")
    report = commands.add_parser(
        REPORT_COMMAND,
        help="report the evaluation budgets of runs (rollouts, labelled examples, tokens) from their run logs",
        description=(
            "Report what every run spent and on which data, from its run log (no LLM call): the task-model "
            "rollouts on the training and validation splits (also for runs made without a token meter), the "
            "number of full validation passes, the distinct labelled examples, the split the reported prompt was "
            "selected on, and -- for metered runs -- the input / output tokens and requests with the share of the "
            "input tokens spent on validation. The runs of one setting (dataset, model, temperature, batch, "
            "method) are summarized as mean +- sample sd. See experiment_py/token_budget_report.py."))
    add_report_arguments(report)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python experiment_py/token_budget.py measure|report ...``; returns the exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # e.g. a cp932 Windows console must not fail on a prompt
        sys.stdout.reconfigure(errors="replace")
    setup_console_logging(bool(getattr(args, "verbose", False)))
    if args.command == REPORT_COMMAND:
        from token_budget_report import run_report_command
        return run_report_command(args)
    if args.command != MEASURE_COMMAND:
        parser.error(f"unknown command {args.command!r}")
    if args.output and len(args.paths) > 1:
        parser.error("--output takes a single input (without it every input gets "
                     f"<stem>{BUDGET_FILE_SUFFIX} next to it)")
    try:
        args.token_counter = canonical_counter_spec(explicit_counter_spec(args))
    except TokenBudgetError as error:
        parser.error(str(error))
    # Imported here: the replay needs TextGrad, which the rest of this module never imports.
    from token_budget_measure import run_measure_command
    return run_measure_command(args)


if __name__ == "__main__":
    # Run the CLI in the module imported under its own name: the measurement imports
    # ``token_budget``, and both have to share one module (its meter, its classes).
    import token_budget as _token_budget

    sys.exit(_token_budget.main())

