"""Shared result / run-log helpers for the prompt-optimization scripts.

Script naming convention (``experiment_py/`` and ``bash_scripts/run_*.sh``)::

    {framework}_{method}[_{option}...][_{dataset}].py

``_`` only separates fields, ``-`` joins words inside a field.  The first field
is the framework the method is built on (``dspy`` / ``textgrad``), the second
the method (``copro`` / ``gepa`` / ``miprov2`` / ``vanilla`` / ``smooth`` /
``tsgd-m``), the last the dataset (``med-easi`` / ``mimic-cxr`` /
``mimic-iii``); options sit in between in a fixed order: the revert policy
(``wo-revert`` / ``w-revert-metric`` / ``w-revert-judge``), then ablations
(``wo-gma`` / ``shuffle-severity``).  The runner of ``<stem>.py`` is ``bash_scripts/run_<stem>.sh``
(smoke tests: ``bash_scripts_smoke/run_<stem>_smoke.sh``).

A script that serves several datasets has no ``_{dataset}`` field and takes
``--dataset`` instead (e.g. ``textgrad_smooth_wo-revert.py --dataset
mimic-cxr``, ``dspy_copro.py`` / ``dspy_miprov2.py`` / ``dspy_gepa.py
--dataset mimic-cxr``); its single runner ``bash_scripts/run_<stem>.sh`` takes
the dataset as its first argument (e.g. ``bash
bash_scripts/run_textgrad_smooth_wo-revert.sh mimic-cxr``).  All experiment
scripts serve every dataset this way; the datasets are defined in
``datasets_common.py``.

Helper modules -- this file, ``datasets_common.py`` (the datasets shared by
the DSPy and the TextGrad scripts), ``textgrad_common.py`` (the building
blocks shared by the TextGrad scripts) and ``dspy_common.py`` (the data
loading and run-log helpers of the DSPy scripts) -- are not experiments: they
do not follow the convention and have no runner.

Output: one run log per run (+ its event log)
---------------------------------------------

Every experiment script -- DSPy and TextGrad alike -- writes **one** run log
``<output>.jsonl`` (:class:`RunLog`): one JSON object per line, appended while
the run is in progress.  Nothing is ever rewritten, so a crashed run keeps
everything up to the crash.  It replaces the former pair ``<output>.json``
(overall results, rewritten every round) + ``<output>_rounds.jsonl``
(per-round log) as well as TextGrad's own
``logs/cache_textgrad/<timestamp>.jsonl``.

The ``event`` lines (the framework's log of every LLM call, by far the largest
part of a run) are not written by default (``--log_events none``): the run log
is then the only output file.  With ``--log_events all`` they go to a second
file next to the run log, the event log ``<output>_events.jsonl``
(:func:`events_log_path` / :func:`prepare_events_log`,
``run_start.events_output``), so that the run log itself stays small enough to
be read as is.

Every line has a ``type`` and a ``time`` (ISO 8601).  Lines written inside the
optimization loop of the TextGrad scripts also carry ``epoch`` / ``step`` /
``round`` (the ``event`` lines too, so that they can be matched with their
``round`` line; the DSPy scripts tag the LLM calls made while a round's
candidate is evaluated with that ``round``), and most lines carry the
``phase`` they were written in (``initial_eval`` / ``optimize`` /
``validation`` / ``test_eval`` / ``full_validation`` / ``final_eval``).  The
line types (:data:`RUN_LOG_TYPES`), in order of appearance:

``run_start`` -- the first line
    ``schema_version`` (:data:`SCHEMA_VERSION`), ``framework`` (``dspy`` /
    ``textgrad``), ``method`` (the script file name without the
    ``[_{dataset}].py`` suffix, e.g. ``dspy_miprov2`` /
    ``textgrad_smooth_wo-revert``), ``dataset`` / ``task`` / ``region``,
    ``output`` (the run log itself), ``events_output`` (the event log;
    ``null`` when the ``event`` lines are not written),
    ``args``, ``run_info`` (start time, host, git commit, command line,
    framework version), ``models`` (role -> ``name`` / ``temperature`` /
    ...), ``dataset_sizes``, ``baseline_instructions`` (the starting prompt)
    and ``config`` (method-specific settings).
``event`` -- optional, only with ``--log_events all`` (in the event log)
    One record of the framework's LLM log: ``source`` (``textgrad`` /
    ``dspy``), ``level``, ``logger``, ``message`` and the fields of the record
    (TextGrad: every forward / backward / optimizer call with its full text;
    DSPy: every LM call with its ``messages`` and ``outputs``).  Not written
    with the default ``--log_events none``.  Before schema version 3 they were
    written into the run log.
``round`` -- one per optimization round
    The keys shared by every method: ``round`` (0-based), ``instructions``
    (the candidate prompt the round produced or evaluated, one entry per
    predictor), ``score`` (the score of that candidate, ``null`` when the round
    did not evaluate it), ``best_score_so_far``, ``eval_type`` (``full_eval``
    / ``minibatch``), ``eval_split`` (``train`` / ``val``) and ``eval_size``
    (the number of examples behind ``score``).  Everything method-specific is
    in ``extra``; ``extra.batch`` holds the examples of the round, one list
    entry per example, aligned by position.

    TextGrad: ``batch`` -- the whole training step: ``size``,
    ``dataset_indices`` (positions in the training split), ``prompt`` (the
    prompt of the forward pass), ``inputs``, ``references`` (the ground
    truths), ``responses``, ``losses`` (the textual loss of every response),
    ``metric_scores`` (automatic metric) / ``verdicts`` (LLM judge),
    ``total_loss`` (``text``: TextGrad's aggregate of the losses;
    ``mean_metric_score`` / ``accuracy`` and ``severity_counts``: its numeric
    summary) and ``gradients`` (``response``: per example the feedback on its
    response, loss -> response; ``prompt``: per example the feedback on the
    prompt, response -> prompt, before any reduce -- both with the
    ``severity`` tag of Smooth-TextGrad's feedback --; ``reduced``: the prompt
    gradients the optimizer received; ``reduce``: whether / how the
    per-example gradients were summarized; ``optimizer_feedback``: the
    gradient text of the update prompt) --, then ``did_batch``,
    ``prompt_after`` / ``accepted``, the timings (``timings``: seconds per
    phase of the step; ``timing_details``: every phase with its mode,
    description and LLM prompts; ``step_seconds``) and the method's own fields
    (revert, test score, TSGD-M, ...).  Schema version 2 held the same
    information as ``prompt_before`` / ``loss`` / ``total_loss`` /
    ``samples`` (one dict per example) / ``gradients`` (+ the gradient fields
    of ``config.gradient_log``); such run logs are still read.

    DSPy: ``trial``, ``prompt_kind`` (``baseline`` for the seed program,
    else ``candidate``), the chosen parameters / output prefixes / demos, ...
    and ``batch`` -- the evaluation of the round's candidate: ``size``,
    ``split`` (``train`` / ``val``) and ``dataset_indices`` (where the
    examples come from), ``prompt`` (the evaluated instructions) and
    ``rendered_prompt`` (the messages the adapter sends, the input left as a
    placeholder), ``inputs``, ``references``, ``responses``, ``reasonings``
    (ChainOfThought), ``metric_scores`` (the metric of every response),
    ``feedbacks`` (GEPA: the metric's textual feedback the reflection LM
    reads), ``raw_completions`` (unparsable outputs, when there are some) and
    ``mean_metric_score`` (= ``score``); ``--log_examples none`` keeps only
    ``size`` / ``split`` / ``prompt`` / ``rendered_prompt`` /
    ``mean_metric_score``.  Schema version 2 wrote these evaluations as an
    ``eval`` line after every round instead; such run logs are still read.
``eval`` -- one per evaluation of a prompt on a data split
    ``split`` (``train`` / ``val`` / ``test``), ``prompt_kind`` (``baseline``
    / ``current`` / ``candidate`` / ``optimized``), ``round`` (the round the
    evaluation belongs to; ``null`` outside the optimization loop),
    ``instructions`` (the evaluated prompt), ``score`` (the mean), ``summary``
    (the mean of every metric), ``n``, ``examples`` (``index``, ``input``,
    ``reference``, ``response``, ``score`` [, ``metrics``, ``dataset_index``,
    ``reasoning``, ``feedback``, ...]; empty when only the mean is known) and
    ``extra`` (e.g. ``eval_type`` -- ``full_eval`` / ``minibatch`` --,
    TSGD-M's ``pid``).  Besides the initial / final evaluations, the
    evaluations made inside the optimization loop besides the rounds' own
    candidate evaluations are written with their ``round``: the per-round
    validation (and test) of the TextGrad w-revert scripts and TSGD-M's
    minibatch / full validations (``--log_examples none`` keeps only their
    mean).
``candidates`` -- optional
    The candidate prompts of the method: ``candidates`` (``id``,
    ``instructions``, ``score``, ``eval_split``, ``extra``) and ``extra``
    (MIPROv2 / COPRO / GEPA: the proposed instructions and the evaluated
    candidates; TSGD-M: the prompt pool).  ``final`` is ``false`` for an
    intermediate snapshot (the TSGD-M checkpoints).
``run_end`` -- the last line (missing when the process was killed)
    ``status`` (``finished`` / ``aborted`` / ``budget_exceeded``, plus
    ``error`` / ``traceback``), ``num_rounds``, ``process_time``,
    ``optimized_instructions`` (the final prompt -- for a run stopped by its
    token budget, the prompt it reported then; ``evaluation/evaluation.py``
    evaluates it), ``best_score`` / ``best_score_split``, ``line_counts``
    (``event``: the lines written to the event log, if there is one) and
    ``extra`` (``token_usage``: see "Token usage" below).
``evaluation_res`` -- only in the results of ``evaluation/evaluation.py``
    The final evaluation of ``run_end.optimized_instructions`` on the first
    ``run_start.dataset_sizes.test`` examples of the test split (without
    TextGrad or DSPy).  The run log itself is never changed: the script writes
    ``evaluation_res/<directory of the run log relative to
    experiment_results/>/<stem>_res.jsonl``, every line of the run log followed
    by this one -- ``prompt``, ``model`` (``provider``, ``name``,
    ``temperature``, ``max_tokens``, ...), ``metrics`` / ``metric_config`` /
    ``metric_errors`` (see ``evaluation/eval_metrics.py``), ``n``, ``summary``
    (the mean of every metric of the examples -- ``bleu`` / ``bleu_1`` ..
    ``bleu_4`` / ``rouge_1`` / ``rouge_2`` / ``rouge_l`` / ``average`` with
    Hugging Face ``evaluate``, ``average_nltk`` as the experiments compute it,
    and the metrics of the dataset: ``sari``, ``bertscore``, ``f1radgraph``,
    ... -- plus ``bleu_corpus`` / ``sari`` / ``f1chexbert*`` computed over all
    the examples), ``score`` (= ``summary.average``) and ``examples``
    (``index``, ``input``, ``reference``, ``response``, ``finish_reason``,
    ``score``, ``metrics``).  The readers below ignore it.

Every score is on the 0..1 scale: the mean of BLEU-1..4 / ROUGE-1/2/L (defined
once in ``metrics_common.py`` for every experiment) or the accuracy of the LLM
judge; the percentages of DSPy's ``Evaluate`` are divided by 100, as is SARI in
``evaluation_res`` (whose rescaled BERTScores can be negative).

Token usage (matched compute, ``experiment_py/token_budget.py``): the scripts
count the input tokens of every LLM request and record them in
``run_start.config.token_budget`` (the budget, where it comes from, the
counter; :data:`TOKEN_BUDGET_CONFIG_KEY`), ``round.extra.tokens`` (the usage
of the round and the running total ``cumulative_input_tokens``;
:data:`ROUND_TOKENS_KEY`) and ``run_end.extra.token_usage`` (the usage of the
run: input / output / total tokens and requests, per split -- ``by_split``:
``train`` / ``val`` (the validation evaluations a method selects / reverts
prompts with) / ``test`` (the excluded test-set requests), with
``total_tokens`` = train + val and ``total_with_test_tokens`` --, per phase
and per role, the excluded test-set requests, the budget;
:data:`TOKEN_USAGE_KEY`).  A request that would
take a run above its budget is not sent and raises
``token_budget.TokenBudgetExceeded``: leaving the ``with RunLog(...)`` block
then writes ``run_end`` with ``status: budget_exceeded`` -- the prompt the run
reports and, in ``extra.token_usage``, the refused request (``refused``) and
where the run stopped (``stopped_at``) -- and suppresses the exception
(:meth:`RunLog.stop_at_budget`): the script goes on and exits normally, and
every line written until then stays.  :func:`summarize_run` shows the usage.

Reading a run: :func:`load_run` returns one dict (``run_start``, ``rounds``,
``evals``, ``candidates``, ``run_end``, ``status`` -- ``incomplete`` without
``run_end`` --, ``optimized_instructions``, ``events_path``, ...; with
``include_events`` also the ``event`` lines of the run log and of its event
log) and also reads the legacy ``<output>.json`` + ``<output>_rounds.jsonl``
pair; :func:`read_run_log` returns the raw lines (optionally of some types
only), e.g. ``read_run_log(path, "round")`` or ``jq -c 'select(.type ==
"round")' <file>``.  The examples of every round: ``jq -c 'select(.type ==
"round") | .extra.batch' <file>`` (or ``.extra.batch.inputs`` /
``.references`` / ``.responses`` / ``.metric_scores`` / ``.prompt``;
TextGrad also ``.losses`` / ``.total_loss`` / ``.gradients``, GEPA
``.feedbacks``); the LLM calls of round 3: ``jq -c 'select(.round == 3)'
<output>_events.jsonl``.
:func:`iter_examples` flattens every per-example record of a run (the
TextGrad training samples -- ``extra.batch``, or ``extra.samples`` of schema
version 2 --, the candidate evaluations of the DSPy rounds -- ``extra.batch``,
or the per-round ``eval`` lines of schema version 2 -- and the ``examples`` of
the ``eval`` lines) into one row per (round / evaluation, example) with the
prompt used, the input, the reference, the response, the score and -- for the
TextGrad training samples -- the loss and gradients.
``python result_logging.py <file>...`` prints a short summary of
runs (``--output`` writes it as JSON; event logs among the files are skipped);
``--export_examples <file>.jsonl|.csv`` writes the rows of
:func:`iter_examples` instead.

The module also centralizes the CLI conventions shared by the TextGrad and the
DSPy scripts:

``--output`` / ``--output_dir``
    ``--output`` (full path of the run log) wins; otherwise ``--output_dir`` +
    an auto-generated ``results_<...>.jsonl`` file name.  A ``.json``
    extension is replaced by ``.jsonl`` (see :func:`resolve_run_log_path`).
    The event log is ``<output>_events.jsonl``.
``--log_events``
    ``all`` / ``none``: whether the ``event`` lines are written (see
    :func:`add_log_event_arguments`).
``--log_examples``
    ``all`` / ``none``: whether the evaluations made inside the optimization
    loop keep their per-example texts (see :func:`add_log_example_arguments`).
``--cache_dir`` / ``--disable_cache``
    TextGrad counterpart of the DSPy cache flags (see
    :func:`configure_textgrad_cache`).
``--temperature`` / ``--test_temperature``
    Sampling temperature of the TextGrad engines (see
    :func:`add_temperature_arguments`); the DSPy scripts declare ``--temperature``
    themselves and pass it to ``dspy.LM``.
``--verbose``
    Console verbosity of the TextGrad scripts (see :func:`setup_console_logging`).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import logging
import math
import os
import platform
import re
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from datetime import datetime
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Union


# Project root (= the directory of this file), used to resolve relative paths.
PROJECT_ROOT: str = os.path.dirname(os.path.abspath(__file__))

# Environment variables understood by stable_textgrad
# (see stable_textgrad/cache_utils.py).
TEXTGRAD_CACHE_DIR_ENV_VAR = "TEXTGRAD_CACHE_DIR"
TEXTGRAD_CACHE_DISABLED_ENV_VAR = "TEXTGRAD_DISABLE_CACHE"

# Sampling temperature shared by every optimizer in this project: the DSPy
# scripts (MIPROv2 / COPRO / GEPA) default to 0.5, so the TextGrad scripts use
# the same value instead of TextGrad's own greedy default of 0.
DEFAULT_TEMPERATURE = 0.5

# Console logger of the experiment scripts; modules log to ``experiment.<name>``
# children, which propagate to it.  The root logger is deliberately left alone:
# configuring it at INFO would make httpx / openai / litellm log every request.
LOGGER_NAME = "experiment"
CONSOLE_FORMAT = "%(asctime)s %(levelname)-7s %(message)s"
CONSOLE_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Version of the run-log format (``run_start.schema_version``).  Version 1 was
# the former ``<output>.json`` + ``<output>_rounds.jsonl`` pair; version 3 groups
# a TextGrad training step in ``round.extra.batch`` (version 2: ``prompt_before``
# / ``loss`` / ``samples`` / ``gradients`` / ...) and moves the ``event`` lines of
# the TextGrad scripts to the event log ``<output>_events.jsonl``.
SCHEMA_VERSION = 3
# ``type`` values of the run log, in order of appearance (see the module docstring);
# ``evaluation_res`` only follows ``run_end`` in the results of evaluation/evaluation.py.
RUN_LOG_TYPES = ("run_start", "event", "round", "eval", "candidates", "run_end", "evaluation_res")
RUN_LOG_EXTENSION = ".jsonl"
# The event log of a run is ``<output>_events.jsonl`` (see events_log_path).
EVENTS_LOG_SUFFIX = "_events"
# ``--log_events`` choices: write the ``event`` lines (the framework's LLM log) or not.
LOG_EVENTS_ALL = "all"
LOG_EVENTS_NONE = "none"
LOG_EVENTS_CHOICES = (LOG_EVENTS_ALL, LOG_EVENTS_NONE)
# ``--log_examples`` choices: keep the per-example texts of the evaluations made inside
# the optimization loop, or only their mean score.
LOG_EXAMPLES_ALL = "all"
LOG_EXAMPLES_NONE = "none"
LOG_EXAMPLES_CHOICES = (LOG_EXAMPLES_ALL, LOG_EXAMPLES_NONE)
# ``status`` of a run: ``run_end.status``, or STATUS_INCOMPLETE when there is no ``run_end``
# line (the run is still going on, or the process was killed).  STATUS_BUDGET_EXCEEDED: the run was
# stopped by its token budget (token_budget.TokenBudgetExceeded, see RunLog.stop_at_budget).
STATUS_FINISHED = "finished"
STATUS_ABORTED = "aborted"
STATUS_BUDGET_EXCEEDED = "budget_exceeded"
STATUS_INCOMPLETE = "incomplete"
# The ``status`` values of a ``run_end`` line.
RUN_END_STATUSES = (STATUS_FINISHED, STATUS_ABORTED, STATUS_BUDGET_EXCEEDED)
# Token usage of a run (experiment_py/token_budget.py, see the module docstring):
# ``run_start.config.token_budget``, ``round.extra.tokens`` and ``run_end.extra.token_usage``.
TOKEN_BUDGET_CONFIG_KEY = "token_budget"
ROUND_TOKENS_KEY = "tokens"
TOKEN_USAGE_KEY = "token_usage"
# ``phase`` context values used by the scripts.
PHASE_INITIAL_EVAL = "initial_eval"
PHASE_OPTIMIZE = "optimize"
PHASE_VALIDATION = "validation"
PHASE_TEST_EVAL = "test_eval"
PHASE_FULL_VALIDATION = "full_validation"
PHASE_FINAL_EVAL = "final_eval"

# Every event line starts with this prefix (``type`` is the first key), which lets
# the readers skip them without parsing.
_EVENT_LINE_PREFIX = '{"type": "event"'

_log = logging.getLogger(f"{LOGGER_NAME}.results")


# --------------------------------------------------------------------------- #
# JSON helpers
# --------------------------------------------------------------------------- #
def to_serializable(value):
    """Convert values to a JSON-safe representation."""
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


def to_jsonable(value: Any) -> Any:
    """Recursively convert ``value`` into JSON-compatible builtins.

    Containers are converted element-wise (sets / tuples become lists), NumPy
    scalars / arrays become Python numbers / lists, ``NaN`` / ``inf`` become
    ``None`` (strict JSON parsers such as ``jq`` reject them), ``bytes`` are
    summarized and anything else (e.g. a TextGrad ``Variable``) is stored as
    ``str(value)``.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (bytes, bytearray)):
        return f"<{len(value)} bytes>"
    if hasattr(value, "dtype") and hasattr(value, "tolist"):  # NumPy scalar / array
        return to_jsonable(value.tolist())
    return str(value)


def serialize_args(args: argparse.Namespace) -> dict:
    """``vars(args)`` with JSON-safe values (``run_start.args``)."""
    return {key: to_serializable(value) for key, value in vars(args).items()}


def save_results(results: Any, path: str) -> str:
    """Write ``results`` as pretty-printed JSON (creating parent dirs); used for run summaries.

    The JSON is written to a temporary sibling first and then moved into place,
    so an interrupted write never leaves a truncated file behind.
    """
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp_path)
        raise
    return path


# --------------------------------------------------------------------------- #
# Time / provenance helpers
# --------------------------------------------------------------------------- #
def now_iso(timestamp: Optional[float] = None) -> str:
    """``timestamp`` (default: now) as ISO 8601 local time with offset (ms precision)."""
    moment = datetime.now() if timestamp is None else datetime.fromtimestamp(timestamp)
    return moment.astimezone().isoformat(timespec="milliseconds")


def format_duration(seconds: float) -> str:
    """Human-readable duration, e.g. ``3725.4`` -> ``'1h 02m 05.4s'``."""
    seconds = max(0.0, float(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{int(hours)}h {int(minutes):02d}m {secs:04.1f}s"
    if minutes:
        return f"{int(minutes)}m {secs:04.1f}s"
    return f"{secs:.1f}s"


def _git_output(*args: str) -> Optional[str]:
    """Output of ``git <args>`` run in the project root, ``None`` if git is unavailable."""
    command: List[str] = ["git", *args]
    try:
        completed = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, check=True,
                                   timeout=10, text=True, encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def collect_run_info(start_time: Optional[float] = None, **extra: Any) -> dict:
    """Provenance of a run: when, where and from which code it was started.

    Stored as ``run_info`` in the ``run_start`` line of the run log (``finished_at`` is added at the end).
    ``git_dirty`` tells whether tracked files had uncommitted changes.
    """
    commit = _git_output("rev-parse", "HEAD")
    changes = _git_output("status", "--porcelain", "--untracked-files=no") if commit else None
    info = {
        "started_at": now_iso(start_time),
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cwd": os.getcwd(),
        "argv": list(sys.argv),
        "git_commit": commit or None,
        "git_dirty": None if changes is None else bool(changes),
    }
    info.update(extra)
    return info


# --------------------------------------------------------------------------- #
# Path helpers
# --------------------------------------------------------------------------- #
def sanitize_for_filename(value: str) -> str:
    """Make an engine/model name safe to use inside a file name.

    ``async-litellm-vllm-qwen3:32B`` -> ``async-litellm-vllm-qwen3_32B``
    ``openai/medgemma-27b-text-it``  -> ``openai_medgemma-27b-text-it``
    """
    return re.sub(r"[^0-9A-Za-z._\-]+", "_", str(value))


def _resolve_path(path: str) -> str:
    """Absolute, normalized ``path``; relative paths are taken from the project root."""
    if os.path.isabs(path):
        return os.path.normpath(path)
    return os.path.normpath(os.path.join(PROJECT_ROOT, path))


def resolve_output_path(path: Optional[str]) -> Optional[str]:
    """Relative output paths are resolved against the project root."""
    return None if path is None else _resolve_path(str(path))


def resolve_run_log_path(output: Optional[str], output_dir: Optional[str], filename: str) -> str:
    """Return the path of the run log (the single output file of a run).

    ``--output`` (full path) wins; otherwise ``--output_dir`` + ``filename``.
    Relative paths are resolved against the project root.  A ``.json``
    extension (the results file of the former format) is replaced by
    ``.jsonl``.
    """
    if output:
        path = _resolve_path(output)
    else:
        path = os.path.join(_resolve_path(output_dir or "."), filename)
    stem, extension = os.path.splitext(path)
    if extension.lower() == ".json":
        path = stem + RUN_LOG_EXTENSION
    return path


def events_log_path(run_log_path: str) -> str:
    """The event log that goes with a run log: ``<stem>_events.jsonl`` next to it.

    Every script writes its ``event`` lines there (see :class:`RunLogger` and
    :func:`prepare_events_log`).  The path only depends on the file name of the
    run log, so the event log is found again when a run directory is copied
    elsewhere (e.g. from the server).
    """
    stem, _ = os.path.splitext(os.path.abspath(run_log_path))
    return f"{stem}{EVENTS_LOG_SUFFIX}{RUN_LOG_EXTENSION}"


def is_events_log(path: str) -> bool:
    """Whether ``path`` is the event log of a run log (``<stem>_events.jsonl`` with ``<stem>.jsonl`` next to it)."""
    stem, extension = os.path.splitext(os.path.abspath(path))
    if extension.lower() != RUN_LOG_EXTENSION or not stem.endswith(EVENTS_LOG_SUFFIX):
        return False
    return os.path.isfile(stem[:-len(EVENTS_LOG_SUFFIX)] + RUN_LOG_EXTENSION)


def prepare_events_log(run_log_path: str, enabled: bool) -> Optional[str]:
    """The ``events_path`` of a :class:`RunLog`: :func:`events_log_path` when the events are written, else ``None``.

    Without events (``--log_events none``) the event log of an earlier run with
    the same output is removed, so that it is never taken for this run's (the
    run log is truncated when the run starts, and so is the event log when it
    is written).
    """
    events_path = events_log_path(run_log_path)
    if enabled:
        return events_path
    if os.path.isfile(events_path):
        try:
            os.remove(events_path)
        except OSError as error:
            _log.warning("could not remove the stale event log %s: %s", events_path, error)
    return None


# --------------------------------------------------------------------------- #
# Run log: writer
# --------------------------------------------------------------------------- #
class RunLogger:
    """Thread-safe writer of a run log: one JSON object per line, tagged with ``type``.

    :meth:`write` appends one line of any type (see :data:`RUN_LOG_TYPES`);
    :meth:`append` writes a ``round`` line and numbers it (``round``, 0-based;
    :attr:`count` counts the rounds only).  Every line also carries ``time``
    and the current context fields (``phase``, ``epoch``, ``step``, ``round``;
    see :meth:`set_context`), so that e.g. the LLM records can be matched with
    the round they belong to.  Writes are serialized with a lock (the
    frameworks also log from worker threads) and every line is on disk as soon
    as it is written.  The file is truncated on creation, so that a re-run does
    not append to the log of a previous run.

    With ``events_path`` the ``event`` lines go to that file (the event log,
    see :func:`events_log_path`) instead of the run log; they get the same
    context fields, are still counted in :attr:`type_counts` and the event log
    is truncated on creation as well.
    """

    def __init__(self, path: str, truncate: bool = True, events_path: Optional[str] = None):
        self.path = os.path.abspath(path)
        self.events_path: Optional[str] = None if events_path is None else os.path.abspath(events_path)
        self.count = 0
        self.type_counts: Counter = Counter()
        self._lock = threading.RLock()
        self._context: Dict[str, Any] = {}
        for target in (self.path, self.events_path):
            if target is None:
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if truncate:
                with open(target, "w", encoding="utf-8"):
                    pass  # truncate previous runs


    # ------------------------------------------------------------- context
    def set_context(self, **fields: Any) -> None:
        """Update the fields added to every following line (``None`` removes one)."""
        with self._lock:
            for key, value in fields.items():
                if value is None:
                    self._context.pop(key, None)
                else:
                    self._context[key] = value

    def clear_context(self) -> None:
        """Remove every context field."""
        with self._lock:
            self._context.clear()

    def get_context(self) -> Dict[str, Any]:
        """A copy of the current context fields (``phase``, ``epoch``, ``step``, ``round``, ...)."""
        with self._lock:
            return dict(self._context)

    @contextlib.contextmanager
    def context(self, **fields: Any) -> Iterator["RunLogger"]:
        """Temporarily update the context fields; the previous ones are restored on exit."""
        with self._lock:
            saved = dict(self._context)
        self.set_context(**fields)
        try:
            yield self
        finally:
            with self._lock:
                self._context = saved

    # ------------------------------------------------------------- writing
    def write(self, record_type: str, payload: Optional[dict] = None, *,
              created: Optional[float] = None) -> dict:
        """Append one ``record_type`` line (context + ``payload``) and return it.

        ``type`` and ``time`` always come from the arguments; the payload can
        override the context fields (a round knows its own ``epoch`` / ``step``).
        ``event`` lines go to the event log when there is one.
        """
        with self._lock:
            line = {"type": record_type, "time": now_iso(created)}
            line.update(self._context)
            for key, value in (payload or {}).items():
                if key not in ("type", "time"):
                    line[key] = to_jsonable(value)
            text = json.dumps(line, ensure_ascii=False)
            target = self.events_path if (record_type == "event" and self.events_path) else self.path
            with open(target, "a", encoding="utf-8") as f:
                f.write(text + "\n")
            self.type_counts[record_type] += 1
        return line

    def append(self, record: dict) -> dict:
        """Write one optimization round (``type: "round"``, numbered with ``round``) and return the line."""
        with self._lock:
            record = dict(record) if "round" in record else {"round": self.count, **record}
            line = self.write("round", record)
            self.count += 1
        return line


# Attributes every ``logging.LogRecord`` has; anything else was passed with ``extra=``.
_LOG_RECORD_ATTRIBUTES = frozenset(
    vars(logging.LogRecord("", logging.INFO, "", 0, "", None, None))
) | {"message", "asctime", "taskName"}
# Fields of a log line that an ``extra`` field must not overwrite.
_RESERVED_LOG_FIELDS = frozenset(
    {"type", "time", "phase", "epoch", "step", "round", "source", "level", "logger", "message", "exception"}
)


class JsonlLogHandler(logging.Handler):
    """:mod:`logging` handler that appends every record to a :class:`RunLogger`.

    A record becomes one ``type: record_type`` line (default: ``event``)
    holding ``source`` (when given), ``level``, ``logger``, ``message`` and the
    fields passed with ``extra=`` (e.g. TextGrad's ``text`` / ``prompt`` /
    ``optimizer.response``), converted with :func:`to_jsonable`.  An ``extra``
    field that would clash with a line field is stored as ``extra.<name>``.
    """

    def __init__(self, run_logger: RunLogger, record_type: str = "event", source: Optional[str] = None,
                 level: int = logging.NOTSET):
        super().__init__(level)
        self.run_logger = run_logger
        self.record_type = record_type
        self.source = source

    def emit(self, record: logging.LogRecord) -> None:
        try:
            payload: Dict[str, Any] = {} if self.source is None else {"source": self.source}
            payload.update(level=record.levelname, logger=record.name, message=record.getMessage())
            for key, value in record.__dict__.items():
                if key not in _LOG_RECORD_ATTRIBUTES:
                    payload[f"extra.{key}" if key in _RESERVED_LOG_FIELDS else key] = value
            if record.exc_info:
                payload["exception"] = "".join(traceback.format_exception(*record.exc_info))
            self.run_logger.write(self.record_type, payload, created=record.created)
        except Exception:  # logging must never break the experiment
            self.handleError(record)


def describe_error(error: BaseException) -> str:
    """``"<ExceptionType>: <message>"`` (only the type when the message is empty)."""
    message = str(error)
    return f"{type(error).__name__}: {message}" if message else type(error).__name__


def _as_instructions(value: Any) -> List[str]:
    """``instructions`` of a line: a list with one prompt per predictor."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def _mean(values: Iterable[Any]) -> Optional[float]:
    """Mean of the non-``None`` values, ``None`` when there are none."""
    numbers = [float(value) for value in values if value is not None]
    return sum(numbers) / len(numbers) if numbers else None


# --------------------------------------------------------------------------- #
# Run log: lifecycle of one run
# --------------------------------------------------------------------------- #
class RunLog:
    """One run, one run log: the lifecycle shared by the DSPy and the TextGrad scripts.

    Use it as a context manager.  :meth:`start` writes the ``run_start`` line,
    :meth:`log_round` / :meth:`log_eval` / :meth:`log_candidates` the lines of
    the run (see the module docstring), and leaving the ``with`` block writes
    the ``run_end`` line: ``finished`` (call :meth:`finish` with the final
    fields before that), or ``aborted`` with the error when an exception --
    ``KeyboardInterrupt`` included -- escapes the block (it is re-raised).
    The exception of the token budget (``token_budget.TokenBudgetExceeded``,
    see :func:`is_budget_stop`) is a controlled stop instead:
    :meth:`stop_at_budget` writes ``run_end`` with ``status: budget_exceeded``
    and the exception is suppressed, so the script goes on after the ``with``
    block and exits normally; every line written until then stays.

    :param path: the run log; truncated on creation.
    :param framework: ``"dspy"`` / ``"textgrad"`` (``run_start.framework``).
    :param method: ``run_start.method`` (the script name, e.g. ``dspy_miprov2``).
    :param start_time: ``time.time()`` at the start of the script (default: now).
    :param run_info_extra: added to ``run_info`` (e.g. the framework version).
    :param events_path: write the ``event`` lines to this file (the event log,
        ``run_start.events_output``; truncated on creation) instead of the run
        log.  The TextGrad scripts pass :func:`events_log_path` of ``path``.

    :ivar final: the fields of the ``run_end`` line (``optimized_instructions``,
        ``best_score``, ``best_score_split``, ``extra``).  :meth:`finish`
        updates it; an aborted run -- or one stopped by its token budget --
        writes whatever it holds at that point.
    :ivar before_end: optional hook ``before_end(error)``, called once right
        before the ``run_end`` line (``error`` is ``None`` for a finished run).
        It may write lines (e.g. the final ``candidates``) and update
        :attr:`final`; when it fails, the run is reported as ``aborted``.
    """

    def __init__(self, path: str, *, framework: str, method: str, start_time: Optional[float] = None,
                 run_info_extra: Optional[Dict[str, Any]] = None, events_path: Optional[str] = None) -> None:
        self.path = os.path.abspath(path)
        self.framework = framework
        self.method = method
        self.start_time = time.time() if start_time is None else start_time
        self.end_time: Optional[float] = None
        self.status = "created"
        self.run_info = collect_run_info(self.start_time, **(run_info_extra or {}))
        self.final: Dict[str, Any] = {}
        self.before_end: Optional[Callable[[Optional[BaseException]], None]] = None
        self.end_line: Optional[Dict[str, Any]] = None
        self.logger = RunLogger(self.path, events_path=events_path)
        # Where a run stopped by its token budget stopped (stop_at_budget -> run_end.extra.token_usage).
        self._budget_stop: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------ state
    @property
    def num_rounds(self) -> int:
        """Number of ``round`` lines written so far (= index of the next round)."""
        return self.logger.count

    @property
    def elapsed(self) -> float:
        """Seconds since the start of the run (frozen once the run has ended)."""
        return (self.end_time if self.end_time is not None else time.time()) - self.start_time

    @property
    def ended(self) -> bool:
        """Whether the ``run_end`` line has been written."""
        return self.status in RUN_END_STATUSES

    def phase(self, name: str):
        """Context manager tagging the lines written inside it with ``phase=name``."""
        return self.logger.context(phase=name)

    # ---------------------------------------------------------------- writing
    def start(self, *, args: Any, baseline_instructions: Any, dataset: Optional[Dict[str, Any]] = None,
              models: Optional[Dict[str, Any]] = None, dataset_sizes: Optional[Dict[str, int]] = None,
              config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Write the ``run_start`` line.

        :param args: the parsed CLI arguments (``argparse.Namespace`` or dict).
        :param baseline_instructions: the starting prompt.
        :param dataset: ``dataset`` / ``task`` / ``region`` (``DatasetConfig.results_fields()``).
        :param models: role -> ``{"name": ..., "temperature": ..., ...}``.
        :param dataset_sizes: number of ``train`` / ``val`` / ``test`` examples.
        :param config: method-specific settings that are not plain CLI arguments.
        """
        self.status = "running"
        if isinstance(args, argparse.Namespace):
            args = serialize_args(args)
        return self.logger.write("run_start", {
            "schema_version": SCHEMA_VERSION,
            "framework": self.framework,
            "method": self.method,
            **(dataset or {}),
            "output": self.path,
            "events_output": self.logger.events_path,
            "args": args,
            "run_info": self.run_info,
            "models": models or {},
            "dataset_sizes": dataset_sizes or {},
            "baseline_instructions": baseline_instructions,
            "config": config or {},
        })

    def log_round(self, *, instructions: Any, score: Optional[float] = None,
                  best_score_so_far: Optional[float] = None, eval_type: Optional[str] = None,
                  eval_split: Optional[str] = None, eval_size: Optional[int] = None,
                  extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Write one ``round`` line (the shared keys + the method-specific ``extra``)."""
        return self.logger.append({
            "instructions": _as_instructions(instructions),
            "score": score,
            "best_score_so_far": best_score_so_far,
            "eval_type": eval_type,
            "eval_split": eval_split,
            "eval_size": eval_size,
            "extra": extra or {},
        })

    def log_eval(self, *, split: str, prompt_kind: str, instructions: Any, scores: Iterable[Any] = (),
                 inputs: Optional[Sequence[Any]] = None, references: Optional[Sequence[Any]] = None,
                 responses: Optional[Sequence[Any]] = None, metrics: Optional[Sequence[Dict[str, Any]]] = None,
                 example_fields: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
                 summary: Optional[Dict[str, Any]] = None, score: Optional[float] = None, n: Optional[int] = None,
                 round_index: Optional[int] = None, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Write one ``eval`` line: the evaluation of ``instructions`` on ``split``.

        ``scores`` and the optional ``inputs`` / ``references`` / ``responses`` /
        ``metrics`` are per example and become ``examples``; ``example_fields``
        (one dict per example, or ``None``) adds further per-example fields such
        as ``dataset_index`` / ``reasoning`` / ``feedback`` (they never replace
        the keys above).  ``score`` defaults to the mean of ``scores``, ``n`` to
        their number and ``summary`` to ``{"score": score}``.  Pass ``score``
        and ``n`` without ``scores`` when only the mean is known.
        ``round_index`` is the round the evaluation belongs to (``None``
        outside the optimization loop).
        """
        scores = list(scores)
        columns = {"input": inputs, "reference": references, "response": responses}
        examples = []
        for index, example_score in enumerate(scores):
            row: Dict[str, Any] = {"index": index}
            for key, values in columns.items():
                if values is not None:
                    row[key] = values[index]
            row["score"] = example_score
            if metrics is not None:
                row["metrics"] = metrics[index]
            if example_fields is not None and example_fields[index]:
                for key, value in example_fields[index].items():
                    row.setdefault(key, value)
            examples.append(row)
        if score is None:
            score = _mean(scores)
        payload: Dict[str, Any] = {
            "round": round_index,
            "split": split,
            "prompt_kind": prompt_kind,
            "instructions": _as_instructions(instructions),
            "score": score,
            "summary": summary if summary is not None else {"score": score},
            "n": len(scores) if n is None else n,
            "examples": examples,
        }
        if extra:
            payload["extra"] = extra
        return self.logger.write("eval", payload)

    def log_candidates(self, candidates: Iterable[Dict[str, Any]], *, extra: Optional[Dict[str, Any]] = None,
                       final: bool = True) -> Dict[str, Any]:
        """Write a ``candidates`` line; ``final=False`` marks an intermediate snapshot.

        Every candidate is a dict with ``id`` (default: its index),
        ``instructions``, ``score`` (0..1 or ``None``), ``eval_split`` and
        ``extra``.
        """
        rows = [
            {
                "id": candidate.get("id", index),
                "instructions": _as_instructions(candidate.get("instructions")),
                "score": candidate.get("score"),
                "eval_split": candidate.get("eval_split"),
                "extra": candidate.get("extra") or {},
            }
            for index, candidate in enumerate(candidates)
        ]
        return self.logger.write("candidates", {
            "final": final,
            "num_candidates": len(rows),
            "candidates": rows,
            "extra": extra or {},
        })

    # -------------------------------------------------------------- lifecycle
    def finish(self, **fields: Any) -> Dict[str, Any]:
        """Write the ``run_end`` line of a finished run; ``fields`` update :attr:`final`."""
        self.final.update(fields)
        return self._end(STATUS_FINISHED)

    def abort(self, error: BaseException) -> Dict[str, Any]:
        """Write the ``run_end`` line of a run aborted by ``error``."""
        _log.error("%s aborted after %d round(s) (%s): %s", self.method, self.num_rounds,
                   format_duration(self.elapsed), describe_error(error))
        return self._end(STATUS_ABORTED, error)

    def stop_at_budget(self, error: BaseException) -> Dict[str, Any]:
        """Write the ``run_end`` line of a run stopped by its token budget (``status: budget_exceeded``).

        ``error`` is the ``token_budget.TokenBudgetExceeded`` that refused a
        request (:func:`is_budget_stop`): a controlled stop, not a failure --
        :meth:`__exit__` suppresses it.  ``run_end`` holds what :attr:`final`
        holds (the scripts keep there the prompt the run reports:
        ``optimized_instructions`` -- the prompt of the last completed round,
        or the best one so far -- and its score), the error and
        ``extra.token_usage``: the usage of the run -- the budget, the input
        tokens used, the refused request (``refused``: its ``requested`` input
        tokens, ``role``, ``phase``, ...), the counts per phase and per role
        and those of the excluded requests; the usage the run recorded itself
        (``token_budget.MeteredRunLog``), else the one the error carries -- and
        ``stopped_at``: ``round`` (the round in progress, i.e. the number of
        completed rounds), ``epoch`` / ``step`` / ``phase`` (the context of
        the run logger when the run stopped, e.g. ``optimize`` /
        ``validation``) and ``request_phase`` / ``request_role`` (the phase and
        the role of the refused request in the token usage, e.g. ``forward`` /
        ``evaluation``).  The lines written before stay as they are.
        """
        details = getattr(error, "details", None)
        details = details if isinstance(details, dict) else {}
        context = self.logger.get_context()
        self._budget_stop = {
            "round": self.num_rounds,
            "epoch": context.get("epoch"),
            "step": context.get("step"),
            "phase": context.get("phase"),
            "request_phase": details.get("phase"),
            "request_role": details.get("role"),
        }
        _log.warning("%s stopped by its token budget after %d round(s) (%s): %s -- run_end written with status %s",
                     self.method, self.num_rounds, format_duration(self.elapsed), describe_error(error),
                     STATUS_BUDGET_EXCEEDED)
        return self._end(STATUS_BUDGET_EXCEEDED, error)

    def on_close(self) -> None:
        """Called once, right after the ``run_end`` line (subclasses release their resources here)."""

    def _budget_stop_extra(self, extra: Any, error: Optional[BaseException]) -> Dict[str, Any]:
        """``run_end.extra`` of a run stopped by its token budget: ``token_usage`` with ``stopped_at``."""
        extra = dict(extra) if isinstance(extra, dict) else {}
        usage = extra.get(TOKEN_USAGE_KEY)
        if not isinstance(usage, dict):  # the run recorded none: the usage the error carries
            usage = getattr(error, "usage", None)
            usage = usage if isinstance(usage, dict) else {}
        extra[TOKEN_USAGE_KEY] = {**usage, "stopped_at": dict(self._budget_stop or {})}
        return extra

    def _end(self, status: str, error: Optional[BaseException] = None) -> Dict[str, Any]:
        if self.ended:
            return self.end_line or {}
        hook = self.before_end
        self.before_end = None  # never run twice
        hook_error: Optional[BaseException] = None
        if callable(hook):
            try:
                hook(error)
            except Exception as exc:  # keep the original error, if there is one
                hook_error = exc
                _log.exception("%s: writing the final lines failed", self.method)
        if hook_error is not None and error is None:
            status, error = STATUS_ABORTED, hook_error
        self.end_time = time.time()
        self.status = status
        self.run_info["finished_at"] = now_iso(self.end_time)
        self.logger.clear_context()
        line_counts = dict(self.logger.type_counts)
        line_counts["run_end"] = line_counts.get("run_end", 0) + 1
        payload: Dict[str, Any] = {
            "status": status,
            "num_rounds": self.num_rounds,
            "process_time": self.elapsed,
            "finished_at": self.run_info["finished_at"],
            "optimized_instructions": None,
            "best_score": None,
            "best_score_split": None,
            "extra": {},
        }
        payload.update(self.final)
        if status == STATUS_BUDGET_EXCEEDED:
            payload["extra"] = self._budget_stop_extra(payload.get("extra"), error)
        if error is not None:
            payload["error"] = describe_error(error)
            payload["traceback"] = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        payload["line_counts"] = line_counts
        end_line: Dict[str, Any] = {}
        try:
            end_line = self.logger.write("run_end", payload)
            self.end_line = end_line
        finally:
            self.on_close()
        if hook_error is not None and error is hook_error:
            raise hook_error
        return end_line

    def __enter__(self) -> "RunLog":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if not self.ended:
            if is_budget_stop(exc):
                self.stop_at_budget(exc)
                return True  # a controlled stop: suppressed, the script goes on (and exits with 0)
            if exc is not None:
                self.abort(exc)
            else:
                self.finish()
        return False  # never swallow any other exception


def is_budget_stop(error: Optional[BaseException]) -> bool:
    """Whether ``error`` stops a run at its token budget (``token_budget.TokenBudgetExceeded``).

    Recognized by its ``RUN_STATUS`` (:data:`STATUS_BUDGET_EXCEEDED`), so that
    this module does not import ``token_budget`` (which imports this module).
    """
    return error is not None and getattr(error, "RUN_STATUS", None) == STATUS_BUDGET_EXCEEDED


# --------------------------------------------------------------------------- #
# Run log: readers
# --------------------------------------------------------------------------- #
def _read_lines(path: str) -> List[str]:
    with open(path, encoding="utf-8") as f:
        return [line for line in (raw.strip() for raw in f) if line]


def _parse_line(path: str, line: str, is_last: bool) -> Optional[dict]:
    """One parsed line; ``None`` for an unparsable *last* line (the process died while writing it)."""
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        if is_last:
            _log.warning("%s: skipping the truncated last line", path)
            return None
        raise
    if isinstance(record, dict):
        record.setdefault("type", "round")  # per-round logs of the former format have no type
    return record


def read_run_log(path: str, record_type: Union[None, str, Iterable[str]] = None) -> List[dict]:
    """Read the lines of a run log (or of a per-round ``_rounds.jsonl`` of the former format).

    :param record_type: keep only these ``type`` values (e.g. ``"round"``);
        ``None`` keeps every line.  ``event`` lines that are not wanted are
        skipped without being parsed.
    :return: the parsed lines.  Lines without ``type`` (per-round logs written
        before the unified format) are returned as ``round`` lines; an
        unparsable *last* line (the process died while writing it) is skipped
        with a warning.
    """
    if record_type is None:
        wanted = None
    elif isinstance(record_type, str):
        wanted = {record_type}
    else:
        wanted = set(record_type)
    skip_events = wanted is not None and "event" not in wanted

    lines = _read_lines(path)
    records = []
    for index, line in enumerate(lines):
        if skip_events and line.startswith(_EVENT_LINE_PREFIX):
            continue
        record = _parse_line(path, line, index == len(lines) - 1)
        if record is None:
            continue
        if wanted is None or record.get("type") in wanted:
            records.append(record)
    return records


def _current_prompt(round_line: Dict[str, Any]) -> Optional[str]:
    """The prompt in effect after a round: ``extra.prompt_after`` (TextGrad), else its first instruction."""
    extra = round_line.get("extra") or {}
    for prompt in (extra.get("prompt_after"), round_line.get("prompt_after")):  # (former format: top level)
        if prompt is not None:
            return prompt
    instructions = round_line.get("instructions") or []
    return instructions[0] if instructions else None


def _last_instructions(rounds: Sequence[Dict[str, Any]], default: Optional[str] = None) -> Optional[str]:
    for round_line in reversed(rounds):
        prompt = _current_prompt(round_line)
        if prompt is not None:
            return prompt
    return default


def _count_event_log_lines(events_path: str, run_start: Optional[Dict[str, Any]],
                           run_end: Optional[Dict[str, Any]]) -> int:
    """Number of ``event`` lines in the event log of a run.

    A finished run that wrote its events there knows the number
    (``run_end.line_counts.event``); otherwise the non-empty lines are counted.
    """
    counts = (run_end or {}).get("line_counts") or {}
    if (run_start or {}).get("events_output") and isinstance(counts.get("event"), int):
        return counts["event"]
    with open(events_path, encoding="utf-8") as f:
        return sum(1 for raw in f if raw.strip())


def load_run(path: str, *, include_events: bool = False) -> Dict[str, Any]:
    """Read one run into a dict: a run log (``.jsonl``) or a results ``.json`` of the former format.

    The dict holds the lines -- ``run_start`` / ``run_end`` (``None`` when
    missing), ``rounds``, ``evals``, ``candidates`` (the last final
    ``candidates`` line, else the last snapshot, else ``None``) and ``events``
    (only with ``include_events``: the ``event`` lines of the run log, then
    those of its event log; ``num_events`` counts them anyway) -- and
    the shortcuts ``path``, ``events_path`` (the event log
    ``<output>_events.jsonl`` next to the run log, ``None`` when there is
    none), ``format`` (``"jsonl"`` / ``"legacy"``),
    ``schema_version``, ``status`` (``run_end.status``; ``"incomplete"``
    without ``run_end``), ``framework``, ``method``, ``dataset``, ``task``,
    ``region``, ``args``, ``baseline_instructions``,
    ``optimized_instructions`` (from ``run_end``), ``last_instructions`` (the
    prompt in effect after the last round), ``best_score`` /
    ``best_score_split`` and ``process_time``.

    :raises ValueError: ``path`` is an event log (pass its run log instead).
    """
    if os.path.splitext(path)[1].lower() == ".json":
        return _load_legacy_run(path)
    if is_events_log(path):
        stem, _ = os.path.splitext(os.path.abspath(path))
        raise ValueError(f"{path} is the event log of {stem[:-len(EVENTS_LOG_SUFFIX)]}{RUN_LOG_EXTENSION}; "
                         "pass the run log itself")

    run_start: Optional[Dict[str, Any]] = None
    run_end: Optional[Dict[str, Any]] = None
    rounds: List[Dict[str, Any]] = []
    evals: List[Dict[str, Any]] = []
    candidates: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []
    num_events = 0
    lines = _read_lines(path)
    for index, line in enumerate(lines):
        if not include_events and line.startswith(_EVENT_LINE_PREFIX):
            num_events += 1
            continue
        record = _parse_line(path, line, index == len(lines) - 1)
        if record is None:
            continue
        kind = record.get("type")
        if kind == "run_start":
            run_start = run_start or record
        elif kind == "run_end":
            run_end = record
        elif kind == "round":
            rounds.append(record)
        elif kind == "eval":
            evals.append(record)
        elif kind == "candidates":
            candidates.append(record)
        elif kind == "event":
            num_events += 1
            events.append(record)

    # The event log of the run (schema version 3), found by its file name.
    events_path: Optional[str] = None
    candidate_events_path = events_log_path(path)
    if os.path.isfile(candidate_events_path):
        events_path = candidate_events_path
        if include_events:
            log_events = read_run_log(candidate_events_path, "event")
            num_events += len(log_events)
            events.extend(log_events)
        else:
            num_events += _count_event_log_lines(candidate_events_path, run_start, run_end)

    start = run_start or {}
    end = run_end or {}
    final_candidates = [line for line in candidates if line.get("final", True)]
    run: Dict[str, Any] = {
        "path": os.path.abspath(path),
        "events_path": events_path,
        "format": "jsonl",
        "schema_version": start.get("schema_version"),
        "status": end.get("status", STATUS_INCOMPLETE),
        "framework": start.get("framework"),
        "method": start.get("method"),
        "dataset": start.get("dataset"),
        "task": start.get("task"),
        "region": start.get("region"),
        "args": start.get("args") or {},
        "baseline_instructions": start.get("baseline_instructions"),
        "optimized_instructions": end.get("optimized_instructions"),
        "last_instructions": _last_instructions(rounds, start.get("baseline_instructions")),
        "best_score": end.get("best_score"),
        "best_score_split": end.get("best_score_split"),
        "process_time": end.get("process_time"),
        "run_start": run_start,
        "run_end": run_end,
        "rounds": rounds,
        "evals": evals,
        "candidates": (final_candidates or candidates or [None])[-1],
        "num_events": num_events,
    }
    if include_events:
        run["events"] = events
    return run


def _load_legacy_run(path: str) -> Dict[str, Any]:
    """:func:`load_run` for a results ``.json`` of the former format (schema version 1).

    The rounds come from the ``_rounds.jsonl`` next to it (or the path stored in
    the file) when it exists, else from ``optimization_rounds``;
    ``optimized_instructions`` falls back to the last entry of ``prompt`` (what
    the final evaluation, ``evaluation/evaluation.py``, used to evaluate).  The whole file is kept as
    ``results``; ``best_score`` is left empty (the former files mix 0..1 and
    0..100 scales).
    """
    with open(path, encoding="utf-8") as f:
        results = json.load(f)
    stem = os.path.splitext(os.path.abspath(path))[0]
    log_candidates = (results.get("round_log"), results.get("optimization_round_log"), f"{stem}_rounds.jsonl")
    log_path = next((candidate for candidate in log_candidates if candidate and os.path.isfile(candidate)), None)
    lines = read_run_log(log_path, ("run_start", "round", "run_end")) if log_path else []
    rounds = [line for line in lines if line.get("type") == "round"] or list(results.get("optimization_rounds") or [])
    run_start = next((line for line in lines if line.get("type") == "run_start"), None)
    run_end = next((line for line in reversed(lines) if line.get("type") == "run_end"), None)

    prompt = results.get("prompt")
    if isinstance(prompt, list):
        last_prompt = prompt[-1] if prompt else None
    else:
        last_prompt = prompt if isinstance(prompt, str) else None
    method = str(results.get("method") or "")
    framework = next((name for name in ("dspy", "textgrad") if method.startswith(name)), None)
    return {
        "path": os.path.abspath(path),
        "events_path": None,
        "format": "legacy",
        "schema_version": 1,
        "status": results.get("status") or (run_end or {}).get("status") or "unknown",
        "framework": framework,
        "method": results.get("method"),
        "dataset": results.get("dataset"),
        "task": results.get("task"),
        "region": results.get("region"),
        "args": results.get("args") or {},
        "baseline_instructions": results.get("baseline_instructions"),
        "optimized_instructions": results.get("optimized_instructions") or last_prompt,
        "last_instructions": last_prompt or _last_instructions(rounds, results.get("optimized_instructions")),
        "best_score": None,
        "best_score_split": None,
        "process_time": results.get("process_time"),
        "run_start": run_start,
        "run_end": run_end,
        "rounds": rounds,
        "evals": [],
        "candidates": None,
        "num_events": 0,
        "results": results,
    }


def final_instructions(run: Dict[str, Any]) -> Optional[str]:
    """The prompt a run ended with (:func:`load_run`'s dict).

    ``optimized_instructions`` of the ``run_end`` line, else -- for a run
    without one (still running, killed) -- the prompt in effect after the last
    round, else the baseline.
    """
    return run.get("optimized_instructions") or run.get("last_instructions")


def _eval_type(line: Dict[str, Any]) -> Optional[str]:
    """``extra.eval_type`` of an ``eval`` line (``full_eval`` / ``minibatch``), ``None`` when not given."""
    return (line.get("extra") or {}).get("eval_type")


def _eval_summary(line: Dict[str, Any]) -> Dict[str, Any]:
    summary = {key: line.get(key) for key in ("split", "prompt_kind", "round", "score", "n")}
    eval_type = _eval_type(line)
    if eval_type:
        summary["eval_type"] = eval_type
    return summary


def _round_summary(line: Dict[str, Any]) -> Dict[str, Any]:
    """One round of :func:`summarize_run` (with the size of its ``batch`` and its input tokens; TextGrad: the
    summary of its ``total_loss`` and the seconds of the step and of each of its phases)."""
    summary = {key: line.get(key) for key in ("round", "epoch", "step", "score", "best_score_so_far",
                                              "eval_type", "eval_split", "eval_size")}
    extra = line.get("extra") or {}
    if isinstance(extra.get("step_seconds"), (int, float)):
        summary["step_seconds"] = round(float(extra["step_seconds"]), 3)
    if isinstance(extra.get("timings"), dict):
        summary["timings"] = extra["timings"]
    tokens = extra.get(ROUND_TOKENS_KEY)
    if isinstance(tokens, dict):
        summary["input_tokens"] = tokens.get("input_tokens")
        summary["cumulative_input_tokens"] = tokens.get("cumulative_input_tokens")
    batch = extra.get("batch")
    if not isinstance(batch, dict):
        return summary
    summary["batch_size"] = batch.get("size")
    total_loss = batch.get("total_loss")
    if isinstance(total_loss, dict):
        summary["total_loss"] = {key: value for key, value in total_loss.items() if key != "text"}
    return summary


def _token_summary(run: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The token usage of a run (``token_usage`` of :func:`summarize_run`); ``None`` when it recorded none.

    ``budget`` / ``counter`` / ``budget_source`` (``run_start.config.token_budget``),
    then from ``run_end.extra.token_usage``: ``input_tokens`` (of the charged
    requests), ``share`` (of the budget), ``output_tokens``, ``requests``,
    ``exhausted``, ``excluded`` (the test-set requests), ``refused`` /
    ``stopped_at`` (a run stopped by its budget) and the input tokens per phase
    / per role.  A run without that usage (no ``run_end``: still running or
    killed) gets the running total of its last metered round instead
    (``input_tokens`` with ``from_round``).
    """
    config = ((run.get("run_start") or {}).get("config") or {}).get(TOKEN_BUDGET_CONFIG_KEY)
    config = config if isinstance(config, dict) else {}
    usage = ((run.get("run_end") or {}).get("extra") or {}).get(TOKEN_USAGE_KEY)
    usage = usage if isinstance(usage, dict) else {}
    summary: Dict[str, Any] = {}
    budget = config.get("budget") if config.get("budget") is not None else usage.get("budget")
    if budget is not None:
        summary["budget"] = budget
    counter = config.get("counter") or usage.get("counter")
    if counter:
        summary["counter"] = counter
    source = config.get("source")
    if isinstance(source, dict):
        origin = next((source[key] for key in ("budget_file", "run_log", "argument") if source.get(key)), None)
        if origin:
            summary["budget_source"] = origin
    if usage:
        used = usage.get("input_tokens")
        summary["input_tokens"] = used
        if isinstance(budget, (int, float)) and budget > 0 and isinstance(used, (int, float)):
            summary["share"] = round(float(used) / float(budget), 4)
        for key in ("output_tokens", "requests", "exhausted"):
            summary[key] = usage.get(key)
        excluded = usage.get("excluded")
        if isinstance(excluded, dict) and excluded.get("requests"):
            summary["excluded"] = excluded
        refused = usage.get("refused")
        if isinstance(refused, dict):
            summary["refused"] = {key: refused.get(key) for key in ("requested", "requests", "role", "phase", "source")}
        if isinstance(usage.get("stopped_at"), dict):
            summary["stopped_at"] = usage["stopped_at"]
        for group in ("by_phase", "by_role"):
            rows = usage.get(group)
            if isinstance(rows, dict):
                summary[f"input_tokens_{group}"] = {name: row.get("input_tokens") for name, row in rows.items()
                                                    if isinstance(row, dict)}
    else:
        for line in reversed(run.get("rounds") or []):
            tokens = (line.get("extra") or {}).get(ROUND_TOKENS_KEY)
            if isinstance(tokens, dict) and tokens.get("cumulative_input_tokens") is not None:
                summary["input_tokens"] = tokens["cumulative_input_tokens"]
                summary["from_round"] = line.get("round")
                break
    return summary or None


def summarize_run(run: Dict[str, Any], *, rounds: bool = False) -> Dict[str, Any]:
    """A compact, JSON-friendly summary of :func:`load_run`'s dict (what the CLI prints).

    The minibatch evaluations made inside the optimization loop (TSGD-M; the
    DSPy optimizers of schema version 2) are only counted (``minibatch_evals``),
    unless ``rounds`` is set.  With ``rounds`` every round is listed with the
    size of its ``batch`` and its input tokens, the TextGrad ones also with the
    numeric summary of their ``total_loss`` (``mean_metric_score`` /
    ``accuracy``, ``severity_counts``) and their ``step_seconds`` / ``timings``.
    A run that recorded its token usage has ``token_usage`` (see
    :func:`_token_summary`; e.g. ``status: budget_exceeded`` with ``stopped_at``).
    """
    end = run.get("run_end") or {}
    evals = run.get("evals") or []
    minibatch = [line for line in evals if _eval_type(line) == "minibatch"]
    summary: Dict[str, Any] = {
        key: run.get(key)
        for key in ("path", "events_path", "format", "status", "framework", "method", "dataset", "task", "region",
                    "process_time", "best_score", "best_score_split")
    }
    summary.update({
        "num_rounds": len(run.get("rounds") or []),
        "num_events": run.get("num_events", 0),
        "evals": [_eval_summary(line) for line in evals if rounds or _eval_type(line) != "minibatch"],
        "error": end.get("error"),
        "baseline_instructions": run.get("baseline_instructions"),
        "optimized_instructions": run.get("optimized_instructions"),
    })
    tokens = _token_summary(run)
    if tokens is not None:
        summary["token_usage"] = tokens
    if minibatch and not rounds:
        summary["minibatch_evals"] = dict(Counter(f"{line.get('split')}/{line.get('prompt_kind')}"
                                                  for line in minibatch))
    if rounds:
        summary["rounds"] = [_round_summary(line) for line in run.get("rounds") or []]
    return summary


# --------------------------------------------------------------------------- #
# Run log: per-example records (flat table)
# --------------------------------------------------------------------------- #
def _prompt_of(instructions: Any) -> Any:
    """The prompt of an ``eval`` line: its instruction, or the list of them for several predictors."""
    items = _as_instructions(instructions)
    if not items:
        return None
    return items[0] if len(items) == 1 else items


# Row key <- list in ``extra.batch`` of a round (schema version 3), see _batch_rows.
_BATCH_COLUMNS = (
    ("dataset_split", "dataset_splits"),  # DSPy, only when the examples come from several splits
    ("dataset_index", "dataset_indices"),
    ("input", "inputs"),
    ("reference", "references"),
    ("response", "responses"),
    ("reasoning", "reasonings"),          # DSPy (ChainOfThought)
    ("raw_completion", "raw_completions"),  # DSPy (unparsable outputs)
    ("loss", "losses"),                   # TextGrad
    ("metric_score", "metric_scores"),
    ("verdict", "verdicts"),              # TextGrad (LLM judge)
    ("feedback", "feedbacks"),            # DSPy GEPA
)
# Row key <- list in ``extra.batch.gradients`` (TextGrad).
_BATCH_GRADIENT_COLUMNS = (("response_gradients", "response"), ("prompt_gradients", "prompt"))


def _batch_rows(batch: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One dict per example of an ``extra.batch`` (none when the batch keeps no per-example lists)."""
    inputs = batch.get("inputs")
    if not isinstance(inputs, list):  # e.g. a DSPy batch written with --log_examples none
        return []
    gradients = batch.get("gradients") or {}
    columns = [(key, batch.get(name)) for key, name in _BATCH_COLUMNS]
    columns += [(key, gradients.get(name)) for key, name in _BATCH_GRADIENT_COLUMNS]
    rows = []
    for index in range(len(inputs)):
        row: Dict[str, Any] = {"index": index}
        for key, values in columns:
            if isinstance(values, list) and index < len(values):
                row[key] = values[index]
        rows.append(row)
    return rows


def _dspy_batch_rows(batch: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The rows of a DSPy round's ``extra.batch`` with the keys of the former per-round ``eval`` examples.

    ``score`` (instead of ``metric_score``), ``dataset_split``, and
    ``reasoning`` / ``feedback`` / ``format_failure`` + ``raw_completion``
    only where they are present.
    """
    rows = []
    for row in _batch_rows(batch):
        row["score"] = row.pop("metric_score", None)
        row.setdefault("dataset_split", batch.get("split"))
        for key in ("reasoning", "feedback", "raw_completion"):
            if row.get(key) is None:
                row.pop(key, None)
        if "raw_completion" in row:
            row["format_failure"] = True
        rows.append(row)
    return rows


def iter_examples(path: str) -> Iterator[Dict[str, Any]]:
    """Every per-example record of a run log as a flat dict, in the order of the file.

    * TextGrad ``round`` lines -- the training minibatch (``extra.batch``; schema
      version 2: ``extra.samples``): ``source: "train_sample"``, ``prompt`` =
      ``extra.batch.prompt`` (the prompt that generated the responses; version
      2: ``extra.prompt_before``), with the ``dataset_index``, the textual
      ``loss``, its ``metric_score`` / ``verdict`` and the per-sample
      ``response_gradients`` / ``prompt_gradients``;
    * DSPy ``round`` lines -- the evaluation of the round's candidate
      (``extra.batch``): ``source: "eval"`` with the same keys as the per-round
      ``eval`` lines of schema version 2 (``score``, ``dataset_split`` /
      ``dataset_index``, ``reasoning``, GEPA's ``feedback``, ...), ``prompt`` =
      ``extra.batch.prompt``, ``prompt_kind`` = ``extra.prompt_kind``,
      ``eval_type`` of the round;
    * ``eval`` lines -- their ``examples``: ``source: "eval"``, ``prompt`` = the
      evaluated instructions (``prompt_kind`` / ``eval_type`` tell which ones).

    Every row also has ``round`` / ``epoch`` / ``step`` / ``phase`` / ``split``.
    Results files of the former format (``.json``) and event logs have no such
    records.
    """
    if os.path.splitext(path)[1].lower() == ".json":
        _log.warning("%s: results files of the former format have no per-example records", path)
        return
    if is_events_log(path):
        _log.warning("%s: event logs have no per-example records (pass the run log)", path)
        return
    framework = None
    for line in read_run_log(path, ("run_start", "round", "eval")):
        kind = line.get("type")
        if kind == "run_start":
            framework = line.get("framework")
            continue
        context = {key: line.get(key) for key in ("round", "epoch", "step", "phase")}
        extra = line.get("extra") or {}
        if kind == "round":
            batch = extra.get("batch")
            if framework == "dspy":
                # Schema version 3; version 2 wrote the evaluation as an ``eval`` line after the round.
                if isinstance(batch, dict):
                    split = batch.get("split") or line.get("eval_split")
                    for row in _dspy_batch_rows(batch):
                        yield {"source": "eval", **context, "split": split, "prompt_kind": extra.get("prompt_kind"),
                               "eval_type": line.get("eval_type"), "prompt": batch.get("prompt"), **row}
                continue
            if isinstance(batch, dict):  # TextGrad, schema version 3
                prompt, samples = batch.get("prompt"), _batch_rows(batch)
            else:  # TextGrad, schema version 2
                prompt, samples = extra.get("prompt_before"), extra.get("samples") or []
            for sample in samples:
                yield {"source": "train_sample", **context, "split": "train", "prompt_kind": "current",
                       "eval_type": "minibatch", "prompt": prompt, **sample}
            continue
        for example in line.get("examples") or []:
            yield {"source": "eval", **context, "split": line.get("split"), "prompt_kind": line.get("prompt_kind"),
                   "eval_type": extra.get("eval_type"), "prompt": _prompt_of(line.get("instructions")), **example}


def _csv_cell(value: Any) -> Any:
    """A CSV cell: nested values (gradients, metrics, ...) as JSON, ``None`` as an empty cell."""
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return value


def export_examples(paths: Sequence[str], output: str) -> int:
    """Write the rows of :func:`iter_examples` of every run log to ``output``; return their number.

    ``output`` ending in ``.csv`` gets a CSV table (nested values as JSON),
    anything else JSON lines.  With several run logs every row also gets the
    ``path`` of its run log.
    """
    output = os.path.abspath(output)
    os.makedirs(os.path.dirname(output), exist_ok=True)

    def rows() -> Iterator[Dict[str, Any]]:
        for path in paths:
            for row in iter_examples(path):
                yield to_jsonable({"path": os.path.abspath(path), **row} if len(paths) > 1 else row)

    if output.lower().endswith(".csv"):
        table = list(rows())
        columns = list(dict.fromkeys(key for row in table for key in row))
        with open(output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for row in table:
                writer.writerow({key: _csv_cell(row.get(key)) for key in columns})
        return len(table)

    count = 0
    with open(output, "w", encoding="utf-8") as f:
        for row in rows():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


# --------------------------------------------------------------------------- #
# Console logging
# --------------------------------------------------------------------------- #
def _console_write(message: str, stream) -> None:
    """``tqdm.write`` (keeps the progress bars intact) if tqdm is installed, else a plain write."""
    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover - tqdm comes with TextGrad and DSPy
        stream.write(message + "\n")
        return
    tqdm.write(message, file=stream)


class TqdmConsoleHandler(logging.StreamHandler):
    """Console handler that prints through ``tqdm.write`` so that progress bars stay intact."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            _console_write(self.format(record), self.stream)
            self.flush()
        except RecursionError:  # same as logging.StreamHandler
            raise
        except Exception:
            self.handleError(record)


def make_console_handler(level: int = logging.NOTSET, stream=None) -> logging.Handler:
    """A :class:`TqdmConsoleHandler` on ``stream`` (default: stdout) with the console format."""
    handler = TqdmConsoleHandler(sys.stdout if stream is None else stream)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(CONSOLE_FORMAT, datefmt=CONSOLE_DATE_FORMAT))
    return handler


def setup_console_logging(verbose: bool = False) -> logging.Logger:
    """Configure the ``experiment`` console logger and return it.

    INFO messages are short progress lines.  ``verbose=True`` also shows the
    DEBUG messages holding the full texts (losses, gradients, prompts, evaluated
    samples); the TextGrad scripts keep those texts in the run log either way.
    Calling it again replaces the previous console handler.
    """
    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        if isinstance(handler, TqdmConsoleHandler):
            logger.removeHandler(handler)
    logger.addHandler(make_console_handler())
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.propagate = False
    return logger


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """The ``experiment`` logger, or its child ``experiment.<name>``."""
    return logging.getLogger(LOGGER_NAME if not name else f"{LOGGER_NAME}.{name}")


# --------------------------------------------------------------------------- #
# Dataset subsetting (smoke tests)
# --------------------------------------------------------------------------- #
def limit_dataset(dataset, max_samples: Optional[int] = None, name: str = ""):
    """Keep only the first ``max_samples`` examples of a task dataset.

    Used for smoke tests (see ``bash_scripts_smoke/*_smoke.sh``);
    ``max_samples=None`` leaves the dataset untouched.
    """
    if dataset is None or max_samples is None:
        return dataset

    data = getattr(dataset, "data", None)
    if data is None:
        _log.warning("[subset] %s: dataset has no 'data' attribute, using the full split", name)
        return dataset

    if hasattr(data, "iloc"):  # pandas DataFrame
        dataset.data = data.iloc[:max_samples]
    else:  # list-like
        dataset.data = data[:max_samples]

    _log.info("[subset] %s: %d examples (max_samples=%d)", name, len(dataset), max_samples)
    return dataset


# --------------------------------------------------------------------------- #
# TextGrad cache configuration (symmetric with the DSPy --cache_dir flags)
# --------------------------------------------------------------------------- #
def configure_textgrad_cache(cache_dir: Optional[str] = None, enabled: bool = True) -> str:
    """Point the TextGrad on-disk cache at ``cache_dir`` / turn it off.

    Only the cache databases are concerned: the experiment scripts no longer let
    TextGrad write its own ``<timestamp>.jsonl`` logs (see ``textgrad_common.py``),
    its log records are ``event`` lines of the run log ``<output>.jsonl`` instead.

    :param cache_dir: Cache root; ``None`` keeps ``$TEXTGRAD_CACHE_DIR`` /
        the default ``<cwd>/logs/cache_textgrad``.
    :param enabled: When ``False`` the engines neither read nor write the cache
        (equivalent to ``dspy.configure_cache(enable_disk_cache=False)``).
    :return: The resolved cache directory.
    """
    if cache_dir:
        cache_dir = _resolve_path(cache_dir)
        os.environ[TEXTGRAD_CACHE_DIR_ENV_VAR] = cache_dir
    else:
        cache_dir = os.getenv(TEXTGRAD_CACHE_DIR_ENV_VAR) or os.path.join(
            os.getcwd(), "logs", "cache_textgrad"
        )
        cache_dir = os.path.abspath(cache_dir)

    if enabled:
        os.environ.pop(TEXTGRAD_CACHE_DISABLED_ENV_VAR, None)
        os.makedirs(cache_dir, exist_ok=True)
    else:
        os.environ[TEXTGRAD_CACHE_DISABLED_ENV_VAR] = "1"

    return cache_dir


# --------------------------------------------------------------------------- #
# Shared CLI arguments
# --------------------------------------------------------------------------- #
def add_output_arguments(parser: argparse.ArgumentParser, default_output_dir: str,
                         default_filename: Optional[str] = None):
    """``--output`` / ``--output_dir`` (shared by all scripts; see :func:`resolve_run_log_path`).

    :param default_filename: shown in the help of ``--output_dir`` (the pattern
        of the generated file name).
    """
    name_help = f" (default: {default_filename})" if default_filename else ""
    parser.add_argument("--output", type=str, default=None,
                        help="Full path of the run log, the single output file of the run (.jsonl; a .json "
                             "extension is replaced by .jsonl). Takes precedence over --output_dir.")
    parser.add_argument("--output_dir", type=str, default=default_output_dir,
                        help=f"Directory of the run log; the file name is generated{name_help}.")
    return parser


def add_log_event_arguments(parser: argparse.ArgumentParser, default: str = LOG_EVENTS_NONE):
    """``--log_events {all,none}``: write the framework's LLM log as ``event`` lines or not.

    The default ``none`` writes no event log, so the run log is the only output
    file (an event log left by an earlier run with the same output is removed,
    see :func:`prepare_events_log`).  ``all`` writes the lines -- TextGrad's
    own log of every call / every DSPy LM call; large, e.g. COPRO scores every
    candidate on the whole training set -- to the event log
    ``<output>_events.jsonl`` next to the run log.
    """
    parser.add_argument("--log_events", choices=LOG_EVENTS_CHOICES, default=default,
                        help="Also write the framework's log of every LLM call (prompts and responses) as 'event' "
                             "lines to <output>_events.jsonl next to the run log (all), or write no event log "
                             "(none). Default: %(default)s.")
    return parser


def add_log_example_arguments(parser: argparse.ArgumentParser, default: str = LOG_EXAMPLES_ALL):
    """``--log_examples {all,none}``: per-example texts of the evaluations inside the optimization loop.

    ``all`` writes the input / reference / response / score of every example the
    optimizer evaluated -- the candidate evaluations of the DSPy optimizers (the
    ``extra.batch`` of their rounds), the per-round validation (and test) of the
    TextGrad w-revert scripts and TSGD-M's minibatch / full validations (the
    ``examples`` of ``eval`` lines tied to their ``round``); ``none`` keeps only
    the mean score of those evaluations (COPRO scores every candidate on the
    whole training set, so the run log grows quickly).  The initial / final
    evaluations and the samples of the TextGrad training minibatches are always
    written in full.
    """
    parser.add_argument("--log_examples", choices=LOG_EXAMPLES_CHOICES, default=default,
                        help="Per-example texts (input, reference, response, score) of the evaluations made inside "
                             "the optimization loop: all, or none (only their mean score). Default: %(default)s.")
    return parser


def log_examples_enabled(args: Any) -> bool:
    """Whether the evaluations inside the optimization loop keep their per-example texts (``--log_examples``)."""
    return getattr(args, "log_examples", LOG_EXAMPLES_ALL) == LOG_EXAMPLES_ALL


def add_cache_arguments(parser: argparse.ArgumentParser):
    """``--cache_dir`` / ``--disable_cache`` (symmetric with the DSPy script)."""
    parser.add_argument("--cache_dir", type=str, default=None,
                        help="Directory of the on-disk LM cache "
                             f"(default: ${TEXTGRAD_CACHE_DIR_ENV_VAR} or <cwd>/logs/cache_textgrad).")
    parser.add_argument("--disable_cache", action="store_true",
                        help="Disable the on-disk LM cache (no reads, no writes).")
    return parser


def add_subset_arguments(parser: argparse.ArgumentParser):
    """``--max_*_samples`` / ``--max_steps`` (smoke tests)."""
    parser.add_argument("--max_train_samples", type=int, default=None,
                        help="Use only the first N training examples (smoke tests).")
    parser.add_argument("--max_val_samples", type=int, default=None,
                        help="Use only the first N validation examples (smoke tests).")
    parser.add_argument("--max_test_samples", type=int, default=None,
                        help="Use only the first N test examples (smoke tests).")
    parser.add_argument("--max_steps", type=int, default=None,
                        help="Stop each epoch after N optimization steps (smoke tests).")
    return parser


def add_verbosity_arguments(parser: argparse.ArgumentParser):
    """``--verbose`` (console verbosity, see :func:`setup_console_logging`)."""
    parser.add_argument("--verbose", action="store_true",
                        help="Also print the full texts (losses, gradients, prompts, evaluated samples) "
                             "to the console. They are always written to the run log.")
    return parser


# --------------------------------------------------------------------------- #
# Sampling temperature (TextGrad engines)
# --------------------------------------------------------------------------- #
def add_temperature_arguments(parser: argparse.ArgumentParser,
                              include_test_engine: bool = False,
                              default: float = DEFAULT_TEMPERATURE):
    """``--temperature`` (+ ``--test_temperature`` when a test engine exists).

    The temperature is passed to ``tg.get_engine`` and becomes the engine-level
    default, so it applies to *every* call TextGrad makes with that engine
    (forward pass, backward engine, optimizer and the evaluation/judge calls),
    none of which specify a temperature themselves.
    """
    parser.add_argument("--temperature", type=float, default=default,
                        help="Sampling temperature of the evaluation/backward engine, i.e. of "
                             "the forward, backward, optimizer and evaluation calls "
                             "(default: %(default)s, matching the DSPy scripts). Must be finite "
                             "and non-negative; cached responses are keyed per temperature.")
    if include_test_engine:
        parser.add_argument("--test_temperature", type=float, default=None,
                            help="Sampling temperature of the test engine "
                                 "(default: inherit --temperature).")
    return parser


def validate_temperatures(parser: argparse.ArgumentParser, args: argparse.Namespace,
                          names=("temperature", "test_temperature")):
    """Reject negative / NaN / infinite temperatures before any API call."""
    for name in names:
        value: Optional[float] = getattr(args, name, None)
        if value is None:
            continue
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name} must be a finite, non-negative number")
    return args


def resolve_test_temperature(args: argparse.Namespace):
    """Test-engine temperature, inheriting ``--temperature`` when unset."""
    test_temperature = getattr(args, "test_temperature", None)
    return args.temperature if test_temperature is None else test_temperature


# --------------------------------------------------------------------------- #
# CLI: summarize run logs
# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python result_logging.py <run log>... [--rounds] [--output summary.json] [--export_examples F]``."""
    parser = argparse.ArgumentParser(
        description="Summarize the run logs written by the experiment scripts "
                    "(results .json files of the former format are read as well).")
    parser.add_argument("paths", nargs="+",
                        help="Run logs (.jsonl) or former results files (.json). Event logs "
                             "(<output>_events.jsonl, e.g. matched by a glob) are skipped.")
    parser.add_argument("--rounds", action="store_true",
                        help="Also list every round (score, best score so far, evaluation; TextGrad: the numeric "
                             "summary of the minibatch's total loss) and every minibatch evaluation.")
    parser.add_argument("--output", default=None,
                        help="Write the summary (a list for several files) to this JSON file instead of printing it.")
    parser.add_argument("--export_examples", default=None, metavar="FILE",
                        help="Instead of the summary, write every per-example record of the run logs -- one row per "
                             "(round / evaluation, example) with the prompt used, the input, the reference, the "
                             "response, the score and, for the TextGrad training samples, the loss and gradients -- "
                             "to FILE (.csv: a CSV table, else JSON lines).")
    args = parser.parse_args(argv)

    paths = [path for path in args.paths if not is_events_log(path)]
    if len(paths) < len(args.paths):
        print(f"skipping {len(args.paths) - len(paths)} event log(s) (<output>_events.jsonl)", file=sys.stderr)
    if not paths:
        parser.error("no run log given (only event logs)")

    if args.export_examples:
        count = export_examples(paths, args.export_examples)
        print(f"{count} example row(s) -> {os.path.abspath(args.export_examples)}")
        return 0

    summaries = [summarize_run(load_run(path), rounds=args.rounds) for path in paths]
    data = summaries[0] if len(summaries) == 1 else summaries
    if args.output:
        print(save_results(to_jsonable(data), args.output))
        return 0
    if hasattr(sys.stdout, "reconfigure"):  # e.g. a cp932 Windows console must not fail on a prompt
        sys.stdout.reconfigure(errors="replace")
    print(json.dumps(to_jsonable(data), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())




