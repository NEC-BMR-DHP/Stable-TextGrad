"""Shared building blocks of the TextGrad experiment scripts (``textgrad_*.py``).

**Import this module before** ``textgrad``.  It sets ``TEXTGRAD_DISABLE_LOGGING=1``
so that TextGrad does not open its own ``logs/cache_textgrad/<timestamp>.jsonl``.
By default (``--log_events none``) TextGrad's log records are not written at
all: the run log ``<output>.jsonl`` is the only output file.  With
``--log_events all`` they (every forward / backward / optimizer LLM call with
its full text) are written as ``type: "event"`` lines with ``source:
"textgrad"`` to the event log ``<output>_events.jsonl`` next to the run log
while an :class:`ExperimentRun` is open.  The format of both files is shared
with the DSPy scripts; see ``result_logging.py``.

Contents

* datasets -- :func:`add_dataset_arguments`, :func:`validate_dataset_args`,
  :func:`resolve_dataset`: ``--dataset`` / ``--region`` of a script whose
  ``load_task`` variant (:data:`TEXTGRAD_VARIANTS`) is fixed.  The datasets
  themselves are defined in ``datasets_common.py``, shared with the DSPy scripts.
* setup -- :func:`set_seed`, :func:`configure_cache`, :func:`load_api_env`,
  :func:`create_engine`, :func:`engine_chat_template_kwargs`,
  :func:`use_batched_calls`, :func:`load_task_data`,
  :func:`result_filename`, :func:`resolve_output`
* metric -- the automatic metric of every task that has one
  (``TaskData.score_fn``) is the ``average`` of the ``metrics_common.Scorer``
  of ``--metric`` (``new``, the default: the metric of the dataset -- SARI /
  ROUGE + F1-RadGraph [+ F1-CheXbert] --; ``old``: the mean of BLEU-1..4 /
  ROUGE-1/2/L), shared with the DSPy scripts (set by :func:`load_task_data`;
  ``--metric`` / ``--metric_device`` come with :func:`add_training_arguments`)
* data -- :func:`materialize_examples`, :func:`epoch_batches`,
  :func:`batch_dataset_indices`
* one training step -- :func:`forward_and_loss`, :func:`run_backward`,
  :class:`StepTimer`, :func:`llm_call_counts`
* the record of a step -- :func:`trace_gradient_reduce`,
  :func:`collect_step_gradients`, :func:`optimizer_feedback`,
  :func:`sample_loss_info`, :func:`batch_record`, :func:`describe_loss`
* LLM-as-a-judge -- :func:`check_judge_loss` (TextGrad's judge of a task vs.
  the TextGrad-free ``metrics_common.judge_spec``), :func:`parse_verdict`
* evaluation -- :func:`evaluate_batched`, :func:`evaluate_sequential`,
  :func:`revert_if_worse`, :func:`update_round`, :func:`log_evaluation`
* bookkeeping -- :class:`ExperimentRun`, :func:`log_run_summary`,
  :func:`report_prompt`, :func:`describe_round_tokens`
* training -- :class:`Method`, :func:`train_prompt`
* drivers -- :func:`run_wo_revert_experiment` (wo-revert scripts; its system
  prompt, task model and optimizer: :func:`build_wo_revert_trainables`, also
  used by the replay of ``token_budget_measure.py``) and
  :func:`run_metric_revert_experiment` (w-revert-metric scripts)
* CLI -- :func:`add_training_arguments`, :func:`add_legacy_arguments`,
  :func:`validate_common_args`

Every ``round`` line of a TextGrad run holds the whole training step in
``extra.batch`` (:func:`batch_record`), one list entry per example of the
minibatch, aligned by position: the prompt of the forward pass (``prompt``),
``dataset_indices``, ``inputs``, ``references`` (the ground truths),
``responses``, the textual ``losses`` and their metric scores / judge
verdicts, ``total_loss`` (TextGrad's aggregate of the losses and its numeric
summary) and ``gradients`` (per example the feedback on its response and on
the prompt, then what the optimizer received).  TextGrad's reduce replaces
the per-example gradients of the prompt by their summary;
:func:`trace_gradient_reduce` records them before that happens, without
changing any LLM call.  The new prompt is ``instructions`` /
``extra.prompt_after`` of the round.

While a step runs, each of its phases -- forward pass, loss, the B / C stages
and the reduce of the batched backward (or the whole sequential backward),
optimizer, and the validation / test evaluations of the w-revert scripts --
writes one INFO line when it ends (:class:`StepTimer`): what it does, how its
LLM prompts were handled (sent one by one / in batches / from the cache,
counted by ``stable_textgrad.engine.litellm.CALL_STATS``, i.e. for the LiteLLM
engines only) and how long it took, e.g. ``epoch 0 step 1/16 | loss [batched]
| textual loss: ... | LiteLLM: 64 prompts (64 sent in 1 batch) | 41.2s``.  The
round keeps the same as ``extra.timings`` (seconds per phase) and
``extra.timing_details``.  Every timed phase is also the phase of the token
meter of the run (``token_budget.meter_phase``): the LLM requests made in it
are counted under its name (``by_phase`` of the token usage); without a meter
nothing changes.

Token budget (matched compute, ``token_budget.py``): :func:`create_engine`
meters every engine, so that every LLM request of a run is counted in input
tokens under the role of its engine (:data:`ROLE_EVALUATION` /
:data:`ROLE_TEST`) and, with ``--token_budget`` / ``--token_budget_from``, a
request that would take the run above its budget is not sent:
``token_budget.TokenBudgetExceeded`` stops the run wherever it is, and its run
log ends with ``status: budget_exceeded`` while the script exits normally
(``result_logging.RunLog.stop_at_budget``).  The drivers
install the meter of the run (``token_budget.configure_token_meter``; the
arguments are validated by :func:`validate_common_args`) and exclude the
test-set evaluations of the w-revert scripts (``token_budget.excluded``: they
are recorded separately, never charged nor refused).  :class:`ExperimentRun`
records the configuration of the meter (``run_start.config.token_budget``),
the usage of every round (``round.extra.tokens``: its increment and the
running total, :meth:`ExperimentRun.round_tokens`) and of the whole run
(``run_end.extra.token_usage``, also for an aborted run).  A run stopped
before its end reports the prompt in effect after its last completed round
(:func:`report_prompt`): the new prompt without revert, the last accepted one
with it, the starting prompt before the first round.

The experiments themselves are the same as in the scripts these helpers were
extracted from: the content and order of the LLM calls, the rule that only
``async`` engines batch the loss / backward calls, the CLI and the result file
names -- except that a run now writes one run log ``results_<...>.jsonl`` (+
its event log ``results_<...>_events.jsonl``) instead of
``results_<...>.json`` + ``results_<...>_rounds.jsonl``.

This is a helper module, not an experiment: it has no runner in ``bash_scripts/``.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import itertools
import logging
import math
import os
import random
import re
import sys
import time
import warnings
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
from tqdm import tqdm

# TextGrad decides at import time whether it opens its own log file, so this
# has to run before ``textgrad`` is imported anywhere.
_TEXTGRAD_IMPORTED_EARLY = "textgrad" in sys.modules
os.environ["TEXTGRAD_DISABLE_LOGGING"] = "1"
# litellm (imported by TextGrad's engines) fetches its model cost map from GitHub at import time.
# When that fails (e.g. SSL errors on the server), recent litellm versions log a warning and start
# a retry thread in the middle of the import, which can crash it (circular import in
# litellm.rust_bridge). Use the bundled map instead (LITELLM_LOCAL_MODEL_COST_MAP=False to fetch).
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

# api_config / result_logging live in the project root, datasets_common / metrics_common next to this file.
PROJECT_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT_DIR: str = os.path.dirname(os.path.abspath(__file__))
for _path in (PROJECT_ROOT, SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import stable_textgrad as tg  # noqa: E402
from stable_textgrad.autograd.batch_backward import (  # noqa: E402
    STAGE_BACKWARD_PROMPT,
    STAGE_BACKWARD_RESPONSE,
    STAGE_REDUCE,
)
from stable_textgrad.optimizer import TextualGradientDescentwithMomentum  # noqa: E402
from stable_textgrad.optimizer.optimizer import get_gradient_and_context_text  # noqa: E402
from stable_textgrad.tasks import DataLoader, load_task  # noqa: E402
from textgrad.variable import Variable  # noqa: E402

# The modules whose reduce functions trace_gradient_reduce() wraps (looked up by name at call time).
_TG_VARIABLE_MODULE = importlib.import_module("textgrad.variable")
_TG_BATCH_BACKWARD_MODULE = importlib.import_module("stable_textgrad.autograd.batch_backward")

from api_config import load_env  # noqa: E402
from result_logging import (  # noqa: E402
    LOG_EVENTS_ALL,
    LOG_EVENTS_NONE,
    PHASE_INITIAL_EVAL,
    PHASE_OPTIMIZE,
    PHASE_TEST_EVAL,
    PHASE_VALIDATION,
    RUN_LOG_EXTENSION,
    JsonlLogHandler,
    RunLog,
    RunLogger,
    configure_textgrad_cache,
    format_duration,
    get_logger,
    limit_dataset,
    log_examples_enabled,
    make_console_handler,
    prepare_events_log,
    resolve_output_path,
    resolve_run_log_path,
    resolve_test_temperature,
    sanitize_for_filename,
    serialize_args,
    to_serializable,
    validate_temperatures,
)
from datasets_common import DEFAULT_REGION, MIMIC_III, DatasetConfig  # noqa: E402
from datasets_common import add_dataset_arguments as _add_common_dataset_arguments  # noqa: E402
from datasets_common import resolve_dataset as _resolve_common_dataset  # noqa: E402
from datasets_common import validate_dataset_args as _validate_common_dataset_args  # noqa: E402
# The automatic metric shared with the DSPy scripts (--metric new / old) and the
# LLM-as-a-judge that does not depend on TextGrad (see check_judge_loss / parse_verdict).
from metrics_common import (  # noqa: E402
    AVERAGE_KEY,
    JUDGE_PARSE_TAGS,
    JudgeSpec,
    Scorer,
    add_metric_arguments,
    format_judge_prompt,
    metric_filename_suffix,
    parse_judge_verdict,
    scorer_from_args,
)
# The token meter of a run (matched compute): every engine is metered (create_engine), every phase
# StepTimer.timed measures is also the phase its LLM requests are counted under, and the run log
# records the usage (ExperimentRun is a MeteredRunLog).  token_budget imports neither TextGrad nor DSPy.
from token_budget import (  # noqa: E402
    ROUND_TOKENS_KEY,
    MeteredRunLog,
    TokenMeter,
    configure_token_meter,
    excluded,
    format_tokens,
    meter_engine,
    meter_phase,
    validate_token_budget_args,
)

if _TEXTGRAD_IMPORTED_EARLY:
    warnings.warn(
        "textgrad was imported before textgrad_common, so TextGrad has already created its own "
        "<timestamp>.jsonl log file; import textgrad_common first.",
        RuntimeWarning,
        stacklevel=2,
    )


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
ENV_FILE = os.path.join(PROJECT_ROOT, ".env")
TEXTGRAD_LOGGER_NAME = "textgrad"

DEFAULT_EVALUATION_ENGINE = "azure-claude-v4.5sonnet"
DEFAULT_TEST_ENGINE = "ollama-qwen:32b"

# Roles of the engines in the token usage of a run (``by_role`` of ``run_end.extra.token_usage``):
# the ``run_start.models`` key of the engine (create_engine).  The replay of token_budget_measure.py
# charges the single engine of the wo-revert scripts under ROLE_EVALUATION as well.
ROLE_EVALUATION = "evaluation"  # loss / backward / optimizer (and the task model of the wo-revert scripts)
ROLE_TEST = "test"              # the task model whose system prompt is optimized

# Role description of the optimized system prompt (wo-revert / w-revert-judge /
# TSGD-M scripts).  The wording is part of every backward / optimizer prompt, so
# it must stay as is (results stay comparable).  The w-revert-metric scripts
# describe the system prompt with the dataset's own role instead
# (``DatasetConfig.system_prompt_role`` of datasets_common.py; Med-EASi keeps its
# historical ``SIMPLIFICATION_SYSTEM_PROMPT_ROLE``).
QA_SYSTEM_PROMPT_ROLE = (
    "structured system prompt to a somewhat capable language model "
    "that specifies the behavior and strategies for the QA task"
)
# Input / ground-truth role descriptions used when the task's loss defines none.
DEFAULT_INPUT_ROLE = "text written by a medical professional"
DEFAULT_TARGET_ROLE = "ground truth simplified medical text"
# Tags the optimizer of the w-revert-metric scripts asks the LLM to wrap the new prompt in.
REVERT_METRIC_VARIABLE_TAGS = ("###START###", "###END###")

# Where TextGrad summarized ("reduced") the per-sample gradients of the system
# prompt (``extra.batch.gradients.reduce.path`` of a round, see :func:`trace_gradient_reduce`).
REDUCE_PATH_AGGREGATE = "aggregate_sequential"   # tg.aggregate[_proposal] + total_loss.backward()
REDUCE_PATH_HIERARCHICAL = "hierarchical_batch"  # run_batch_backward[_proposal] (async engines)
# Severity tags Smooth-TextGrad's backward prompt (BACKWARD_SYSTEM_PROMPT_PROPOSAL) asks the
# feedback to start with; recorded as ``severity`` of a gradient.
SEVERITY_LABELS = ("MAJOR", "MINOR", "INSIGNIFICANT")
SEVERITY_PATTERN = re.compile(r"\[\s*(" + "|".join(SEVERITY_LABELS) + r")\s*\]", re.IGNORECASE)
_SEVERITY_SEARCH_CHARS = 200  # the tag is expected at the beginning of the feedback

# Non-secret API settings worth showing; API keys are never printed.
_ENDPOINT_ENV_VARS = ("AZURE_OPENAI_API_BASE", "AZURE_OPENAI_API_VERSION", "OLLAMA_BASE_URL", "LITELLM_BASE_URL")

# The phases StepTimer times, name -> (mode, what the phase does), shown in the
# INFO line every phase writes when it ends.  ``mode`` is how the phase sends
# its LLM prompts; ``None`` when the caller passes it (or it is not fixed).  The
# LLM prompt counts of the line show what actually happened (sent one by one /
# in batches / from the cache).  The stages of the batched backward are named by
# stable_textgrad.autograd.batch_backward (its ``stage_timer`` hook).
TIMED_PHASES: Dict[str, Tuple[Optional[str], Optional[str]]] = {
    "forward": ("sequential", "task model answers every sample with the current prompt"),
    "loss": (None, "textual loss: the LLM evaluates every response"),
    "aggregate": (None, "concatenate the per-sample losses into the total loss (no LLM call)"),
    "backward": ("sequential", "gradients loss -> response -> system prompt of every sample, then their reduce"),
    STAGE_BACKWARD_RESPONSE: ("batched", "B stage: gradient of every response from its loss"),
    STAGE_BACKWARD_PROMPT: ("batched", "C stage: gradient of the system prompt from every response"),
    STAGE_REDUCE: ("batched", "summarize the system-prompt gradients (hierarchical reduce)"),
    "optimizer": (None, "TextualGradientDescent writes the new prompt from the gradients"),
    "validation": (None, "score the candidate prompt on the validation set"),
    "test_eval": (None, "score the current prompt on the test set"),
    "initial_test": (None, "score the starting prompt on the test set"),
    "initial_validation": (None, "score the starting prompt on the validation set"),
}
# Module of ChatLiteLLMVLLM; its CALL_STATS counts the prompts of every LiteLLM engine (llm_call_counts).
_LITELLM_ENGINE_MODULE = "stable_textgrad.engine.litellm"
# CALL_STATS counters that partition the prompts: each prompt is in exactly one of them.
_LLM_PROMPT_COUNTERS = ("cache_hits", "sent_one_by_one", "sent_in_batch", "failed")

log = get_logger()


# --------------------------------------------------------------------------- #
# Datasets (``--dataset`` / ``--region``, defined in datasets_common.py)
# --------------------------------------------------------------------------- #
# Variants of TextGrad's ``load_task`` names (``<task>_<variant>``, e.g.
# ``Med-EASi_proposal`` / ``mimic_iii_CT_chest_proposal``).  Every script fixes
# its variant; ``--dataset`` / ``--region`` select the task.
VARIANT_PROPOSAL = "proposal"              # WeightedTextLoss (Smooth-TextGrad)
VARIANT_BASELINE = "baseline"              # TextGrad's textual difference loss (vanilla TextGrad)
VARIANT_LLM_AS_A_JUDGE = "LLM-as-a-judge"  # 0/1 LLM-as-a-judge verdict, no automatic metric
VARIANT_TSGD_M = "TSGD-M"                  # textual loss of the TSGD-M script
TEXTGRAD_VARIANTS: Tuple[str, ...] = (VARIANT_PROPOSAL, VARIANT_BASELINE, VARIANT_LLM_AS_A_JUDGE, VARIANT_TSGD_M)


def _check_variant(variant: str) -> str:
    if variant not in TEXTGRAD_VARIANTS:
        raise ValueError(f"unknown TextGrad variant {variant!r} (choose from {', '.join(TEXTGRAD_VARIANTS)})")
    return variant


def add_dataset_arguments(parser: argparse.ArgumentParser, variant: str) -> argparse.ArgumentParser:
    """``--dataset`` / ``--region`` of a script whose ``load_task`` variant is ``variant``.

    The help lists the resulting tasks (e.g. ``mimic-cxr -> task mimic_cxr_proposal``).
    """
    return _add_common_dataset_arguments(parser, variant=_check_variant(variant))


def validate_dataset_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    """Reject invalid ``--dataset`` / ``--region`` combinations before any API call.

    On top of :func:`datasets_common.validate_dataset_args`, ``--dataset
    mimic-iii`` checks the MIMIC-III loader: the copy of
    ``stable_textgrad`` must support regions (``DEFAULT_REGION`` /
    ``AVAILABLE_REGIONS`` in ``stable_textgrad/tasks/mimic_iii.py``), know the region
    and use the default region of ``datasets_common.py``.  Otherwise an
    outdated copy (e.g. a server copy that has not been re-synced) would
    silently load another region under the same task name.  Med-EASi /
    MIMIC-CXR never import the MIMIC-III loader, so they keep working with such
    a copy.
    """
    _validate_common_dataset_args(parser, args)
    if args.dataset != MIMIC_III:
        return args
    try:
        import stable_textgrad.tasks.mimic_iii as mimic_iii_task
    except ImportError as error:
        mimic_iii_task = None
        parser.error(f"--dataset {MIMIC_III} needs stable_textgrad/tasks/mimic_iii.py, which cannot be imported "
                     f"({error}). Sync stable_textgrad with this script.")
    source = getattr(mimic_iii_task, "__file__", "stable_textgrad/tasks/mimic_iii.py")
    textgrad_default = getattr(mimic_iii_task, "DEFAULT_REGION", None)
    textgrad_regions = tuple(getattr(mimic_iii_task, "AVAILABLE_REGIONS", ()))
    if textgrad_default is None or not textgrad_regions:
        parser.error(f"--dataset {MIMIC_III} needs DEFAULT_REGION / AVAILABLE_REGIONS from {source}, but that "
                     "copy of stable_textgrad predates them. Sync stable_textgrad with this script.")
    if textgrad_default != DEFAULT_REGION:
        parser.error(f"the default MIMIC-III region of {source} ({textgrad_default}) differs from the one of "
                     f"datasets_common.py ({DEFAULT_REGION}); keep them in sync.")
    region = args.region or DEFAULT_REGION
    if region not in textgrad_regions:
        parser.error(f"--region {region} is not a region of {source} (one of: {', '.join(textgrad_regions)}); "
                     "keep datasets_common.py and stable_textgrad in sync.")
    return args


def resolve_dataset(name: str, region: Optional[str], variant: str) -> DatasetConfig:
    """:func:`datasets_common.resolve_dataset` for ``variant``: ``task`` is the ``load_task`` name.

    E.g. ``resolve_dataset("mimic-iii", "CT_chest", VARIANT_PROPOSAL).task`` is
    ``"mimic_iii_CT_chest_proposal"``; the default region keeps
    ``mimic_iii_proposal``, so the result file names do not change.
    """
    return _resolve_common_dataset(name, region, variant=_check_variant(variant))


# --------------------------------------------------------------------------- #
# Setup
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    """Seed ``random`` and NumPy's global generator.

    ``tg.tasks.DataLoader`` shuffles the training set with NumPy's global
    generator, so the seed fixes the minibatches; the LLM sampling is not seeded.
    """
    np.random.seed(seed)
    random.seed(seed)


def configure_cache(args: argparse.Namespace) -> str:
    """Apply ``--cache_dir`` / ``--disable_cache`` and log where the LM cache lives."""
    cache_dir = configure_textgrad_cache(args.cache_dir, enabled=not args.disable_cache)
    log.info("LM cache: %s", "disabled" if args.disable_cache else cache_dir)
    return cache_dir


def load_api_env(env_file: str = ENV_FILE) -> str:
    """Load the API settings of every provider from ``env_file`` (relative to the project root).

    The file used to be loaded three times through ``ngs_api_config`` /
    ``ollama_api_config`` / ``litellm_vllm_api_config(display=True)``, which also
    printed the API keys; it is now loaded once and only the endpoints are shown.
    """
    path = load_env(resolve_output_path(env_file))
    endpoints = ", ".join(
        f"{name}={os.environ[name]}" for name in _ENDPOINT_ENV_VARS if os.environ.get(name)
    )
    log.info("API settings: %s%s", path, f" ({endpoints})" if endpoints else "")
    return path


def create_engine(engine_name: str, temperature: Optional[float], purpose: str, *, role: str):
    """``tg.get_engine`` with ``temperature`` as the engine-level default, metered under ``role``.

    TextGrad's own calls (forward pass, loss, backward pass, optimizer) never
    pass a temperature, so the engine default applies to all of them.

    Every request of the engine is charged to the token meter of the process
    before it is sent (``token_budget.meter_engine``: its ``generate`` /
    ``batch_generate`` / ``continue_generate``, a batch as a whole, with the
    ``chat_template_kwargs`` the engine sends, :func:`engine_chat_template_kwargs`);
    a request beyond the budget of the run is not sent
    (``token_budget.TokenBudgetExceeded``).  Without a meter nothing is counted.

    :param purpose: what the engine does, for the console.
    :param role: the ``run_start.models`` key of the engine (:data:`ROLE_EVALUATION`
        / :data:`ROLE_TEST`), its role in the token usage (``by_role``).
    """
    engine = tg.get_engine(engine_name=engine_name, temperature=temperature)
    meter_engine(engine, role=role, model=engine_name, template_kwargs=engine_chat_template_kwargs(engine_name))
    log.info("%s engine: %s (temperature %s)", purpose, engine_name, temperature)
    return engine


# ``chat_template_kwargs`` TextGrad's LiteLLM engine (``ChatLiteLLMVLLM``,
# stable_textgrad/engine/litellm.py) sends with every request: Qwen3's thinking is off.
LITELLM_CHAT_TEMPLATE_KWARGS: Dict[str, Any] = {"enable_thinking": False}


def engine_chat_template_kwargs(engine_name: str) -> Optional[Dict[str, Any]]:
    """The ``chat_template_kwargs`` the engine of ``engine_name`` sends with its requests (``None``: none).

    Only TextGrad's LiteLLM engine (``ChatLiteLLMVLLM``: ``async-litellm-vllm-<model>``
    / ``litellm-vllm-<model>``) sends some (:data:`LITELLM_CHAT_TEMPLATE_KWARGS`).
    The token counter applies them with the chat template of the served model
    (``token_budget.meter_engine`` / ``HFTokenCounter``), so that a request is
    counted as vLLM receives it.  The name is resolved as ``tg.get_engine``
    dispatches it, without creating the engine (which would contact the API).
    """
    name = str(engine_name)
    if name.startswith(("experimental:", "azure", "bedrock-", "ollama")):
        return None
    if any(key in name for key in ("gpt-4", "gpt-3.5", "claude", "gemini", "together")):
        return None
    if "litellm" in name and ("async-litellm" in name or "litellm-vllm" in name):
        return dict(LITELLM_CHAT_TEMPLATE_KWARGS)
    return None


def use_batched_calls(engine_name: str) -> bool:
    """Whether a training step batches its loss and backward calls.

    The rule is unchanged: only engines whose name contains ``"async"``
    (``async-litellm-vllm-*``) batch them.  The forward pass of the training
    minibatch is never batched.
    """
    return "async" in engine_name


@dataclass
class TaskData:
    """The splits and evaluation functions of a ``stable_textgrad.tasks.load_task`` task."""

    name: str
    train_set: Any
    val_set: Any
    test_set: Any
    loss_fn: Any                               # textual loss (``eval_fn_text``) or LLM judge
    # Scorer.average_score of --metric: score_fn(prediction=..., ground_truth_answer=..., source=<input>);
    # None for judge tasks
    score_fn: Optional[Callable[..., float]]
    starting_prompt: str
    roles: Tuple[str, str]                     # role descriptions of the input / the ground truth
    scorer: Optional[Scorer] = None            # the metric of --metric (run_start.config.metric); None for judge tasks

    @property
    def sizes(self) -> Dict[str, int]:
        return {"train": len(self.train_set), "val": len(self.val_set), "test": len(self.test_set)}

    def metric_config(self) -> Optional[Dict[str, Any]]:
        """``run_start.config.metric``: the metric of ``--metric`` (``None`` for a judge task)."""
        return None if self.scorer is None else self.scorer.describe()


def task_role_descriptions(loss_fn: Any) -> Tuple[str, str]:
    """Role descriptions of the input and the ground truth, taken from the task's loss.

    The loss re-applies them to its inputs in ``forward()`` anyway; using its own
    strings keeps them consistent for every dataset (and MIMIC-III region).
    """
    roles = list(getattr(loss_fn, "role_descriptions", None) or [])
    input_role = roles[0] if len(roles) > 0 else DEFAULT_INPUT_ROLE
    target_role = roles[1] if len(roles) > 1 else DEFAULT_TARGET_ROLE
    return input_role, target_role


def load_task_data(dataset: DatasetConfig, evaluation_engine, args: Optional[argparse.Namespace] = None) -> TaskData:
    """Load the task of ``dataset`` (``dataset.task``) and apply the ``--max_*_samples`` subsets of ``args``.

    A task with an automatic metric returns it as its 5th value (the
    ``evaluate_with_auto_metrics`` of ``stable_textgrad/tasks/*.py``); the experiments
    score with the metric of the ``--metric`` / ``--metric_device`` of ``args``
    instead (``metrics_common.scorer_from_args``; ``new``, the default, is the
    metric of the dataset, ``old`` the mean of BLEU-1..4 / ROUGE-1/2/L),
    defined once for the TextGrad and the DSPy scripts: ``score_fn`` is its
    ``average_score``, called with the input of the example as ``source``.
    Its models are loaded here, i.e. before the first LLM call.  LLM-as-a-judge
    tasks (4 values) have no automatic metric (``score_fn`` / ``scorer`` are
    ``None``).
    """
    task_name = dataset.task
    loaded: Tuple[Any, ...] = tuple(load_task(task_name, evaluation_api=evaluation_engine))
    if len(loaded) not in (4, 5):
        raise ValueError(f"load_task({task_name!r}) returned {len(loaded)} values, expected 4 or 5")
    train_set, val_set, test_set, loss_fn = loaded[:4]
    # LLM-as-a-judge tasks have no automatic metric.
    scorer = scorer_from_args(args, dataset) if len(loaded) == 5 else None

    train_set = limit_dataset(train_set, getattr(args, "max_train_samples", None), "train")
    val_set = limit_dataset(val_set, getattr(args, "max_val_samples", None), "val")
    test_set = limit_dataset(test_set, getattr(args, "max_test_samples", None), "test")

    data = TaskData(
        name=task_name,
        train_set=train_set,
        val_set=val_set,
        test_set=test_set,
        loss_fn=loss_fn,
        score_fn=None if scorer is None else scorer.average_score,
        starting_prompt=train_set.get_task_description(),
        roles=task_role_descriptions(loss_fn),
        scorer=scorer,
    )
    sizes = data.sizes
    log.info("task %s: %d train / %d val / %d test examples",
             task_name, sizes["train"], sizes["val"], sizes["test"])
    log.info("starting prompt: %s", data.starting_prompt)
    if scorer is not None:
        log.info("automatic metric: %s", scorer.summary())
    return data


def result_filename(task_name: str, engine_name: str, args: argparse.Namespace, suffix: str = "") -> str:
    """``results_<task>_<engine>_epoch-<E>_batch-<B><suffix>[_metric-new].jsonl`` (the historical naming scheme).

    Only the extension changed: the run log replaces the former results JSON.
    ``--metric new`` appends ``_metric-new`` (``metrics_common.metric_filename_suffix``),
    so that the runs of the two metrics never overwrite each other; ``--metric old``
    keeps the historical name.
    """
    return (f"results_{task_name}_{sanitize_for_filename(engine_name)}"
            f"_epoch-{args.max_epochs}_batch-{args.batch_size}{suffix}"
            f"{metric_filename_suffix(getattr(args, 'metric', None))}{RUN_LOG_EXTENSION}")


def resolve_output(args: argparse.Namespace, filename: str) -> str:
    """Path of the run log, the single output file of a run (``--output`` / ``--output_dir`` + ``filename``)."""
    path = resolve_run_log_path(args.output, args.output_dir, filename)
    log.info("run log: %s", path)
    return path


def log_events_enabled(args: argparse.Namespace) -> bool:
    """Whether TextGrad's log records are written to the event log (``--log_events all``; default ``none``)."""
    return getattr(args, "log_events", LOG_EVENTS_NONE) == LOG_EVENTS_ALL


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def materialize_examples(dataset) -> List[Tuple[Any, Any]]:
    """All ``(x, y)`` pairs of ``dataset``.

    ``print()`` calls of the dataset's ``__getitem__`` are silenced (Med-EASi
    prints an empty line per example, which breaks the progress bars).  Call it
    from the main thread while no other thread prints.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        return [dataset[index] for index in range(len(dataset))]


def epoch_batches(loader: DataLoader, max_steps: Optional[int] = None) -> Iterator[Tuple[Sequence[Any], Sequence[Any]]]:
    """One epoch of ``loader`` (a ``tg.tasks.DataLoader``): at most ``max_steps`` minibatches.

    ``iter(loader)`` reshuffles the training set with NumPy's global generator
    exactly once per epoch, as before; the minibatch after the last step is not
    fetched.  ``print()`` calls of the dataset are silenced.
    """
    iterator = iter(loader)
    steps = itertools.count() if max_steps is None else range(max_steps)
    for _ in steps:
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                batch = next(iterator)
            except StopIteration:
                return
        yield batch


def batch_dataset_indices(loader: DataLoader) -> Optional[List[int]]:
    """Positions in the training split of the minibatch ``loader`` returned last.

    ``tg.tasks.DataLoader`` returns ``indices[current_index:current_index +
    batch_size]`` of its shuffled ``indices`` and then advances
    ``current_index`` by ``batch_size``.  Call it inside the loop over
    :func:`epoch_batches` (which does not read ahead), before the next
    minibatch is drawn.  ``None`` for a loader without these attributes.
    """
    indices = getattr(loader, "indices", None)
    current = getattr(loader, "current_index", None)
    batch_size = getattr(loader, "batch_size", None)
    if indices is None or not isinstance(current, int) or not isinstance(batch_size, int) or batch_size < 1:
        return None
    start = max(0, current - batch_size)
    return [int(index) for index in indices[start:current]]


# --------------------------------------------------------------------------- #
# One training step
# --------------------------------------------------------------------------- #
@dataclass
class StepOutputs:
    """The variables of one training minibatch, aligned by index."""

    inputs: List[Variable] = field(default_factory=list)
    targets: List[Variable] = field(default_factory=list)
    responses: List[Variable] = field(default_factory=list)
    losses: List[Variable] = field(default_factory=list)


def forward_and_loss(model, loss_fn, batch_x: Sequence[Any], batch_y: Sequence[Any],
                     roles: Tuple[str, str], *, batched: bool,
                     timer: Optional[StepTimer] = None) -> StepOutputs:
    """Forward pass with the current prompt and the textual loss of every sample.

    ``batched=False``: each sample is generated and evaluated in turn
    (forward 1, loss 1, forward 2, loss 2, ...).  ``batched=True``: every
    response is generated first (still one call per sample), then all losses are
    computed with a single ``loss_fn.batch_forward`` call.

    :param timer: gets the phases ``forward`` and ``loss``; each writes its
        console line once every sample is done (the sequential calls of a phase
        are added up).
    """
    timer = timer if timer is not None else StepTimer(log_phases=False)
    loss_mode = "batched" if batched else "sequential"
    input_role, target_role = roles
    outputs = StepOutputs()
    for x, y in zip(batch_x, batch_y):
        x_var = tg.Variable(x, requires_grad=False, role_description=input_role)
        y_var = tg.Variable(y, requires_grad=False, role_description=target_role)
        with timer.timed("forward", report=False):
            response = model(x_var)
        outputs.inputs.append(x_var)
        outputs.targets.append(y_var)
        outputs.responses.append(response)
        if not batched:
            with timer.timed("loss", mode=loss_mode, report=False):
                outputs.losses.append(loss_fn([x_var, y_var, response]))
    timer.report("forward")
    if batched:
        triplets = [list(triplet) for triplet in zip(outputs.inputs, outputs.targets, outputs.responses)]
        with timer.timed("loss", mode=loss_mode):
            outputs.losses = list(loss_fn.batch_forward(triplets))
    else:
        timer.report("loss")
    return outputs


def run_backward(total_loss: Variable, outputs: StepOutputs, system_prompt: Variable, backward_engine,
                 batch_backward: Optional[Callable[..., bool]] = None,
                 timer: Optional[StepTimer] = None) -> bool:
    """Back-propagate the losses of one minibatch into ``system_prompt``.

    ``batch_backward`` (``run_batch_backward[_proposal]``) sends the two backward
    stages (loss -> response, response -> system prompt) as two batches and
    returns ``False`` when the engine has no ``batch_generate``.  In that case,
    and when ``batch_backward`` is ``None``, the usual sequential
    ``total_loss.backward()`` runs instead.

    :param timer: gets the stages of the batched backward as separate phases
        (``backward_response`` / ``backward_prompt`` / ``reduce``, through the
        ``stage_timer`` hook of ``batch_backward``), or the whole sequential
        ``backward`` as one phase.
    :return: whether the batched backward was used (``did_batch`` of the round log).
    """
    timer = timer if timer is not None else StepTimer(log_phases=False)
    did_batch = False
    if batch_backward is not None:
        did_batch = bool(batch_backward(
            losses=outputs.losses,
            responses=outputs.responses,
            system_prompt=system_prompt,
            backward_engine=backward_engine,
            stage_timer=timer.timed,
        ))
    if not did_batch:
        with timer.timed("backward"):
            total_loss.backward()
    return did_batch


# --------------------------------------------------------------------------- #
# The record of one step (``extra.batch`` of a round)
# --------------------------------------------------------------------------- #
@dataclass
class ReduceCall:
    """One reduce of the gradients of the traced variable (see :func:`trace_gradient_reduce`)."""

    path: str                                   # REDUCE_PATH_AGGREGATE / REDUCE_PATH_HIERARCHICAL
    inputs: List[Variable]                      # the gradients going into the reduce
    contexts: List[Optional[Dict[str, Any]]]    # their ``gradients_context`` entries
    outputs: List[Variable]                     # the gradients coming out of it

    @property
    def num_used(self) -> int:
        """Inputs that took part in the reduce.

        ``_check_and_reduce_gradients`` only summarizes the gradients that carry
        a ``_reduce_meta`` and drops the others; the hierarchical reduce of the
        batched backward uses all of them.
        """
        if self.path == REDUCE_PATH_AGGREGATE:
            return len([gradient for gradient in self.inputs if gradient._reduce_meta])
        return len(self.inputs)


@dataclass
class GradientTrace:
    """The reduces of ``target``'s gradients seen by :func:`trace_gradient_reduce`."""

    target: Variable
    reduces: List[ReduceCall] = field(default_factory=list)


def _gradient_context(variable: Variable, gradient: Variable) -> Optional[Dict[str, Any]]:
    """The context TextGrad stored for ``gradient`` of ``variable`` (``None`` for a reduced gradient)."""
    contexts = getattr(variable, "gradients_context", None) or {}
    try:
        return contexts.get(gradient)  # .get: never inserts into the defaultdict
    except TypeError:
        return None


@contextlib.contextmanager
def trace_gradient_reduce(target: Variable) -> Iterator[GradientTrace]:
    """Record every reduce of ``target``'s gradients made inside the ``with`` block.

    TextGrad replaces the per-sample gradients of the system prompt by an LLM
    summary of them (the "reduce") in two places, after which they are gone:
    ``textgrad.variable._check_and_reduce_gradients`` (sequential
    ``total_loss.backward()`` of ``tg.aggregate`` / ``tg.aggregate_proposal``)
    and ``stable_textgrad.autograd.batch_backward._hierarchical_reduce``
    (``run_batch_backward[_proposal]`` of the ``async`` engines).  Both module
    functions are wrapped for the duration of the block: the wrappers snapshot
    the gradients (and their contexts) going in and coming out and call the
    original function unchanged, so the LLM calls and the result are exactly
    those of an untraced step.  The originals are always restored.
    """
    trace = GradientTrace(target=target)
    original_check = _TG_VARIABLE_MODULE._check_and_reduce_gradients
    original_hierarchical = _TG_BATCH_BACKWARD_MODULE._hierarchical_reduce

    def check_and_reduce(variable, backward_engine):
        if variable is not target:
            return original_check(variable, backward_engine)
        before = list(variable.gradients)
        contexts = [_gradient_context(variable, gradient) for gradient in before]
        result = original_check(variable, backward_engine)
        if result is not variable.gradients:  # a new set: the gradients were reduced
            trace.reduces.append(ReduceCall(REDUCE_PATH_AGGREGATE, before, contexts, list(result)))
        return result

    def hierarchical_reduce(gradients, backward_engine, *args, **kwargs):
        before = list(gradients)
        contexts = [_gradient_context(target, gradient) for gradient in before]
        result = original_hierarchical(gradients, backward_engine, *args, **kwargs)
        trace.reduces.append(ReduceCall(REDUCE_PATH_HIERARCHICAL, before, contexts,
                                        [] if result is None else [result]))
        return result

    _TG_VARIABLE_MODULE._check_and_reduce_gradients = check_and_reduce
    _TG_BATCH_BACKWARD_MODULE._hierarchical_reduce = hierarchical_reduce
    try:
        yield trace
    finally:
        _TG_VARIABLE_MODULE._check_and_reduce_gradients = original_check
        _TG_BATCH_BACKWARD_MODULE._hierarchical_reduce = original_hierarchical


def gradient_severity(text: Any) -> Optional[str]:
    """``MAJOR`` / ``MINOR`` / ``INSIGNIFICANT`` when the feedback starts with Smooth-TextGrad's severity tag."""
    match = SEVERITY_PATTERN.search(str(text or "")[:_SEVERITY_SEARCH_CHARS])
    return match.group(1).upper() if match else None


def gradient_entry(gradient: Variable, **fields: Any) -> Dict[str, Any]:
    """``{**fields, "value"[, "severity"]}`` of one textual gradient."""
    entry: Dict[str, Any] = dict(fields)
    entry["value"] = to_serializable(gradient.value)
    severity = gradient_severity(gradient.value)
    if severity is not None:
        entry["severity"] = severity
    return entry


def _match_sample(context: Optional[Dict[str, Any]], outputs: StepOutputs, assigned: Set[int]) -> Optional[int]:
    """The sample whose forward call a system-prompt gradient was computed from (``None`` if unknown).

    The context of the gradient is the conversation it was computed on
    (TextGrad's ``CONVERSATION_TEMPLATE``: ``<LM_INPUT> input </LM_INPUT>`` /
    ``<LM_OUTPUT> response </LM_OUTPUT>``); identical samples are assigned in order.
    """
    conversation = context.get("context") if isinstance(context, dict) else None
    if not isinstance(conversation, str):
        return None
    pairs = list(zip(outputs.inputs, outputs.responses))
    candidates = [index for index, (x_var, response) in enumerate(pairs)
                  if f"<LM_INPUT> {x_var.value} </LM_INPUT>" in conversation
                  and f"<LM_OUTPUT> {response.value} </LM_OUTPUT>" in conversation]
    if not candidates:  # a different conversation template: plain containment
        candidates = [index for index, (x_var, response) in enumerate(pairs)
                      if str(x_var.value) in conversation and str(response.value) in conversation]
    for index in candidates:
        if index not in assigned:
            assigned.add(index)
            return index
    return candidates[0] if candidates else None


@dataclass
class StepGradients:
    """The gradients of one training step, aligned with the samples of the minibatch.

    :ivar response: per sample, the feedback on its response (loss -> response, "B stage").
    :ivar prompt: per sample, the feedback on the system prompt computed from it
        (response -> system prompt, "C stage"), *before* any reduce.
    :ivar pre_reduce: every C-stage gradient (``gradient_id``, ``sample_index``, ``value``).
    :ivar reduced: the gradients of the system prompt after the backward pass, i.e.
        what the optimizer receives (the C-stage gradients themselves without a reduce).
    :ivar reduce: ``applied``, ``path`` (:data:`REDUCE_PATH_AGGREGATE` /
        :data:`REDUCE_PATH_HIERARCHICAL`), ``num_inputs`` / ``num_used`` /
        ``num_dropped`` / ``num_outputs``.
    :ivar unmatched: C-stage gradients that could not be tied to a sample (normally none).
    """

    response: List[List[Dict[str, Any]]]
    prompt: List[List[Dict[str, Any]]]
    pre_reduce: List[Dict[str, Any]]
    reduced: List[Dict[str, Any]]
    reduce: Dict[str, Any]
    unmatched: List[Dict[str, Any]] = field(default_factory=list)


def _severity_counts(entries: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    """How often every severity tag (``MAJOR`` / ``MINOR`` / ``INSIGNIFICANT``) occurs in gradient ``entries``."""
    return dict(Counter(entry["severity"] for entry in entries if "severity" in entry))


def collect_step_gradients(system_prompt: Variable, outputs: StepOutputs, trace: GradientTrace) -> StepGradients:
    """The gradients of a training step after its backward pass, tied to the samples.

    The C-stage gradients come from the first reduce seen by ``trace`` (their
    state before it) or, without a reduce, from ``system_prompt.gradients``;
    every one is tied to its sample through its context (:func:`_match_sample`).
    """
    response = [[gradient_entry(gradient) for gradient in variable.gradients] for variable in outputs.responses]

    call = trace.reduces[0] if trace.reduces else None
    if call is not None:
        pre = list(zip(call.inputs, call.contexts))
    else:
        pre = [(gradient, _gradient_context(system_prompt, gradient)) for gradient in system_prompt.gradients]

    prompt: List[List[Dict[str, Any]]] = [[] for _ in outputs.responses]
    pre_reduce: List[Dict[str, Any]] = []
    unmatched: List[Dict[str, Any]] = []
    assigned: Set[int] = set()
    for gradient_id, (gradient, context) in enumerate(pre):
        sample_index = _match_sample(context, outputs, assigned)
        entry = gradient_entry(gradient, gradient_id=gradient_id, sample_index=sample_index)
        pre_reduce.append(entry)
        if sample_index is None:
            unmatched.append(entry)
        else:
            prompt[sample_index].append(gradient_entry(gradient))

    if call is None:
        reduced = [dict(entry) for entry in pre_reduce]
    else:
        reduced = [gradient_entry(gradient, gradient_id=gradient_id)
                   for gradient_id, gradient in enumerate(system_prompt.gradients)]
    num_used = len(pre) if call is None else call.num_used
    reduce: Dict[str, Any] = {
        "applied": call is not None,
        "path": None if call is None else call.path,
        "num_inputs": len(pre),
        "num_used": num_used,
        "num_dropped": len(pre) - num_used,
        "num_outputs": len(system_prompt.gradients),
    }
    if len(trace.reduces) > 1:
        reduce["num_calls"] = len(trace.reduces)
    return StepGradients(response=response, prompt=prompt, pre_reduce=pre_reduce, reduced=reduced,
                         reduce=reduce, unmatched=unmatched)


def optimizer_feedback(optimizer: Any, variable: Variable) -> Optional[str]:
    """The gradient text the optimizer writes into its update prompt for ``variable``.

    ``TextualGradientDescent`` and TSGD-M use the gradients together with the
    conversation they were computed on (``get_gradient_and_context_text``; a
    reduced gradient has no context), ``TextualGradientDescentwithMomentum`` the
    bare gradients.  Call it before ``optimizer.step()``.
    """
    try:
        if isinstance(optimizer, TextualGradientDescentwithMomentum):
            return to_serializable(variable.get_gradient_text())
        text = get_gradient_and_context_text(variable)
    except Exception as error:  # the log must never break the step
        log.warning("could not rebuild the optimizer feedback: %s", error)
        return None
    return text if isinstance(text, str) else to_serializable(text)



def _variable_text(value: Any) -> Optional[str]:
    """The text of a Variable (or of a plain value), ``None`` for ``None``."""
    if value is None:
        return None
    return to_serializable(getattr(value, "value", value))


def describe_loss(loss_fn: Any) -> Dict[str, Any]:
    """The textual loss / LLM judge of a task (``run_start.config.loss``), constant for the whole run.

    Every loss call sends ``evaluation_instruction`` followed by the input, the
    ground truth and the response under their ``role_descriptions`` (with
    ``system_prompt``), so the rounds only keep the loss outputs.
    """
    system_prompt = getattr(loss_fn, "system_prompt", None)
    if system_prompt is None:
        system_prompt = getattr(loss_fn, "eval_system_prompt", None)
    parse_tags = getattr(loss_fn, "parse_tags", None)
    return {
        "type": type(loss_fn).__name__,
        "evaluation_instruction": _variable_text(getattr(loss_fn, "evaluation_instruction", None)),
        "system_prompt": _variable_text(system_prompt),
        "role_descriptions": list(getattr(loss_fn, "role_descriptions", None) or []),
        "parse_tags": list(parse_tags) if parse_tags else None,
    }


def check_judge_loss(spec: JudgeSpec, loss_fn: Any) -> None:
    """Check that TextGrad's judge of a ``*_LLM-as-a-judge`` task asks exactly the question of ``spec``.

    ``textgrad_vanilla_w-revert-judge.py`` judges the validation / test sets
    with ``metrics_common.LLMJudge`` (no TextGrad; the requests go through
    ``llm_client.py``) but keeps the task's ``MultiFieldTokenParsedEvaluation``
    (``load_task``) as its training loss, because TextGrad back-propagates it.
    Both must send the same messages: the evaluation instruction, the role
    descriptions, the system prompt, the parse tags and the user message
    rendered with sample texts must be equal.  A difference means that
    ``metrics_common.judge_spec`` and ``stable_textgrad/tasks/__init__.py``
    are out of sync.  No LLM call is made.

    :raises ValueError: on the first difference.
    """
    def mismatch(what: str, ours: Any, theirs: Any) -> ValueError:
        return ValueError(
            f"the LLM-as-a-judge of metrics_common.judge_spec and the judge of the TextGrad task "
            f"({type(loss_fn).__name__}) differ in their {what}:\n  metrics_common: {ours!r}\n  TextGrad task:  "
            f"{theirs!r}\nKeep experiment_py/metrics_common.py and stable_textgrad/tasks/__init__.py "
            "in sync."
        )

    instruction = _variable_text(getattr(loss_fn, "evaluation_instruction", None))
    if instruction != spec.instruction:
        raise mismatch("evaluation instruction", spec.instruction, instruction)
    roles = tuple(getattr(loss_fn, "role_descriptions", None) or ())
    if roles != tuple(spec.role_descriptions):
        raise mismatch("role descriptions", list(spec.role_descriptions), list(roles))
    system_prompt = _variable_text(getattr(loss_fn, "system_prompt", None))
    if system_prompt != spec.system_prompt:
        raise mismatch("system prompt", spec.system_prompt, system_prompt)
    parse_tags = tuple(getattr(loss_fn, "parse_tags", None) or ())
    if parse_tags != tuple(spec.parse_tags):
        raise mismatch("parse tags", list(spec.parse_tags), list(parse_tags))
    # The user message as TextGrad's FormattedLLMCall fills in the format string of the loss.
    format_string = getattr(loss_fn, "format_string", None)
    samples = ("<sample input>", "<sample ground truth>", "<sample response>")
    try:
        theirs = format_string.format(instruction=instruction, **dict(zip(roles, samples)))
    except (AttributeError, KeyError, IndexError, TypeError, ValueError) as error:
        raise ValueError(f"cannot render the user message of the TextGrad task's judge "
                         f"({type(loss_fn).__name__}.format_string): {error!r}") from error
    ours = format_judge_prompt(spec, *samples)
    if ours != theirs:
        raise mismatch("user message", ours, theirs)


def parse_verdict(judge: Any, loss: Variable) -> Optional[int]:
    """The 0/1 verdict of a training loss of an LLM judge (``<ACCURACY> 1 </ACCURACY>``), ``None`` when unparsable.

    The rule of the validation / test verdicts (``metrics_common.parse_judge_verdict``,
    with the judge's own ``parse_tags``).  TODO(judge-failures): an unparsable
    training loss only records ``None`` in ``extra.batch.verdicts`` (its text is
    back-propagated all the same), whereas an unparsable validation / test
    verdict aborts the run (see ``textgrad_vanilla_w-revert-judge.judge_dataset``);
    the two are kept as they were and are to be aligned when the failures are handled.
    """
    tags = getattr(judge, "parse_tags", None) or JUDGE_PARSE_TAGS
    try:
        return parse_judge_verdict(loss, tags)
    except Exception:  # unparsable judge output
        return None


def sample_loss_info(data: "TaskData", outputs: StepOutputs) -> List[Dict[str, Any]]:
    """The numeric companion of every textual loss of a minibatch (``metric_scores`` / ``verdicts`` of ``extra.batch``).

    ``metric_score``: the automatic metric of the response (tasks with one:
    ``TaskData.score_fn``, the ``average`` of the metric of ``--metric``, with
    the input of the example as its source), computed locally;
    ``verdict``: the parsed 0/1 verdict of an LLM-as-a-judge loss (tasks whose
    loss has ``parse_tags``).  Empty dicts otherwise.
    """
    parse_tags = getattr(data.loss_fn, "parse_tags", None)
    rows: List[Dict[str, Any]] = []
    for x_var, y_var, response, loss in zip(outputs.inputs, outputs.targets, outputs.responses, outputs.losses):
        row: Dict[str, Any] = {}
        if data.score_fn is not None:
            try:
                row["metric_score"] = float(data.score_fn(prediction=response.value, ground_truth_answer=y_var,
                                                          source=x_var))
            except Exception as error:  # the metric must never break the step
                log.debug("metric of a training sample failed: %s", error)
                row["metric_score"] = None
        elif parse_tags:
            row["verdict"] = parse_verdict(data.loss_fn, loss)
        rows.append(row)
    return rows


def _mean_or_none(values: Sequence[Any]) -> Optional[float]:
    """Mean of the non-``None`` values, ``None`` when there are none."""
    numbers = [float(value) for value in values if value is not None]
    return float(np.mean(numbers)) if numbers else None


# Per-example companion of the losses (key of sample_loss_info) -> list in ``extra.batch``
# and the key of its mean in ``extra.batch.total_loss``.
_LOSS_COMPANIONS = (("metric_score", "metric_scores", "mean_metric_score"),
                    ("verdict", "verdicts", "accuracy"))


def batch_record(prompt: Any, outputs: StepOutputs, total_loss: Any, step_gradients: StepGradients, *,
                 loss_info: Optional[Sequence[Dict[str, Any]]] = None, feedback: Optional[str] = None,
                 dataset_indices: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Everything about one training step: ``extra.batch`` of its ``round`` line.

    Every list has one entry per example of the minibatch, aligned by position
    (``inputs[i]`` / ``references[i]`` / ``responses[i]`` / ``losses[i]`` /
    ``gradients.response[i]`` / ``gradients.prompt[i]`` belong to the same
    example).  The keys follow the order of the computation:

    ``size``
        Number of examples in the minibatch.
    ``dataset_indices``
        Their positions in the training split (:func:`batch_dataset_indices`;
        ``None`` when unknown).
    ``prompt``
        The system prompt of the forward pass, i.e. the prompt *before* the
        update (the new one is ``instructions`` / ``extra.prompt_after``).
    ``inputs`` / ``references`` / ``responses``
        The inputs, their ground truths and the responses generated with ``prompt``.
    ``losses``
        The textual loss of every response.
    ``metric_scores`` / ``verdicts``
        The numeric companion of every loss (``loss_info``, see
        :func:`sample_loss_info`): the automatic metric of the response, or the
        parsed 0/1 verdict of an LLM judge.  Only present for such tasks.
    ``total_loss``
        ``text``: TextGrad's aggregate of the losses (``tg.aggregate_proposal``
        / ``tg.aggregate`` / ``tg.sum`` join them with newlines; with the batched
        backward it is not back-propagated itself).  Its numeric summary:
        ``mean_metric_score`` / ``accuracy`` (mean of ``metric_scores`` /
        ``verdicts``) and ``severity_counts`` (how often the feedback on the
        responses starts with Smooth-TextGrad's ``[MAJOR]`` / ``[MINOR]`` /
        ``[INSIGNIFICANT]``; empty without such tags).
    ``gradients``
        ``response``: per example the feedback on its response (loss ->
        response, "B stage"); ``prompt``: per example the feedback on the prompt
        computed from it (response -> prompt, "C stage", before any reduce) --
        both lists of ``{"value"[, "severity"]}`` --; ``reduced``: the gradients
        of the prompt the optimizer received (``gradient_id``, ``value``[,
        ``severity``]); ``reduce``: whether / how the per-example gradients
        were summarized (see :class:`StepGradients`); ``optimizer_feedback``:
        the gradient text of the update prompt (``feedback``, see
        :func:`optimizer_feedback`); ``unmatched``: prompt gradients that could
        not be tied to an example (only when there are some).
    """
    size = len(outputs.inputs)
    if dataset_indices is not None and len(dataset_indices) != size:
        log.warning("the dataset indices of the minibatch (%d) do not match its %d example(s); not recorded",
                    len(dataset_indices), size)
        dataset_indices = None
    record: Dict[str, Any] = {
        "size": size,
        "dataset_indices": None if dataset_indices is None else [int(index) for index in dataset_indices],
        "prompt": to_serializable(prompt),
        "inputs": [to_serializable(x_var.get_value()) for x_var in outputs.inputs],
        "references": [to_serializable(y_var.get_value()) for y_var in outputs.targets],
        "responses": [to_serializable(response.get_value()) for response in outputs.responses],
        "losses": [to_serializable(loss.value) for loss in outputs.losses],
    }
    rows = list(loss_info) if loss_info is not None else []
    summary: Dict[str, Any] = {}
    for key, column, mean_key in _LOSS_COMPANIONS:
        if any(key in row for row in rows):
            values = [row.get(key) for row in rows]
            record[column] = values
            summary[mean_key] = _mean_or_none(values)
    record["total_loss"] = {
        "text": to_serializable(getattr(total_loss, "value", total_loss)),
        **summary,
        "severity_counts": _severity_counts(entry for entries in step_gradients.response for entry in entries),
    }
    gradients: Dict[str, Any] = {
        "response": step_gradients.response,
        "prompt": step_gradients.prompt,
        "reduced": step_gradients.reduced,
        "reduce": step_gradients.reduce,
        "optimizer_feedback": feedback,
    }
    if step_gradients.unmatched:
        gradients["unmatched"] = step_gradients.unmatched
    record["gradients"] = gradients
    return record


def llm_call_counts() -> Optional[Dict[str, int]]:
    """Snapshot of the process-wide LLM call counters (``stable_textgrad.engine.litellm.CALL_STATS``).

    The counters only grow; the LLM prompts of a block of work are the change
    over the block (:class:`StepTimer`).  ``None`` when no LiteLLM engine module
    is loaded (other engines are not counted).  The module is looked up in
    ``sys.modules`` instead of being imported, so that runs with other engines
    never import litellm.
    """
    stats = getattr(sys.modules.get(_LITELLM_ENGINE_MODULE), "CALL_STATS", None)
    return stats.snapshot() if stats is not None else None


def _count_delta(before: Optional[Dict[str, int]], after: Optional[Dict[str, int]]) -> Optional[Dict[str, int]]:
    """``after - before`` per counter (``None`` when nothing is counted)."""
    if after is None:
        return None
    before = before or {}
    return {key: value - before.get(key, 0) for key, value in after.items()}


def count_llm_prompts(calls: Dict[str, int]) -> int:
    """Number of LLM prompts in ``calls`` (a delta of :func:`llm_call_counts`)."""
    return sum(calls.get(key, 0) for key in _LLM_PROMPT_COUNTERS)


def describe_llm_calls(calls: Optional[Dict[str, int]]) -> Optional[str]:
    """How the LiteLLM prompts of ``calls`` were handled, e.g.
    ``'LiteLLM: 64 prompts (60 sent in 1 batch; 4 from the cache)'``.

    Only the ``ChatLiteLLMVLLM`` engines are counted, so a phase run by another
    engine (e.g. an Ollama ``--test_engine``) shows ``LiteLLM: no call``.
    ``None`` when no LiteLLM engine module is loaded.
    """
    if calls is None:
        return None
    prompts = count_llm_prompts(calls)
    if prompts == 0:
        return "LiteLLM: no call"
    batches = calls.get("batch_calls", 0)
    one_by_one = calls.get("sent_one_by_one", 0)
    fallbacks = min(calls.get("fallbacks", 0), one_by_one)
    parts: List[str] = []
    if batches:
        parts.append(f"{calls.get('sent_in_batch', 0)} sent in {batches} batch{'es' if batches != 1 else ''}")
    if one_by_one:
        retried = f", {fallbacks} of them after a failed batch" if fallbacks else ""
        parts.append(f"{one_by_one} sent one by one{retried}")
    if calls.get("cache_hits", 0):
        parts.append(f"{calls['cache_hits']} from the cache")
    if calls.get("failed", 0):
        parts.append(f"{calls['failed']} failed (empty answer)")
    return f"LiteLLM: {prompts} prompt{'s' if prompts != 1 else ''} ({'; '.join(parts)})"


@dataclass
class PhaseTiming:
    """One phase of a :class:`StepTimer`: its wall-clock time and the LLM prompts it handled."""

    name: str
    mode: Optional[str] = None
    description: Optional[str] = None
    seconds: float = 0.0
    # Summed deltas of llm_call_counts() over the timed blocks; None when nothing was counted.
    llm_calls: Optional[Dict[str, int]] = None

    def add(self, seconds: float, calls: Optional[Dict[str, int]]) -> None:
        self.seconds += seconds
        if calls is None:
            return
        total = self.llm_calls if self.llm_calls is not None else {}
        for key, value in calls.items():
            total[key] = total.get(key, 0) + value
        self.llm_calls = total

    def as_record(self) -> Dict[str, Any]:
        """The ``extra.timing_details`` entry of the phase (``litellm_*``: only the LiteLLM engines are counted)."""
        record: Dict[str, Any] = {"name": self.name, "mode": self.mode, "description": self.description,
                                  "seconds": round(self.seconds, 3)}
        if self.llm_calls is not None:
            record["litellm_prompts"] = count_llm_prompts(self.llm_calls)
            record["litellm_calls"] = dict(self.llm_calls)
        return record


class StepTimer:
    """Wall-clock time and LLM prompts of the named phases of one step.

    The round record keeps them as ``timings`` (phase -> seconds) and
    ``timing_details`` (:meth:`PhaseTiming.as_record` of every phase, in order).
    The phases do not overlap, so their times add up to (nearly) the whole step.
    Every phase writes one console line when it ends (:meth:`report`), e.g.
    ``epoch 0 step 1/16 | loss [batched] | textual loss: the LLM evaluates every
    response | LiteLLM: 64 prompts (64 sent in 1 batch) | 41.2s``; its prompt
    counts are the change of :func:`llm_call_counts` over the phase (LiteLLM
    engines only).

    Every phase is also the phase of the token meter of the run
    (``token_budget.meter_phase``): the LLM requests made inside :meth:`timed`
    are counted under its name (``by_phase`` of the token usage); the replay of
    ``token_budget_measure.py`` answers each request with the recorded output
    of that phase.  Without a meter nothing changes.

    :param label: prefix of the console lines (e.g. ``epoch 0 step 1/16``).
    :param log_phases: ``False`` only measures (no console line).
    """

    def __init__(self, label: str = "", *, log_phases: bool = True) -> None:
        self.label = label
        self.log_phases = log_phases
        self.phases: Dict[str, PhaseTiming] = {}

    @contextlib.contextmanager
    def timed(self, name: str, *, mode: Optional[str] = None, description: Optional[str] = None,
              report: bool = True, level: int = logging.INFO) -> Iterator[None]:
        """Add the time and the LLM prompts of the ``with`` block to phase ``name``.

        ``mode`` / ``description`` default to :data:`TIMED_PHASES` (set when the
        phase is first timed).  With ``report`` the phase is logged at ``level``
        when the block ends -- also when it raises (the duration is then marked
        ``aborted``).  ``report=False`` only adds up, for a phase made of several
        blocks (the sequential forward pass / loss of :func:`forward_and_loss`);
        :meth:`report` then logs it once.  This is also the ``stage_timer`` hook
        of ``run_batch_backward[_proposal]`` (:func:`run_backward`).  The block
        is the phase ``name`` of the token meter (``token_budget.meter_phase``).
        """
        start = time.perf_counter()
        before = llm_call_counts()
        aborted = True
        try:
            with meter_phase(name):
                yield
            aborted = False
        finally:
            phase = self._phase(name, mode, description)
            phase.add(time.perf_counter() - start, _count_delta(before, llm_call_counts()))
            if report:
                self.report(name, level=level, aborted=aborted)

    def _phase(self, name: str, mode: Optional[str], description: Optional[str]) -> PhaseTiming:
        phase = self.phases.get(name)
        if phase is None:
            default_mode, default_description = TIMED_PHASES.get(name, (None, None))
            phase = PhaseTiming(name=name,
                                mode=mode if mode is not None else default_mode,
                                description=description if description is not None else default_description)
            self.phases[name] = phase
        return phase

    def report(self, name: str, *, level: int = logging.INFO, aborted: bool = False) -> None:
        """Log phase ``name``: ``label | name [mode] | description | LLM prompts | duration``."""
        phase = self.phases.get(name)
        if phase is None or not self.log_phases:
            return
        head = f"{phase.name} [{phase.mode}]" if phase.mode else phase.name
        duration = format_duration(phase.seconds) + (" (aborted)" if aborted else "")
        fields = (self.label, head, phase.description, describe_llm_calls(phase.llm_calls), duration)
        log.log(level, " | ".join(field for field in fields if field))

    def as_dict(self) -> Dict[str, float]:
        """``extra.timings`` of the round: seconds per phase."""
        return {name: round(phase.seconds, 3) for name, phase in self.phases.items()}

    def details(self) -> List[Dict[str, Any]]:
        """``extra.timing_details`` of the round: every phase with its mode, description and LLM prompts."""
        return [phase.as_record() for phase in self.phases.values()]

    def describe(self) -> str:
        return ", ".join(f"{name} {format_duration(phase.seconds)}" for name, phase in self.phases.items())


# --------------------------------------------------------------------------- #
# Evaluation (w-revert scripts)
# --------------------------------------------------------------------------- #
@dataclass
class EvalResult:
    """Per-example scores, inputs, ground truths and responses of one evaluation."""

    scores: List[float] = field(default_factory=list)
    inputs: List[Any] = field(default_factory=list)
    targets: List[Any] = field(default_factory=list)
    responses: List[Any] = field(default_factory=list)

    @property
    def mean(self) -> float:
        return float(np.mean(self.scores)) if self.scores else float("nan")


def evaluate_batched(dataset, score_fn: Callable[..., float], model, roles: Tuple[str, str], *,
                     batch_size: int, desc: str = "evaluating") -> EvalResult:
    """Score ``model`` on ``dataset``; responses are generated ``batch_size`` at a time.

    Uses ``model.batch_forward``, so the model's engine needs ``batch_generate``.
    The automatic metric (``score_fn``, see :func:`load_task_data`) is computed
    locally, one example at a time, with the input of the example as its source.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    examples = materialize_examples(dataset)
    input_role, target_role = roles
    result = EvalResult()
    with tqdm(total=len(examples), desc=desc, leave=False) as progress:
        for start in range(0, len(examples), batch_size):
            chunk = examples[start:start + batch_size]
            x_vars = [tg.Variable(x, requires_grad=False, role_description=input_role) for x, _ in chunk]
            y_vars = [tg.Variable(y, requires_grad=False, role_description=target_role) for _, y in chunk]
            responses = model.batch_forward(x_vars)
            if len(responses) != len(chunk):
                raise RuntimeError(
                    f"model.batch_forward returned {len(responses)} responses for {len(chunk)} inputs"
                )
            for x_var, y_var, response in zip(x_vars, y_vars, responses):
                result.scores.append(score_fn(prediction=response, ground_truth_answer=y_var, source=x_var))
                result.inputs.append(x_var.value)
                result.targets.append(y_var.value)
                result.responses.append(response.value)
            progress.update(len(chunk))
            progress.set_postfix(score=f"{result.mean:.4f}")
    return result


def evaluate_sequential(dataset, score_fn: Callable[..., float], model, roles: Tuple[str, str], *,
                        desc: str = "evaluating") -> EvalResult:
    """Score ``model`` on ``dataset``, one example at a time (works with every engine).

    The automatic metric (``score_fn``, see :func:`load_task_data`) gets the input of the example as its source.
    """
    examples = materialize_examples(dataset)
    input_role, target_role = roles
    result = EvalResult()
    with tqdm(examples, desc=desc, leave=False) as progress:
        for x, y in progress:
            x_var = tg.Variable(x, requires_grad=False, role_description=input_role)
            y_var = tg.Variable(y, requires_grad=False, role_description=target_role)
            response = model(x_var)
            log.debug("[%s] input:\n%s\n[%s] ground truth:\n%s\n[%s] response:\n%s",
                      desc, x, desc, y, desc, response.value)
            result.scores.append(score_fn(prediction=response.value, ground_truth_answer=y_var, source=x_var))
            result.inputs.append(x_var.value)
            result.targets.append(y_var.value)
            result.responses.append(response.value)
            progress.set_postfix(score=f"{result.mean:.4f}")
    return result


def revert_if_worse(system_prompt: Variable, state: Dict[str, Any], val_scores: Sequence[float]) -> Dict[str, Any]:
    """The validation revert of the w-revert scripts (unchanged rule).

    The new prompt is kept unless its mean validation score is lower than the
    previous one; then ``system_prompt`` is reset to ``state["prompt"][-1]``
    and the previous score is carried over.  The resulting score is appended to
    ``state["validation_acc"]`` (``state`` is :attr:`ExperimentRun.state`).

    :return: the fields of the round (see :func:`update_round`): ``score`` (of
        the new prompt), ``best_score_so_far`` (the validation score after the
        revert -- the best one so far), ``eval_type`` / ``eval_split`` /
        ``eval_size`` and ``extra`` (``previous_score``, ``reverted``).
    """
    candidate = float(np.mean(val_scores))
    previous = float(np.mean(state["validation_acc"][-1]))
    reverted = candidate < previous
    if reverted:
        log.debug("rejected prompt:\n%s", system_prompt.value)
        system_prompt.set_value(state["prompt"][-1])
    validation_acc = previous if reverted else candidate
    state["validation_acc"].append(validation_acc)
    log.info("validation %.4f (previous %.4f): %s", candidate, previous,
             "prompt reverted" if reverted else "prompt kept")
    return {
        "score": candidate,
        "best_score_so_far": validation_acc,
        "eval_type": "full_eval",
        "eval_split": "val",
        "eval_size": len(val_scores),
        "extra": {"previous_score": previous, "reverted": reverted},
    }


def update_round(record: Dict[str, Any], fields: Dict[str, Any]) -> Dict[str, Any]:
    """Merge round ``fields`` into ``record`` (its ``extra`` is updated, not replaced)."""
    for key, value in fields.items():
        if key == "extra":
            record.setdefault("extra", {}).update(value)
        else:
            record[key] = value
    return record


def log_evaluation(run: RunLog, result: EvalResult, *, split: str, prompt_kind: str, prompt: str,
                   round_index: Optional[int] = None, metric: str = AVERAGE_KEY, examples: bool = True,
                   extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Write ``result`` (the evaluation of ``prompt`` on ``split``) as an ``eval`` line of the run log.

    :param metric: name of the mean in ``summary`` -- ``average`` (the score of
        the metric of ``--metric``, ``metrics_common.AVERAGE_KEY``, the key the
        DSPy scripts use as well) or ``accuracy`` (LLM-as-a-judge).
    :param examples: write the per-example inputs / ground truths / responses /
        scores; ``False`` (``--log_examples none`` for the evaluations inside
        the optimization loop) keeps only the mean.
    :param extra: ``extra`` of the line (e.g. ``{"eval_type": "full_eval"}``).
    """
    mean = result.mean if result.scores else None
    if not examples:
        return run.log_eval(split=split, prompt_kind=prompt_kind, instructions=[prompt], summary={metric: mean},
                            score=mean, n=len(result.scores), round_index=round_index, extra=extra)
    return run.log_eval(split=split, prompt_kind=prompt_kind, instructions=[prompt], scores=result.scores,
                        inputs=result.inputs, references=result.targets, responses=result.responses,
                        summary={metric: mean}, score=mean, round_index=round_index, extra=extra)


# --------------------------------------------------------------------------- #
# Run bookkeeping
# --------------------------------------------------------------------------- #
def route_textgrad_logs(run_logger: RunLogger, write_events: bool = True) -> List[logging.Handler]:
    """Send TextGrad's log records to ``run_logger`` (``event`` lines with ``source: "textgrad"``).

    The run logger of an :class:`ExperimentRun` writes them to the event log
    ``<output>_events.jsonl`` next to the run log.
    TextGrad's own ``<timestamp>.jsonl`` handler (present only when textgrad was
    imported before this module) is removed, the records no longer propagate to
    the root logger, and warnings / errors are also printed to the console.
    With ``write_events=False`` (``--log_events none``, the default) only the console
    handler is installed and TextGrad's INFO records are not even created.

    :return: the installed handlers (for :func:`unroute_textgrad_logs`).
    """
    textgrad_logger = logging.getLogger(TEXTGRAD_LOGGER_NAME)
    for handler in list(textgrad_logger.handlers):
        if isinstance(handler, logging.FileHandler):
            textgrad_logger.removeHandler(handler)
            handler.close()
    handlers: List[logging.Handler] = [make_console_handler(logging.WARNING)]
    if write_events:
        handlers.insert(0, JsonlLogHandler(run_logger, record_type="event", source="textgrad"))
    for handler in handlers:
        textgrad_logger.addHandler(handler)
    textgrad_logger.setLevel(logging.INFO if write_events else logging.WARNING)
    textgrad_logger.propagate = False
    return handlers


def unroute_textgrad_logs(handlers: Sequence[logging.Handler]) -> None:
    """Detach the handlers installed by :func:`route_textgrad_logs`."""
    textgrad_logger = logging.getLogger(TEXTGRAD_LOGGER_NAME)
    for handler in handlers:
        textgrad_logger.removeHandler(handler)
        handler.close()



class ExperimentRun(MeteredRunLog):
    """The run log of a TextGrad run (:class:`result_logging.RunLog` with ``framework="textgrad"``).

    For the lifetime of the run, TextGrad's log records are written as
    ``event`` lines (``source: "textgrad"``) to the event log
    ``<output>_events.jsonl`` next to the run log
    (:func:`result_logging.prepare_events_log`, ``run_start.events_output``)
    only when ``log_events`` is true (``--log_events all``); by default no
    event log is written and the one of an earlier run with the same output is
    removed, so that it is never taken for this run's.  Like the run log, the
    event log is truncated when the run starts.  :attr:`state` keeps the
    in-memory history the training loop needs -- ``prompt`` (the prompt after
    every round, preceded by the initial prompt in the w-revert scripts) and
    ``validation_acc`` (the validation scores of the w-revert scripts); the run
    log holds the rounds and evaluations instead.

    Use it as a context manager (see :class:`result_logging.RunLog`): leaving
    the ``with`` block writes the ``run_end`` line (``aborted`` with the error
    when an exception escapes; it is re-raised -- except a stop at the token
    budget, ``token_budget.TokenBudgetExceeded``: ``budget_exceeded``, and the
    exception is suppressed, so that the driver goes on after the ``with``
    block and the script exits normally).

    As a ``token_budget.MeteredRunLog`` it records the token meter of the
    process when the run is created (:attr:`token_meter`, ``None`` when the
    usage is not recorded): its configuration in ``run_start.config.token_budget``,
    the usage of every round in ``extra.tokens`` (:meth:`round_tokens`, written
    by :func:`train_prompt` and TSGD-M) and the usage of the whole run in
    ``run_end.extra.token_usage`` -- also for a run stopped by its budget
    (with ``stopped_at``) or aborted.  From :meth:`start` on, :attr:`final`
    holds the starting prompt as ``optimized_instructions``, so that a run
    stopped before its first round reports it (:func:`report_prompt` then
    replaces it after every round).
    """

    def __init__(self, *, method: str, path: str, start_time: Optional[float] = None,
                 log_events: bool = False) -> None:
        super().__init__(path, framework="textgrad", method=method, start_time=start_time,
                         run_info_extra={"textgrad_version": getattr(tg, "__version__", None)},
                         events_path=prepare_events_log(path, log_events))
        self.state: Dict[str, List[Any]] = {"prompt": [], "validation_acc": []}
        self._textgrad_handlers = route_textgrad_logs(self.logger, write_events=log_events)

    def __enter__(self) -> "ExperimentRun":
        # Typed for ``with ExperimentRun(...) as run`` (RunLog.__enter__ returns a RunLog).
        return self


    def on_close(self) -> None:
        unroute_textgrad_logs(self._textgrad_handlers)
        self._textgrad_handlers = []


def report_prompt(run: RunLog, prompt: Any, *, best_score: Optional[float] = None,
                  best_score_split: Optional[str] = None) -> None:
    """Make ``prompt`` the prompt ``run`` reports if it stops before :meth:`RunLog.finish`.

    A run stopped by its token budget (``token_budget.TokenBudgetExceeded``) --
    or by an error -- writes its ``run_end`` line with whatever
    :attr:`RunLog.final` holds.  :func:`train_prompt` calls this after every
    completed round with the prompt in effect (``prompt_after``: the new prompt
    without revert, the last accepted one with it), so that a stopped run
    reports that prompt -- never the candidate of an unfinished round.
    ``best_score`` / ``best_score_split``: the validation score of ``prompt``
    (w-revert scripts); left unchanged when ``None``.
    """
    run.final["optimized_instructions"] = to_serializable(prompt)
    if best_score is not None:
        run.final.update(best_score=float(best_score), best_score_split=best_score_split)


def describe_round_tokens(tokens: Dict[str, Any], meter: Optional[TokenMeter] = None) -> str:
    """One console fragment of a round's ``extra.tokens``, e.g. ``input tokens 12,345 (total 123,456 / 1,000,000)``.

    The total is followed by the budget of ``meter`` when it has one, and the
    input tokens of the excluded requests (test-set evaluations) of the round
    are added when there are some.
    """
    total = format_tokens(tokens.get("cumulative_input_tokens"))
    budget = None if meter is None else meter.budget
    if budget is not None:
        total = f"{total} / {format_tokens(budget)}"
    text = f"input tokens {format_tokens(tokens.get('input_tokens'))} (total {total})"
    excluded_usage = tokens.get("excluded") or {}
    if excluded_usage.get("input_tokens"):
        text += f", excluded {format_tokens(excluded_usage['input_tokens'])}"
    return text


def log_run_summary(run: ExperimentRun, final_prompt: Optional[str] = None) -> None:
    """Final console summary of a run (with its token usage when it was metered)."""
    log.info("%s %s: %d round(s) in %s", run.method, run.status, run.num_rounds, format_duration(run.elapsed))
    log.info("run log: %s", run.path)
    if run.logger.events_path:
        log.info("event log: %s (%d TextGrad event(s))", run.logger.events_path, run.logger.type_counts["event"])
    if run.token_meter is not None:
        log.info("token usage: %s", run.token_meter.describe())
    if final_prompt is not None:
        log.info("final prompt:\n%s", final_prompt)


# --------------------------------------------------------------------------- #
# Training loop
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Method:
    """What distinguishes the TextGrad variants that share :func:`train_prompt`.

    :ivar name: ``run_start.method`` of the run log.
    :ivar aggregate: combines the per-sample losses into the total loss
        (``tg.aggregate_proposal`` / ``tg.aggregate`` / ``tg.sum``).
    :ivar batch_backward: batched two-stage backward used with ``async`` engines
        (``run_batch_backward_proposal`` / ``run_batch_backward``); ``None``
        means "never batch" (neither the loss nor the backward pass).

    Every variant writes the same round record (``extra.batch``, see
    :func:`batch_record`).
    """

    name: str
    aggregate: Callable[[List[Variable]], Variable]
    batch_backward: Optional[Callable[..., bool]] = None


# ``after_step(record, timer)`` hook of :func:`train_prompt`; ``record`` holds the
# arguments of :meth:`RunLog.log_round` (update it with :func:`update_round`).
AfterStep = Callable[[Dict[str, Any], StepTimer], None]


def _log_step_details(batch: Dict[str, Any]) -> None:
    """DEBUG (``--verbose``) dump of the losses and gradients of a step (``extra.batch`` of its round)."""
    if not log.isEnabledFor(logging.DEBUG):
        return
    size = batch.get("size") or 0
    losses = batch.get("losses") or []
    gradients = batch.get("gradients") or {}
    for index in range(size):
        number = f"{index + 1}/{size}"
        companion = ", ".join(f"{key} {batch[column][index]}" for key, column, _ in _LOSS_COMPANIONS
                              if column in batch and index < len(batch[column]))
        log.debug("sample %s loss%s:\n%s", number, f" ({companion})" if companion else "",
                  losses[index] if index < len(losses) else None)
        for key in ("response", "prompt"):
            per_sample = gradients.get(key) or []
            for gradient in (per_sample[index] if index < len(per_sample) else []):
                severity = f" [{gradient['severity']}]" if "severity" in gradient else ""
                log.debug("sample %s %s gradient%s:\n%s", number, key, severity, gradient["value"])
    reduce = gradients.get("reduce") or {}
    if reduce.get("applied"):
        log.debug("reduce (%s): %s gradient(s) in, %s used, %s out", reduce.get("path"), reduce.get("num_inputs"),
                  reduce.get("num_used"), reduce.get("num_outputs"))
        for gradient in gradients.get("reduced") or []:
            log.debug("reduced gradient %s:\n%s", gradient.get("gradient_id"), gradient["value"])


def warn_dropped_gradients(step_gradients: StepGradients) -> None:
    """Warn that a reduce ignored some of the per-sample gradients of the system prompt.

    ``_check_and_reduce_gradients`` only summarizes the gradients that carry a
    ``_reduce_meta``; the sequential backward of ``tg.aggregate`` /
    ``tg.aggregate_proposal`` tags only one of them.  Call it once per run.
    """
    reduce = step_gradients.reduce
    log.warning("the %s reduce of the system-prompt gradients used %d of %d per-sample gradient(s) (the others "
                "carry no _reduce_meta and are dropped by TextGrad); see extra.batch.gradients.reduce of the rounds",
                reduce.get("path"), reduce.get("num_used"), reduce.get("num_inputs"))


def train_prompt(run: ExperimentRun, method: Method, *, model, system_prompt: Variable, optimizer,
                 data: TaskData, backward_engine, epochs: int, batch_size: int,
                 max_steps: Optional[int] = None, batched: bool = False,
                 loss_fn: Optional[Callable[[List[Variable]], Variable]] = None,
                 after_step: Optional[AfterStep] = None) -> None:
    """The TextGrad training loop shared by the experiment scripts.

    For every minibatch: forward pass and textual loss (:func:`forward_and_loss`),
    ``method.aggregate``, backward pass (:func:`run_backward`, traced by
    :func:`trace_gradient_reduce`) and ``optimizer.step()``.  The new prompt is
    the round's candidate (``instructions``).  ``after_step(record, timer)``
    (validation / revert / test evaluation of the w-revert scripts) may then
    fill in its ``score`` and extend ``extra`` (see :func:`update_round`).
    Finally the prompt in effect is appended to ``run.state["prompt"]`` and the
    ``round`` line is written; its ``extra`` holds ``batch`` (the whole step:
    prompt, dataset indices, inputs, references, responses, losses, total loss
    and gradients, see :func:`batch_record`), ``did_batch``, the fields of
    ``after_step``, ``prompt_after`` / ``accepted`` and the timings
    (``timings``: seconds per phase; ``timing_details``: every phase with its
    mode, description and LLM prompts; ``step_seconds``) and, when the run is
    metered, its token usage (``tokens``: the increment of the round -- the
    phases of ``after_step`` included -- and the running total, see
    :meth:`ExperimentRun.round_tokens`).  Every phase of a
    step (forward, loss, the backward stages, optimizer and the phases of
    ``after_step``) also writes one INFO line when it ends, see
    :class:`StepTimer`; a summary line closes the step.  Every
    line written during a step (the TextGrad events included) carries its
    ``epoch`` / ``step`` / ``round``.

    Once the round line is written, the prompt in effect (``prompt_after``)
    and -- when ``after_step`` scored it (w-revert: ``best_score_so_far``) --
    its validation score become what the run reports if it stops before its
    end (:func:`report_prompt`): a run stopped by its token budget in the
    middle of a step reports the prompt of the last completed round.

    :param batched: batch the loss and backward calls (``async`` engines);
        ignored when ``method`` has no ``batch_backward``.
    :param max_steps: stop every epoch after this many minibatches.
    :param loss_fn: replaces ``data.loss_fn``; called with ``[x, y, response]``.
    """
    loss_fn = data.loss_fn if loss_fn is None else loss_fn
    batch_backward = method.batch_backward if batched else None
    loader = DataLoader(data.train_set, batch_size=batch_size, shuffle=True)
    steps_per_epoch = math.ceil(len(data.train_set) / batch_size)
    total_steps = steps_per_epoch if max_steps is None else min(steps_per_epoch, max_steps)
    log.info("training: %d epoch(s) x %d step(s), batch size %d, batched loss/backward: %s",
             epochs, total_steps, batch_size, batch_backward is not None)
    warned_dropped = False

    for epoch in range(epochs):
        with tqdm(epoch_batches(loader, max_steps), total=total_steps, desc=f"Epoch {epoch}",
                  ncols=100, dynamic_ncols=False) as progress:
            for step, (batch_x, batch_y) in enumerate(progress):
                step_start = time.perf_counter()
                tokens_before = run.token_snapshot()
                dataset_indices = batch_dataset_indices(loader)
                run.logger.set_context(phase=PHASE_OPTIMIZE, epoch=epoch, step=step, round=run.num_rounds)
                timer = StepTimer(label=f"epoch {epoch} step {step + 1}/{total_steps}")
                prompt_before = system_prompt.get_value()
                optimizer.zero_grad()

                outputs = forward_and_loss(model, loss_fn, batch_x, batch_y, data.roles,
                                           batched=batch_backward is not None, timer=timer)
                # No LLM call (concatenation), so only shown with --verbose.
                with timer.timed("aggregate", level=logging.DEBUG):
                    total_loss = method.aggregate(outputs.losses)
                with trace_gradient_reduce(system_prompt) as trace:
                    did_batch = run_backward(total_loss, outputs, system_prompt, backward_engine, batch_backward,
                                             timer=timer)

                step_gradients = collect_step_gradients(system_prompt, outputs, trace)
                extra: Dict[str, Any] = {
                    "batch": batch_record(prompt_before, outputs, total_loss, step_gradients,
                                          loss_info=sample_loss_info(data, outputs),
                                          feedback=optimizer_feedback(optimizer, system_prompt),
                                          dataset_indices=dataset_indices),
                    "did_batch": did_batch,
                }
                _log_step_details(extra["batch"])
                if step_gradients.reduce["num_dropped"] and not warned_dropped:
                    warned_dropped = True
                    warn_dropped_gradients(step_gradients)

                with timer.timed("optimizer"):
                    optimizer.step()
                candidate = system_prompt.get_value()
                log.debug("updated prompt:\n%s", candidate)

                record: Dict[str, Any] = {
                    "instructions": [to_serializable(candidate)],
                    "score": None,
                    "best_score_so_far": None,
                    "eval_type": None,
                    "eval_split": None,
                    "eval_size": None,
                    "extra": extra,
                }
                if after_step is not None:
                    after_step(record, timer)

                prompt_after = system_prompt.get_value()
                run.state["prompt"].append(prompt_after)
                extra["prompt_after"] = to_serializable(prompt_after)
                extra["accepted"] = not extra.get("reverted", False)
                extra["timings"] = timer.as_dict()
                extra["timing_details"] = timer.details()
                extra["step_seconds"] = time.perf_counter() - step_start
                tokens = run.round_tokens(tokens_before)
                if tokens is not None:
                    extra[ROUND_TOKENS_KEY] = tokens
                run.log_round(**record)
                # The prompt this run reports if it stops before its end (e.g. at its token budget).
                report_prompt(run, prompt_after, best_score=record.get("best_score_so_far"),
                              best_score_split=record.get("eval_split"))

                log.info("epoch %d step %d/%d | backward %s | prompt %s (%d chars) | %s | step %s%s",
                         epoch, step + 1, total_steps, "batched" if did_batch else "sequential",
                         "changed" if prompt_after != prompt_before else "unchanged", len(prompt_after),
                         timer.describe(), format_duration(extra["step_seconds"]),
                         "" if tokens is None else " | " + describe_round_tokens(tokens, run.token_meter))
                progress.set_postfix(sec=f"{extra['step_seconds']:.1f}")
        if max_steps is not None and steps_per_epoch > max_steps:
            log.info("epoch %d stopped after %d of %d steps", epoch, max_steps, steps_per_epoch)
    run.logger.clear_context()


# --------------------------------------------------------------------------- #
# Experiment drivers
# --------------------------------------------------------------------------- #
def build_wo_revert_trainables(engine, starting_prompt: str) -> Tuple[Variable, Any, Any]:
    """``(system_prompt, model, optimizer)`` of :func:`run_wo_revert_experiment`.

    The optimized system prompt (described as :data:`QA_SYSTEM_PROMPT_ROLE`),
    the task model ``tg.BlackboxLLM(engine, system_prompt)`` and
    ``tg.TextualGradientDescent`` with its default tags on ``engine``.  The
    replay of ``token_budget_measure.py`` builds them here as well, so that it
    rebuilds the forward / backward / optimizer requests of the run exactly.
    """
    system_prompt = tg.Variable(starting_prompt, requires_grad=True, role_description=QA_SYSTEM_PROMPT_ROLE)
    model = tg.BlackboxLLM(engine, system_prompt)
    optimizer = tg.TextualGradientDescent(engine=engine, parameters=[system_prompt])
    return system_prompt, model, optimizer


def run_wo_revert_experiment(args: argparse.Namespace, method: Method, *, dataset: DatasetConfig, filename: str,
                             extra_config: Optional[Dict[str, Any]] = None,
                             start_time: Optional[float] = None,
                             after_step: Optional[AfterStep] = None) -> ExperimentRun:
    """Driver of the wo-revert scripts (no validation loop).

    A single engine (``--evaluation_engine``) is the task model whose system
    prompt is optimized and also computes the loss, the backward pass and the
    update.  Every round's candidate is accepted (no score); the last one is
    ``run_end.optimized_instructions``.

    The token meter of the run (``--token_budget`` / ``--token_budget_from`` /
    ``--token_counter``) is installed before the first request; every request
    of the engine is charged under :data:`ROLE_EVALUATION`.  A run stopped by its
    budget reports the ``prompt_after`` of its last completed round.

    :param dataset: the resolved ``--dataset`` / ``--region`` (:func:`resolve_dataset`);
        ``dataset.task`` is loaded with ``load_task``.
    :param filename: file name of the run log inside ``--output_dir``.
    :param extra_config: additional ``run_start.config`` fields.
    :param after_step: ``after_step(record, timer)`` hook of :func:`train_prompt`
        (e.g. extra round fields of an ablation).
    """
    start_time = time.time() if start_time is None else start_time
    log.info("method: %s / dataset: %s", method.name, dataset.describe())

    set_seed(args.seed)
    configure_cache(args)
    load_api_env(args.env_file)
    configure_token_meter(args)  # before the first request: the tokenizer of the counter is loaded here

    engine = create_engine(args.evaluation_engine, args.temperature,
                           "evaluation (task model / loss / backward / optimizer)", role=ROLE_EVALUATION)
    tg.set_backward_engine(engine, override=True)
    batched = method.batch_backward is not None and use_batched_calls(args.evaluation_engine)

    data = load_task_data(dataset, engine, args)
    path = resolve_output(args, filename)

    system_prompt, model, optimizer = build_wo_revert_trainables(engine, data.starting_prompt)

    with ExperimentRun(method=method.name, path=path, start_time=start_time,
                       log_events=log_events_enabled(args)) as run:
        run.start(
            args=serialize_args(args),
            baseline_instructions=to_serializable(data.starting_prompt),
            dataset=dataset.results_fields(),
            models={"evaluation": {"name": args.evaluation_engine, "temperature": args.temperature}},
            dataset_sizes=data.sizes,
            config={"revert": None, "batched_calls": batched,
                    "loss": describe_loss(data.loss_fn), "metric": data.metric_config(), **(extra_config or {})},
        )
        train_prompt(run, method, model=model, system_prompt=system_prompt, optimizer=optimizer, data=data,
                     backward_engine=engine, epochs=args.max_epochs, batch_size=args.batch_size,
                     max_steps=args.max_steps, batched=batched, after_step=after_step)
        run.finish(optimized_instructions=system_prompt.get_value())
    log_run_summary(run, run.final.get("optimized_instructions"))
    return run


def run_metric_revert_experiment(args: argparse.Namespace, method: Method, *, dataset: DatasetConfig,
                                 eval_batch_size: Optional[int], test_every_step: bool,
                                 start_time: Optional[float] = None) -> ExperimentRun:
    """Driver of the w-revert-metric scripts.

    ``--test_engine`` is the task model whose system prompt is optimized;
    ``--evaluation_engine`` computes the loss, the backward pass and the update.
    The initial prompt is scored on the test and the validation set.  After every
    optimizer step the prompt is scored on the validation set with the automatic
    metric and reverted when it got worse (:func:`revert_if_worse`); with
    ``test_every_step`` it is scored on the test set as well.  The optimizer sees
    the system prompt under the dataset's own role
    (``dataset.system_prompt_role``, unchanged for Med-EASi).

    Run log: ``eval`` lines for the initial prompt (``prompt_kind: baseline``,
    test and validation), for the validation of every round's candidate
    (``prompt_kind: candidate``, before the revert) and, with
    ``test_every_step``, for the prompt in effect after every round
    (``prompt_kind: current``, test); the in-loop ones keep their per-example
    texts unless ``--log_examples none``.  Every ``round`` has the validation
    score of its candidate (``score``) and the best one so far.

    Token budget: the meter of the run is installed before the first request;
    the requests of ``--evaluation_engine`` are charged under
    :data:`ROLE_EVALUATION`, those of ``--test_engine`` under :data:`ROLE_TEST`.
    The validations select the prompt, so they are charged; the test-set
    evaluations (``initial_test`` / ``test_eval``) only measure it: they are
    excluded (``token_budget.excluded``), never charged nor refused.  A run
    stopped by its budget reports the last accepted prompt and its validation
    score.

    :param dataset: the resolved ``--dataset`` / ``--region`` (:func:`resolve_dataset`);
        ``dataset.task`` is loaded with ``load_task`` and must have an automatic metric.
    :param eval_batch_size: generate the evaluation responses in batches of this
        size (:func:`evaluate_batched`, needs a batch-capable ``--test_engine``);
        ``None`` evaluates one example at a time (:func:`evaluate_sequential`).
    """
    start_time = time.time() if start_time is None else start_time
    log.info("method: %s / dataset: %s", method.name, dataset.describe())

    set_seed(args.seed)
    configure_cache(args)
    load_api_env(args.env_file)
    configure_token_meter(args)  # before the first request: the tokenizer of the counter is loaded here

    test_temperature = resolve_test_temperature(args)
    evaluation_engine = create_engine(args.evaluation_engine, args.temperature,
                                      "evaluation (loss / backward / optimizer)", role=ROLE_EVALUATION)
    test_engine = create_engine(args.test_engine, test_temperature, "test (task model)", role=ROLE_TEST)
    tg.set_backward_engine(evaluation_engine, override=True)
    batched = method.batch_backward is not None and use_batched_calls(args.evaluation_engine)
    write_examples = log_examples_enabled(args)

    data = load_task_data(dataset, evaluation_engine, args)
    if data.score_fn is None:
        raise ValueError(f"task {dataset.task!r} has no automatic metric; use a *_baseline or *_proposal task")
    score_fn: Callable[..., float] = data.score_fn
    path = resolve_output(args, result_filename(dataset.task, args.test_engine, args))

    system_prompt = tg.Variable(data.starting_prompt, requires_grad=True,
                                role_description=dataset.system_prompt_role)
    model = tg.BlackboxLLM(test_engine, system_prompt)

    def evaluate(dataset_split, desc: str) -> EvalResult:
        if eval_batch_size is None:
            return evaluate_sequential(dataset_split, score_fn, model, data.roles, desc=desc)
        return evaluate_batched(dataset_split, score_fn, model, data.roles, batch_size=eval_batch_size, desc=desc)

    # How evaluate() generates the responses (mode of the evaluation phases' console lines).
    eval_mode = "sequential" if eval_batch_size is None else f"batched, {eval_batch_size} per batch"

    with ExperimentRun(method=method.name, path=path, start_time=start_time,
                       log_events=log_events_enabled(args)) as run:
        run.start(
            args=serialize_args(args),
            baseline_instructions=to_serializable(data.starting_prompt),
            dataset=dataset.results_fields(),
            models={"evaluation": {"name": args.evaluation_engine, "temperature": args.temperature},
                    "test": {"name": args.test_engine, "temperature": test_temperature}},
            dataset_sizes=data.sizes,
            config={"revert": "metric", "batched_calls": batched,
                    "eval_batch_size": eval_batch_size, "test_every_step": test_every_step,
                    "loss": describe_loss(data.loss_fn), "metric": data.metric_config()},
        )

        initial_timer = StepTimer(label="initial prompt")
        with run.phase(PHASE_INITIAL_EVAL):
            # The test set measures the prompt and takes no part in the method: not charged (excluded).
            with initial_timer.timed("initial_test", mode=eval_mode), excluded():
                initial_test = evaluate(data.test_set, "initial test")
            log_evaluation(run, initial_test, split="test", prompt_kind="baseline", prompt=data.starting_prompt)
            with initial_timer.timed("initial_validation", mode=eval_mode):
                initial_val = evaluate(data.val_set, "initial validation")
            log_evaluation(run, initial_val, split="val", prompt_kind="baseline", prompt=data.starting_prompt)
        run.state["validation_acc"].append(list(initial_val.scores))
        run.state["prompt"].append(system_prompt.get_value())
        report_prompt(run, data.starting_prompt, best_score=float(np.mean(run.state["validation_acc"][-1])),
                      best_score_split="val")
        log.info("initial prompt: test %.4f / validation %.4f", initial_test.mean, initial_val.mean)

        optimizer = tg.TextualGradientDescent(engine=evaluation_engine, parameters=[system_prompt],
                                              new_variable_tags=list(REVERT_METRIC_VARIABLE_TAGS))

        def after_step(record: Dict[str, Any], timer: StepTimer) -> None:
            candidate = record["instructions"][0]  # the new prompt, before a possible revert
            with timer.timed("validation", mode=eval_mode), run.phase(PHASE_VALIDATION):
                validation = evaluate(data.val_set, "validation")
                log_evaluation(run, validation, split="val", prompt_kind="candidate", prompt=candidate,
                               round_index=run.num_rounds, examples=write_examples,
                               extra={"eval_type": "full_eval"})
            update_round(record, revert_if_worse(system_prompt, run.state, validation.scores))
            if test_every_step:
                with timer.timed("test_eval", mode=eval_mode), run.phase(PHASE_TEST_EVAL), excluded():
                    test = evaluate(data.test_set, "test")
                    log_evaluation(run, test, split="test", prompt_kind="current",
                                   prompt=system_prompt.get_value(), round_index=run.num_rounds,
                                   examples=write_examples, extra={"eval_type": "full_eval"})
                record["extra"]["test_score"] = test.mean if test.scores else None
                log.info("test %.4f", test.mean)

        train_prompt(run, method, model=model, system_prompt=system_prompt, optimizer=optimizer, data=data,
                     backward_engine=evaluation_engine, epochs=args.max_epochs, batch_size=args.batch_size,
                     max_steps=args.max_steps, batched=batched, after_step=after_step)
        run.finish(optimized_instructions=system_prompt.get_value(),
                   best_score=float(np.mean(run.state["validation_acc"][-1])), best_score_split="val")
    log_run_summary(run, run.final.get("optimized_instructions"))
    return run


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def add_training_arguments(parser: argparse.ArgumentParser, *, evaluation_help: str, test_engine: bool = False,
                           batch_size: int = 3, max_epochs: int = 3) -> argparse.ArgumentParser:
    """``--evaluation_engine`` [``--test_engine``] ``--batch_size`` ``--max_epochs`` ``--seed`` ``--env_file``
    and the automatic metric ``--metric`` / ``--metric_device`` (``metrics_common.add_metric_arguments``).

    Every script that uses it scores with the automatic metric (the
    LLM-as-a-judge script defines its own arguments).
    """
    parser.add_argument("--evaluation_engine", type=str, default=DEFAULT_EVALUATION_ENGINE, help=evaluation_help)
    if test_engine:
        parser.add_argument("--test_engine", type=str, default=DEFAULT_TEST_ENGINE,
                            help="Engine of the task model whose system prompt is optimized "
                                 "(training forward pass, validation and test).")
    parser.add_argument("--batch_size", type=int, default=batch_size, help="Training minibatch size.")
    parser.add_argument("--max_epochs", type=int, default=max_epochs, help="Number of training epochs.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed of random / NumPy. It fixes how the training set is shuffled into "
                             "minibatches; the LLM sampling is not seeded.")
    parser.add_argument("--env_file", type=str, default=ENV_FILE,
                        help="File holding the API settings of every provider "
                             "(relative paths are resolved against the project root).")
    add_metric_arguments(parser)
    return parser


def add_legacy_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Flags of the original TextGrad example scripts that have no effect.

    They are still accepted, so that old command lines keep working, but are
    hidden from ``--help``.
    """
    parser.add_argument("--run_validation", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--do_not_run_larger_model", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--num_threads", type=int, default=32, help=argparse.SUPPRESS)
    return parser


_POSITIVE_INT_ARGUMENTS = (
    "batch_size", "max_epochs", "max_steps", "eval_batch_size",
    "max_train_samples", "max_val_samples", "max_test_samples",
)


def validate_common_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    """Reject invalid temperatures, non-positive sizes / counts and an invalid token budget before any API call.

    The token budget (``--token_budget`` / ``--token_budget_from`` /
    ``--token_counter`` of ``token_budget.add_token_budget_arguments``) is
    checked by ``token_budget.validate_token_budget_args``: a positive budget,
    a readable budget file, a known counter -- the one the budget was counted
    with.  ``--token_budget_from`` becomes an absolute path.
    """
    validate_temperatures(parser, args)
    for name in _POSITIVE_INT_ARGUMENTS:
        value: Optional[int] = getattr(args, name, None)
        if value is None:
            continue
        if value < 1:
            parser.error(f"--{name} must be >= 1 (got {value})")
    validate_token_budget_args(parser, args)
    return args

