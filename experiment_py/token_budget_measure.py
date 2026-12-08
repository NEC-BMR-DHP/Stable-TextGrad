r"""``token_budget.py measure``: the token budget B of a Smooth-TextGrad run, measured by replaying its run log.

The matched-compute comparison (``token_budget.py``) gives every method the
number of input tokens a Smooth-TextGrad run without revert
(``textgrad_smooth_wo-revert``) sent to the LLM as its budget ``B``.  Those runs
were made without a token meter, but their run logs keep every training step in
full (``round.extra.batch``: the prompt of the step, the inputs, the
references, the responses, the losses and the gradients; ``extra.prompt_after``),
which is all it takes to rebuild every request: each round is replayed with the
training code itself on an engine that sends nothing, metered exactly as a run
is metered online (``token_budget.meter_engine``).  No LLM is called.

Input
-----

``<stem>_res.jsonl``, the result of ``evaluation/evaluation.py`` (every line of
the run log, then its ``evaluation_res`` line); the run log itself works too.
Pre-checks: ``run_start.method`` is ``textgrad_smooth_wo-revert``,
``run_end.status`` ``finished``, ``run_start.schema_version`` 3 (the step record
of ``round.extra.batch``), ``run_start.config.batched_calls`` true (an
``async-litellm-vllm-*`` engine: every step went through
``run_batch_backward_proposal``; ``extra.did_batch`` of every round) and no
revert.

Replay
------

The loss of the run is rebuilt with TextGrad's ``load_task(run_start.task,
...)`` -- its ``describe_loss`` must equal ``run_start.config.loss`` -- and the
system prompt, the task model and the optimizer with those of the wo-revert
driver (``textgrad_common.build_wo_revert_trainables``), all on one
:class:`ReplayEngine` metered as the engine of the run (role ``evaluation``,
the ``chat_template_kwargs`` of its engine).  The ``METHOD`` of the script
(``tg.aggregate_proposal`` / ``run_batch_backward_proposal``) is loaded from the
script itself.  Then every ``round`` line, in order, runs the training step of
``textgrad_common.train_prompt`` from its own prompt (``extra.batch.prompt``)
on its own minibatch (``extra.batch.inputs`` / ``references``):
``forward_and_loss`` (batched loss) -> ``aggregate`` -> ``run_backward`` (B
stage, C stage, hierarchical reduce) -> ``TextualGradientDescent.step``.  The
engine answers every request with the recorded output of the phase it is made
in -- the phase of the token meter, switched by ``StepTimer.timed``:

=====================  ==================================================
phase                  answer (from ``round.extra``)
=====================  ==================================================
``forward``            ``batch.responses`` (one request per example)
``loss``               ``batch.losses``
``backward_response``  ``batch.gradients.response`` (B stage)
``backward_prompt``    ``batch.gradients.prompt`` (C stage)
``reduce``             ``batch.gradients.reduced`` (the final summary)
``optimizer``          ``prompt_after`` between the optimizer's tags
=====================  ==================================================

Approximations
--------------

The hierarchical reduce summarizes the C-stage gradients in chunks (of 8) and
then the summaries again, until one is left; only the final summary is
recorded.  The reduce of a minibatch of more than 8 examples therefore replays
its intermediate summaries with the final one: the input tokens of its second
and later levels are approximate (and the output tokens of all but its last
level).  The chunks follow the set order of the replay, which the run did not
record either.  The optimizer's response is replayed as the new prompt between
its tags: its output tokens are approximate.  The budget file reports all of
them (``approximation``); only the first part is in ``B``.

Checks
------

Per round: the requests of every phase equal the LiteLLM prompts the run
counted (``extra.timing_details[].litellm_prompts``), the optimizer receives the
recorded feedback (``batch.gradients.optimizer_feedback``), the reduce has the
recorded shape (``batch.gradients.reduce``), every recorded output is asked
for and the optimizer ends with ``prompt_after``.  When the run was itself
metered with the same counter (``run_end.extra.token_usage`` and
``round.extra.tokens``, see ``token_budget.py``), its input tokens are compared
with the replay's per phase: they must be equal except for an approximate
reduce -- the smoke check of the replay: meter a smoke run, evaluate it and
measure its result.  A failed check leaves the budget file unwritten unless
``--force``; warnings (e.g. a round that does not start from the previous
``prompt_after``) are only recorded.

Output
------

``<stem>_tokens.json`` next to the input (``token_budget.budget_file_path``;
``--output`` overrides it), the token budget file of ``--token_budget_from``
(``token_budget.save_token_budget``): ``input_tokens`` (= ``B``), ``counter``,
``source`` (the run: run log, result, method, dataset, models, batch size,
seed, ...), ``output_tokens``, ``requests``, ``by_phase`` / ``by_role``,
``approximation``, ``checks``, ``measurement`` (counter details, chat
template kwargs, time, ...) and ``rounds`` (per round its usage in the format
of ``round.extra.tokens`` of a metered run, the prompts of every reduce level
and its approximate input tokens).

Usage (from the project root: TextGrad and the datasets of the runs are needed)::

    python experiment_py/token_budget.py measure \
        evaluation/results/<dataset>/<model>/temperature-<T>/batch-<B>_seed-<S>/textgrad_smooth_wo-revert/<stem>_res.jsonl \
        --token_counter hf:/path/to/the/served/model

    # every evaluated Smooth-TextGrad run (one budget file next to each result)
    python experiment_py/token_budget.py measure \
        evaluation/results/*/*/*/*/textgrad_smooth_wo-revert/*_res.jsonl --token_counter hf:/path/to/the/served/model

This is a helper module, not an experiment: ``token_budget.py`` runs it.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

SCRIPT_DIR: str = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT: str = os.path.dirname(SCRIPT_DIR)
for _path in (PROJECT_ROOT, SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# textgrad_common must be imported before textgrad (it keeps TextGrad from opening its own log file).
import textgrad_common as tgc  # noqa: E402
import stable_textgrad as tg  # noqa: E402
from stable_textgrad.autograd.batch_backward import (  # noqa: E402
    STAGE_BACKWARD_PROMPT,
    STAGE_BACKWARD_RESPONSE,
    STAGE_REDUCE,
)
from stable_textgrad.engine import EngineLM  # noqa: E402
from stable_textgrad.tasks import load_task  # noqa: E402
from tqdm import tqdm  # noqa: E402

from result_logging import (  # noqa: E402
    RUN_LOG_EXTENSION,
    STATUS_FINISHED,
    collect_run_info,
    describe_error,
    format_duration,
    get_logger,
    is_events_log,
    now_iso,
    read_run_log,
    resolve_output_path,
    to_jsonable,
)
from token_budget import (  # noqa: E402
    COUNTING_RULE,
    ROUND_TOKENS_KEY,
    TOKEN_USAGE_KEY,
    Charge,
    TokenBudget,
    TokenBudgetError,
    TokenCounter,
    TokenCounterError,
    TokenMeter,
    budget_file_path,
    budget_source,
    build_counter,
    canonical_counter_spec,
    format_tokens,
    install_meter,
    meter_engine,
    save_token_budget,
    usage_delta,
)

__all__ = [
    "APPROXIMATIONS",
    "REPLAYABLE_METHODS",
    "REPLAY_ROLE",
    "MeasureError",
    "Measurement",
    "RecordedRun",
    "ReplayEngine",
    "ReplayError",
    "RoundRecord",
    "check_run",
    "load_method",
    "measure",
    "parse_round",
    "read_recorded_run",
    "resolve_input_path",
    "run_measure_command",
]

log = get_logger("token_budget.measure")


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
# The runs that can be replayed: run_start.method -> the script that defines its METHOD (the
# aggregate and the batched backward it trained with) and VARIANT (of its load_task task).
REPLAYABLE_METHODS: Dict[str, str] = {
    "textgrad_smooth_wo-revert": "textgrad_smooth_wo-revert.py",
}
# The step record the replay reads (round.extra.batch) is that of schema version 3.
REQUIRED_SCHEMA_VERSION = 3
# Role of the replayed engine: the run_start.models key of the single engine of the wo-revert scripts,
# under which a metered run charges its requests (textgrad_common.create_engine).
REPLAY_ROLE = tgc.ROLE_EVALUATION
# Phases of a training step (StepTimer.timed / textgrad_common.TIMED_PHASES) besides the stages
# of the batched backward (STAGE_BACKWARD_RESPONSE / STAGE_BACKWARD_PROMPT / STAGE_REDUCE).
PHASE_FORWARD = "forward"
PHASE_LOSS = "loss"
PHASE_AGGREGATE = "aggregate"
PHASE_OPTIMIZER = "optimizer"
# Keys of round.extra.batch.gradients.reduce compared with the replay (textgrad_common.collect_step_gradients).
_REDUCE_KEYS: Tuple[str, ...] = ("applied", "path", "num_inputs", "num_used", "num_dropped", "num_outputs",
                                 "num_calls")
# At most this many failed checks / warnings are logged one by one (the budget file holds them all).
_MAX_LOGGED = 10
MEASURE_TOOL = "experiment_py/token_budget.py measure"

# What the replay cannot rebuild exactly (``approximation.items`` of the budget file).
APPROXIMATIONS: Dict[str, str] = {
    "reduce_intermediate_summaries": (
        "the hierarchical reduce summarizes the per-example prompt gradients in chunks and then the summaries "
        "again; only the final summary is recorded, so the intermediate summaries are replayed with it: the input "
        "tokens of the second and later reduce levels (part of B) and the output tokens of all but the last level "
        "are approximate. The chunks follow the set order of the replay, which the run did not record either."),
    "optimizer_output": (
        "the optimizer's response is replayed as the new prompt between its tags (whatever the LLM wrote around "
        "them is not recorded): its output tokens are approximate."),
    "unmatched_prompt_gradients": (
        "some prompt gradients of the run were not tied to their example (gradients.unmatched): they are assigned "
        "to the examples in order; the token totals do not change."),
}


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class MeasureError(RuntimeError):
    """The run cannot be measured: not a replayable run, a missing or inconsistent record, an unusable input."""


class ReplayError(MeasureError):
    """The training code asked the replay engine for an output the run log does not hold."""


# --------------------------------------------------------------------------- #
# The replay engine and its meter
# --------------------------------------------------------------------------- #
class ReplayEngine(EngineLM):
    """A TextGrad engine that sends nothing: every request gets the recorded output of the phase it is made in.

    The phase is the current phase of the token meter (:attr:`TokenMeter.current_phase`),
    which ``StepTimer.timed`` sets around every phase of a training step.
    :meth:`load` gives the outputs of the next round: per phase a list handed
    out in order (``generate`` takes one, ``batch_generate`` one per prompt), or
    one text answering every request of the phase (the reduce).  A request in
    a phase without outputs, or beyond the recorded ones, raises
    :class:`ReplayError`.  Metered with ``token_budget.meter_engine``, it is
    charged exactly like the engine of the run.

    The engine of the replayed runs, TextGrad's LiteLLM engine
    (``ChatLiteLLMVLLM``), has no default system prompt: neither has this one.
    """

    system_prompt: str = ""

    def __init__(self, meter: TokenMeter, model_string: str) -> None:
        self.meter = meter
        self.model_string = model_string
        self._label = ""
        self._outputs: Dict[str, List[str]] = {}
        self._used: Dict[str, int] = {}
        self._fixed: Dict[str, str] = {}

    def load(self, label: str, outputs: Mapping[str, Sequence[str]],
             fixed: Optional[Mapping[str, str]] = None) -> None:
        """The outputs of the next round: ``outputs[phase]`` in order, ``fixed[phase]`` for every request of ``phase``."""
        self._label = label
        self._outputs = {phase: list(texts) for phase, texts in outputs.items()}
        self._used = {}
        self._fixed = dict(fixed or {})

    def unused(self) -> Dict[str, int]:
        """Per phase, the recorded outputs of the round no request asked for (none after a faithful replay)."""
        return {phase: len(texts) - self._used.get(phase, 0) for phase, texts in self._outputs.items()
                if self._used.get(phase, 0) < len(texts)}

    def _answer(self, count: int, method: str) -> List[str]:
        phase = self.meter.current_phase
        if phase in self._fixed:
            return [self._fixed[phase]] * count
        texts = self._outputs.get(phase)
        if texts is None:
            raise ReplayError(f"{self._label}: {method}() in phase {phase!r}, for which the run recorded no output")
        start = self._used.get(phase, 0)
        if start + count > len(texts):
            raise ReplayError(f"{self._label}: {method}() asks for {count} more output(s) of phase {phase!r} after "
                              f"{start}, but the run recorded {len(texts)}")
        self._used[phase] = start + count
        return texts[start:start + count]

    def generate(self, prompt: Any, system_prompt: Optional[str] = None, **kwargs: Any) -> str:
        return self._answer(1, "generate")[0]

    def batch_generate(self, prompts: Sequence[Any], system_prompt: Optional[str] = None,
                       **kwargs: Any) -> List[str]:
        return self._answer(len(prompts), "batch_generate")

    def __call__(self, prompt: Any, **kwargs: Any) -> str:
        return self.generate(prompt, **kwargs)


@dataclass
class _Call:
    """One charged request (or batch) of the replay, in order, with the output tokens of its answers."""

    phase: str
    requests: int
    input_tokens: int
    output_tokens: int = 0


class _ReplayMeter(TokenMeter):
    """A :class:`TokenMeter` without budget that also keeps every charge in order (:attr:`calls`).

    The replay sends one request (or batch) after the other, so the output
    recorded for a charge (:meth:`record_output`) belongs to its call.  The
    calls of the reduce tell its levels apart: one batch per level.
    """

    def __init__(self, counter: TokenCounter) -> None:
        super().__init__(counter)
        self.calls: List[_Call] = []
        self._open: Dict[int, _Call] = {}

    def charge_batch(self, requests: Sequence[Any], **kwargs: Any) -> Charge:
        charge = super().charge_batch(requests, **kwargs)
        call = _Call(phase=charge.phase, requests=charge.requests, input_tokens=charge.input_tokens)
        self.calls.append(call)
        self._open[id(charge)] = call
        return charge

    def record_output(self, charge: Optional[Charge], outputs: Optional[Any]) -> int:
        tokens = super().record_output(charge, outputs)
        call = None if charge is None else self._open.pop(id(charge), None)
        if call is not None:
            call.output_tokens += tokens
        return tokens


class _Checks:
    """The failed checks (``errors``) and ``warnings`` of one measurement; the first ones are logged."""

    def __init__(self) -> None:
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.counts: Counter = Counter()

    def error(self, message: str) -> None:
        self.errors.append(message)
        if len(self.errors) <= _MAX_LOGGED:
            log.error("check failed: %s", message)
        elif len(self.errors) == _MAX_LOGGED + 1:
            log.error("further failed checks are only written to the budget file (checks.errors)")

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        if len(self.warnings) <= _MAX_LOGGED:
            log.warning("%s", message)
        elif len(self.warnings) == _MAX_LOGGED + 1:
            log.warning("further warnings are only written to the budget file (checks.warnings)")

    def count(self, name: str, value: int = 1) -> None:
        self.counts[name] += value


# --------------------------------------------------------------------------- #
# The recorded run
# --------------------------------------------------------------------------- #
@dataclass
class RecordedRun:
    """The lines of a run log / evaluation result the measurement reads."""

    path: str
    run_start: Dict[str, Any]
    run_end: Dict[str, Any]
    rounds: List[Dict[str, Any]]
    evaluation: Optional[Dict[str, Any]]  # the evaluation_res line of an evaluation result

    @property
    def run_log(self) -> str:
        """The run log of the run: ``evaluation_res.run_log`` of an evaluation result, else the file itself."""
        if self.evaluation is not None:
            for value in (self.evaluation.get("run_log"), self.run_start.get("output")):
                if isinstance(value, str) and value:
                    return value
        return self.path


def resolve_input_path(path: str) -> str:
    """Absolute path of an input: as given (relative to the current directory), else relative to the project root."""
    candidates = [path]
    if not os.path.isabs(path):
        candidates.append(os.path.join(PROJECT_ROOT, path))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    raise MeasureError(f"not found: {path} (current directory: {os.getcwd()}, project root: {PROJECT_ROOT})")


def read_recorded_run(path: str) -> RecordedRun:
    """The ``run_start`` / ``round`` / ``run_end`` / ``evaluation_res`` lines of ``path``."""
    if os.path.splitext(path)[1].lower() != RUN_LOG_EXTENSION:
        raise MeasureError(f"{path}: not a run log or an evaluation result ({RUN_LOG_EXTENSION})")
    if is_events_log(path):
        raise MeasureError(f"{path} is an event log; pass its run log or the evaluation result of the run")
    try:
        lines = read_run_log(path, ("run_start", "round", "run_end", "evaluation_res"))
    except (OSError, ValueError) as error:
        raise MeasureError(f"{path}: cannot be read ({describe_error(error)})") from error
    run_start = next((line for line in lines if line.get("type") == "run_start"), None)
    if run_start is None:
        raise MeasureError(f"{path}: no run_start line")
    run_end = next((line for line in reversed(lines) if line.get("type") == "run_end"), None)
    if run_end is None:
        raise MeasureError(f"{path}: no run_end line -- the run is still going on or was killed")
    evaluation = next((line for line in reversed(lines) if line.get("type") == "evaluation_res"), None)
    rounds = [line for line in lines if line.get("type") == "round"]
    return RecordedRun(path=path, run_start=run_start, run_end=run_end, rounds=rounds, evaluation=evaluation)


def check_run(run: RecordedRun) -> str:
    """The pre-checks: ``run`` is a finished, batched ``textgrad_smooth_wo-revert`` run of schema version 3.

    :return: the name of its engine (``run_start.models.evaluation.name``).
    :raises MeasureError: it cannot be replayed.
    """
    start, end, path = run.run_start, run.run_end, run.path
    method = start.get("method")
    if start.get("framework") != "textgrad" or method not in REPLAYABLE_METHODS:
        raise MeasureError(f"{path}: a run of {method!r} (framework {start.get('framework')!r}); only "
                           f"{', '.join(REPLAYABLE_METHODS)} runs can be measured")
    if start.get("schema_version") != REQUIRED_SCHEMA_VERSION:
        raise MeasureError(f"{path}: run log schema version {start.get('schema_version')!r}; the replay reads the "
                           f"training steps of schema version {REQUIRED_SCHEMA_VERSION} (round.extra.batch)")
    if end.get("status") != STATUS_FINISHED:
        error = f" ({end['error']})" if end.get("error") else ""
        raise MeasureError(f"{path}: the run did not finish (run_end.status: {end.get('status')}){error}")
    config = start.get("config") if isinstance(start.get("config"), Mapping) else {}
    if config.get("batched_calls") is not True:
        raise MeasureError(f"{path}: its loss and backward calls were not batched (run_start.config.batched_calls: "
                           f"{config.get('batched_calls')!r}); the replay needs the steps of "
                           "run_batch_backward_proposal, i.e. a run with an async-litellm-vllm-* engine")
    if config.get("revert") is not None:
        raise MeasureError(f"{path}: a run with revert (run_start.config.revert: {config.get('revert')!r})")
    if not isinstance(config.get("loss"), Mapping):
        raise MeasureError(f"{path}: run_start.config.loss is missing (the loss to rebuild)")
    if not isinstance(start.get("task"), str) or not start["task"]:
        raise MeasureError(f"{path}: run_start.task is missing")
    entry = (start.get("models") or {}).get(REPLAY_ROLE) if isinstance(start.get("models"), Mapping) else None
    if not isinstance(entry, Mapping) or not isinstance(entry.get("name"), str) or not entry["name"]:
        raise MeasureError(f"{path}: run_start.models.{REPLAY_ROLE}.name (the engine of the run) is missing")
    if not run.rounds:
        raise MeasureError(f"{path}: no round line")
    if end.get("num_rounds") != len(run.rounds):
        raise MeasureError(f"{path}: run_end.num_rounds is {end.get('num_rounds')!r} but the file holds "
                           f"{len(run.rounds)} round line(s)")
    return str(entry["name"])


_METHODS: Dict[str, Tuple[Any, Optional[str]]] = {}


def load_method(name: str) -> Tuple[Any, Optional[str]]:
    """``(METHOD, VARIANT)`` of the script of method ``name`` (:data:`REPLAYABLE_METHODS`), loaded from the script.

    ``METHOD`` (``textgrad_common.Method``) holds the aggregate and the batched
    backward the run trained with, so the replay uses exactly those.  The
    script is imported under another name: its ``main()`` does not run.
    """
    if name in _METHODS:
        return _METHODS[name]
    path = os.path.join(SCRIPT_DIR, REPLAYABLE_METHODS[name])
    module_name = "_token_budget_replay_" + os.path.splitext(os.path.basename(path))[0].replace("-", "_")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise MeasureError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as error:  # a broken script
        raise MeasureError(f"cannot load {path} ({describe_error(error)})") from error
    method = getattr(module, "METHOD", None)
    if not isinstance(method, tgc.Method) or method.name != name or method.batch_backward is None:
        raise MeasureError(f"{path} defines no METHOD named {name} with a batched backward")
    _METHODS[name] = (method, getattr(module, "VARIANT", None))
    return _METHODS[name]


# --------------------------------------------------------------------------- #
# One round
# --------------------------------------------------------------------------- #
@dataclass
class RoundRecord:
    """What the replay of one ``round`` line needs, taken from its ``extra``."""

    index: int
    epoch: Optional[int]
    step: Optional[int]
    prompt: str                            # extra.batch.prompt: the prompt of the forward pass
    inputs: List[str]
    references: List[str]
    outputs: Dict[str, List[str]]          # the recorded outputs per phase (the optimizer's: see _replay_round)
    final_summary: Optional[str]           # the reduced prompt gradient (None: no reduce)
    prompt_after: str
    candidate: Optional[str]               # instructions[0]: the optimizer's new prompt
    feedback: Optional[str]                # gradients.optimizer_feedback
    reduce: Dict[str, Any]                 # gradients.reduce
    prompt_gradients: List[List[str]]      # gradients.prompt (the values, per example)
    unmatched: bool                        # some prompt gradients were not tied to their example
    prompt_counts: Dict[str, Optional[int]]  # LiteLLM prompts per timed phase (None: not counted)
    online_tokens: Optional[Dict[str, Any]]  # round.extra.tokens of a metered run

    @property
    def size(self) -> int:
        return len(self.inputs)


def _texts(where: str, name: str, values: Any, size: int) -> List[str]:
    """``extra.batch.<name>``: one text per example."""
    if not isinstance(values, list) or len(values) != size or not all(isinstance(value, str) for value in values):
        raise MeasureError(f"{where}: extra.batch.{name} must hold {size} text(s), one per example")
    return list(values)


def _values(where: str, name: str, entries: Any) -> List[str]:
    """The ``value`` of every gradient entry (``{"value"[, "severity", ...]}``) of ``extra.batch.<name>``."""
    if not isinstance(entries, list):
        raise MeasureError(f"{where}: extra.batch.{name} must be a list of gradients")
    values: List[str] = []
    for entry in entries:
        value = entry.get("value") if isinstance(entry, Mapping) else None
        if not isinstance(value, str):
            raise MeasureError(f"{where}: a gradient of extra.batch.{name} has no text value")
        values.append(value)
    return values


def _prompt_counts(details: Any) -> Dict[str, Optional[int]]:
    """The LiteLLM prompts of every timed phase of a round (``extra.timing_details``); ``None``: not counted."""
    counts: Dict[str, Optional[int]] = {}
    for entry in details if isinstance(details, list) else []:
        if isinstance(entry, Mapping) and isinstance(entry.get("name"), str):
            value = entry.get("litellm_prompts")
            counts[entry["name"]] = value if isinstance(value, int) and not isinstance(value, bool) else None
    return counts


def _optional_int(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def parse_round(line: Mapping[str, Any], position: int) -> RoundRecord:
    """The :class:`RoundRecord` of a ``round`` line (schema version 3, batched backward).

    :raises MeasureError: the line does not hold a complete step of
        ``run_batch_backward_proposal`` (one response gradient and one prompt
        gradient per example, the reduced gradient of an applied reduce, ...).
    """
    index = _optional_int(line.get("round"))
    index = position if index is None else index
    where = f"round {index}"
    extra = line.get("extra") if isinstance(line.get("extra"), Mapping) else {}
    batch = extra.get("batch")
    if not isinstance(batch, Mapping):
        raise MeasureError(f"{where}: no extra.batch (schema version 3 keeps the whole training step there)")
    if extra.get("did_batch") is not True:
        raise MeasureError(f"{where}: its backward pass was not batched (extra.did_batch: "
                           f"{extra.get('did_batch')!r}); only the steps of run_batch_backward_proposal are replayed")
    raw_inputs = batch.get("inputs")
    if not isinstance(raw_inputs, list) or not raw_inputs:
        raise MeasureError(f"{where}: extra.batch.inputs is empty")
    size = len(raw_inputs)
    if batch.get("size") not in (None, size):
        raise MeasureError(f"{where}: extra.batch.size is {batch.get('size')!r} but it holds {size} input(s)")
    inputs = _texts(where, "inputs", raw_inputs, size)
    references = _texts(where, "references", batch.get("references"), size)
    responses = _texts(where, "responses", batch.get("responses"), size)
    losses = _texts(where, "losses", batch.get("losses"), size)

    gradients = batch.get("gradients")
    if not isinstance(gradients, Mapping):
        raise MeasureError(f"{where}: extra.batch.gradients is missing")
    # B stage: the feedback on every response, exactly one per example.
    response_entries = gradients.get("response")
    if not isinstance(response_entries, list) or len(response_entries) != size:
        raise MeasureError(f"{where}: extra.batch.gradients.response must hold the gradients of {size} response(s)")
    response_gradients: List[str] = []
    for sample, entries in enumerate(response_entries):
        values = _values(where, f"gradients.response[{sample}]", entries)
        if len(values) != 1:
            raise MeasureError(f"{where}: example {sample} has {len(values)} response gradient(s); the batched "
                               "backward gives each response exactly one")
        response_gradients.append(values[0])
    # C stage: the feedback on the prompt from every example, one per example (in example order;
    # those the run could not tie to their example come last).
    prompt_entries = gradients.get("prompt")
    if not isinstance(prompt_entries, list) or len(prompt_entries) != size:
        raise MeasureError(f"{where}: extra.batch.gradients.prompt must hold the gradients of {size} example(s)")
    prompt_gradients = [_values(where, f"gradients.prompt[{sample}]", entries)
                        for sample, entries in enumerate(prompt_entries)]
    unmatched = _values(where, "gradients.unmatched", gradients.get("unmatched") or [])
    c_stage = [value for values in prompt_gradients for value in values] + unmatched
    if len(c_stage) != size:
        raise MeasureError(f"{where}: {len(c_stage)} prompt gradient(s) for {size} example(s); the batched backward "
                           "gives exactly one per example")
    # The reduce: its output is the gradient the optimizer received.
    reduce = gradients.get("reduce")
    if not isinstance(reduce, Mapping):
        raise MeasureError(f"{where}: extra.batch.gradients.reduce is missing")
    reduced = _values(where, "gradients.reduced", gradients.get("reduced") or [])
    final_summary: Optional[str] = None
    if reduce.get("applied"):
        if reduce.get("path") != tgc.REDUCE_PATH_HIERARCHICAL:
            raise MeasureError(f"{where}: a reduce on the {reduce.get('path')!r} path; the batched backward reduces "
                               f"on {tgc.REDUCE_PATH_HIERARCHICAL!r}")
        if len(reduced) != 1:
            raise MeasureError(f"{where}: the reduce left {len(reduced)} gradient(s); the hierarchical reduce leaves one")
        final_summary = reduced[0]

    prompt, prompt_after = batch.get("prompt"), extra.get("prompt_after")
    if not isinstance(prompt, str) or not isinstance(prompt_after, str):
        raise MeasureError(f"{where}: extra.batch.prompt / extra.prompt_after must be texts")
    instructions = line.get("instructions")
    candidate = instructions[0] if isinstance(instructions, list) and instructions else None
    feedback = gradients.get("optimizer_feedback")
    online = extra.get(ROUND_TOKENS_KEY)
    return RoundRecord(
        index=index,
        epoch=_optional_int(line.get("epoch")),
        step=_optional_int(line.get("step")),
        prompt=prompt,
        inputs=inputs,
        references=references,
        outputs={
            PHASE_FORWARD: responses,
            PHASE_LOSS: losses,
            STAGE_BACKWARD_RESPONSE: response_gradients,
            STAGE_BACKWARD_PROMPT: c_stage,
        },
        final_summary=final_summary,
        prompt_after=prompt_after,
        candidate=candidate if isinstance(candidate, str) else None,
        feedback=feedback if isinstance(feedback, str) else None,
        reduce=dict(reduce),
        prompt_gradients=prompt_gradients,
        unmatched=bool(unmatched) or any(len(values) != 1 for values in prompt_gradients),
        prompt_counts=_prompt_counts(extra.get("timing_details")),
        online_tokens=dict(online) if isinstance(online, Mapping) else None,
    )


@dataclass
class _Replay:
    """The replay of one run: the metered engine and the objects of the wo-revert driver built on it."""

    engine: ReplayEngine
    meter: _ReplayMeter
    method: Any            # textgrad_common.Method of the script
    loss_fn: Any           # the loss of load_task(run_start.task)
    roles: Tuple[str, str]
    system_prompt: Any     # tg.Variable
    model: Any             # tg.BlackboxLLM
    optimizer: Any         # tg.TextualGradientDescent


@dataclass
class _RoundResult:
    entry: Dict[str, Any]           # the round in the budget file
    reduce_calls: List[_Call]       # one per reduce level
    optimizer_output_tokens: int
    unmatched: bool


def _first_difference(ours: str, theirs: str, width: int = 60) -> str:
    """Where two texts part, e.g. ``first difference at character 12 (of 80 / 81): 'abc' vs 'abd'``."""
    index = next((position for position, (a, b) in enumerate(zip(ours, theirs)) if a != b),
                 min(len(ours), len(theirs)))
    return (f"first difference at character {index} (of {len(ours)} / {len(theirs)}): "
            f"{ours[index:index + width]!r} vs {theirs[index:index + width]!r}")


def _input_tokens(row: Any) -> int:
    value = row.get("input_tokens") if isinstance(row, Mapping) else None
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def _check_prompt_counts(where: str, recorded: Mapping[str, Optional[int]], tokens: Mapping[str, Any],
                         checks: _Checks) -> None:
    """The requests of every phase of the replay against the LiteLLM prompts the run counted (``timing_details``)."""
    replayed = {phase: int(row.get("requests") or 0) for phase, row in (tokens.get("by_phase") or {}).items()}
    for phase in dict.fromkeys([*recorded, *replayed]):
        count = replayed.get(phase, 0)
        if phase not in recorded:
            checks.error(f"{where}: {count} request(s) replayed in phase {phase}, which the run did not time")
        elif recorded[phase] is None:
            checks.count("litellm_prompts.unchecked")
        elif recorded[phase] != count:
            checks.error(f"{where}: phase {phase}: {count} request(s) replayed, {recorded[phase]} LiteLLM prompt(s) "
                         "counted by the run")
        else:
            checks.count("litellm_prompts.checked")


def _compare_phases(where: str, counted: Mapping[str, Any], replayed: Mapping[str, Any], checks: _Checks, *,
                    approximate: Set[str]) -> Dict[str, Dict[str, int]]:
    """The input tokens per phase a metered run counted against those of the replay.

    Every phase must be equal but those of ``approximate`` (a reduce whose
    later levels are approximate), whose difference is only reported.
    """
    counted_phases = counted.get("by_phase") or {}
    replayed_phases = replayed.get("by_phase") or {}
    rows: Dict[str, Dict[str, int]] = {}
    for phase in dict.fromkeys([*counted_phases, *replayed_phases]):
        run_tokens = _input_tokens(counted_phases.get(phase))
        replay_tokens = _input_tokens(replayed_phases.get(phase))
        rows[phase] = {"run": run_tokens, "replay": replay_tokens, "difference": replay_tokens - run_tokens}
        if run_tokens != replay_tokens and phase not in approximate:
            checks.error(f"{where}: phase {phase}: {format_tokens(replay_tokens)} input tokens replayed, "
                         f"{format_tokens(run_tokens)} counted by the run")
    return rows


def _replay_round(replay: _Replay, record: RoundRecord, checks: _Checks, *, compare_online: bool) -> _RoundResult:
    """Replay one training step (that of ``textgrad_common.train_prompt``) and check it against its record."""
    where = f"round {record.index}"
    engine, meter, optimizer, system_prompt = replay.engine, replay.meter, replay.optimizer, replay.system_prompt
    start_tag, end_tag = optimizer.new_variable_tags[0], optimizer.new_variable_tags[1]
    outputs = dict(record.outputs)
    outputs[PHASE_OPTIMIZER] = [f"{start_tag}{record.prompt_after}{end_tag}"]
    engine.load(where, outputs, None if record.final_summary is None else {STAGE_REDUCE: record.final_summary})

    # The training step of train_prompt, from the prompt of the round and on its minibatch.
    system_prompt.set_value(record.prompt)
    optimizer.zero_grad()
    timer = tgc.StepTimer(label=f"replay {where}", log_phases=False)
    first_call = len(meter.calls)
    before = meter.snapshot()
    step = tgc.forward_and_loss(replay.model, replay.loss_fn, record.inputs, record.references, replay.roles,
                                batched=True, timer=timer)
    with timer.timed(PHASE_AGGREGATE, level=logging.DEBUG):
        total_loss = replay.method.aggregate(step.losses)
    with tgc.trace_gradient_reduce(system_prompt) as trace:
        did_batch = tgc.run_backward(total_loss, step, system_prompt, engine, replay.method.batch_backward,
                                     timer=timer)
    step_gradients = tgc.collect_step_gradients(system_prompt, step, trace)
    feedback = tgc.optimizer_feedback(optimizer, system_prompt)
    with timer.timed(PHASE_OPTIMIZER):
        optimizer.step()
    tokens = usage_delta(before, meter.snapshot())
    calls = meter.calls[first_call:]

    # Checks against the record of the round.
    if not did_batch:
        checks.error(f"{where}: the replayed backward pass was not batched")
    unused = engine.unused()
    if unused:
        checks.error(f"{where}: recorded output(s) no request asked for: "
                     + ", ".join(f"{count} of phase {phase}" for phase, count in unused.items()))
    _check_prompt_counts(where, record.prompt_counts, tokens, checks)
    if record.feedback is None:
        checks.count("optimizer_feedback.unchecked")
    elif feedback != record.feedback:
        checks.error(f"{where}: the optimizer receives another feedback than extra.batch.gradients."
                     f"optimizer_feedback ({_first_difference(str(feedback), record.feedback)})")
    else:
        checks.count("optimizer_feedback.checked")
    keys = [key for key in _REDUCE_KEYS if key in step_gradients.reduce or key in record.reduce]
    replayed_reduce = {key: step_gradients.reduce.get(key) for key in keys}
    recorded_reduce = {key: record.reduce.get(key) for key in keys}
    if replayed_reduce != recorded_reduce:
        checks.error(f"{where}: the replayed reduce {replayed_reduce} differs from extra.batch.gradients.reduce "
                     f"{recorded_reduce}")
    else:
        checks.count("reduce.checked")
    if system_prompt.get_value() != record.prompt_after:
        checks.error(f"{where}: the optimizer ends with another prompt than extra.prompt_after "
                     f"({_first_difference(system_prompt.get_value(), record.prompt_after)})")
    if not record.unmatched:
        replayed_prompt = [[entry["value"] for entry in entries] for entries in step_gradients.prompt]
        if replayed_prompt != record.prompt_gradients:
            checks.warn(f"{where}: the replayed prompt gradients are tied to other examples than in the run (the "
                        "token totals do not change)")

    reduce_calls = [call for call in calls if call.phase == STAGE_REDUCE]
    if compare_online and record.online_tokens is not None:
        checks.count("online_usage.rounds")
        _compare_phases(where, record.online_tokens, tokens, checks,
                        approximate={STAGE_REDUCE} if len(reduce_calls) > 1 else set())
    log.debug("%s (epoch %s, step %s, %d example(s)): input %s tokens in %d request(s) -- %s; cumulative %s", where,
              record.epoch, record.step, record.size, format_tokens(tokens["input_tokens"]), tokens["requests"],
              ", ".join(f"{phase} {format_tokens(row['input_tokens'])}" for phase, row in tokens["by_phase"].items()),
              format_tokens(tokens["cumulative_input_tokens"]))
    entry = {
        "round": record.index,
        "epoch": record.epoch,
        "step": record.step,
        "size": record.size,
        "tokens": tokens,
        "reduce_calls": [call.requests for call in reduce_calls],
        "approximate_input_tokens": sum(call.input_tokens for call in reduce_calls[1:]),
    }
    return _RoundResult(entry=entry, reduce_calls=reduce_calls,
                        optimizer_output_tokens=sum(call.output_tokens for call in calls
                                                    if call.phase == PHASE_OPTIMIZER),
                        unmatched=record.unmatched)


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #
def _check_sequence(run: RecordedRun, records: Sequence[RoundRecord], variant: Optional[str],
                    checks: _Checks) -> None:
    """Warnings about the run log itself; none changes the replay (every round starts from its own prompt)."""
    start = run.run_start
    if variant:
        try:
            expected = tgc.resolve_dataset(str(start.get("dataset")), start.get("region"), variant).task
        except (TypeError, ValueError) as error:
            checks.warn(f"run_start.dataset / region cannot be resolved ({error})")
        else:
            if expected != start.get("task"):
                checks.warn(f"run_start.task is {start.get('task')!r}, but dataset {start.get('dataset')!r} / region "
                            f"{start.get('region')!r} give {expected!r}")
    if [record.index for record in records] != list(range(len(records))):
        checks.warn("the round lines are not numbered 0, 1, 2, ...")
    baseline = start.get("baseline_instructions")
    if isinstance(baseline, str) and records[0].prompt != baseline:
        checks.warn("round 0 does not start from run_start.baseline_instructions")
    for previous, current in zip(records, records[1:]):
        if current.prompt != previous.prompt_after:
            checks.warn(f"round {current.index} does not start from the prompt_after of round {previous.index}")
    for record in records:
        if record.candidate is not None and record.candidate != record.prompt_after:
            checks.warn(f"round {record.index}: instructions[0] differs from extra.prompt_after (a run without "
                        "revert keeps every new prompt)")
    final = run.run_end.get("optimized_instructions")
    if isinstance(final, str) and final != records[-1].prompt_after:
        checks.warn("run_end.optimized_instructions differs from the prompt_after of the last round")


def _online_usage(run: RecordedRun, counter: TokenCounter, checks: _Checks) -> Optional[Dict[str, Any]]:
    """``run_end.extra.token_usage`` of a run metered with the same counter as the replay (``None`` otherwise)."""
    extra = run.run_end.get("extra") if isinstance(run.run_end.get("extra"), Mapping) else {}
    usage = extra.get(TOKEN_USAGE_KEY)
    if not isinstance(usage, Mapping):
        return None
    spec = usage.get("counter")
    try:
        recorded = canonical_counter_spec(spec) if isinstance(spec, str) and spec.strip() else None
    except TokenBudgetError:
        recorded = None
    if recorded != counter.spec:
        checks.warn(f"the run recorded its own token usage (run_end.extra.{TOKEN_USAGE_KEY}) with the counter "
                    f"{spec!r}: measure with --token_counter {spec} to compare the replay with it")
        return None
    return dict(usage)


def _setup_replay(run: RecordedRun, engine_name: str, method: Any, meter: _ReplayMeter, starting_prompt: str,
                  checks: _Checks) -> _Replay:
    """The metered :class:`ReplayEngine`, the loss of ``load_task(run_start.task)`` and the objects of the driver."""
    engine = ReplayEngine(meter, engine_name)
    meter_engine(engine, role=REPLAY_ROLE, model=engine_name,
                 template_kwargs=tgc.engine_chat_template_kwargs(engine_name), meter=meter)
    tg.set_backward_engine(engine, override=True)
    task = run.run_start["task"]
    try:
        loaded = tuple(load_task(task, evaluation_api=engine))
    except Exception as error:  # unknown task, missing data, ...
        raise MeasureError(f"load_task({task!r}) failed ({describe_error(error)}); the loss of the run is rebuilt "
                           "with TextGrad's load_task, which also loads the splits of its dataset: measure from the "
                           "project root, where the datasets are") from error
    if len(loaded) < 4:
        raise MeasureError(f"load_task({task!r}) returned {len(loaded)} values; the loss is the 4th")
    loss_fn = loaded[3]
    rebuilt = to_jsonable(tgc.describe_loss(loss_fn))
    recorded = run.run_start["config"]["loss"]
    if rebuilt != recorded:
        keys = sorted(key for key in set(rebuilt) | set(recorded) if rebuilt.get(key) != recorded.get(key))
        checks.error(f"the loss rebuilt with load_task({task!r}) differs from run_start.config.loss in "
                     f"{', '.join(keys)}: its requests are not those of the run")
    else:
        checks.count("loss.checked")
    system_prompt, model, optimizer = tgc.build_wo_revert_trainables(engine, starting_prompt)
    return _Replay(engine=engine, meter=meter, method=method, loss_fn=loss_fn,
                   roles=tgc.task_role_descriptions(loss_fn), system_prompt=system_prompt, model=model,
                   optimizer=optimizer)


@dataclass
class Measurement:
    """What :func:`measure` found: the budget, the rest of its budget file and the checks."""

    budget: TokenBudget
    details: Dict[str, Any]   # the fields of the budget file besides those of TokenBudget.to_record
    errors: List[str]         # failed checks
    warnings: List[str]

    @property
    def passed(self) -> bool:
        return not self.errors

    def describe(self) -> str:
        """One line, e.g. ``B = 12,345,678 input tokens [hf:...] -- 11 round(s), 5,830 request(s), ...``."""
        approximation = self.details.get("approximation") or {}
        approximate = ""
        if approximation.get("input_tokens"):
            approximate = (f"; approximate: {format_tokens(approximation['input_tokens'])} input tokens "
                           f"({100.0 * float(approximation.get('share') or 0.0):.2f}%, the later reduce levels)")
        checks = "checks passed" if self.passed else f"{len(self.errors)} check(s) failed"
        if self.warnings:
            checks += f", {len(self.warnings)} warning(s)"
        return (f"B = {format_tokens(self.budget.input_tokens)} input tokens [{self.budget.counter}] -- "
                f"{self.budget.source.get('num_rounds')} round(s), {self.details.get('requests')} request(s), output "
                f"{format_tokens(self.details.get('output_tokens'))} tokens{approximate}; {checks}")


def measure(path: str, counter: TokenCounter) -> Measurement:
    """Replay the run of ``path`` and count the input tokens of every request (see the module docstring).

    The failed checks are in the result (:attr:`Measurement.errors`); the
    caller decides whether its budget file is written.

    :param path: a ``<stem>_res.jsonl`` of ``evaluation/evaluation.py`` or a run log (absolute path).
    :param counter: the token counter (``token_budget.build_counter``).
    :raises MeasureError: the run cannot be replayed (pre-checks, incomplete records, ``load_task``).
    """
    started = time.time()
    run = read_recorded_run(path)
    engine_name = check_run(run)
    method, variant = load_method(run.run_start["method"])
    records = [parse_round(line, position) for position, line in enumerate(run.rounds)]
    checks = _Checks()
    _check_sequence(run, records, variant, checks)
    online_usage = _online_usage(run, counter, checks)
    baseline = run.run_start.get("baseline_instructions")
    starting_prompt = baseline if isinstance(baseline, str) else records[0].prompt
    fallbacks = counter.fallbacks

    meter = _ReplayMeter(counter)
    previous = install_meter(meter)  # StepTimer.timed sets the phases of the meter of the process
    try:
        replay = _setup_replay(run, engine_name, method, meter, starting_prompt, checks)
        results = [_replay_round(replay, record, checks, compare_online=online_usage is not None)
                   for record in tqdm(records, desc="replay", unit="round", leave=False, dynamic_ncols=True)]
    finally:
        install_meter(previous)
    snapshot = meter.snapshot()
    total = int(snapshot["input_tokens"])

    # What the replay could not rebuild exactly.
    approximated = [result for result in results if len(result.reduce_calls) > 1]
    approximate_input = sum(call.input_tokens for result in approximated for call in result.reduce_calls[1:])
    approximate_requests = sum(call.requests for result in approximated for call in result.reduce_calls[1:])
    approximate_reduce_output = sum(call.output_tokens for result in approximated
                                    for call in result.reduce_calls[:-1])
    optimizer_output = sum(result.optimizer_output_tokens for result in results)
    unmatched = sum(1 for result in results if result.unmatched)
    items: List[Dict[str, Any]] = []
    if approximated:
        items.append({"kind": "reduce_intermediate_summaries",
                      "description": APPROXIMATIONS["reduce_intermediate_summaries"],
                      "rounds": len(approximated), "requests": approximate_requests,
                      "input_tokens": approximate_input, "output_tokens": approximate_reduce_output})
    items.append({"kind": "optimizer_output", "description": APPROXIMATIONS["optimizer_output"],
                  "rounds": len(results), "requests": len(results), "input_tokens": 0,
                  "output_tokens": optimizer_output})
    if unmatched:
        items.append({"kind": "unmatched_prompt_gradients", "description": APPROXIMATIONS["unmatched_prompt_gradients"],
                      "rounds": unmatched, "requests": 0, "input_tokens": 0, "output_tokens": 0})

    # The usage of a metered run, as a whole (its rounds were compared one by one).
    online_check: Optional[Dict[str, Any]] = None
    if online_usage is not None:
        approximate_phases = {STAGE_REDUCE} if approximated else set()
        counted = _input_tokens(online_usage)
        online_check = {
            "counter": counter.spec,
            "input_tokens": {"run": counted, "replay": total, "difference": total - counted},
            "by_phase": _compare_phases("the whole run", online_usage, snapshot, checks,
                                        approximate=approximate_phases),
            "rounds_compared": checks.counts.get("online_usage.rounds", 0),
            "approximate_phases": sorted(approximate_phases),
        }
    unchecked = checks.counts.get("litellm_prompts.unchecked", 0)
    if unchecked:
        checks.warn(f"{unchecked} timed phase(s) of the rounds hold no LiteLLM prompt count (the engine of the run "
                    "is not a LiteLLM engine): their requests could not be checked")
    fallback_count = counter.fallbacks - fallbacks
    if fallback_count:
        checks.warn(f"{fallback_count} request(s) were counted with OpenAI's rule for chat messages: the chat "
                    f"template of {counter.spec} could not be applied to them")

    source = budget_source(run.run_start, run.run_log)
    run_info = run.run_start.get("run_info") if isinstance(run.run_start.get("run_info"), Mapping) else {}
    source.update({
        "result": path if run.evaluation is not None else None,
        "schema_version": run.run_start.get("schema_version"),
        "num_rounds": len(records),
        "dataset_sizes": run.run_start.get("dataset_sizes"),
        "started_at": run_info.get("started_at"),
        "finished_at": run.run_end.get("finished_at"),
        "git_commit": run_info.get("git_commit"),
        "test_score": None if run.evaluation is None else run.evaluation.get("score"),
    })
    try:
        budget = TokenBudget(input_tokens=total, counter=counter.spec, source=source)
    except TokenBudgetError as error:
        raise MeasureError(f"{path}: the replay counted no input token ({error})") from error
    details: Dict[str, Any] = {
        "output_tokens": snapshot["output_tokens"],
        "requests": snapshot["requests"],
        "by_phase": snapshot["by_phase"],
        "by_role": snapshot["by_role"],
        "approximation": {
            "input_tokens": approximate_input,
            "share": approximate_input / total if total else None,
            "requests": approximate_requests,
            "output_tokens": approximate_reduce_output + optimizer_output,
            "items": items,
        },
        "checks": {
            "passed": not checks.errors,
            "errors": list(checks.errors),
            "warnings": list(checks.warnings),
            "counts": dict(checks.counts),
            "online_usage": online_check,
        },
        "measurement": {
            "tool": MEASURE_TOOL,
            "how": ("every round replayed with the training code on an engine answering with the recorded outputs; "
                    "every request rebuilt and counted, no LLM called"),
            "input": path,
            "measured_at": now_iso(),
            "seconds": round(time.time() - started, 3),
            "engine": engine_name,
            "role": REPLAY_ROLE,
            "chat_template_kwargs": tgc.engine_chat_template_kwargs(engine_name),
            "counter_info": {**counter.describe(), "fallbacks": fallback_count},
            "rule": COUNTING_RULE,
            "textgrad_version": getattr(tg, "__version__", None),
            "run_info": collect_run_info(started),
        },
        "rounds": [result.entry for result in results],
    }
    return Measurement(budget=budget, details=details, errors=list(checks.errors), warnings=list(checks.warnings))


# --------------------------------------------------------------------------- #
# Command line (token_budget.py measure)
# --------------------------------------------------------------------------- #
def run_measure_command(args: argparse.Namespace) -> int:
    """``token_budget.py measure``: measure every input and write its budget file; returns the exit code.

    ``args``: ``paths``, ``token_counter`` (a canonical specification),
    ``output`` (a single input only), ``force``.  Every input is measured even
    when another fails; the exit code is 1 when one of them could not be
    measured or failed a check without ``--force`` (nothing is written for it).
    """
    try:
        counter = build_counter(args.token_counter)
    except (TokenBudgetError, TokenCounterError) as error:
        log.error("%s", error)
        return 1
    # TextGrad logs every call with its full texts at INFO; nothing reads them here.
    logging.getLogger(tgc.TEXTGRAD_LOGGER_NAME).setLevel(logging.WARNING)
    log.info("token counter: %s", counter.spec)
    failures = 0
    for given in args.paths:
        started = time.time()
        try:
            path = resolve_input_path(given)
            output = resolve_output_path(args.output) if args.output else budget_file_path(path)
            if os.path.normcase(os.path.abspath(output)) == os.path.normcase(path):
                raise MeasureError(f"the budget file would overwrite its input: {output}")
            log.info("measuring %s", path)
            result = measure(path, counter)
            if not result.passed and not args.force:
                raise MeasureError(f"{path}: {len(result.errors)} check(s) of the replay failed (see above); "
                                   "--force writes the budget file anyway, with the failures in its checks")
            written = save_token_budget(output, result.budget, **result.details)
        except MeasureError as error:
            failures += 1
            log.error("%s", error)
            log.error("nothing was written for %s", given)
            continue
        except Exception:  # one broken input must not stop the others
            failures += 1
            log.exception("the measurement of %s failed; nothing was written", given)
            continue
        log.info("%s", result.describe())
        if not result.passed:
            log.warning("written although %d check(s) failed (--force): see checks.errors of the budget file",
                        len(result.errors))
        log.info("budget file: %s (%s)", written, format_duration(time.time() - started))
    if len(args.paths) > 1:
        log.info("%d of %d input(s) measured", len(args.paths) - failures, len(args.paths))
    return 1 if failures else 0

