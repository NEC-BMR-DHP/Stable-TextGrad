"""
Prompt optimization with DSPy MIPROv2 on Med-EASi / MIMIC-CXR / MIMIC-III.

This is the script version of ``jupyter_files/prompt_optimiza_med-easi_dspy.ipynb``,
extended to every dataset; ``--dataset`` selects it (see ``datasets_common.py``):

``med-easi`` -> task ``Med-EASi``
    Simplify a text written by a medical professional.
``mimic-cxr`` -> task ``mimic_cxr``
    Summarize the findings section of a chest X-ray radiology report into an
    impression.
``mimic-iii`` -> task ``mimic_iii`` / ``mimic_iii_<region>``
    Summarize the findings section of a radiology report of ``--region``
    (default ``MR_abdomen``) into an impression.

The splits and starting prompts are those of the TextGrad experiments; the task
is the ``{task}`` part of the result file name. Usage examples are in
``bash_scripts/run_dspy_miprov2.sh`` (and
``bash_scripts_smoke/run_dspy_miprov2_smoke.sh``), which take the dataset as
their first argument (e.g. ``bash bash_scripts/run_dspy_miprov2.sh mimic-cxr``).

NOTE: if ``--num_trials`` is too small, MIPROv2 returns the baseline
      instructions unchanged (rule of thumb: num_trials >= 3 * num_candidates).

The metric is selected with ``--metric`` (``metrics_common.py``, shared with
the other experiments; ``dspy_common.build_average_metric`` / ``eval_dataset``):
``new`` (the default) is the metric of the dataset -- Med-EASi: SARI;
MIMIC-CXR: the mean of ROUGE (the mean of ROUGE-1/2/L), F1-RadGraph and
F1-CheXbert; MIMIC-III: the mean of ROUGE and F1-RadGraph -- whose models run
on ``--metric_device`` (default ``cpu``) and whose run log name ends with
``_metric-new``; ``old`` is the former mean of BLEU-1..4 / ROUGE-1/2/L.

Every run writes its run log ``<output>.jsonl`` (format shared with the
TextGrad scripts, see ``result_logging.py``), streamed while the run is in
progress: ``run_start`` (dataset, args, models, the baseline instructions),
one ``round`` per optimization round (minibatch trial / full evaluation,
including the full evaluation of the default program; ``score`` on the 0..1
scale, ``extra.trial`` / ``prompt_kind`` / ``chosen_params`` / ``demos``) with
the evaluation of its candidate in ``extra.batch``, one list entry per
evaluated validation example: ``prompt`` (the evaluated instructions) and
``rendered_prompt`` (the messages sent to the LM, i.e. the full prompt used),
``split`` / ``dataset_indices``, ``inputs``, ``references``, ``responses``,
``reasonings``, ``metric_scores`` and ``mean_metric_score``
(``--log_examples none`` keeps only the prompt and the mean), ``candidates``
(the instructions proposed in MIPROv2 step 2 and the fully evaluated
programs), ``eval`` (the test evaluation of the optimized program, per
example) and ``run_end`` (``optimized_instructions``, ``best_score``), e.g.
``jq -c 'select(.type == "round") | .extra.batch' <output>.jsonl``.  Every
round is also printed to stdout.  ``--log_events all`` writes every LM call to
the event log ``<output>_events.jsonl`` next to it (the calls made while a
round's candidate is evaluated carry its ``round``).

Token budget (matched compute, ``token_budget.py``; ``--token_budget`` /
``--token_budget_from`` / ``--token_counter``): every LM call is counted in
input tokens before it is sent, cached answers included
(``dspy_common.enable_token_meter``) -- the candidate evaluations under role
``task`` / phase ``evaluation``, the rest of MIPROv2 (the instruction
proposals) under ``prompt`` / ``proposal``.  The test evaluation of the
optimized program only measures it: it is excluded (recorded separately, never
charged nor refused).  ``run_start.config.token_budget`` records the budget,
every ``round`` its usage in ``extra.tokens`` (the usage since the previous
candidate evaluation, the proposals included, and the running total) and
``run_end`` the usage of the run in ``extra.token_usage``.  With a budget, the
LM call that would exceed it is not sent and the run stops: its ``run_end``
reports the best full evaluation so far (what MIPROv2 would return) as
``optimized_instructions`` / ``best_score``.  To let MIPROv2 use the whole
budget, raise ``--num_trials``.

The on-disk LM cache is kept inside the project, mirroring TextGrad:
``<cwd>/logs/cache_dspy`` (instead of DSPy's default ``~/.dspy_cache``).
Override it with the ``DSPY_CACHEDIR`` env var or ``--cache_dir``, and turn
caching off entirely with ``--disable_cache``.
"""

import os
import sys
import time
import random
import inspect
import argparse
from collections import deque

import numpy as np

# --------------------------------------------------------------------------- #
# Cache location (mirrors ``stable_textgrad/cache_utils.py``)
# --------------------------------------------------------------------------- #
# DSPy stores its on-disk LM cache in the home directory by default
# (``~/.dspy_cache``).  Just like TextGrad (``<cwd>/logs/cache_textgrad``) we
# keep it inside the project so that it is easy to inspect/clear per experiment
# and easy to exclude from git.
#
# Default: ``<cwd>/logs/cache_dspy`` (scripts are launched from the project
# root, see ``bash_scripts/*.sh``).  Override with the ``DSPY_CACHEDIR`` env var
# or ``--cache_dir``.
DEFAULT_CACHE_DIR_NAME = os.path.join("logs", "cache_dspy")
CACHE_DIR_ENV_VAR = "DSPY_CACHEDIR"


def get_cache_dir(*subpaths: str, create: bool = False) -> str:
    """Return the DSPy cache directory (optionally a sub-directory of it)."""
    root = os.getenv(CACHE_DIR_ENV_VAR) or os.path.join(os.getcwd(), DEFAULT_CACHE_DIR_NAME)
    path = os.path.abspath(os.path.join(root, *subpaths) if subpaths else root)

    if create:
        os.makedirs(path, exist_ok=True)

    return path


# DSPy resolves the disk-cache directory at *import* time, so the env var has to
# be set before ``import dspy``.
os.environ[CACHE_DIR_ENV_VAR] = get_cache_dir()
# Likewise before ``import dspy`` (which imports litellm): use litellm's bundled model cost map
# instead of fetching it at import time, which can crash the import when the fetch fails
# (see experiment_py/textgrad_common.py). LITELLM_LOCAL_MODEL_COST_MAP=False to fetch it.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import dspy
from dspy.teleprompt import MIPROv2
from dspy.utils.callback import BaseCallback

# Allow importing modules that live in the project root (api_config,
# result_logging) and next to this script (dspy_common, metrics_common, token_budget).
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for _path in (PROJECT_ROOT, SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# NGS, Ollama, and vLLM credentials are configured in the project root's .env.
ENV_FILE = os.path.join(PROJECT_ROOT, ".env")

from api_config import ngs_api_config, ollama_api_config, litellm_vllm_api_config
from result_logging import (
    PHASE_FINAL_EVAL,
    PHASE_OPTIMIZE,
    RUN_LOG_EXTENSION,
    RunLog,
    add_log_event_arguments,
    add_log_example_arguments,
    add_output_arguments,
    log_examples_enabled,
    resolve_output_path,
    resolve_run_log_path,
    sanitize_for_filename,
    serialize_args,
    to_serializable,
)
from dspy_common import (
    MED_EASI,
    add_dataset_arguments,
    batch_record,
    build_average_metric,
    enable_disk_cache_closer,
    enable_lm_events,
    enable_token_meter,
    eval_dataset,
    example_index_map,
    lm_description,
    load_splits,
    log_evaluation,
    percent_to_unit,
    render_prompt,
    report_instructions,
    resolve_dataset,
    run_log_events_path,
    validate_dataset_args,
)
# The metric shared with the other experiments (--metric new / old).
from metrics_common import add_metric_arguments, metric_filename_suffix, scorer_from_args
# The token budget of the run (matched compute, see token_budget.py).
from token_budget import (
    ROUND_TOKENS_KEY,
    MeteredRunLog,
    add_token_budget_arguments,
    configure_token_meter,
    excluded,
    validate_token_budget_args,
)


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def set_seed(seed: int):
    np.random.seed(seed)
    random.seed(seed)



# --------------------------------------------------------------------------- #
# Task definition
# --------------------------------------------------------------------------- #
# The starting prompt of every dataset is the TextGrad one
# (stable_textgrad/tasks/*.py -> _task_description, see datasets_common.py).
# Identifies this experiment in the run log (run_start.method).
METHOD_NAME = "dspy_miprov2"


class TextGeneration(dspy.Signature):
    """Simplify the text written by a medical professional."""

    input_text = dspy.InputField(
        desc="text written by a medical professional",
    )
    text_generation = dspy.OutputField(
        desc="simplified medical text",
    )


def build_signature(dataset):
    """Signature for ``dataset`` (a ``datasets_common.DatasetConfig``).

    Med-EASi keeps ``TextGeneration`` unchanged, so its prompt and LM cache
    entries stay as before. The other datasets get their own field descriptions
    and instructions; the field names are shared, so the metric and the results
    schema do not depend on the dataset.
    """
    if dataset.name == MED_EASI:
        return TextGeneration
    return (
        TextGeneration
        .with_updated_fields("input_text", desc=dataset.input_desc)
        .with_updated_fields("text_generation", desc=dataset.output_desc)
        .with_instructions(dataset.starting_prompt)
    )


def set_instructions(program, instructions: str):
    """Overwrite the instructions of every predictor in the program.

    DSPy derives the baseline instructions from the Signature docstring
    (falling back to "Given the fields ..., produce the fields ...").
    MIPROv2 uses these instructions as the seed candidate, so they must be
    set *before* ``optimizer.compile``.
    """
    if not instructions:
        return program
    for predictor in program.predictors():
        predictor.signature = predictor.signature.with_instructions(instructions)
    return program


# --------------------------------------------------------------------------- #
# Data (--dataset / --region / --data_dir, see dspy_common.py)
# --------------------------------------------------------------------------- #
def to_examples(pairs) -> list:
    """``(input, target)`` pairs as dspy.Example whose input is ``input_text``."""
    return [
        dspy.Example(
            input_text=x,
            text_generation=y,
        ).with_inputs("input_text")
        for x, y in pairs
    ]


def load_examples(dataset, max_train=None, max_val=None, max_test=None):
    """Train / validation / test examples of ``dataset`` (optionally truncated)."""
    print(f"data dir: {dataset.data_dir}")
    train_pairs, val_pairs, test_pairs = load_splits(
        dataset, max_train=max_train, max_val=max_val, max_test=max_test,
    )
    return to_examples(train_pairs), to_examples(val_pairs), to_examples(test_pairs)


# --------------------------------------------------------------------------- #
# LM setup
# --------------------------------------------------------------------------- #
def build_lm(args):
    """Create a dspy.LM for the selected provider."""
    if args.provider == "ngs":
        ngs_api_config(args.env_file, display=True)
        return dspy.LM(
            model=args.model,
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_base=os.getenv("AZURE_OPENAI_API_BASE"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            num_retries=args.max_retries,
            cache=not args.disable_cache,
        )

    if args.provider == "litellm":
        litellm_vllm_api_config(args.env_file, display=True)
        return dspy.LM(
            model=args.model,
            api_key=os.getenv("LITELLM_API_KEY", "dummy"),
            api_base=os.getenv("LITELLM_BASE_URL"),
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            num_retries=args.max_retries,
            cache=not args.disable_cache,
        )

    if args.provider == "ollama":
        ollama_api_config(args.env_file, display=True)
        return dspy.LM(
            model=args.model,
            api_base=os.getenv("OLLAMA_BASE_URL"),
            api_key="",
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            num_retries=args.max_retries,
            cache=not args.disable_cache,
        )

    raise ValueError(f"Unknown provider: {args.provider}")


def configure_cache(cache_dir: str, enabled: bool) -> str:
    """Point the DSPy cache at ``cache_dir`` (TextGrad-style, project-local).

    ``dspy.LM(cache=...)`` only toggles caching per LM; the *location* of the
    on-disk cache is a global setting, hence this helper.
    """
    cache_dir = os.path.abspath(cache_dir)
    os.environ[CACHE_DIR_ENV_VAR] = cache_dir
    if enabled:
        os.makedirs(cache_dir, exist_ok=True)

    configure = getattr(dspy, "configure_cache", None)
    if not callable(configure):  # older DSPy versions: the env var is all we have
        return cache_dir

    try:
        configure(
            enable_disk_cache=enabled,
            enable_memory_cache=enabled,
            disk_cache_dir=cache_dir,
        )
    except TypeError as error:  # signature changed upstream
        print(f"[warn] dspy.configure_cache failed ({error}); relying on {CACHE_DIR_ENV_VAR}")
    return cache_dir


def build_adapter(name: str):
    if name == "chat":
        return dspy.ChatAdapter()
    if name == "json":
        return dspy.JSONAdapter()
    return None


def get_instructions(program) -> str:
    return program.predictors()[0].signature.instructions


def get_demos(program):
    if program is None:
        return []
    return [to_serializable(demo) for demo in program.predictors()[0].demos]


def get_all_instructions(program) -> list:
    """Instructions (= the prompt being optimized) of every predictor."""
    if program is None:
        return []
    return [predictor.signature.instructions for predictor in program.predictors()]


# The metric of --metric is the one of metrics_common.py:
# dspy_common.build_average_metric for MIPROv2, dspy_common.eval_dataset for the test evaluation.
def evaluate_and_log(run: RunLog, program, dataset, *, scorer, split: str, prompt_kind: str, desc: str) -> dict:
    """Evaluate ``program`` on ``dataset`` and write the ``eval`` line (per-example metrics and texts).

    ``dataset`` is the list of examples; ``scorer`` the ``metrics_common.Scorer`` of ``--metric``.
    """
    scores, xs, ys, responses, reasonings = eval_dataset(program, dataset, desc=desc, scorer=scorer)
    line = log_evaluation(run, split=split, prompt_kind=prompt_kind, instructions=get_all_instructions(program),
                          score_dicts=scores, inputs=xs, references=ys, responses=responses,
                          example_fields=[{"reasoning": r} if r is not None else {} for r in reasonings])
    print(f"{desc} summary: {line['summary']}")
    return line


# --------------------------------------------------------------------------- #
# Prompt-optimization tracking
# --------------------------------------------------------------------------- #
def _bound_arguments(method, args, kwargs) -> dict:
    """Map the (version dependent) positional args of a DSPy hook to their names."""
    try:
        bound = inspect.signature(method).bind(*args, **kwargs)
        bound.apply_defaults()
        return dict(bound.arguments)
    except (TypeError, ValueError):
        return {}


class CandidateEvaluationCollector(BaseCallback):
    """Keeps the per-example results of MIPROv2's candidate evaluations, in call order.

    MIPROv2 only keeps the score of ``eval_candidate_program``; its Evaluate
    calls carry ``callback_metadata={"metric_key": "eval_full" | "eval_minibatch"}``,
    which identifies them.  :class:`TrackedMIPROv2` consumes one entry per
    round, first in first out (the evaluation of the default program comes
    first, then one per trial / periodic full evaluation), so the n-th
    evaluation becomes round n: with a ``run``, the lines its run logger writes
    while the evaluation runs (the LM calls of the event log) carry that
    ``round``, and the entry holds the token usage since the previous
    evaluation ended (``tokens``, ``MeteredRunLog.next_round_tokens``: the
    proposals before the evaluation included).  An evaluation interrupted by a
    ``BaseException`` (e.g. ``token_budget.TokenBudgetExceeded``) is not a
    round.  Register it in ``dspy.context(callbacks=...)`` around ``compile``.
    """

    METRIC_KEYS = ("eval_full", "eval_minibatch")

    def __init__(self, run: MeteredRunLog = None):
        self.run = run
        self.pending = {}
        self.queue = deque()
        self.num_started = 0

    def on_evaluate_start(self, call_id, instance, inputs):
        if (inputs.get("callback_metadata") or {}).get("metric_key") not in self.METRIC_KEYS:
            return
        # Snapshot of the full prompt before MIPROv2 changes the candidate program again.
        self.pending[call_id] = {"rendered_prompt": render_prompt(inputs["program"])}
        if self.run is not None:
            self.run.logger.set_context(round=self.num_started)
        self.num_started += 1

    def on_evaluate_end(self, call_id, outputs, exception=None):
        entry = self.pending.pop(call_id, None)
        if entry is None:
            return
        if self.run is not None and not self.pending:
            self.run.logger.set_context(round=None)  # the LM calls between evaluations carry no round
        if outputs is None and exception is None:
            return  # interrupted by a BaseException (e.g. the token budget): no round
        entry["results"] = [] if outputs is None else list(getattr(outputs, "results", None) or [])
        if exception is not None:
            entry["error"] = str(exception)
        if self.run is not None:
            entry["tokens"] = self.run.next_round_tokens()
        self.queue.append(entry)

    def pop(self):
        """The oldest evaluation not yet written, ``None`` when there is none."""
        return self.queue.popleft() if self.queue else None


class TrackedMIPROv2(MIPROv2):
    """MIPROv2 that prints every optimization round and writes it to the run log.

    One ``round`` line per trial (minibatch or full evaluation) and per periodic
    full evaluation, plus the full evaluation of the default program MIPROv2
    starts with (``extra.trial`` 1, ``extra.default_program``,
    ``extra.prompt_kind: baseline``; written together with the first trial, or
    by :meth:`finalize` after ``compile``).  ``score`` / ``best_score_so_far``
    are MIPROv2's own percentages on the 0..1 scale; ``best_score_so_far`` is
    the best *full* evaluation so far.  With a ``collector``
    (:class:`CandidateEvaluationCollector`) every round holds the evaluation of
    its candidate in ``extra.batch`` (``dspy_common.batch_record``): the prompt
    and the rendered prompt, the input / reference / response / reasoning /
    metric score of every evaluated validation example and their
    ``dataset_indices``; with ``log_examples=False`` only the prompt and the
    mean score.  With a metered run (``token_budget.MeteredRunLog``) every round
    also holds its token usage in ``extra.tokens``.  Whenever a full
    evaluation beats the best one so far (strictly, as MIPROv2 compares them),
    its instructions and score become what the run reports if it stops before
    its end (``dspy_common.report_instructions``): the program MIPROv2 would
    return at that point.
    """

    def __init__(self, *args, run: MeteredRunLog = None, collector: CandidateEvaluationCollector = None,
                 index_map=None, log_examples: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.run = run
        self.collector = collector
        self.index_map = index_map
        self.log_examples = log_examples
        self.instruction_candidates_log = {}
        self.round_records = []
        self._default_logged = False
        self._best_full_score = None  # the best full evaluation so far (0..1), see _record_round

    # -- bookkeeping -------------------------------------------------------- #
    def _record_round(self, trial_num, eval_type, score, best_score, batch_size,
                      chosen_params, program, total_eval_calls, default_program=False):
        instructions = get_all_instructions(program)
        extra = {
            "trial": trial_num,
            "prompt_kind": "baseline" if default_program else "candidate",
            "chosen_params": [str(p) for p in (chosen_params or [])],
            "demos": get_demos(program),
            "total_eval_calls_so_far": to_serializable(total_eval_calls),
        }
        if default_program:
            extra["default_program"] = True
        extra.update(self._candidate_evaluation(instructions))
        fields = {
            "instructions": instructions,
            "score": percent_to_unit(score),
            "best_score_so_far": percent_to_unit(best_score),
            "eval_type": eval_type,
            "eval_split": "val",
            "eval_size": to_serializable(batch_size),
            "extra": extra,
        }
        if self.run is not None:
            record = self.run.log_round(**fields)
        else:
            record = {"round": len(self.round_records), **fields}
        self.round_records.append(record)
        # MIPROv2 returns the best full evaluation (the default program's, unless a later one beats it):
        # that is what a run stopped now (e.g. at its token budget) reports.
        if eval_type == "full_eval" and fields["score"] is not None and (
                self._best_full_score is None or fields["score"] > self._best_full_score):
            self._best_full_score = fields["score"]
            report_instructions(self.run, instructions, score=fields["score"], split="val")

        print(f"\n===== [Round {record['round']} / trial {trial_num}] {eval_type} | score: {record['score']} "
              f"| best so far: {record['best_score_so_far']} =====")
        if extra["chosen_params"]:
            print(f"chosen params: {extra['chosen_params']}")
        for idx, instruction in enumerate(record["instructions"]):
            print(f"--- prompt (predictor {idx}) ---\n{instruction}")
        print("=" * 110, flush=True)

    def _candidate_evaluation(self, instructions) -> dict:
        """The ``extra`` fields of a round from the evaluation the collector saw for it (first in, first out).

        ``batch`` (``dspy_common.batch_record``), or ``error`` when the
        evaluation failed, and ``tokens`` (its token usage, with a metered
        run); nothing without a collector.
        """
        entry = self.collector.pop() if self.collector is not None else None
        if entry is None:
            return {}
        if "error" in entry:
            fields = {"error": entry["error"]}
        else:
            fields = {"batch": batch_record(entry["results"], instructions=instructions,
                                            rendered_prompt=entry.get("rendered_prompt"), index_map=self.index_map,
                                            examples=self.log_examples)}
        if entry.get("tokens") is not None:
            fields[ROUND_TOKENS_KEY] = entry["tokens"]
        return fields

    def _log_default_program(self, trial_logs) -> None:
        """The round of the full evaluation of the default program (``trial_logs[1]``), written once."""
        if self._default_logged:
            return
        log = (trial_logs or {}).get(1) or {}
        if "full_eval_score" not in log:
            return
        self._default_logged = True
        self._record_round(
            trial_num=1,
            eval_type="full_eval",
            score=log.get("full_eval_score"),
            best_score=log.get("full_eval_score"),
            batch_size=log.get("total_eval_calls_so_far"),  # = len(valset) at that point
            chosen_params=None,
            program=log.get("full_eval_program"),
            total_eval_calls=log.get("total_eval_calls_so_far"),
            default_program=True,
        )

    def finalize(self, optimized) -> None:
        """After ``compile``: write the default program's round if no trial did (e.g. no trial ran)."""
        self._log_default_program(getattr(optimized, "trial_logs", None))

    # -- STEP 2: proposed instruction candidates ---------------------------- #
    def _propose_instructions(self, *args, **kwargs):
        candidates = super()._propose_instructions(*args, **kwargs)
        self.instruction_candidates_log = {
            str(pred_idx): [str(instruction) for instruction in instructions]
            for pred_idx, instructions in candidates.items()
        }
        print("\n===== Proposed instruction candidates (MIPROv2 step 2) =====")
        for pred_idx, instructions in self.instruction_candidates_log.items():
            for cand_idx, instruction in enumerate(instructions):
                print(f"[predictor {pred_idx}] candidate {cand_idx}:\n{instruction}\n")
        print("=" * 110, flush=True)
        return candidates

    # -- STEP 3: one record per trial --------------------------------------- #
    def _log_minibatch_eval(self, *args, **kwargs):
        parent = super()._log_minibatch_eval
        parent(*args, **kwargs)
        params = _bound_arguments(parent, args, kwargs)
        self._log_default_program(params.get("trial_logs"))
        self._record_round(
            trial_num=params.get("trial_num"),
            eval_type="minibatch",
            score=params.get("score"),
            best_score=params.get("best_score"),
            batch_size=params.get("batch_size"),
            chosen_params=params.get("chosen_params"),
            program=params.get("candidate_program"),
            total_eval_calls=params.get("total_eval_calls"),
        )

    def _log_normal_eval(self, *args, **kwargs):
        parent = super()._log_normal_eval
        parent(*args, **kwargs)
        params = _bound_arguments(parent, args, kwargs)
        self._log_default_program(params.get("trial_logs"))
        self._record_round(
            trial_num=params.get("trial_num"),
            eval_type="full_eval",
            score=params.get("score"),
            best_score=params.get("best_score"),
            batch_size=params.get("batch_size"),
            chosen_params=params.get("chosen_params"),
            program=params.get("candidate_program"),
            total_eval_calls=params.get("total_eval_calls"),
        )

    def _perform_full_evaluation(self, *args, **kwargs):
        parent = super()._perform_full_evaluation
        params = _bound_arguments(parent, args, kwargs)
        best_score, best_program, total_eval_calls = parent(*args, **kwargs)

        trial_logs = params.get("trial_logs") or {}
        self._log_default_program(trial_logs)
        trial_num = params.get("trial_num")
        log = trial_logs.get(trial_num + 1, {}) if isinstance(trial_num, int) else {}
        valset = params.get("valset") or []
        self._record_round(
            trial_num=(trial_num + 1) if isinstance(trial_num, int) else None,
            eval_type="full_eval",
            score=log.get("full_eval_score"),
            best_score=best_score,
            batch_size=len(valset),
            chosen_params=None,
            program=log.get("full_eval_program"),
            total_eval_calls=log.get("total_eval_calls_so_far", total_eval_calls),
        )
        return best_score, best_program, total_eval_calls


def summarize_candidate_programs(optimized) -> list:
    """Full-eval candidate programs sorted by score (attached by MIPROv2), as ``candidates`` of the run log."""
    return [
        {
            "id": index,
            "instructions": get_all_instructions(entry.get("program")),
            "score": percent_to_unit(entry.get("score")),
            "eval_split": "val",
            "extra": {"full_eval": to_serializable(entry.get("full_eval")), "demos": get_demos(entry.get("program"))},
        }
        for index, entry in enumerate(getattr(optimized, "candidate_programs", None) or [])
    ]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args():
    parser = argparse.ArgumentParser(
        description="Optimize a prompt with DSPy MIPROv2 on Med-EASi / MIMIC-CXR / MIMIC-III."
    )
    # data (--dataset / --region / --data_dir) and metric (--metric / --metric_device)
    add_dataset_arguments(parser)
    add_metric_arguments(parser)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)
    parser.add_argument("--max_test_samples", type=int, default=None)

    # model / provider
    parser.add_argument("--provider", type=str, default="ngs", choices=["ngs", "litellm", "ollama"])
    parser.add_argument("--model", type=str, default="azure/claude-v4.5sonnet")
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--adapter", type=str, default="chat", choices=["chat", "json", "default"])
    parser.add_argument("--disable_cache", action="store_true",
                        help="Disable the LM response cache (memory + disk).")
    parser.add_argument("--cache_dir", type=str, default=None,
                        help="Directory of the on-disk LM cache "
                             f"(default: ${CACHE_DIR_ENV_VAR} or <cwd>/{DEFAULT_CACHE_DIR_NAME}, "
                             "mirroring TextGrad's logs/cache_textgrad).")

    # starting prompt (kept identical to the TextGrad experiments by default)
    parser.add_argument("--baseline_instructions", type=str, default=None,
                        help="Initial instructions given to the predictor (default: the dataset's "
                             "starting prompt, shared with TextGrad). Pass an empty string to keep "
                             "the signature's instructions.")

    # env file (shared by every provider)
    parser.add_argument("--env_file", type=str, default=ENV_FILE,
                        help="Config file holding the API settings for every provider.")

    # MIPROv2
    parser.add_argument("--num_candidates", type=int, default=10)
    parser.add_argument("--num_trials", type=int, default=30)
    parser.add_argument("--minibatch_size", type=int, default=32)
    parser.add_argument("--minibatch_full_eval_steps", type=int, default=10)
    parser.add_argument("--no_minibatch", action="store_true")
    parser.add_argument("--max_bootstrapped_demos", type=int, default=0)
    parser.add_argument("--max_labeled_demos", type=int, default=0)
    parser.add_argument("--num_threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)

    # output
    parser.add_argument("--eval_baseline", action="store_true",
                        help="Evaluate the unoptimized program on the test set as well.")
    add_output_arguments(parser, default_output_dir="./experiment_results/dspy",
                         default_filename="results_{task}_{model}_miprov2_trials-{n}_batch-{n}[_metric-new].jsonl, "
                                          "{task} following --dataset / --region, _metric-new with --metric new")
    parser.add_argument("--save_program", type=str, default=None,
                        help="Optional path to save the optimized DSPy program (json).")
    add_log_event_arguments(parser, default="none")
    add_log_example_arguments(parser)
    add_token_budget_arguments(parser)
    args = parser.parse_args()
    validate_dataset_args(parser, args)
    validate_token_budget_args(parser, args)
    return args


def resolve_default_output(args, task: str) -> str:
    """``--output`` or ``--output_dir`` + ``results_{task}_{model}_miprov2_trials-{n}_batch-{n}[_metric-new].jsonl``.

    ``--metric new`` appends ``_metric-new`` (``metrics_common.metric_filename_suffix``), so that the runs of
    the two metrics do not overwrite each other (``--metric old`` keeps the historical name).
    """
    return resolve_run_log_path(
        args.output,
        args.output_dir,
        f"results_{sanitize_for_filename(task)}_{sanitize_for_filename(args.model)}"
        f"_miprov2_trials-{args.num_trials}_batch-{args.minibatch_size}"
        f"{metric_filename_suffix(args.metric)}{RUN_LOG_EXTENSION}",
    )


def main():
    args = parse_args()
    start_time = time.time()

    # The dataset names the result files; resolving it first also fails fast on a missing data dir.
    dataset = resolve_dataset(args.dataset, args.region, args.data_dir)
    args.region, args.data_dir = dataset.region, dataset.data_dir
    if args.baseline_instructions is None:
        args.baseline_instructions = dataset.starting_prompt

    args.output = resolve_default_output(args, dataset.task)
    args.save_program = resolve_output_path(args.save_program)
    args.env_file = resolve_output_path(args.env_file)

    print("--------------------------------- Setup ----------------------------------------------------------")
    print(f"dataset : {dataset.describe()}")
    print(f"run log : {args.output}")
    # The metric (--metric / --metric_device); its models are loaded now, before any LM call.
    scorer = scorer_from_args(args, dataset)
    print(f"metric  : {scorer.summary()}")
    set_seed(args.seed)

    args.cache_dir = configure_cache(args.cache_dir or get_cache_dir(),
                                     enabled=not args.disable_cache)
    print(f"LM cache: {'disabled' if args.disable_cache else args.cache_dir}")
    # DSPy's worker threads must close their disk-cache connections ("Too many open files" otherwise).
    enable_disk_cache_closer()

    lm = build_lm(args)
    # The token meter of the run (--token_budget / --token_budget_from / --token_counter), before the first
    # LM call: the tokenizer of its counter is loaded here (build_lm has loaded the API settings).
    configure_token_meter(args)
    adapter = build_adapter(args.adapter)
    if adapter is None:
        dspy.configure(lm=lm)
    else:
        dspy.configure(lm=lm, adapter=adapter)

    print(f"provider: {args.provider} / model: {args.model} / adapter: {args.adapter}")

    print("--------------------------------- Load datasets ----------------------------------------------------------")
    train_set, val_set, test_set = load_examples(
        dataset,
        max_train=args.max_train_samples,
        max_val=args.max_val_samples,
        max_test=args.max_test_samples,
    )
    print("Train/Val/Test Set Lengths: ", len(train_set), len(val_set), len(test_set))

    program = dspy.ChainOfThought(build_signature(dataset))
    program = set_instructions(program, args.baseline_instructions)
    baseline_instructions = get_instructions(program)
    print("Baseline instructions:\n", baseline_instructions)

    with MeteredRunLog(args.output, framework="dspy", method=METHOD_NAME, start_time=start_time,
                       run_info_extra={"dspy_version": getattr(dspy, "__version__", None)},
                       events_path=run_log_events_path(args.output, args.log_events)) as run:
        run.start(
            args=serialize_args(args),
            baseline_instructions=baseline_instructions,
            dataset=dataset.results_fields(),
            models={"task": lm_description(args.provider, args.model, args.temperature, args.max_tokens,
                                           adapter=args.adapter)},
            dataset_sizes={"train": len(train_set), "val": len(val_set), "test": len(test_set)},
            config={"optimizer": "MIPROv2", "minibatch": not args.no_minibatch, "score_split": "val",
                    "prompt_model": "task", "metric": scorer.describe()},
        )
        # Every LM call is charged to the token meter of the run: the candidate evaluations under "task",
        # the instruction proposals under "prompt" (the task LM is also MIPROv2's prompt model); the
        # evaluations on val_set are filed under the split "val".
        enable_token_meter(proposal_role="prompt", valset=val_set)
        enable_lm_events(run, args.log_events)

        # if args.eval_baseline:
        #     print("--------------------------------- Baseline (zero-shot) evaluation ----------------------------------------------------------")
        #     with run.phase(PHASE_FINAL_EVAL):
        #         evaluate_and_log(run, program, test_set, scorer=scorer, split="test", prompt_kind="baseline",
        #                          desc="Baseline")

        print("--------------------------------- Prompt optimization (MIPROv2) ----------------------------------------------------------")
        collector = CandidateEvaluationCollector(run=run)
        optimizer = TrackedMIPROv2(
            metric=build_average_metric(scorer),
            auto=None,               # manual mode
            num_candidates=args.num_candidates,
            max_bootstrapped_demos=args.max_bootstrapped_demos,
            max_labeled_demos=args.max_labeled_demos,
            num_threads=args.num_threads,
            seed=args.seed,
            track_stats=True,        # keeps trial_logs / candidate_programs on the program
            run=run,
            collector=collector,
            index_map=example_index_map(train=train_set, val=val_set),
            log_examples=log_examples_enabled(args),
        )

        # The collector sees the candidate evaluations of compile only (not the final test evaluation).
        callbacks = list(dspy.settings.get("callbacks", None) or []) + [collector]
        with dspy.context(callbacks=callbacks), run.phase(PHASE_OPTIMIZE):
            optimized = optimizer.compile(
                program,
                trainset=train_set,
                valset=val_set,
                minibatch=not args.no_minibatch,
                minibatch_size=args.minibatch_size,
                minibatch_full_eval_steps=args.minibatch_full_eval_steps,
                num_trials=args.num_trials,
                requires_permission_to_run=False,
            )
            optimizer.finalize(optimized)

        optimized_instructions = get_instructions(optimized)
        optimized_demos = get_demos(optimized)
        best_val_score = percent_to_unit(getattr(optimized, "score", None))
        run.log_candidates(summarize_candidate_programs(optimized),
                           extra={"instruction_candidates": optimizer.instruction_candidates_log})

        print(f"\nrounds recorded: {run.num_rounds} (best val score: {best_val_score})")
        print("=== Optimized Instructions ===")
        print(optimized_instructions)
        print("=== Optimized Demos ===")
        print(optimized_demos)

        if args.save_program:
            os.makedirs(os.path.dirname(os.path.abspath(args.save_program)), exist_ok=True)
            optimized.save(args.save_program)
            print(f"optimized program saved to: {args.save_program}")

        print("--------------------------------- Optimized evaluation ----------------------------------------------------------")
        # The test set measures the optimized program and takes no part in MIPROv2: not charged (excluded).
        with run.phase(PHASE_FINAL_EVAL), excluded():
            evaluate_and_log(run, optimized, test_set, scorer=scorer, split="test", prompt_kind="optimized",
                             desc="Optimized")

        run.finish(
            optimized_instructions=optimized_instructions,
            best_score=best_val_score,
            best_score_split="val",
            extra={"optimized_demos": optimized_demos, "saved_program": args.save_program},
        )

    print(f"run log saved to: {args.output}")
    print(f"Process Time: {time.time() - start_time:.4f} seconds")


if __name__ == "__main__":
    main()

