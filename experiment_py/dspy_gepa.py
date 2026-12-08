"""Prompt optimization with DSPy GEPA on Med-EASi / MIMIC-CXR / MIMIC-III.

Mirrors ``dspy_miprov2.py``: same ``--dataset`` choices (see ``datasets_common.py``),
starting prompts, ChainOfThought program, data splits, metric (``--metric``,
``metrics_common.py``, shared with every experiment), providers and output
conventions:

``med-easi`` -> task ``Med-EASi``
    Simplify a text written by a medical professional.
``mimic-cxr`` -> task ``mimic_cxr``
    Summarize the findings section of a chest X-ray radiology report into an
    impression.
``mimic-iii`` -> task ``mimic_iii`` / ``mimic_iii_<region>``
    Summarize the findings section of a radiology report of ``--region``
    (default ``MR_abdomen``) into an impression.

The splits and starting prompts are those of the TextGrad experiments; the task
is the ``{task}`` part of the result file name. The reflection feedback is worded
for the selected dataset (Med-EASi's wording is unchanged).
The metric is selected with ``--metric``: ``new`` (the default) is the metric
of the dataset -- Med-EASi: SARI; MIMIC-CXR: the mean of ROUGE (the mean of
ROUGE-1/2/L), F1-RadGraph and F1-CheXbert; MIMIC-III: the mean of ROUGE and
F1-RadGraph -- whose models run on ``--metric_device`` (default ``cpu``) and
whose run log name ends with ``_metric-new``; ``old`` is the former mean of
BLEU-1..4 / ROUGE-1/2/L, with exactly the former feedback.
Usage: ``bash_scripts/run_dspy_gepa.sh`` or
``bash_scripts_smoke/run_dspy_gepa_smoke.sh``, which take the dataset as their
first argument (e.g. ``bash bash_scripts/run_dspy_gepa.sh mimic-cxr``).

Requires the project's DSPy installation (including its GEPA dependency).
GEPA optimizes instructions only; reflection uses the task LM unless overridden.
--temperature controls task generation during optimization and test evaluation
(default: 0.5). --reflection_temperature overrides it for reflection only.
Resolved temperatures are printed and stored in ``run_start.models`` of the run log.
Its budget counts optimization example evaluations, not reflection LM requests
or the separate baseline/final test evaluations. A final iteration can exceed
the requested budget.
The reflection prompt holds the whole minibatch of ``--reflection_minibatch_size``
training examples (input, reasoning, response and feedback with the reference).
When it exceeds the reflection LM's context window (e.g. 100 examples with
qwen3:32B on vLLM, 32768 tokens), GEPA would skip the iteration; instead, the
reflection is retried with the first examples of the minibatch only (a random
subset: GEPA shuffles the training set), see ``ContextFittingProposer``.  A
prompt that fits is sent unchanged.  ``extra.reflection`` of the
``candidates`` / ``run_end`` lines records how many examples every proposal used.

Every run writes its run log ``<output>.jsonl`` (format shared with the
TextGrad scripts, see ``result_logging.py``), streamed while the run is in
progress: ``run_start``, one ``round`` per optimizer evaluation (including the
seed and the reflection minibatches; ``eval_type`` ``full_eval`` /
``minibatch``, ``eval_split`` ``val`` / ``train``) with the evaluation of its
candidate in ``extra.batch``, one list entry per evaluated example: ``prompt``
(the evaluated instructions) and ``rendered_prompt`` (the messages sent to the
LM, i.e. the full prompt used), ``split`` / ``dataset_indices``, ``inputs``,
``references``, ``responses``, ``reasonings``, ``metric_scores``,
``feedbacks`` (GEPA's textual feedback, what the reflection LM reads) and
``mean_metric_score`` (``--log_examples none`` keeps only the prompt and the
mean), ``candidates`` (the accepted candidates with their lineage and
validation scores, from ``optimized.detailed_results``, plus GEPA's
statistics), ``eval`` (baseline / final test evaluations, per example) and
``run_end`` (``optimized_instructions``, ``best_score`` = the best validation
score), e.g. ``jq -c 'select(.type == "round") | .extra.batch' <output>.jsonl``.
Every evaluation is also printed.  All stored scores use the metric's 0..1
scale, not DSPy Evaluate's percentage display.  ``--log_events all`` writes
every LM call (task and reflection LM) to the event log
``<output>_events.jsonl`` next to it (the calls made while a round's candidate
is evaluated carry its ``round``).
Token budget (matched compute, ``token_budget.py``; ``--token_budget`` /
``--token_budget_from`` / ``--token_counter``): every LM call is counted in
input tokens before it is sent, cached answers included
(``dspy_common.enable_token_meter``) -- the candidate evaluations (seed,
minibatches, full validations) under role ``task`` / phase ``evaluation``, the
reflection under ``reflection`` / ``proposal`` (a reflection prompt rejected
for the context window included: it was sent).  The baseline / final test
evaluations only measure the programs: they are excluded (recorded separately,
never charged nor refused).  ``run_start.config.token_budget`` records the
budget, every ``round`` its usage in ``extra.tokens`` (the usage since the
previous evaluation, the reflection included, and the running total) and
``run_end`` the usage of the run in ``extra.token_usage``.  With a budget, the
LM call that would exceed it is not sent and the run stops: its ``run_end``
reports the best full validation so far (what GEPA would return) as
``optimized_instructions`` / ``best_score``.  GEPA's own budget
(``--auto`` / ``--max_full_evals`` / ``--max_metric_calls``) still applies: to
let GEPA use the whole token budget, raise it.
The LM cache defaults to ``<cwd>/logs/cache_dspy``; override with DSPY_CACHEDIR
or --cache_dir, or disable with --disable_cache.
"""

import argparse
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np


# DSPy resolves its disk-cache directory at import time.
DEFAULT_CACHE_DIR_NAME = os.path.join("logs", "cache_dspy")
CACHE_DIR_ENV_VAR = "DSPY_CACHEDIR"


def get_cache_dir() -> str:
    return os.path.abspath(
        os.getenv(CACHE_DIR_ENV_VAR) or os.path.join(os.getcwd(), DEFAULT_CACHE_DIR_NAME)
    )


os.environ[CACHE_DIR_ENV_VAR] = get_cache_dir()
# Likewise before ``import dspy`` (which imports litellm): use litellm's bundled model cost map
# instead of fetching it at import time, which can crash the import when the fetch fails
# (see experiment_py/textgrad_common.py). LITELLM_LOCAL_MODEL_COST_MAP=False to fetch it.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import dspy
from dspy.teleprompt import GEPA
from dspy.utils.callback import BaseCallback
from dspy.utils.exceptions import ContextWindowExceededError
# The reflection prompt of DSPy GEPA's default instruction proposer (see ContextFittingProposer).
from gepa.strategies.instruction_proposal import InstructionProposalSignature

SCRIPT_DIR = str(Path(__file__).resolve().parent)
PROJECT_ROOT = str(Path(SCRIPT_DIR).parent)
for _path in (PROJECT_ROOT, SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from api_config import litellm_vllm_api_config, ngs_api_config, ollama_api_config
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
    enable_disk_cache_closer,
    enable_lm_events,
    enable_token_meter,
    eval_dataset,
    example_index_map,
    lm_description,
    load_splits,
    log_evaluation,
    render_prompt,
    report_instructions,
    resolve_dataset,
    run_log_events_path,
    validate_dataset_args,
)
# The metric shared with the other experiments (--metric new / old).
from metrics_common import AVERAGE_KEY, METRIC_OLD, add_metric_arguments, metric_filename_suffix, scorer_from_args
# The token budget of the run (matched compute, see token_budget.py).
from token_budget import (
    ROUND_TOKENS_KEY,
    MeteredRunLog,
    add_token_budget_arguments,
    configure_token_meter,
    excluded,
    validate_token_budget_args,
)

ENV_FILE = os.path.join(PROJECT_ROOT, ".env")
# Identifies this experiment in the run log (run_start.method).
METHOD_NAME = "dspy_gepa"


# --------------------------------------------------------------------------- #
# Task / data (same definitions and splits as MIPROv2, see datasets_common.py / dspy_common.py)
# --------------------------------------------------------------------------- #
def set_seed(seed: int):
    np.random.seed(seed)
    random.seed(seed)


class TextGeneration(dspy.Signature):
    """Simplify the text written by a medical professional."""

    input_text = dspy.InputField(desc="text written by a medical professional")
    text_generation = dspy.OutputField(desc="simplified medical text")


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
    if instructions:
        for predictor in program.predictors():
            predictor.signature = predictor.signature.with_instructions(instructions)
    return program


def get_instructions(program) -> str:
    return program.predictors()[0].signature.instructions


def get_all_instructions(program) -> list:
    return [predictor.signature.instructions for predictor in program.predictors()]


def get_demos(program) -> list:
    return [
        to_serializable(demo.toDict() if hasattr(demo, "toDict") else demo)
        for demo in program.predictors()[0].demos
    ]


def to_examples(pairs) -> list:
    """``(input, target)`` pairs as DSPy examples whose input is ``input_text``."""
    return [
        dspy.Example(
            input_text=x, text_generation=y,
        ).with_inputs("input_text")
        for x, y in pairs
    ]


def load_examples(dataset, max_train=None, max_val=None, max_test=None):
    """Train / validation / test examples of ``dataset``; every split keeps at least one example."""
    print(f"data dir: {dataset.data_dir}")
    splits = load_splits(dataset, max_train=max_train, max_val=max_val, max_test=max_test)
    return tuple(to_examples(pairs) for pairs in splits)


# --------------------------------------------------------------------------- #
# Metric / evaluation (the metric of --metric is the one of metrics_common.py, the
# test evaluations use dspy_common.eval_dataset)
# --------------------------------------------------------------------------- #
# What the score is (in parentheses after it) and what it is not, in the feedback.  The texts of
# --metric old are the former ones, unchanged: the feedback is part of the reflection prompt, hence
# of the LM cache keys.
OLD_FEEDBACK_SUMMARY = "mean of seven lexical overlap metrics"
OLD_FEEDBACK_NOTE = "Lexical overlap is the optimization signal, not a guarantee of clinical correctness."
NEW_FEEDBACK_NOTE = "The score is the optimization signal, not a guarantee of clinical correctness."


def build_metric(wording, scorer):
    """GEPA's five-argument metric, worded for a dataset (``DatasetConfig.feedback``).

    The score is the ``average`` of ``scorer`` (the ``metrics_common.Scorer``
    of ``--metric``, the metric of every experiment).  The feedback says how it
    is computed (``scorer.description`` for ``--metric new``) and lists its
    values in ``scorer.metric_keys`` order: the seven BLEU / ROUGE metrics of
    ``--metric old`` -- whose feedback is exactly the former one --, e.g.
    ``rouge_1`` .. ``f1chexbert`` of ``--metric new``.  The score is the same
    at both granularities: there is only one predictor.
    Feedback uses the supplied reference, the input (the source of SARI) and
    the metric, not an additional LLM judge or any held-out test examples.
    Med-EASi's wording is unchanged.
    """
    old = scorer.metric == METRIC_OLD
    summary = OLD_FEEDBACK_SUMMARY if old else scorer.description
    note = OLD_FEEDBACK_NOTE if old else NEW_FEEDBACK_NOTE

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        reference = getattr(gold, "text_generation", "")
        response = getattr(pred, "text_generation", "")
        scores = scorer(reference, response, source=getattr(gold, "input_text", ""))
        breakdown = ", ".join(f"{name}={scores[name]:.4f}" for name in scorer.metric_keys)
        feedback = (
            f"The {wording.output_name} scored {scores[AVERAGE_KEY]:.4f} out of 1.0 "
            f"({summary}; higher is better). {breakdown}.\n"
            f"Reference {wording.example_name}:\n{reference}\n"
            f"Generated {wording.example_name}:\n{response}\n"
            "Compare the generated text with the reference and the original input. "
            f"{wording.guidance} Avoid unsupported additions. {note} "
            "Derive generalizable instructions rather than memorizing this example."
        )
        if not response or not str(response).strip():
            feedback += (
                f" The {wording.missing_output} output is missing or empty; produce a non-empty answer."
            )
        return dspy.Prediction(score=scores[AVERAGE_KEY], feedback=feedback)

    return metric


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
# LM / cache setup
# --------------------------------------------------------------------------- #
def build_lm(args):
    kwargs = {
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "num_retries": args.max_retries,
        "cache": not args.disable_cache,
    }
    # Do not print API keys from the shared configuration helpers.
    if args.provider == "ngs":
        ngs_api_config(args.env_file, display=False)
        kwargs.update(
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_base=os.getenv("AZURE_OPENAI_API_BASE"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        )
    elif args.provider == "litellm":
        litellm_vllm_api_config(args.env_file, display=False)
        kwargs.update(
            api_key=os.getenv("LITELLM_API_KEY", "dummy"),
            api_base=os.getenv("LITELLM_BASE_URL"),
        )
    elif args.provider == "ollama":
        ollama_api_config(args.env_file, display=False)
        kwargs.update(api_key="", api_base=os.getenv("OLLAMA_BASE_URL"))
    else:
        raise ValueError(f"Unknown provider: {args.provider}")
    return dspy.LM(**kwargs)


def build_reflection_lm(args, task_lm):
    overrides = {
        name: getattr(args, f"reflection_{name}")
        for name in ("provider", "model", "temperature", "max_tokens")
        if getattr(args, f"reflection_{name}") is not None
    }
    if not overrides:
        return task_lm
    reflection_args = argparse.Namespace(**{**vars(args), **overrides})
    return build_lm(reflection_args)


def configure_cache(cache_dir: str, enabled: bool) -> str:
    cache_dir = os.path.abspath(cache_dir)
    os.environ[CACHE_DIR_ENV_VAR] = cache_dir
    if enabled:
        os.makedirs(cache_dir, exist_ok=True)
    dspy.configure_cache(
        enable_disk_cache=enabled,
        enable_memory_cache=enabled,
        disk_cache_dir=cache_dir,
    )
    return cache_dir


def build_adapter(name: str):
    if name == "chat":
        return dspy.ChatAdapter()
    if name == "json":
        return dspy.JSONAdapter()
    return None


# --------------------------------------------------------------------------- #
# Reflection: GEPA's instruction proposal, fitted to the reflection LM's context window
# --------------------------------------------------------------------------- #
# Before any reflection prompt has been accepted, a rejected prompt is followed by prompts of at
# most this fraction of its length.
REFLECTION_SHRINK = 0.75
# Afterwards the limit bisects between the longest accepted and the shortest rejected prompt,
# until the accepted one is at least this fraction of the rejected one.
REFLECTION_CLOSE_ENOUGH = 0.95


class ContextFittingProposer:
    """DSPy GEPA's default instruction proposal, retried on fewer examples when its prompt is too long.

    GEPA's reflection prompt holds every example of the reflection minibatch
    (``--reflection_minibatch_size``): input, reasoning, response and the
    metric's feedback (with the reference).  With a large minibatch (e.g. 100)
    it exceeds the context window of the reflection LM (e.g. 32768 tokens for
    qwen3:32B on vLLM); GEPA then skips the iteration -- after the minibatch
    has been evaluated -- without proposing a candidate.

    This proposer renders the same prompt as DSPy GEPA's default proposer
    (GEPA's ``InstructionProposalSignature``) and calls the reflection LM the
    same way (``DspyAdapter.stripped_lm_call``), so a prompt that fits is
    exactly the same request as before (same LM cache entry).  When the LM
    rejects the prompt (``ContextWindowExceededError``), the proposal is
    retried with the first examples of the minibatch only -- GEPA shuffles the
    training set, so they are a random subset of it -- as many as fit in a
    length limit (in characters) learnt from the accepted and rejected
    prompts: ``shrink`` times the shortest rejected prompt while none has been
    accepted, then the bisection between the longest accepted and the shortest
    rejected prompt (until they are close enough).  The limit is kept for the
    following proposals, so that they rarely hit the context window again.  A
    prompt that does not fit with a single example fails as before.  The new
    candidate is still evaluated on the whole minibatch.

    ``records`` has one entry per proposal: ``round`` (the minibatch
    evaluation it reflects on), ``component``, ``examples`` (the reflective
    examples of the minibatch), ``used`` (those in the prompt; ``None`` when no
    prompt fitted), ``prompt_chars`` and ``context_overflows`` (the rejected
    prompts); :meth:`summary` is ``extra.reflection`` of the ``candidates`` and
    ``run_end`` lines.
    """

    def __init__(self, reflection_lm, run: RunLog = None, shrink: float = REFLECTION_SHRINK,
                 close_enough: float = REFLECTION_CLOSE_ENOUGH):
        self.reflection_lm = reflection_lm
        self.run = run
        self.shrink = shrink
        self.close_enough = close_enough
        self.accepted_chars = None  # longest accepted prompt (shorter than every rejected one)
        self.rejected_chars = None  # shortest rejected prompt (None: no limit)
        self.records = []

    def __call__(self, candidate, reflective_dataset, components_to_update):
        # GEPA's ProposalFn; DspyAdapter.propose_new_texts calls it with keyword arguments.
        return {name: self.propose(name, candidate[name], reflective_dataset[name])
                for name in components_to_update}

    def propose(self, name: str, instruction: str, examples: list) -> str:
        total = len(examples)
        count = self._fit(instruction, examples, total)
        overflows = 0
        while True:
            input_dict = self._input_dict(instruction, examples[:count])
            chars = self._prompt_chars(input_dict)
            try:
                new_instruction = InstructionProposalSignature.run(
                    lm=self._call_lm, input_dict=input_dict,
                )["new_instruction"]
            except ContextWindowExceededError:
                overflows += 1
                self._rejected(chars)
                if count <= 1:
                    self._record(name, total, None, chars, overflows)
                    raise
                retry = self._fit(instruction, examples, count - 1)
                print(f"[reflection] the prompt with {count}/{total} examples ({chars:,} characters) exceeds the "
                      f"context window of {self._model}; retrying with {retry} examples", flush=True)
                count = retry
                continue
            self._accepted(chars)
            self._record(name, total, count, chars, overflows)
            if count < total:
                print(f"[reflection] proposed from {count}/{total} examples of the minibatch "
                      f"({chars:,} characters, context window of {self._model})", flush=True)
            return new_instruction

    def summary(self) -> dict:
        records = self.records
        return {
            "proposals": len(records),
            "trimmed": sum(1 for record in records
                           if record["used"] is not None and record["used"] < record["examples"]),
            "failed": sum(1 for record in records if record["used"] is None),
            "context_overflows": sum(record["context_overflows"] for record in records),
            "prompt_char_limit": self._limit(),
            "accepted_chars": self.accepted_chars,
            "rejected_chars": self.rejected_chars,
            "records": records,
        }

    @property
    def _model(self) -> str:
        return getattr(self.reflection_lm, "model", None) or "the reflection LM"

    @staticmethod
    def _input_dict(instruction: str, examples: list) -> dict:
        # The input of DSPy GEPA's default proposer (DspyAdapter.propose_new_texts).
        return {"current_instruction_doc": instruction, "dataset_with_feedback": examples}

    @staticmethod
    def _prompt_chars(input_dict: dict) -> int:
        prompt = InstructionProposalSignature.prompt_renderer(input_dict)
        return len(prompt if isinstance(prompt, str) else str(prompt))

    def _rejected(self, chars: int) -> None:
        if self.rejected_chars is None or chars < self.rejected_chars:
            self.rejected_chars = chars
        if self.accepted_chars is not None and self.accepted_chars >= chars:
            self.accepted_chars = None  # the characters per token vary: approach the limit from below again

    def _accepted(self, chars: int) -> None:
        if self.rejected_chars is None or chars < self.rejected_chars:
            self.accepted_chars = max(self.accepted_chars or 0, chars)

    def _limit(self):
        """The longest prompt (characters) to send; ``None`` while no prompt has been rejected."""
        accepted, rejected = self.accepted_chars, self.rejected_chars
        if rejected is None:
            return None
        if accepted is None:
            return int(rejected * self.shrink)
        if accepted >= rejected * self.close_enough:
            return accepted
        return (accepted + rejected) // 2

    def _fit(self, instruction: str, examples: list, upper: int) -> int:
        """The most examples (at most ``upper``, at least 1) whose prompt is within :meth:`_limit`."""
        def chars(count: int) -> int:
            return self._prompt_chars(self._input_dict(instruction, examples[:count]))

        limit = self._limit()
        if limit is None or upper <= 1 or chars(upper) <= limit:
            return upper
        low, high = 1, upper - 1  # the prompt grows with the number of examples
        while low < high:
            middle = (low + high + 1) // 2
            if chars(middle) <= limit:
                low = middle
            else:
                high = middle - 1
        return low

    def _call_lm(self, prompt: str) -> str:
        # Same call as DspyAdapter.stripped_lm_call(prompt)[0]: the text of the first output.
        output = self.reflection_lm(prompt)[0]
        if isinstance(output, dict):
            if "text" not in output:
                raise KeyError("Missing 'text' field in the output from the reflection LM!")
            return output["text"]
        if not isinstance(output, str):
            raise TypeError("Unexpected output type from the reflection LM! Expected str or dict")
        return output

    def _record(self, name: str, total: int, used, chars: int, overflows: int) -> None:
        rounds = self.run.num_rounds if self.run is not None else 0
        self.records.append({
            "round": rounds - 1 if rounds else None,
            "component": name,
            "examples": total,
            "used": used,
            "prompt_chars": chars,
            "context_overflows": overflows,
        })


# --------------------------------------------------------------------------- #
# Live optimization tracking (public Evaluate callbacks, no GEPA monkeypatches)
# --------------------------------------------------------------------------- #
class GEPARoundLogger(BaseCallback):
    """Record every optimizer evaluation as a ``round`` line; track the best full validation score.

    GEPA selects batches from the original Examples. Use their identities to
    distinguish validation from training, including when both batches have the
    same size. GEPA's callback_metadata/size heuristic is ambiguous in that case.
    This callback is active only during compile, never during test evaluation.
    Every round holds the evaluation of its candidate in ``extra.batch``
    (``dspy_common.batch_record``): the prompt and the rendered prompt, the
    input / reference / response / reasoning / metric score / feedback of every
    evaluated example and their ``split`` / ``dataset_indices``; with
    ``log_examples=False`` only the prompt and the mean score.  The evaluation
    of ``baseline_instructions`` (the seed) is ``extra.prompt_kind: baseline``,
    every other one ``candidate``.  While a candidate is evaluated, the lines
    of the run logger (the LM calls of the event log) carry the ``round`` the
    evaluation is written as; the reflection calls between rounds carry none.
    With a metered run (``token_budget.MeteredRunLog``) every round also holds
    its token usage in ``extra.tokens`` (since the previous evaluation, the
    reflection included).  Whenever a full validation beats the best one so
    far (strictly: GEPA returns the first candidate of the best validation
    score), its instructions and score become what the run reports if it stops
    before its end (``dspy_common.report_instructions``).  An evaluation
    interrupted by a ``BaseException`` (e.g. ``token_budget.TokenBudgetExceeded``)
    is not a round.
    """

    def __init__(self, valset, run: MeteredRunLog = None, *, trainset=None, log_examples: bool = True,
                 baseline_instructions=None):
        self.val_example_ids = {id(example) for example in valset}
        self.val_size = len(valset)
        self.run = run
        self.index_map = example_index_map(train=trainset, val=valset)
        self.log_examples = log_examples
        self.baseline_instructions = None if baseline_instructions is None else list(baseline_instructions)
        self.round_records = []
        self.instruction_candidates_log = {}
        self.pending = {}
        self.best_val_score = None
        self.total_eval_calls = 0

    def on_evaluate_start(self, call_id, instance, inputs):
        program = inputs["program"]
        dataset = inputs.get("devset")
        if dataset is None:
            dataset = instance.devset
        example_ids = {id(example) for example in dataset}
        is_val = bool(example_ids) and example_ids.issubset(self.val_example_ids)
        full_val = is_val and len(dataset) == self.val_size and example_ids == self.val_example_ids
        instructions = get_all_instructions(program)
        self.pending[call_id] = {
            "instructions": instructions,
            "eval_type": "full_eval" if full_val else "minibatch",
            "eval_split": "val" if is_val else "train",
            "eval_size": len(dataset),
            "demos": get_demos(program),
            "rendered_prompt": render_prompt(program),
        }
        for idx, instruction in enumerate(instructions):
            candidates = self.instruction_candidates_log.setdefault(str(idx), [])
            if instruction not in candidates:
                candidates.append(instruction)
        if self.run is not None:
            # GEPA evaluates one candidate at a time, so this evaluation becomes the next round.
            self.run.logger.set_context(round=self.run.num_rounds + len(self.pending) - 1)

    def on_evaluate_end(self, call_id, outputs, exception=None):
        pending = self.pending.pop(call_id, None)
        if pending is None:
            return
        if self.run is not None and not self.pending:
            self.run.logger.set_context(round=None)  # the reflection calls between rounds carry no round
        if outputs is None and exception is None:
            return  # interrupted by a BaseException (e.g. the token budget): not a round
        score = None
        improved = False
        if exception is None:
            # Average unrounded per-example scores, not EvaluationResult.score
            # (which DSPy rounds and scales to 0..100).
            values = [float(getattr(item[2], "score", item[2])) for item in outputs.results]
            score = sum(values) / len(values) if values else None
            self.total_eval_calls += len(values)
            if pending["eval_type"] == "full_eval" and score is not None and (
                    self.best_val_score is None or score > self.best_val_score):
                self.best_val_score = score
                improved = True
        trial = len(self.round_records) + 1
        baseline = self.baseline_instructions is not None and list(pending["instructions"]) == self.baseline_instructions
        extra = {
            "trial": trial,
            "prompt_kind": "baseline" if baseline else "candidate",
            "demos": pending["demos"],
            # Completed example evaluations, not reflection requests or feedback calls.
            "total_eval_calls_so_far": self.total_eval_calls,
        }
        if exception is not None:
            extra["error"] = str(exception)
        elif outputs is not None:
            extra["batch"] = batch_record(
                getattr(outputs, "results", None), instructions=pending["instructions"],
                rendered_prompt=pending["rendered_prompt"], index_map=self.index_map, examples=self.log_examples,
            )
        tokens = None if self.run is None else self.run.next_round_tokens()
        if tokens is not None:
            extra[ROUND_TOKENS_KEY] = tokens
        fields = {
            "instructions": pending["instructions"],
            "score": score,
            "best_score_so_far": self.best_val_score,
            "eval_type": pending["eval_type"],
            "eval_split": pending["eval_split"],
            "eval_size": pending["eval_size"],
            "extra": extra,
        }
        record = self.run.log_round(**fields) if self.run is not None else {"round": trial - 1, **fields}
        self.round_records.append(record)
        if improved:
            # The candidate GEPA would return now: what a run stopped here (e.g. at its token budget) reports.
            report_instructions(self.run, pending["instructions"], score=score, split="val")
        print(f"\n===== [Round {record['round']} / trial {trial}] {record['eval_type']} ({record['eval_split']}) "
              f"| score: {score} | best val: {self.best_val_score} =====")
        for idx, instruction in enumerate(record["instructions"]):
            print(f"--- prompt (predictor {idx}) ---\n{instruction}")
        print("=" * 110, flush=True)


def summarize_candidate_programs(optimized) -> list:
    """Accepted full-validation candidates, retaining their original lineage IDs (``candidates`` of the run log)."""
    details = optimized.detailed_results
    candidates = []
    for idx, program in enumerate(details.candidates):
        candidates.append({
            "id": idx,
            "instructions": get_all_instructions(program),
            "score": float(details.val_aggregate_scores[idx]),
            "eval_split": "val",
            "extra": {
                "full_eval": True,
                "parents": details.parents[idx],
                "discovery_eval_count": details.discovery_eval_counts[idx],
                "demos": get_demos(program),
            },
        })
    return sorted(candidates, key=lambda candidate: candidate["score"], reverse=True)


# --------------------------------------------------------------------------- #
# CLI / main
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Optimize a prompt with DSPy GEPA on Med-EASi / MIMIC-CXR / MIMIC-III."
    )
    add_dataset_arguments(parser)
    add_metric_arguments(parser)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)
    parser.add_argument("--max_test_samples", type=int, default=None)

    parser.add_argument("--provider", default="ngs", choices=["ngs", "litellm", "ollama"])
    parser.add_argument("--model", default="azure/claude-v4.5sonnet")
    parser.add_argument("--temperature", type=float, default=0.5,
                        help="Task-model sampling temperature for optimization and baseline/final "
                             "evaluation (default: 0.5). Must be finite and non-negative; "
                             "additional limits depend on the provider/model.")
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--adapter", default="chat", choices=["chat", "json", "default"])
    parser.add_argument("--env_file", default=ENV_FILE,
                        help="Config file holding API settings for task and reflection providers.")
    parser.add_argument("--disable_cache", action="store_true",
                        help="Disable the LM response cache (memory + disk) for both LMs.")
    parser.add_argument("--cache_dir", default=None,
                        help=f"LM cache directory (default: ${CACHE_DIR_ENV_VAR} "
                             f"or <cwd>/{DEFAULT_CACHE_DIR_NAME}).")
    parser.add_argument("--baseline_instructions", default=None,
                        help="Initial instructions (default: the dataset's starting prompt, shared with "
                             "TextGrad); pass an empty string to keep the signature's instructions.")

    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--auto", choices=["light", "medium", "heavy"], default=None,
                        help="Preset GEPA budget (default: light if no explicit budget is given).")
    budget.add_argument("--max_full_evals", type=int, default=None,
                        help="Budget in train+val dataset passes, not an exact iteration count.")
    budget.add_argument("--max_metric_calls", type=int, default=None,
                        help="Approximate optimization example-evaluation budget; excludes test evaluation.")
    parser.add_argument("--reflection_minibatch_size", type=int, default=3,
                        help="Training examples per GEPA iteration: evaluated and shown to the reflection LM "
                             "(only the first ones when the reflection prompt exceeds the reflection LM's "
                             "context window, see ContextFittingProposer).")
    parser.add_argument("--reflection_provider", choices=["ngs", "litellm", "ollama"], default=None,
                        help="Reflection provider (default: task provider).")
    parser.add_argument("--reflection_model", default=None,
                        help="Reflection model (default: task model). A stronger model can help GEPA.")
    parser.add_argument("--reflection_temperature", type=float, default=None,
                        help="Reflection-only sampling temperature (default: inherit --temperature). "
                             "Must be finite and non-negative; 0 is a valid explicit override.")
    parser.add_argument("--reflection_max_tokens", type=int, default=None,
                        help="Reflection response limit (default: task max_tokens).")
    parser.add_argument("--candidate_selection_strategy", choices=["pareto", "current_best"],
                        default="pareto")
    parser.add_argument("--no_merge", action="store_true", help="Disable candidate merging.")
    parser.add_argument("--max_merge_invocations", type=int, default=5)
    parser.add_argument("--no_skip_perfect_score", action="store_true",
                        help="Include perfect-scoring examples in reflection.")
    parser.add_argument("--add_format_failure_as_feedback", action="store_true",
                        help="Include output-format failures in reflection feedback.")
    parser.add_argument("--num_threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gepa_log_dir", default=None,
                        help="Optional native GEPA checkpoint directory. Reusing it resumes a run; "
                             "the run log covers only this invocation.")

    parser.add_argument("--eval_baseline", action="store_true",
                        help="Also evaluate the unoptimized program on the held-out test split.")
    add_output_arguments(parser, default_output_dir="./experiment_results/dspy",
                         default_filename="results_{task}_{model}_gepa_{budget}_batch-{n}[_metric-new].jsonl, "
                                          "{task} following --dataset / --region, _metric-new with --metric new")
    parser.add_argument("--save_program", default=None,
                        help="Optional path to save the optimized DSPy program (json).")
    add_log_event_arguments(parser, default="none")
    add_log_example_arguments(parser)
    add_token_budget_arguments(parser)
    args = parser.parse_args(argv)
    validate_dataset_args(parser, args)
    validate_token_budget_args(parser, args)
    if all(getattr(args, name) is None for name in ("auto", "max_full_evals", "max_metric_calls")):
        args.auto = "light"
    for name in ("max_train_samples", "max_val_samples", "max_test_samples", "max_tokens",
                 "reflection_max_tokens", "max_full_evals", "max_metric_calls",
                 "reflection_minibatch_size", "num_threads"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name} must be at least 1")
    for name in ("max_retries", "max_merge_invocations"):
        if getattr(args, name) < 0:
            parser.error(f"--{name} must be non-negative")
    for name in ("temperature", "reflection_temperature"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error(f"--{name} must be a finite, non-negative number")
    return args


def resolve_default_output(args, task: str) -> str:
    """``--output`` or ``--output_dir`` + ``results_{task}_{model}_gepa_{budget}_batch-{n}[_metric-new].jsonl``.

    ``--metric new`` appends ``_metric-new`` (``metrics_common.metric_filename_suffix``), so that the runs of
    the two metrics do not overwrite each other (``--metric old`` keeps the historical name).
    """
    if args.auto is not None:
        budget = f"auto-{args.auto}"
    elif args.max_full_evals is not None:
        budget = f"full-evals-{args.max_full_evals}"
    else:
        budget = f"metric-calls-{args.max_metric_calls}"
    return resolve_run_log_path(
        args.output,
        args.output_dir,
        f"results_{sanitize_for_filename(task)}_{sanitize_for_filename(args.model)}"
        f"_gepa_{budget}_batch-{args.reflection_minibatch_size}{metric_filename_suffix(args.metric)}"
        f"{RUN_LOG_EXTENSION}",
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
    args.gepa_log_dir = resolve_output_path(args.gepa_log_dir)
    set_seed(args.seed)

    print("--------------------------------- Setup ---------------------------------")
    print(f"dataset : {dataset.describe()}")
    print(f"run log : {args.output}")
    # The metric (--metric / --metric_device); its models are loaded now, before any LM call.
    scorer = scorer_from_args(args, dataset)
    print(f"metric  : {scorer.summary()}")
    args.cache_dir = configure_cache(args.cache_dir or get_cache_dir(), not args.disable_cache)
    print(f"LM cache: {'disabled' if args.disable_cache else args.cache_dir}")
    # DSPy's worker threads must close their disk-cache connections ("Too many open files" otherwise).
    enable_disk_cache_closer()

    train_set, val_set, test_set = load_examples(
        dataset, args.max_train_samples, args.max_val_samples, args.max_test_samples,
    )
    print("Train/Val/Test Set Lengths:", len(train_set), len(val_set), len(test_set))
    if args.max_metric_calls is not None and args.max_metric_calls <= len(val_set):
        print("[warn] The budget only covers the seed validation; GEPA may return the baseline unchanged.")

    lm = build_lm(args)
    reflection_lm = build_reflection_lm(args, lm)
    # The token meter of the run (--token_budget / --token_budget_from / --token_counter), before the first
    # LM call: the tokenizer of its counter is loaded here (build_lm has loaded the API settings).
    configure_token_meter(args)
    # Record the resolved LM settings, including inherited reflection temperature,
    # rather than only the CLI overrides. Do not serialize credentials in LM kwargs.
    model_temperatures = {
        "task": lm.kwargs["temperature"],
        "reflection": reflection_lm.kwargs["temperature"],
    }
    adapter = build_adapter(args.adapter)
    if adapter is None:
        dspy.configure(lm=lm)
    else:
        dspy.configure(lm=lm, adapter=adapter)
    print(f"task LM: {args.provider} / {args.model} / adapter: {args.adapter} / "
          f"temperature: {model_temperatures['task']}")
    print(f"reflection LM: {args.reflection_provider or args.provider} / "
          f"{args.reflection_model or args.model} / "
          f"temperature: {model_temperatures['reflection']}")

    # GEPA copies this predictor configuration into each instruction candidate.
    # Reflection uses its own LM temperature, independently of this task setting.
    program = set_instructions(
        dspy.ChainOfThought(build_signature(dataset), temperature=args.temperature),
        args.baseline_instructions,
    )
    baseline_instructions = get_instructions(program)
    print("Baseline instructions:\n", baseline_instructions)

    with MeteredRunLog(args.output, framework="dspy", method=METHOD_NAME, start_time=start_time,
                       run_info_extra={"dspy_version": getattr(dspy, "__version__", None)},
                       events_path=run_log_events_path(args.output, args.log_events)) as run:
        run.start(
            args=serialize_args(args),
            baseline_instructions=baseline_instructions,
            dataset=dataset.results_fields(),
            models={
                "task": lm_description(args.provider, args.model, model_temperatures["task"], args.max_tokens,
                                       adapter=args.adapter),
                "reflection": lm_description(args.reflection_provider or args.provider,
                                             args.reflection_model or args.model, model_temperatures["reflection"],
                                             reflection_lm.kwargs.get("max_tokens")),
            },
            dataset_sizes={"train": len(train_set), "val": len(val_set), "test": len(test_set)},
            config={"optimizer": "GEPA", "score_split": "val",
                    "budget": {"auto": args.auto, "max_full_evals": args.max_full_evals,
                               "max_metric_calls": args.max_metric_calls},
                    "metric": scorer.describe(),
                    "reflection": {"proposer": "context_fitting", "shrink": REFLECTION_SHRINK,
                                   "close_enough": REFLECTION_CLOSE_ENOUGH}},
        )
        # Every LM call is charged to the token meter of the run: the candidate evaluations under "task",
        # the reflection under "reflection" (also when the reflection LM is the task LM itself); the
        # evaluations on val_set are filed under the split "val", the training minibatches under "train".
        enable_token_meter(proposal_role="reflection", valset=val_set)
        enable_lm_events(run, args.log_events)
        tracker = GEPARoundLogger(val_set, run, trainset=train_set, log_examples=log_examples_enabled(args),
                                  baseline_instructions=get_all_instructions(program))
        # DSPy GEPA's default reflection, retried on fewer examples when its prompt exceeds the
        # reflection LM's context window instead of skipping the iteration (see ContextFittingProposer).
        proposer = ContextFittingProposer(reflection_lm, run)

        print("--------------------------------- Prompt optimization (GEPA) ---------------------------------")
        optimizer = GEPA(
            metric=build_metric(dataset.feedback, scorer),
            auto=args.auto,
            max_full_evals=args.max_full_evals,
            max_metric_calls=args.max_metric_calls,
            reflection_lm=reflection_lm,
            reflection_minibatch_size=args.reflection_minibatch_size,
            candidate_selection_strategy=args.candidate_selection_strategy,
            skip_perfect_score=not args.no_skip_perfect_score,
            add_format_failure_as_feedback=args.add_format_failure_as_feedback,
            instruction_proposer=proposer,
            use_merge=not args.no_merge,
            max_merge_invocations=args.max_merge_invocations,
            num_threads=args.num_threads,
            failure_score=0.0,
            perfect_score=1.0,
            log_dir=args.gepa_log_dir,
            track_stats=True,
            seed=args.seed,
        )
        # Preserve any existing callbacks and scope tracking to optimization only.
        with dspy.context(callbacks=list(dspy.settings.callbacks or []) + [tracker]), run.phase(PHASE_OPTIMIZE):
            optimized = optimizer.compile(program, trainset=train_set, valset=val_set)

        details = optimized.detailed_results
        optimized_instructions = get_instructions(optimized)
        best_val_score = float(details.val_aggregate_scores[details.best_idx])
        gepa_stats = {
            "best_idx": details.best_idx,
            "total_metric_calls": details.total_metric_calls,
            "num_full_val_evals": details.num_full_val_evals,
            "log_dir": details.log_dir,
            "seed": details.seed,
        }
        reflection_stats = proposer.summary()
        run.log_candidates(summarize_candidate_programs(optimized),
                           extra={"instruction_candidates": tracker.instruction_candidates_log,
                                  "gepa_stats": gepa_stats, "reflection": reflection_stats})
        print("=== Optimized Instructions ===\n", optimized_instructions)
        print(f"rounds recorded: {run.num_rounds}; best val score: {best_val_score}")
        print(f"reflection: {reflection_stats['proposals']} proposal(s), {reflection_stats['trimmed']} from fewer "
              f"examples than the minibatch, {reflection_stats['failed']} without a fitting prompt "
              f"(context window)")

        if args.save_program:
            os.makedirs(os.path.dirname(args.save_program), exist_ok=True)
            optimized.save(args.save_program)
            print(f"optimized program saved to: {args.save_program}")

        # The test set measures the programs and takes no part in GEPA: not charged (excluded).
        with run.phase(PHASE_FINAL_EVAL), excluded():
            if args.eval_baseline:
                evaluate_and_log(run, program, test_set, scorer=scorer, split="test", prompt_kind="baseline",
                                 desc="Baseline")
            evaluate_and_log(run, optimized, test_set, scorer=scorer, split="test", prompt_kind="optimized",
                             desc="Optimized")

        run.finish(
            optimized_instructions=optimized_instructions,
            best_score=best_val_score,
            best_score_split="val",
            extra={"optimized_demos": get_demos(optimized), "gepa_stats": gepa_stats,
                   "reflection": reflection_stats, "saved_program": args.save_program},
        )

    elapsed = time.time() - start_time
    print(f"run log saved to: {args.output}")
    print(f"Process Time: {elapsed:.4f} seconds")


if __name__ == "__main__":
    main()

