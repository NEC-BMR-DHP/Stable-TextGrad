"""Prompt optimization with DSPy COPRO on Med-EASi / MIMIC-CXR / MIMIC-III.

One script for every dataset; ``--dataset`` selects it (see ``datasets_common.py``):

``med-easi`` -> task ``Med-EASi``
    Simplify a text written by a medical professional.
``mimic-cxr`` -> task ``mimic_cxr``
    Summarize the findings section of a chest X-ray radiology report into an
    impression.
``mimic-iii`` -> task ``mimic_iii`` / ``mimic_iii_<region>``
    Summarize the findings section of a radiology report of ``--region``
    (default ``MR_abdomen``) into an impression.

The splits and starting prompts are those of the TextGrad experiments; the task
is the ``{task}`` part of the result file names. Companion to ``dspy_miprov2.py``
and ``dspy_gepa.py``; usage examples are in ``bash_scripts/run_dspy_copro.sh``
and ``bash_scripts_smoke/run_dspy_copro_smoke.sh``, which take the dataset as
their first argument (e.g. ``bash bash_scripts/run_dspy_copro.sh mimic-cxr``).

COPRO optimizes both instructions and the last output field's prefix, without
adding demonstrations. Unlike MIPROv2, it scores every candidate on the entire
dataset passed as ``trainset``. All train, validation, and test rows are used by
default. Training evaluation processes consecutive batches of 100 examples
(``--train_batch_size``), including the final partial batch. Each candidate is
ranked by its mean score over ALL training examples, not one batch; prompts are
not updated between batches. Optional ``--max_*_samples`` flags truncate splits
only for explicitly requested smaller runs. Validation checks the optimized
program, followed by final held-out test evaluation. Neither validation nor
test scores feed back into COPRO. Batching does not reduce total LM calls;
``--num_threads`` controls concurrent requests within each batch.

Every run writes its run log
``results_{task}_{model}_copro_breadth-{n}_depth-{n}_batch-{train_batch_size}[_metric-new].jsonl``
(format shared with the TextGrad scripts, see ``result_logging.py``), streamed
while the run is in progress: ``run_start``, one ``round`` per candidate
evaluation on the training set (``score`` on the 0..1 scale; ``prompt_kind``,
the output prefixes, demos and batching in ``extra``) with the evaluation of
the candidate in ``extra.batch``, one list entry per training example:
``prompt`` (the evaluated instructions) and ``rendered_prompt`` (the messages
sent to the LM, i.e. the full prompt used, output prefix included),
``split`` / ``dataset_indices``, ``inputs``, ``references``, ``responses``,
``reasonings``, ``metric_scores`` and ``mean_metric_score``
(``--log_examples none`` keeps only the prompt and the mean), ``candidates``
(the candidates COPRO keeps, sorted by score, and every instruction it
proposed), ``eval`` (the post-optimization validation check, the optional
baseline test and the final test evaluation, per example) and ``run_end``
(``optimized_instructions``, ``best_score`` = the best training score).
Every candidate evaluation is also printed.  ``--log_events all`` writes every
LM call to the event log ``<run log>_events.jsonl`` next to it (the calls made
while a round's candidate is evaluated carry its ``round``).
All scores are on the 0..1 scale (DSPy's percentages are divided by 100).
The metric is selected with ``--metric`` (``metrics_common.py``, shared with
the other experiments; ``dspy_common.build_average_metric`` / ``eval_dataset``):
``new`` (the default) is the metric of the dataset -- Med-EASi: SARI;
MIMIC-CXR: the mean of ROUGE (the mean of ROUGE-1/2/L), F1-RadGraph and
F1-CheXbert; MIMIC-III: the mean of ROUGE and F1-RadGraph -- whose models run
on ``--metric_device`` (default ``cpu``) and whose run log name ends with
``_metric-new``; ``old`` is the former mean of BLEU-1..4 / ROUGE-1/2/L.
Token budget (matched compute, ``token_budget.py``; ``--token_budget`` /
``--token_budget_from`` / ``--token_counter``): every LM call is counted in
input tokens before it is sent, cached answers included
(``dspy_common.enable_token_meter``) -- the candidate evaluations on the
training set under role ``task`` / phase ``evaluation``, the instruction
generation under ``prompt`` / ``proposal``.  The post-optimization validation
check and the test evaluations only measure the programs (they do not feed
back into COPRO): they are excluded (recorded separately, never charged nor
refused).  ``run_start.config.token_budget`` records the budget, every
``round`` its usage in ``extra.tokens`` (the usage since the previous
candidate evaluation, the instruction generation included, and the running
total) and ``run_end`` the usage of the run in ``extra.token_usage``.  With a
budget, the LM call that would exceed it is not sent and the run stops: its
``run_end`` reports the best candidate so far (best training score, its
output prefixes in ``extra.optimized_output_prefixes``) as
``optimized_instructions`` / ``best_score``.  To let COPRO use the whole
budget, raise ``--depth``.
The LM cache defaults to ``<cwd>/logs/cache_dspy``; override with
``DSPY_CACHEDIR`` / ``--cache_dir``, or disable with ``--disable_cache``.
"""

import argparse
import os
import random
import sys
import time
from contextlib import contextmanager
from functools import partial

import numpy as np


# DSPy resolves its disk-cache directory at import time.
DEFAULT_CACHE_DIR_NAME = os.path.join("logs", "cache_dspy")
CACHE_DIR_ENV_VAR = "DSPY_CACHEDIR"


def get_cache_dir(*subpaths: str, create: bool = False) -> str:
    root = os.getenv(CACHE_DIR_ENV_VAR) or os.path.join(os.getcwd(), DEFAULT_CACHE_DIR_NAME)
    path = os.path.abspath(os.path.join(root, *subpaths) if subpaths else root)
    if create:
        os.makedirs(path, exist_ok=True)
    return path


os.environ[CACHE_DIR_ENV_VAR] = get_cache_dir()
# Likewise before ``import dspy`` (which imports litellm): use litellm's bundled model cost map
# instead of fetching it at import time, which can crash the import when the fetch fails
# (see experiment_py/textgrad_common.py). LITELLM_LOCAL_MODEL_COST_MAP=False to fetch it.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import dspy
from dspy.evaluate.evaluate import Evaluate, EvaluationResult
from dspy.teleprompt import COPRO
from dspy.utils.callback import BaseCallback, with_callbacks

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for _path in (PROJECT_ROOT, SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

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
# Task definition (same starting prompts as TextGrad, MIPROv2 and GEPA)
# --------------------------------------------------------------------------- #
# Identifies this experiment in the run log (run_start.method).
METHOD_NAME = "dspy_copro"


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
    """Set COPRO's seed instructions before compiling the program."""
    if instructions:
        for predictor in program.predictors():
            predictor.signature = predictor.signature.with_instructions(instructions)
    return program


def get_instructions(program) -> str:
    return program.predictors()[0].signature.instructions


def get_all_instructions(program) -> list:
    if program is None:
        return []
    return [predictor.signature.instructions for predictor in program.predictors()]


def get_output_prefixes(program) -> list:
    """The final output-field prefix is part of the prompt optimized by COPRO."""
    if program is None:
        return []
    prefixes = []
    for predictor in program.predictors():
        last_field = list(predictor.signature.fields.values())[-1]
        prefixes.append((last_field.json_schema_extra or {}).get("prefix", ""))
    return prefixes


def get_demos(program) -> list:
    if program is None:
        return []
    return [to_serializable(demo) for demo in program.predictors()[0].demos]


# --------------------------------------------------------------------------- #
# Data (--dataset / --region / --data_dir, see dspy_common.py)
# --------------------------------------------------------------------------- #
def to_examples(pairs) -> list:
    """``(input, target)`` pairs as DSPy examples whose input is ``input_text``."""
    return [
        dspy.Example(input_text=x, text_generation=y).with_inputs("input_text")
        for x, y in pairs
    ]


def load_examples(dataset, max_train=None, max_val=None, max_test=None):
    """Train / validation / test examples of ``dataset`` (optionally truncated)."""
    print(f"data dir: {dataset.data_dir}")
    splits = load_splits(dataset, max_train=max_train, max_val=max_val, max_test=max_test)
    return tuple(to_examples(pairs) for pairs in splits)


# --------------------------------------------------------------------------- #
# Evaluation (the metric of --metric is the one of metrics_common.py:
# dspy_common.build_average_metric / eval_dataset)
# --------------------------------------------------------------------------- #

def evaluate_and_log(run: RunLog, program, dataset, *, scorer, split: str, prompt_kind: str, desc: str) -> dict:
    """Evaluate ``program`` on a held-out split and write the ``eval`` line (per-example metrics and texts).

    ``dataset`` is the list of examples; ``scorer`` the ``metrics_common.Scorer`` of ``--metric``.
    """
    scores, xs, ys, responses, reasonings = eval_dataset(program, dataset, desc=desc, scorer=scorer)
    line = log_evaluation(run, split=split, prompt_kind=prompt_kind, instructions=get_all_instructions(program),
                          score_dicts=scores, inputs=xs, references=ys, responses=responses,
                          example_fields=[{"reasoning": r} if r is not None else {} for r in reasonings])
    print(f"{desc} summary: {line['summary']}")
    return line


class BatchedTrainEvaluate(Evaluate):
    """Score a COPRO candidate on all train rows, scheduling one batch at a time.

    The outer callback reports one full candidate evaluation; nested Evaluate
    calls are marked as batches so they do not become optimization rounds.
    """

    def __init__(self, *, batch_size: int, **kwargs):
        if batch_size < 1:
            raise ValueError("Training batch size must be at least 1.")
        super().__init__(**kwargs)
        self.batch_size = batch_size

    @with_callbacks
    def __call__(self, program, metric=None, devset=None, callback_metadata=None, **kwargs):
        dataset = self.devset if devset is None else devset
        if not dataset:
            raise ValueError("COPRO training data must not be empty.")
        num_batches = (len(dataset) + self.batch_size - 1) // self.batch_size
        results = []
        for batch_index, start in enumerate(range(0, len(dataset), self.batch_size), 1):
            batch = dataset[start:start + self.batch_size]
            print(f"[COPRO train batch {batch_index}/{num_batches}] "
                  f"examples {start + 1}-{start + len(batch)} of {len(dataset)}", flush=True)
            batch_result = super().__call__(
                program,
                metric=metric,
                devset=batch,
                callback_metadata={
                    **(callback_metadata or {}),
                    "copro_train_batch": batch_index,
                },
                **kwargs,
            )
            results.extend(batch_result.results)

        # Use unrounded per-example scores, not a mean of rounded batch means:
        # the final short batch must contribute in proportion to its row count.
        score = round(100 * sum(float(row[2]) for row in results) / len(dataset), 2)
        return EvaluationResult(score=score, results=results)


@contextmanager
def copro_train_batches(batch_size: int):
    """Scope the evaluator override to this CLI's single COPRO compile call.

    COPRO constructs its module-level Evaluate directly, with no evaluator
    factory hook. Replace only that reference (not dspy.Evaluate), and always
    restore it, including when compilation fails.
    """
    copro_module = sys.modules[COPRO.__module__]
    original_evaluate = copro_module.Evaluate
    copro_module.Evaluate = partial(BatchedTrainEvaluate, batch_size=batch_size)
    try:
        yield
    finally:
        copro_module.Evaluate = original_evaluate


# --------------------------------------------------------------------------- #
# LM / cache setup
# --------------------------------------------------------------------------- #
def build_lm(args):
    """Use the same provider configuration as MIPROv2, without printing keys."""
    if args.provider == "ngs":
        ngs_api_config(args.env_file, display=False)
        provider_kwargs = {
            "api_key": os.getenv("AZURE_OPENAI_API_KEY"),
            "api_base": os.getenv("AZURE_OPENAI_API_BASE"),
            "api_version": os.getenv("AZURE_OPENAI_API_VERSION"),
        }
    elif args.provider == "litellm":
        litellm_vllm_api_config(args.env_file, display=False)
        provider_kwargs = {
            "api_key": os.getenv("LITELLM_API_KEY", "dummy"),
            "api_base": os.getenv("LITELLM_BASE_URL"),
        }
    elif args.provider == "ollama":
        ollama_api_config(args.env_file, display=False)
        provider_kwargs = {"api_key": "", "api_base": os.getenv("OLLAMA_BASE_URL")}
    else:
        raise ValueError(f"Unknown provider: {args.provider}")
    return dspy.LM(
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        num_retries=args.max_retries,
        cache=not args.disable_cache,
        **provider_kwargs,
    )


def configure_cache(cache_dir: str, enabled: bool) -> str:
    cache_dir = os.path.abspath(cache_dir)
    os.environ[CACHE_DIR_ENV_VAR] = cache_dir
    if enabled:
        os.makedirs(cache_dir, exist_ok=True)
    configure = getattr(dspy, "configure_cache", None)
    if callable(configure):
        try:
            configure(
                enable_disk_cache=enabled,
                enable_memory_cache=enabled,
                disk_cache_dir=cache_dir,
            )
        except TypeError as error:
            print(f"[warn] dspy.configure_cache failed ({error}); relying on {CACHE_DIR_ENV_VAR}")
    return cache_dir


def build_adapter(name: str):
    if name == "chat":
        return dspy.ChatAdapter()
    if name == "json":
        return dspy.JSONAdapter()
    return None


# --------------------------------------------------------------------------- #
# Prompt-optimization tracking
# --------------------------------------------------------------------------- #
class COPRORoundLogger(BaseCallback):
    """Capture each Evaluate call, including repeated instruction/prefix pairs.

    COPRO's final candidate_programs are deduplicated and score-sorted, so they
    cannot reconstruct the chronological history. Record only aggregate
    candidate evaluations, not individual training batches: one ``round`` line
    per candidate evaluation on the training set (``score`` = DSPy's percentage
    on the 0..1 scale) holding the evaluation of the candidate in
    ``extra.batch`` (``dspy_common.batch_record``): the prompt and the rendered
    prompt, the input / reference / response / reasoning / metric score of every
    training example and their ``dataset_indices``; with ``log_examples=False``
    only the prompt and the mean score.  While a candidate is evaluated, the
    lines of the run logger (the LM calls of the event log) carry the ``round``
    the evaluation is written as; the proposal calls between rounds carry none.
    With a metered run (``token_budget.MeteredRunLog``) every round also holds
    its token usage in ``extra.tokens`` (since the previous candidate
    evaluation, the instruction generation included).  Whenever a candidate
    beats the best training score so far (strictly: the first candidate of the
    best score), its instructions, score and output prefixes become what the
    run reports if it stops before its end (``dspy_common.report_instructions``).
    An evaluation interrupted by a ``BaseException`` (e.g.
    ``token_budget.TokenBudgetExceeded``) is not a round.

    :param index_map: ``id(example)`` -> ``(split, index)`` (``dspy_common.example_index_map``).
    :param baseline: ``(instructions, output prefixes)`` of the seed program; its
        evaluation is ``extra.prompt_kind: baseline``, every other one ``candidate``.
    """

    def __init__(self, run: MeteredRunLog = None, *, index_map=None, log_examples: bool = True, baseline=None):
        self.run = run
        self.index_map = index_map
        self.log_examples = log_examples
        self.baseline = baseline
        self.round_records = []
        self.instruction_candidates_log = {}
        self.best_score = None
        self.pending = {}

    def on_evaluate_start(self, call_id, instance, inputs):
        if (inputs.get("callback_metadata") or {}).get("copro_train_batch") is not None:
            return
        program = inputs["program"]
        dataset = inputs.get("devset")
        if dataset is None:
            dataset = instance.devset
        batch_size = getattr(instance, "batch_size", len(dataset))
        # Snapshot before COPRO mutates the candidate program again.
        instructions = get_all_instructions(program)
        self.pending[call_id] = {
            "instructions": instructions,
            "eval_size": len(dataset),
            "rendered_prompt": render_prompt(program),
            "extra": {
                "train_batch_size": batch_size,
                "num_batches": (len(dataset) + batch_size - 1) // batch_size,
                "output_prefixes": get_output_prefixes(program),
                "demos": get_demos(program),
            },
        }
        for idx, instruction in enumerate(instructions):
            candidates = self.instruction_candidates_log.setdefault(str(idx), [])
            if instruction not in candidates:
                candidates.append(instruction)
        if self.run is not None:
            # COPRO evaluates one candidate at a time, so this evaluation becomes the next round.
            self.run.logger.set_context(round=self.run.num_rounds + len(self.pending) - 1)

    def on_evaluate_end(self, call_id, outputs, exception=None):
        pending = self.pending.pop(call_id, None)
        if pending is None:
            return
        if self.run is not None and not self.pending:
            self.run.logger.set_context(round=None)  # the proposal calls between rounds carry no round
        if outputs is None and exception is None:
            return  # interrupted by a BaseException (e.g. the token budget): not a round
        score = None
        improved = False
        if exception is None:
            # Current DSPy returns EvaluationResult; older releases returned a float (both in percent).
            score = percent_to_unit(getattr(outputs, "score", outputs))
            if score is not None and (self.best_score is None or score > self.best_score):
                self.best_score = score
                improved = True
        trial = len(self.round_records) + 1
        prompt = (pending["instructions"], pending["extra"]["output_prefixes"])
        baseline = self.baseline is not None and prompt == self.baseline
        extra: dict = {"trial": trial, "prompt_kind": "baseline" if baseline else "candidate", **pending["extra"],
                       "total_eval_calls_so_far": trial}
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
            "best_score_so_far": self.best_score,
            "eval_type": "full_eval",
            "eval_split": "train",
            "eval_size": pending["eval_size"],
            "extra": extra,
        }
        record = self.run.log_round(**fields) if self.run is not None else {"round": trial - 1, **fields}
        self.round_records.append(record)
        if improved:
            # The best candidate so far: what a run stopped here (e.g. at its token budget) reports.
            report_instructions(self.run, pending["instructions"], score=score, split="train",
                                extra={"optimized_output_prefixes": pending["extra"]["output_prefixes"]})
        print(f"\n===== [Round {record['round']} / trial {trial}] full_eval | score: {score} "
              f"| best so far: {self.best_score} =====")
        for idx, instruction in enumerate(record["instructions"]):
            print(f"--- prompt (predictor {idx}) ---\n{instruction}")
            print(f"output prefix: {extra['output_prefixes'][idx]}")
        print("=" * 110, flush=True)


def summarize_candidate_programs(optimized) -> list:
    """COPRO attaches score-sorted candidates, but no program.score attribute (``candidates`` of the run log)."""
    return [
        {
            "id": index,
            "instructions": get_all_instructions(entry.get("program")),
            "score": percent_to_unit(entry.get("score")),
            "eval_split": "train",
            "extra": {
                "full_eval": True,
                "depth": to_serializable(entry.get("depth")),  # DSPy's zero-based depth
                "output_prefixes": get_output_prefixes(entry.get("program")),
            },
        }
        for index, entry in enumerate(getattr(optimized, "candidate_programs", None) or [])
    ]


# --------------------------------------------------------------------------- #
# CLI / main
# --------------------------------------------------------------------------- #
def parse_args():
    parser = argparse.ArgumentParser(
        description="Optimize a prompt with DSPy COPRO on Med-EASi / MIMIC-CXR / MIMIC-III."
    )
    add_dataset_arguments(parser)
    add_metric_arguments(parser)
    parser.add_argument("--max_train_samples", type=int, default=None,
                        help="Optionally limit training to the first N examples "
                             "(default: all rows; independent of batch size).")
    parser.add_argument("--max_val_samples", type=int, default=None,
                        help="Limit the post-optimization validation check (default: all rows).")
    parser.add_argument("--max_test_samples", type=int, default=None,
                        help="Limit the final test evaluation (default: all rows).")
    parser.add_argument("--train_batch_size", type=int, default=100,
                        help="Evaluate each candidate over all train rows in batches of N "
                             "(default: 100); aggregate all batches before ranking candidates.")

    parser.add_argument("--provider", default="ngs", choices=["ngs", "litellm", "ollama"])
    parser.add_argument("--model", type=str, default="azure/claude-v4.5sonnet")
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--adapter", default="chat", choices=["chat", "json", "default"])
    parser.add_argument("--disable_cache", action="store_true",
                        help="Disable the LM response cache (memory + disk).")
    parser.add_argument("--cache_dir", type=str, default=None,
                        help=f"LM cache directory (default: ${CACHE_DIR_ENV_VAR} "
                             f"or <cwd>/{DEFAULT_CACHE_DIR_NAME}).")
    parser.add_argument("--baseline_instructions", type=str, default=None,
                        help="Initial instructions (default: the dataset's starting prompt, shared with "
                             "TextGrad); pass an empty string to keep the signature's instructions.")
    parser.add_argument("--env_file", type=str, default=ENV_FILE,
                        help="Config file holding API settings for every provider.")

    parser.add_argument("--breadth", type=int, default=10,
                        help="Candidates per depth (>=2); the first depth includes the baseline.")
    parser.add_argument("--depth", type=int, default=3,
                        help="Number of prompt-refinement iterations (>=1).")
    parser.add_argument("--init_temperature", type=float, default=1.4,
                        help="Temperature for instruction generation, not task predictions.")
    parser.add_argument("--num_threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--eval_baseline", action="store_true",
                        help="Also evaluate the unoptimized program during the final test stage.")
    add_output_arguments(parser, default_output_dir="./experiment_results/dspy",
                         default_filename="results_{task}_{model}_copro_breadth-{n}_depth-{n}_batch-{n}"
                                          "[_metric-new].jsonl, {task} following --dataset / --region, "
                                          "batch = --train_batch_size, _metric-new with --metric new")
    parser.add_argument("--save_program", type=str, default=None,
                        help="Optional path to save the optimized DSPy program (json).")
    add_log_event_arguments(parser, default="none")
    add_log_example_arguments(parser)
    add_token_budget_arguments(parser)
    args = parser.parse_args()
    validate_dataset_args(parser, args)
    validate_token_budget_args(parser, args)
    if args.breadth < 2:
        parser.error("--breadth must be at least 2 (COPRO requires breadth > 1)")
    for name in ("depth", "num_threads", "train_batch_size",
                 "max_train_samples", "max_val_samples", "max_test_samples"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name} must be at least 1")
    return args


def resolve_default_output(args, task: str) -> str:
    """``--output`` or ``--output_dir`` + ``results_{task}_{model}_copro_breadth-{n}_depth-{n}_batch-{n}[_metric-new].jsonl``.

    The training batch size is part of the name (it was part of the former
    ``_rounds.jsonl`` name), so that runs with different batch sizes do not
    overwrite each other; ``--metric new`` appends ``_metric-new``
    (``metrics_common.metric_filename_suffix``), so that the runs of the two
    metrics do not either (``--metric old`` keeps the historical name).
    """
    return resolve_run_log_path(
        args.output,
        args.output_dir,
        f"results_{sanitize_for_filename(task)}_{sanitize_for_filename(args.model)}"
        f"_copro_breadth-{args.breadth}_depth-{args.depth}_batch-{args.train_batch_size}"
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

    print("--------------------------------- Setup ---------------------------------")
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

    print("--------------------------------- Load datasets ---------------------------------")
    train_set, val_set, test_set = load_examples(
        dataset,
        max_train=args.max_train_samples,
        max_val=args.max_val_samples,
        max_test=args.max_test_samples,
    )
    print("Train/Val/Test Set Lengths: ", len(train_set), len(val_set), len(test_set))
    train_batches = (len(train_set) + args.train_batch_size - 1) // args.train_batch_size
    print(f"COPRO scores every candidate on all {len(train_set)} loaded training examples "
          f"in {train_batches} batches of up to {args.train_batch_size}. "
          "Candidates are ranked after all batches; validation and test follow optimization.")

    program = set_instructions(dspy.ChainOfThought(build_signature(dataset)), args.baseline_instructions)
    baseline_instructions = get_instructions(program)
    print("Baseline instructions:\n", baseline_instructions)

    with MeteredRunLog(args.output, framework="dspy", method=METHOD_NAME, start_time=start_time,
                       run_info_extra={"dspy_version": getattr(dspy, "__version__", None)},
                       events_path=run_log_events_path(args.output, args.log_events)) as run:
        task_lm = lm_description(args.provider, args.model, args.temperature, args.max_tokens, adapter=args.adapter)
        run.start(
            args=serialize_args(args),
            baseline_instructions=baseline_instructions,
            dataset=dataset.results_fields(),
            models={"task": task_lm, "prompt": {**task_lm, "init_temperature": args.init_temperature}},
            dataset_sizes={"train": len(train_set), "val": len(val_set), "test": len(test_set)},
            config={"optimizer": "COPRO", "score_split": "train", "train_batch_size": args.train_batch_size,
                    "train_batches_per_candidate": train_batches,
                    "baseline_output_prefixes": get_output_prefixes(program),
                    "metric": scorer.describe()},
        )
        # Every LM call is charged to the token meter of the run: the candidate evaluations under "task",
        # the instruction generation under "prompt" (COPRO's prompt model).
        enable_token_meter(proposal_role="prompt")
        enable_lm_events(run, args.log_events)

        print("--------------------------------- Prompt optimization (COPRO) ---------------------------------")
        tracker = COPRORoundLogger(run, index_map=example_index_map(train=train_set),
                                   log_examples=log_examples_enabled(args),
                                   baseline=(get_all_instructions(program), get_output_prefixes(program)))
        optimizer = COPRO(
            prompt_model=lm,
            metric=build_average_metric(scorer),
            breadth=args.breadth,
            depth=args.depth,
            init_temperature=args.init_temperature,
            track_stats=True,
        )
        # Each candidate sees all training batches before COPRO compares scores.
        # Keep validation/test and per-batch scores out of candidate selection.
        callbacks = list(dspy.settings.get("callbacks", [])) + [tracker]
        with copro_train_batches(args.train_batch_size), dspy.context(callbacks=callbacks), \
                run.phase(PHASE_OPTIMIZE):
            optimized = optimizer.compile(
                program,
                trainset=train_set,
                eval_kwargs={
                    "num_threads": args.num_threads,
                    "display_progress": True,
                    "display_table": 0,
                },
            )

        optimized_instructions = get_instructions(optimized)
        optimized_output_prefixes = get_output_prefixes(optimized)
        candidates = summarize_candidate_programs(optimized)
        best_train_score = candidates[0]["score"] if candidates else None
        total_eval_calls = to_serializable(getattr(optimized, "total_calls", None))
        # Replace transient predictor object IDs with stable predictor indices.
        stats = {
            name: {str(idx): to_serializable(value) for idx, value in enumerate(getattr(optimized, name, {}).values())}
            for name in ("results_best", "results_latest")
        }
        run.log_candidates(candidates, extra={"instruction_candidates": tracker.instruction_candidates_log,
                                              "total_eval_calls": total_eval_calls, **stats})

        print(f"\nrounds recorded: {run.num_rounds} (best train score: {best_train_score})")
        print("=== Optimized Instructions ===\n", optimized_instructions)
        print("=== Optimized Output Prefixes ===\n", optimized_output_prefixes)

        if args.save_program:
            os.makedirs(os.path.dirname(args.save_program), exist_ok=True)
            optimized.save(args.save_program)
            print(f"optimized program saved to: {args.save_program}")

        # The validation check and the test evaluations measure the programs and do not feed back into
        # COPRO: not charged (excluded).
        with run.phase(PHASE_FINAL_EVAL), excluded():
            print("--------------------------------- Post-optimization validation ---------------------------------")
            evaluate_and_log(run, optimized, val_set, scorer=scorer, split="val", prompt_kind="optimized",
                             desc="Validation")

            # No test examples are evaluated until optimization and validation are complete.
            if args.eval_baseline:
                print("--------------------------------- Baseline test evaluation ---------------------------------")
                evaluate_and_log(run, program, test_set, scorer=scorer, split="test", prompt_kind="baseline",
                                 desc="Baseline test")

            print("--------------------------------- Final test evaluation ---------------------------------")
            evaluate_and_log(run, optimized, test_set, scorer=scorer, split="test", prompt_kind="optimized",
                             desc="Optimized test")

        run.finish(
            optimized_instructions=optimized_instructions,
            best_score=best_train_score,
            best_score_split="train",
            extra={"optimized_output_prefixes": optimized_output_prefixes, "optimized_demos": get_demos(optimized),
                   "total_eval_calls": total_eval_calls, "saved_program": args.save_program},
        )

    print(f"run log saved to: {args.output}")
    print(f"Process Time: {time.time() - start_time:.4f} seconds")


if __name__ == "__main__":
    main()
