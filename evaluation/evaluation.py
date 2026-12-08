r"""Final evaluation of an optimized prompt on the test split -- without TextGrad or DSPy.

One call evaluates one run log (``<output>.jsonl``) of an experiment script
(``experiment_py/*.py``; DSPy and TextGrad alike, see
``result_logging.py``):

1. The prompt is ``run_end.optimized_instructions``.  A run log without a
   ``run_end`` line (the run is still going on, or was killed), of a run that
   did not finish (``run_end.status`` other than ``finished`` or
   ``budget_exceeded`` -- a run stopped by its token budget, see
   ``experiment_py/token_budget.py``, is evaluated with the prompt it reported
   when it stopped) or without that prompt is an error, as is a results file
   of the former format (``.json``).
2. The inputs are the first ``run_start.dataset_sizes.test`` examples of the
   test split of ``run_start.dataset`` (and ``region``), i.e. the test examples
   of the run itself.  The splits are those of the experiments
   (``dspy_common.load_splits``, which only needs pandas; DSPy is not imported).
3. Every input is sent to the LLM as the user message, with the prompt as the
   system message -- nothing else, whatever the method -- through one of the
   APIs configured in ``.env`` (see ``api_config.py``; the clients are those of
   ``llm_client.py``, shared with the LLM-as-a-judge of
   ``experiment_py/textgrad_vanilla_w-revert-judge.py``):

   ``litellm``
       vLLM behind LiteLLM (OpenAI-compatible): ``LITELLM_BASE_URL`` /
       ``LITELLM_API_KEY``.  ``chat_template_kwargs.enable_thinking`` is set to
       ``false`` as in TextGrad's LiteLLM engine, and the LiteLLM host is put
       on ``NO_PROXY`` (``LITELLM_BYPASS_PROXY=0`` keeps the proxy).
   ``ngs``
       NGS API (Azure OpenAI-compatible; the model is the deployment):
       ``AZURE_OPENAI_API_BASE`` / ``AZURE_OPENAI_API_KEY`` /
       ``AZURE_OPENAI_API_VERSION``.  The requests are spaced by
       ``--min_interval`` (default 1 s).
   ``ollama``
       Ollama (OpenAI-compatible): ``OLLAMA_BASE_URL``.
   ``bedrock``
       AWS Bedrock (Converse API, needs ``boto3``): ``AWS_ACCESS_KEY_ID`` /
       ``AWS_SECRET_ACCESS_KEY`` [/ ``AWS_SESSION_TOKEN``] / ``region_name`` /
       ``service_name``.

   The LLM and the temperature default to those the prompt was optimized for,
   from ``run_start.models``: ``test`` (two-engine TextGrad scripts), else
   ``evaluation`` (single-engine TextGrad scripts), else ``task`` (DSPy).  The
   provider and the model name the API expects come from the name: TextGrad
   engine names (``async-litellm-vllm-<model>``, ``litellm-vllm-<model>``,
   ``azure-<model>``, ``ollama-<model>``, ``bedrock-<model>``) and LiteLLM
   model names of the DSPy scripts (``openai/<model>``, ``azure/<model>``,
   ``ollama_chat/<model>``, ...; the ``provider`` recorded with them wins).
   ``--provider`` / ``--model`` / ``--temperature`` override them;
   ``--max_tokens`` (default 2000) is the same for every run log.  Transient
   errors (connection, timeout, 429, 5xx) are retried ``--max_retries``
   times; a request that still fails stops the evaluation and nothing is
   written.  API keys are neither printed nor written.
4. Every response is scored against the reference of its example (see
   ``evaluation/eval_metrics.py``).  Whatever the dataset, with Hugging Face
   ``evaluate``: BLEU (``bleu``: 13a tokenizer, no smoothing) -- the sentence
   BLEU and the individual n-gram BLEU-1..4 of every example, and the corpus
   BLEU of all the examples (``bleu_corpus``) --, ROUGE-1 / ROUGE-2 / ROUGE-L
   (``rouge``: F-measure, Porter stemmer) and ``average``, the mean of
   BLEU-1..4 and ROUGE-1/2/L.  ``average_nltk`` is that mean computed as in
   the experiments (NLTK ``sentence_bleu`` on whitespace tokens with smoothing
   method 1; ``compute_scores`` of the DSPy scripts, ``stable_textgrad/tasks/*.py``),
   i.e. the metric the prompt was optimized for, comparable with the scores of
   the run log.  Plus the metrics of the dataset (``--metrics auto``): METEOR
   (``evaluate``'s ``meteor``, NLTK's ``meteor_score``; per example) for every
   dataset, and

   ``med-easi``
       SARI (``evaluate``'s ``sari``, the input being the source) and
       BERTScore (``evaluate``'s ``bertscore``: ``roberta-large``, bert-score's
       default).
   ``mimic-cxr``
       BERTScore (``evaluate``'s ``bertscore`` as in RadSum23:
       ``distilbert-base-uncased``, 5 layers, rescaled with the baseline),
       F1-CheXbert (``f1chexbert``: micro F1 of the 5 observations, over all
       the examples together) and F1-RadGraph (as for mimic-iii).
   ``mimic-iii``
       BERTScore (as for mimic-cxr) and F1-RadGraph (``radgraph``,
       ``model_type="radgraph"``; ``f1radgraph`` is the partial reward).

   ``--metrics lexical`` keeps BLEU / ROUGE only.  The ``evaluate`` modules and
   the models (from the Hugging Face Hub) are loaded before the first request,
   so a missing package (see ``requirements.txt``) or model stops the
   evaluation before anything is sent; BERTScore / F1-CheXbert / F1-RadGraph run on
   ``--metric_device`` (default ``cpu``: vLLM keeps most of the GPU memory).
   A metric of the dataset that fails while scoring is left out: the result is
   written all the same (the responses are kept), with the error in
   ``metric_errors`` and ``status`` ``incomplete``, and the exit code is 1.
   Every value is on the 0..1 scale (SARI is divided by 100; rescaled
   BERTScores can be negative).
5. The result is written to ``evaluation/results/<directory of the run log
   relative to experiment_results/>/<run log stem>_res.jsonl`` (``--output``
   overrides it): every line of the run log, unchanged, plus a last line
   ``{"type": "evaluation_res", ...}`` with the ``prompt``, the ``model``
   (provider, name, temperature, max_tokens, ...), ``metrics`` (the metric
   groups), ``metric_config`` (how each metric is computed, with the versions
   of the packages), ``metric_errors``, ``n``, ``summary`` (the mean of every
   metric of the examples, plus ``bleu_corpus`` / ``sari`` / ``f1chexbert*``
   computed over all the examples), ``score`` (= ``summary.average``) and
   ``examples`` (``index`` -- the position in the test split --, ``input``,
   ``reference``, ``response``, ``finish_reason``, ``score`` (= its
   ``average``) and ``metrics`` (every metric of the example)).

Example (from the project root)::

    python evaluation/evaluation.py --run_log experiment_results/smoke/med-easi/medgemma-27b-text-it/temperature-0.1/batch-10_seed-42/textgrad_smooth_wo-revert/results_Med-EASi_proposal_async-litellm-vllm-medgemma-27b-text-it_epoch-1_batch-10_without_eval.jsonl

evaluates its prompt with ``medgemma-27b-text-it`` through LiteLLM at
temperature 0.1 (``run_start.models.evaluation``) on the first 4 test examples
(``run_start.dataset_sizes.test``) and writes
``evaluation/results/smoke/med-easi/medgemma-27b-text-it/temperature-0.1/batch-10_seed-42/textgrad_smooth_wo-revert/results_Med-EASi_proposal_async-litellm-vllm-medgemma-27b-text-it_epoch-1_batch-10_without_eval_res.jsonl``.
The scores of a result::

    jq -c 'select(.type == "evaluation_res") | .summary' <file>

``evaluation/run_final_evaluation.sh`` calls this script for several run logs,
one call per run log.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tqdm import tqdm

# This script lives in <project root>/evaluation/ next to ``eval_metrics`` (the metrics):
# ``api_config``, the API clients (``llm_client``) and the run log (``result_logging``) are in the
# project root, the data splits (``dspy_common``) in experiment_py/.
EVALUATION_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(EVALUATION_DIR)
EXPERIMENT_DIR = os.path.join(PROJECT_ROOT, "experiment_py")
for _path in (PROJECT_ROOT, EXPERIMENT_DIR, EVALUATION_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# dspy_common reads the raw CSVs with pandas only; it does not import DSPy (nor TextGrad).
from dspy_common import load_splits, resolve_dataset  # noqa: E402
# eval_metrics imports Hugging Face evaluate and the packages of the model-based metrics only
# when the metrics are loaded.
from eval_metrics import (  # noqa: E402
    AUTO,
    BERTSCORE_PRESETS,
    DATASET_METRICS,
    DEFAULT_METRIC_DEVICE,
    DEFAULT_RADGRAPH_MODEL,
    EXTRA_METRICS,
    LEXICAL,
    METRIC_LABELS,
    MetricSetupError,
    build_metric_suite,
    metric_warnings,
    order_metrics,
    parse_metrics_spec,
    resolve_extra_metrics,
    validate_device,
)
# The API clients (litellm / ngs / ollama / bedrock, configured in .env through api_config), shared
# with the LLM-as-a-judge of experiment_py/textgrad_vanilla_w-revert-judge.py.  llm_client imports
# neither DSPy nor TextGrad, and openai / boto3 only when a client of their provider is built.
from llm_client import (  # noqa: E402
    DEFAULT_MAX_RETRIES,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MIN_INTERVAL,
    DEFAULT_NUM_THREADS,
    DEFAULT_TIMEOUT,
    PROVIDERS,
    RETRY_WAIT_MAX,
    RETRY_WAIT_MIN,
    ChatClient,
    Completion,
    LLMClientError,
    ModelChoice,
    build_client,
    split_model_name,
)
from result_logging import (  # noqa: E402
    RUN_LOG_EXTENSION,
    STATUS_BUDGET_EXCEEDED,
    STATUS_FINISHED,
    STATUS_INCOMPLETE,
    collect_run_info,
    describe_error,
    format_duration,
    get_logger,
    is_events_log,
    now_iso,
    read_run_log,
    resolve_output_path,
    serialize_args,
    setup_console_logging,
    to_jsonable,
)


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
# The APIs (PROVIDERS), the model-name prefixes and the request defaults (DEFAULT_MAX_TOKENS,
# DEFAULT_MAX_RETRIES, DEFAULT_TIMEOUT, DEFAULT_NUM_THREADS, DEFAULT_MIN_INTERVAL, RETRY_WAIT_*)
# are those of llm_client.py (imported above).

# Roles of ``run_start.models`` naming the model whose prompt was optimized, by preference:
# the task model of the two-engine TextGrad scripts (--test_engine), the single engine of the
# other TextGrad scripts (--evaluation_engine), the task LM of the DSPy scripts (--model).
MODEL_ROLES: Tuple[str, ...] = ("test", "evaluation", "task")

# Output
EVALUATION_RES_TYPE = "evaluation_res"
RESULT_SUFFIX = "_res"
EXPERIMENT_RESULTS_DIRNAME = "experiment_results"
DEFAULT_RESULTS_DIR = os.path.join(PROJECT_ROOT, "evaluation", "results")
PROMPT_SOURCE = "run_end.optimized_instructions"
# ``run_end.status`` of the run logs that are evaluated: finished runs and runs stopped by their token
# budget (matched compute, experiment_py/token_budget.py), whose run_end holds the prompt they reported.
EVALUABLE_STATUSES = (STATUS_FINISHED, STATUS_BUDGET_EXCEEDED)
TEST_SPLIT = "test"
# ``finish_reason`` values telling that a response was cut by max_tokens / filtered
# (OpenAI-compatible APIs / Bedrock's stopReason).
TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens"})
FILTERED_FINISH_REASONS = frozenset({"content_filter", "content_filtered", "guardrail_intervened"})


# --------------------------------------------------------------------------- #
# Metrics (computed by evaluation/eval_metrics.py)
# --------------------------------------------------------------------------- #
_log = get_logger("evaluation")


def summarize(score_dicts: Sequence[Dict[str, Any]], overall: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """The mean of every metric over the examples, plus ``overall`` (values computed over all the examples).

    A value of ``overall`` replaces the mean of the same name (``sari``: the value of Hugging Face
    evaluate over all the examples).  ``{}`` without any example nor ``overall``.
    """
    values: Dict[str, List[float]] = {}
    for scores in score_dicts:
        for name, value in scores.items():
            if _is_number(value):
                values.setdefault(name, []).append(float(value))
    summary: Dict[str, float] = {name: sum(items) / len(items) for name, items in values.items()}
    summary.update(overall or {})
    return order_metrics(summary)


def format_scores(scores: Dict[str, Any]) -> str:
    """E.g. ``BLEU 0.1234 / BLEU-1 0.4567 / ... / average 0.2345 / SARI 0.4012``."""
    return " / ".join(f"{METRIC_LABELS.get(name, name)} {value:.4f}"
                      for name, value in order_metrics(scores).items() if _is_number(value))


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class EvaluationError(Exception):
    """A problem that stops the evaluation; nothing is written (exit code 1).

    The setup errors of the API clients are ``llm_client.LLMClientError``; :func:`main` treats them alike.
    """


class GenerationError(Exception):
    """A request that still failed after its retries."""

    def __init__(self, index: int, error: BaseException):
        super().__init__(f"test example {index}: {describe_error(error)}")
        self.index = index
        self.error = error


# --------------------------------------------------------------------------- #
# Run log
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RunLogInfo:
    """What the evaluation needs from a run log."""

    path: str                   # absolute path of the run log
    text: str                   # its content, copied unchanged to the result
    run_start: Dict[str, Any]
    run_end: Dict[str, Any]
    prompt: str                 # run_end.optimized_instructions
    num_test: int               # run_start.dataset_sizes.test


def resolve_run_log_path(path: str) -> str:
    """``path`` as given (relative to the current directory), else relative to the project root."""
    candidates = [path]
    if not os.path.isabs(path):
        candidates.append(os.path.join(PROJECT_ROOT, path))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    raise EvaluationError(f"run log not found: {path} (current directory: {os.getcwd()}, "
                          f"project root: {PROJECT_ROOT})")


def _optimized_prompt(path: str, run_end: Dict[str, Any]) -> str:
    """``run_end.optimized_instructions``: a non-empty string (or a list holding exactly one)."""
    value = run_end.get("optimized_instructions")
    if isinstance(value, list):
        if len(value) != 1:
            raise EvaluationError(f"{path}: run_end.optimized_instructions holds {len(value)} prompts "
                                  "(one per predictor); only a single prompt can be evaluated")
        value = value[0]
    if not isinstance(value, str) or not value.strip():
        raise EvaluationError(f"{path}: run_end.optimized_instructions is missing or empty")
    return value


def read_run_log_info(path: str) -> RunLogInfo:
    """Read the run log and check everything the evaluation needs (:class:`EvaluationError` otherwise)."""
    if os.path.splitext(path)[1].lower() != RUN_LOG_EXTENSION:
        raise EvaluationError(f"{path}: not a run log ({RUN_LOG_EXTENSION}); results files of the former "
                              "format (.json) are not supported")
    if is_events_log(path):
        raise EvaluationError(f"{path} is an event log; pass the run log next to it")
    try:
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
        # The event lines (if the run log has any) are skipped without being parsed.
        lines = read_run_log(path, ("run_start", "run_end", EVALUATION_RES_TYPE))
    except (OSError, ValueError, AttributeError) as error:  # ValueError: JSON / UTF-8 decoding
        raise EvaluationError(f"{path}: cannot read the run log ({describe_error(error)})") from error

    if any(line.get("type") == EVALUATION_RES_TYPE for line in lines):
        raise EvaluationError(f"{path} already holds an {EVALUATION_RES_TYPE} line (it is a result of this "
                              "script); pass the run log of the experiment")
    run_start = next((line for line in lines if line.get("type") == "run_start"), None)
    if run_start is None:
        raise EvaluationError(f"{path}: no run_start line")
    run_end = next((line for line in reversed(lines) if line.get("type") == "run_end"), None)
    if run_end is None:
        raise EvaluationError(f"{path}: no run_end line -- the run is still going on or was killed")
    status = run_end.get("status")
    if status not in EVALUABLE_STATUSES:
        error = f" ({run_end['error']})" if run_end.get("error") else ""
        raise EvaluationError(f"{path}: the run did not finish (run_end.status: {status}){error}")
    if status == STATUS_BUDGET_EXCEEDED:
        _log.info("%s: the run was stopped by its token budget; evaluating the prompt it reported "
                  "(run_end.optimized_instructions)", path)
    prompt = _optimized_prompt(path, run_end)

    if not run_start.get("dataset"):
        raise EvaluationError(f"{path}: run_start.dataset is missing")
    sizes = run_start.get("dataset_sizes")
    num_test = sizes.get("test") if isinstance(sizes, dict) else None
    if isinstance(num_test, bool) or not isinstance(num_test, int) or num_test < 1:
        raise EvaluationError(f"{path}: run_start.dataset_sizes.test must be a positive integer (got {num_test!r})")
    return RunLogInfo(path=path, text=text, run_start=run_start, run_end=run_end, prompt=prompt,
                      num_test=num_test)


# --------------------------------------------------------------------------- #
# Test examples
# --------------------------------------------------------------------------- #
def _as_text(value: Any) -> str:
    """A cell of the dataset as text (a missing cell -- None / NaN -- is empty)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def load_test_examples(run_start: Dict[str, Any], num_test: int, data_dir: Optional[str]):
    """``(dataset, inputs, references)``: the first ``num_test`` examples of the test split of the run."""
    name, region = str(run_start["dataset"]), run_start.get("region")
    try:
        dataset = resolve_dataset(name, region, data_dir)
        _, _, test_pairs = load_splits(dataset, max_test=num_test)
    except (ValueError, KeyError, OSError) as error:  # unknown dataset / region, missing files or columns
        raise EvaluationError(f"cannot load the test split of {name!r} (region: {region}): "
                              f"{describe_error(error)}") from error
    if len(test_pairs) < num_test:
        raise EvaluationError(f"run_start.dataset_sizes.test is {num_test}, but the test split of "
                              f"{dataset.describe()} has only {len(test_pairs)} examples ({dataset.data_dir})")
    inputs = [_as_text(source) for source, _ in test_pairs]
    references = [_as_text(target) for _, target in test_pairs]
    return dataset, inputs, references


# --------------------------------------------------------------------------- #
# LLM choice (ModelChoice / split_model_name: llm_client.py)
# --------------------------------------------------------------------------- #

def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def logged_model(run_start: Dict[str, Any]) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """``(role, entry)`` of the first of :data:`MODEL_ROLES` in ``run_start.models``, ``(None, None)`` if none."""
    models = run_start.get("models")
    if not isinstance(models, dict):
        return None, None
    for role in MODEL_ROLES:
        entry = models.get(role)
        if isinstance(entry, dict) and entry.get("name"):
            return role, entry
    return None, None


def choose_model(args: argparse.Namespace, run_start: Dict[str, Any]) -> ModelChoice:
    """The LLM and temperature: ``--provider`` / ``--model`` / ``--temperature``, else ``run_start.models``.

    :raises LLMClientError: the provider cannot be told from the model name (``split_model_name``).
    """
    role, entry = logged_model(run_start)
    if args.model:
        name, source, entry_provider = args.model, "--model", None
    elif entry is not None:
        name, source = str(entry["name"]), f"run_start.models.{role}"
        entry_provider = entry.get("provider") if entry.get("provider") in PROVIDERS else None
    else:
        raise EvaluationError("run_start.models names no model (test / evaluation / task); "
                              "pass --provider and --model")
    provider, model = split_model_name(name, args.provider or entry_provider)

    if args.temperature is not None:
        temperature, temperature_source = float(args.temperature), "--temperature"
    elif entry is not None and _is_number(entry.get("temperature")):
        temperature, temperature_source = float(entry["temperature"]), f"run_start.models.{role}.temperature"
    else:  # TextGrad's engines decode greedily when no temperature is given
        temperature, temperature_source = 0.0, "default (no temperature in run_start.models)"
    if not math.isfinite(temperature) or temperature < 0:
        raise EvaluationError(f"invalid temperature {temperature!r} ({temperature_source})")
    return ModelChoice(provider=provider, model=model, temperature=temperature, logged_name=name,
                       source=source, temperature_source=temperature_source)


# --------------------------------------------------------------------------- #
# Generation (ChatClient / build_client: llm_client.py)
# --------------------------------------------------------------------------- #
def generate_all(client: ChatClient, system_prompt: str, inputs: Sequence[str], num_threads: int) -> List[Completion]:
    """The responses to every input, in the order of ``inputs`` (``num_threads`` requests at a time).

    :raises GenerationError: a request failed after its retries; the requests
        not started yet are cancelled (the running ones are awaited).
    """
    completions: List[Optional[Completion]] = [None] * len(inputs)
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = {executor.submit(client.complete, system_prompt, text): index for index, text in enumerate(inputs)}
        try:
            with tqdm(total=len(futures), desc=f"test ({client.provider} / {client.model})",
                      dynamic_ncols=True) as progress:
                for future in as_completed(futures):
                    index = futures[future]
                    try:
                        completions[index] = future.result()
                    except Exception as error:
                        raise GenerationError(index, error) from error
                    progress.update(1)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return completions  # type: ignore[return-value]  # every slot is set once all the futures are done


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def results_subdir(directory: str) -> str:
    """The directory of a run log relative to ``experiment_results/`` (the layout of bash_scripts/common_paths.sh).

    The last ``experiment_results`` component of the path counts, so a run log
    copied elsewhere with its directories (e.g. from the server) keeps its
    place; a run log outside any ``experiment_results`` directory keeps only the
    name of its own directory.
    """
    parts = [part for part in os.path.normpath(os.path.abspath(directory)).split(os.sep) if part]
    for index in range(len(parts) - 1, -1, -1):
        if parts[index].lower() == EXPERIMENT_RESULTS_DIRNAME:
            return os.path.join("", *parts[index + 1:])
    return parts[-1] if parts else ""


def default_output_path(run_log_path: str) -> str:
    """``evaluation/results/<directory relative to experiment_results>/<run log stem>_res.jsonl``."""
    directory, filename = os.path.split(os.path.abspath(run_log_path))
    stem = os.path.splitext(filename)[0]
    return os.path.join(DEFAULT_RESULTS_DIR, results_subdir(directory), f"{stem}{RESULT_SUFFIX}{RUN_LOG_EXTENSION}")


def write_result(path: str, run_log_text: str, record: Dict[str, Any]) -> None:
    """Write the run log unchanged + ``record`` as its last line (through a temporary file: never half-written)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="") as f:
            f.write(run_log_text)
            if run_log_text and not run_log_text.endswith("\n"):
                f.write("\n")
            f.write(json.dumps(to_jsonable(record), ensure_ascii=False) + "\n")
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp_path)
        raise


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate(args: argparse.Namespace, start_time: float) -> Tuple[str, Dict[str, str]]:
    """Evaluate the prompt of ``args.run_log`` on its test examples.

    Returns the path of the result and the errors of the metrics that failed while scoring
    (``{}`` when every metric was computed).  Such a metric is left out of the result, which
    is written all the same (the responses are kept) with ``status`` ``incomplete``.
    """
    run_log_path = resolve_run_log_path(args.run_log)
    run = read_run_log_info(run_log_path)
    run_start = run.run_start
    output_path = resolve_output_path(args.output) if args.output else default_output_path(run_log_path)
    if os.path.normcase(output_path) == os.path.normcase(run_log_path):
        raise EvaluationError(f"the result must not overwrite the run log: {output_path}")

    choice = choose_model(args, run_start)
    num_threads = args.num_threads or DEFAULT_NUM_THREADS[choice.provider]
    min_interval = DEFAULT_MIN_INTERVAL[choice.provider] if args.min_interval is None else args.min_interval
    dataset, inputs, references = load_test_examples(run_start, run.num_test, args.data_dir)
    try:  # nothing is loaded yet (see metrics.load below)
        extra_metrics = resolve_extra_metrics(args.metrics, dataset.name)
        metrics = build_metric_suite(dataset.name, extra_metrics, device=args.metric_device,
                                     bertscore_model=args.bertscore_model, radgraph_model=args.radgraph_model)
    except (ValueError, MetricSetupError) as error:
        raise EvaluationError(f"cannot set up the metrics: {error}") from error

    _log.info("run log    : %s", run_log_path)
    _log.info("method     : %s (%s)", run_start.get("method"), run_start.get("framework"))
    _log.info("test split : %s, the first %d examples (run_start.dataset_sizes.test) of %s",
              dataset.describe(), len(inputs), dataset.data_dir)
    _log.info("prompt     : %s (%d characters)", PROMPT_SOURCE, len(run.prompt))
    _log.info("LLM        : %s / %s (%s: %s), temperature %g (%s), max_tokens %d",
              choice.provider, choice.model, choice.source, choice.logged_name, choice.temperature,
              choice.temperature_source, args.max_tokens)
    _log.info("requests   : %d thread(s), min interval %gs, %d retries, timeout %gs",
              num_threads, min_interval, args.max_retries, args.timeout)
    _log.info("metrics    : %s", metrics.describe())
    for message in metric_warnings(extra_metrics, dataset.name):
        _log.warning("%s", message)
    _log.info("output     : %s", output_path)
    _log.debug("prompt:\n%s", run.prompt)

    client = build_client(choice, max_tokens=args.max_tokens, timeout=args.timeout, max_retries=args.max_retries,
                          min_interval=min_interval, env_file=args.env_file)
    _log.info("endpoint   : %s", client.endpoint)

    # The evaluate modules and the models of the metrics are loaded (downloaded if needed) before the
    # first request: a missing package or model stops the evaluation before anything is sent.
    try:
        metrics.load()
    except MetricSetupError as error:
        raise EvaluationError(f"cannot set up the metrics: {error}") from error

    try:
        completions = generate_all(client, run.prompt, inputs, num_threads)
    except GenerationError as error:
        raise EvaluationError(f"the LLM call failed for {error}; the evaluation is stopped") from error

    responses = [completion.text for completion in completions]
    _log.info("scoring the %d responses: %s", len(responses), ", ".join(metrics.names))
    try:
        score_dicts, overall, metric_errors = metrics.score(inputs, references, responses)
    except Exception as error:  # BLEU / ROUGE are required: nothing is written
        raise EvaluationError(f"the lexical metrics (BLEU / ROUGE) failed: {describe_error(error)}") from error
    for name, message in metric_errors.items():
        _log.error("the metric %s failed and is left out of the result: %s", name, message)

    examples: List[Dict[str, Any]] = []
    for index, (text, reference, completion, scores) in enumerate(zip(inputs, references, completions,
                                                                       score_dicts)):
        scores = order_metrics(scores)
        examples.append({
            "index": index,  # position in the test split
            "input": text,
            "reference": reference,
            "response": completion.text,
            "finish_reason": completion.finish_reason,
            "score": scores.get("average"),
            "metrics": scores,
            "attempts": completion.attempts,
            "seconds": round(completion.seconds, 3),
        })
        _log.debug("[%d] %s\n--- input ---\n%s\n--- reference ---\n%s\n--- response ---\n%s",
                   index, format_scores(scores), text, reference, completion.text)
    summary = summarize(score_dicts, overall)

    finish_reasons = Counter(str(completion.finish_reason) for completion in completions)
    truncated = sum(count for reason, count in finish_reasons.items() if reason in TRUNCATED_FINISH_REASONS)
    filtered = sum(count for reason, count in finish_reasons.items() if reason in FILTERED_FINISH_REASONS)
    if truncated:
        _log.warning("%d response(s) were cut at max_tokens=%d", truncated, args.max_tokens)
    if filtered:
        _log.warning("%d response(s) were filtered by the API", filtered)

    end_time = time.time()
    run_info = collect_run_info(start_time)
    run_info["finished_at"] = now_iso(end_time)
    record: Dict[str, Any] = {
        "type": EVALUATION_RES_TYPE,
        "time": now_iso(end_time),
        "status": STATUS_INCOMPLETE if metric_errors else STATUS_FINISHED,
        "split": TEST_SPLIT,
        "run_log": run_log_path,
        "framework": run_start.get("framework"),
        "method": run_start.get("method"),
        "dataset": dataset.name,
        "task": run_start.get("task"),
        "region": dataset.region,
        "data_dir": dataset.data_dir,
        "prompt_source": PROMPT_SOURCE,
        "prompt": run.prompt,
        "message_format": {"system": "prompt", "user": "input"},
        "model": {
            "provider": choice.provider,
            "name": choice.model,
            "logged_name": choice.logged_name,
            "source": choice.source,
            "temperature": choice.temperature,
            "temperature_source": choice.temperature_source,
            "max_tokens": args.max_tokens,
            "request_options": client.request_options,
        },
        "requests": {"num_threads": num_threads, "min_interval": min_interval, "max_retries": args.max_retries,
                     "timeout": args.timeout},
        "metrics": metrics.names,
        "metric_config": metrics.config(),
        "metric_errors": metric_errors,
        "n": len(examples),
        "score": summary.get("average"),
        "summary": summary,
        "finish_reasons": dict(finish_reasons),
        "examples": examples,
        "args": serialize_args(args),
        "run_info": run_info,
        "process_time": end_time - start_time,
    }
    write_result(output_path, run.text, record)
    _log.info("test (n=%d): %s", len(examples), format_scores(summary))
    return output_path, metric_errors


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate run_end.optimized_instructions of one run log on the first "
                    "run_start.dataset_sizes.test examples of the test split (BLEU / ROUGE with Hugging Face "
                    "evaluate, plus the metrics of the dataset: METEOR, SARI, BERTScore, F1-CheXbert, "
                    "F1-RadGraph), "
                    "without TextGrad or DSPy. Writes evaluation/results/<directory of the run log "
                    "relative to experiment_results>/<run log stem>_res.jsonl: the run log + an "
                    "evaluation_res line.")
    parser.add_argument("--run_log", "--prompt_json", dest="run_log", required=True, metavar="RUN_LOG",
                        help="Run log (.jsonl) of an experiment (experiment_py/*.py). Relative paths are taken "
                             "from the current directory, then from the project root.")

    group = parser.add_argument_group("LLM (default: the model and the temperature of run_start.models)")
    group.add_argument("--provider", choices=PROVIDERS, default=None,
                       help="API of .env: litellm (vLLM behind LiteLLM), ngs (Azure OpenAI-compatible), ollama, "
                            "bedrock. Default: the provider of the model name.")
    group.add_argument("--model", "--evaluation_engine", dest="model", default=None,
                       help="A TextGrad engine name (async-litellm-vllm-<model>, azure-<model>, ollama-<model>, "
                            "bedrock-<model>), a DSPy model name (openai/<model>, azure/<model>, "
                            "ollama_chat/<model>) or, with --provider, the model name of the API. Default: the "
                            "model of run_start.models (test, else evaluation, else task).")
    group.add_argument("--temperature", type=float, default=None,
                       help="Sampling temperature (default: the temperature of that model in run_start.models; "
                            "0 when none is recorded).")
    group.add_argument("--max_tokens", type=int, default=DEFAULT_MAX_TOKENS,
                       help="Maximum number of tokens of a response, the same for every run log "
                            "(default: %(default)s).")

    group = parser.add_argument_group("requests")
    group.add_argument("--num_threads", type=int, default=None,
                       help="Concurrent requests (default: "
                            + ", ".join(f"{name} {count}" for name, count in DEFAULT_NUM_THREADS.items()) + ").")
    group.add_argument("--max_retries", type=int, default=DEFAULT_MAX_RETRIES,
                       help="Retries of a request after a transient error (connection, timeout, 429, 5xx), "
                            f"waiting {RETRY_WAIT_MIN:g}s, then twice as long each time up to {RETRY_WAIT_MAX:g}s. "
                            "A request that still fails stops the evaluation and nothing is written "
                            "(default: %(default)s).")
    group.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                       help="Seconds per request (default: %(default)s).")
    group.add_argument("--min_interval", type=float, default=None,
                       help="Minimum seconds between the starts of two requests (default: "
                            + ", ".join(f"{name} {value:g}" for name, value in DEFAULT_MIN_INTERVAL.items()) + ").")

    group = parser.add_argument_group("metrics (BLEU / ROUGE / average with Hugging Face evaluate are always "
                                      "computed; see evaluation/eval_metrics.py)")
    group.add_argument("--metrics", type=str.lower, default=AUTO,
                       help=f"Further metrics: {AUTO} (default) = those of the dataset ("
                            + "; ".join(f"{name}: {', '.join(names)}" for name, names in DATASET_METRICS.items())
                            + f"), {LEXICAL} = none, or a comma-separated list of {', '.join(EXTRA_METRICS)}.")
    group.add_argument("--metric_device", type=str.lower, default=DEFAULT_METRIC_DEVICE,
                       help="Device of BERTScore / F1-CheXbert / F1-RadGraph: cpu (default; vLLM keeps most of "
                            "the GPU memory), cuda, cuda:N or auto (cuda when a GPU is visible).")
    group.add_argument("--bertscore_model", default=None,
                       help="BERTScore model instead of the preset of the dataset ("
                            + "; ".join(f"{name}: {settings.model_type}" for name, settings in BERTSCORE_PRESETS.items())
                            + "), with bert-score's default number of layers for it.")
    group.add_argument("--radgraph_model", default=DEFAULT_RADGRAPH_MODEL,
                       help="model_type of F1-RadGraph (default: %(default)s; e.g. radgraph-xl).")

    group = parser.add_argument_group("files")
    group.add_argument("--env_file", default=None,
                       help="API settings (default: .env of the project root). API keys are never printed.")
    group.add_argument("--data_dir", default=None,
                       help="Raw data directory of the dataset (default: the one of the experiments, e.g. "
                            "datasets/Med-EASi).")
    group.add_argument("--output", default=None,
                       help="Result file (default: evaluation/results/<directory of the run log relative to "
                            "experiment_results>/<run log stem>_res.jsonl). Relative paths are taken from the "
                            "project root.")
    parser.add_argument("--verbose", action="store_true",
                        help="Also print the prompt and every input / reference / response with its scores.")
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject invalid numbers / metrics before anything is read or sent."""
    if args.temperature is not None and (not math.isfinite(args.temperature) or args.temperature < 0):
        parser.error("--temperature must be a finite, non-negative number")
    if args.max_tokens < 1:
        parser.error("--max_tokens must be at least 1")
    if args.num_threads is not None and args.num_threads < 1:
        parser.error("--num_threads must be at least 1")
    if args.max_retries < 0:
        parser.error("--max_retries must not be negative")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive number of seconds")
    if args.min_interval is not None and (not math.isfinite(args.min_interval) or args.min_interval < 0):
        parser.error("--min_interval must be a finite, non-negative number of seconds")
    try:
        parse_metrics_spec(args.metrics)
    except ValueError as error:
        parser.error(f"--metrics: {error}")
    try:
        args.metric_device = validate_device(args.metric_device)
    except ValueError as error:
        parser.error(f"--metric_device: {error}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    if hasattr(sys.stdout, "reconfigure"):  # e.g. a cp932 Windows console must not fail on a prompt
        sys.stdout.reconfigure(errors="replace")
    setup_console_logging(args.verbose)

    start_time = time.time()
    try:
        output_path, metric_errors = evaluate(args, start_time)
    except (EvaluationError, LLMClientError) as error:  # LLMClientError: setup of the API client (llm_client)
        _log.error("%s", error)
        _log.error("nothing was written")
        return 1
    if metric_errors:
        _log.error("written without %s (see metric_errors of the result) in %s: %s", ", ".join(metric_errors),
                   format_duration(time.time() - start_time), output_path)
        return 1
    _log.info("done in %s: %s", format_duration(time.time() - start_time), output_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

