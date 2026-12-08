r"""One-shot evaluation of a prompt on the first rows of a CSV file -- without a run log, TextGrad or DSPy.

``evaluation/evaluation.py`` evaluates the optimized prompt of a run log
(``experiment_results/``) on the test examples of its run and writes a result
file.  This script evaluates a prompt given directly on a CSV file given
directly, with the same LLM calls and the same metrics, and only prints the
values of the metrics as a table:

1. The prompt is ``--prompt``, as text (``evaluation/run_evaluation_one-shot.sh``
   holds it): the system message of every request.
2. The examples are the first ``--data_amount`` usable rows of
   ``--test_data_file`` (a CSV file, UTF-8 with or without a BOM), in file
   order: a row whose input or reference is missing or blank is skipped (as in
   the MIMIC splits of the experiments), and asking for more rows than the file
   has is an error.  The input / reference columns are the first of these pairs
   that the file has (``--input_column`` / ``--reference_column`` replace them):

   ``Expert`` -> ``Simple``
       Med-EASi (``datasets/Med-EASi/{train,validation,test}.csv``).
   ``findings`` -> ``impression``
       The raw MIMIC CSVs (``datasets/mimic_cxr/mimic_cxr_sectioned.csv``,
       ``datasets/mimic_iii/<region>/<region>_test.csv``); both texts are
       stripped, as in the experiments.
   ``x`` -> ``y``
       The splits the TextGrad scripts write to their cache
       (``logs/cache_textgrad/Med-EASi/test.csv``,
       ``logs/cache_textgrad/mimic_cxr/test.csv``,
       ``logs/cache_textgrad/mimic_iii/<region>/test.csv``).

   NOTE: the experiments split a raw MIMIC CSV into train / val / test in file
   order, so its first rows are training examples (a warning says so): for the
   test split pass the ``test.csv`` of TextGrad's cache.  Med-EASi's
   ``datasets/Med-EASi/test.csv`` is its test split.
3. Every input is sent to the LLM as ``evaluation.py`` sends it, with its API
   clients (``.env``, see ``api_config.py``), retries and request options: the
   prompt as the system message, the input as the user message.  There is no
   run log to take the model from, so ``--model`` is required (a TextGrad
   engine name such as ``async-litellm-vllm-qwen3:32B``, a DSPy model name such
   as ``openai/qwen3:32B``, or the model name of the API with ``--provider``);
   ``--temperature`` defaults to 0.
4. The responses are scored as in ``evaluation.py`` (``evaluation/eval_metrics.py``):
   BLEU, BLEU-1..4, ROUGE-1/2/L, ``average`` and ``average_nltk``, plus the
   metrics of the dataset (``--metrics auto``): METEOR for every dataset, SARI
   and BERTScore for med-easi, BERTScore, F1-CheXbert and F1-RadGraph for
   mimic-cxr, BERTScore and F1-RadGraph for mimic-iii.  The dataset is
   ``--dataset``, else the one named in the path of the file (``Med-EASi`` /
   ``mimic_cxr`` / ``mimic_iii``), else the one its columns tell (``Expert`` /
   ``Simple``: med-easi); when none tells it, ``--metrics auto`` is an error.
5. The values -- the ``summary`` of ``evaluation.py``: the mean of every metric
   over the examples, ``bleu_corpus`` / ``sari`` / ``f1chexbert*`` being
   computed over all the examples -- are printed as a table, below a table of
   the settings.  Nothing is written.

Exit code 0; 1 when the evaluation fails (only the error is printed) or when a
metric of the dataset fails while scoring (the table holds the other metrics,
the error is printed below it).

Example (from the project root)::

    python evaluation/evaluation_one-shot.py \
        --test_data_file datasets/Med-EASi/test.csv --data_amount 300 \
        --prompt "Simplify the text written by a medical professional." \
        --model async-litellm-vllm-qwen3:32B --temperature 0.1

``bash evaluation/run_evaluation_one-shot.sh`` runs it with the prompt and the
settings written in that script.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# This script lives in <project root>/evaluation/ next to evaluation.py (whose LLM calls and summary it
# reuses) and eval_metrics.py (the metrics); api_config is in the project root, the dataset helpers are in
# experiment_py/.  evaluation/ is put first, so that ``import evaluation`` is always evaluation.py and
# never the evaluation/ directory of the project root.
EVALUATION_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(EVALUATION_DIR)
EXPERIMENT_DIR = os.path.join(PROJECT_ROOT, "experiment_py")
for _path in (PROJECT_ROOT, EXPERIMENT_DIR, EVALUATION_DIR):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import pandas as pd  # noqa: E402

# datasets_common uses the standard library only, dspy_common pandas: neither imports DSPy or TextGrad.
from datasets_common import AVAILABLE_REGIONS, DATASET_NAMES, MED_EASI, MIMIC_CXR, MIMIC_III  # noqa: E402
from dspy_common import MIMIC_CXR_SPLIT_SIZES, MIMIC_III_SPLIT_SIZES  # noqa: E402
# eval_metrics imports Hugging Face evaluate and the packages of the model-based metrics only when the
# metrics are loaded.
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
    MetricSuite,
    build_metric_suite,
    metric_warnings,
    order_metrics,
    parse_metrics_spec,
    resolve_extra_metrics,
)
# evaluation.py: the API clients (.env), the generation with its retries and the summary of the scores.
from evaluation import (  # noqa: E402
    DEFAULT_MAX_RETRIES,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MIN_INTERVAL,
    DEFAULT_NUM_THREADS,
    DEFAULT_TIMEOUT,
    FILTERED_FINISH_REASONS,
    PROVIDERS,
    RETRY_WAIT_MAX,
    RETRY_WAIT_MIN,
    TRUNCATED_FINISH_REASONS,
    EvaluationError,
    GenerationError,
    ModelChoice,
    build_client,
    format_scores,
    generate_all,
    split_model_name,
    summarize,
    validate_args,
)
# The setup errors of the API clients (llm_client.py, whose clients evaluation.py imports): a model name whose
# provider cannot be told, a missing package or .env setting.  They are not EvaluationError; main() treats them
# alike (as evaluation.py does).
from llm_client import LLMClientError  # noqa: E402
from result_logging import describe_error, format_duration, get_logger, setup_console_logging  # noqa: E402


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
# Input / reference columns, tried in this order, and the dataset they tell (None: several datasets).
KNOWN_COLUMNS: Tuple[Tuple[str, str, Optional[str]], ...] = (
    ("Expert", "Simple", MED_EASI),    # Med-EASi: datasets/Med-EASi/*.csv
    ("findings", "impression", None),  # the raw MIMIC-CXR / MIMIC-III CSVs
    ("x", "y", None),                  # the splits of TextGrad's cache: logs/cache_textgrad/<task>/[<region>/]*.csv
)
# Columns whose texts the experiments strip (dspy_common._split_sections, stable_textgrad/tasks/mimic_*.py).
STRIPPED_COLUMNS: Tuple[str, str] = ("findings", "impression")

# Names in the path of a CSV file that tell its dataset (compared in lower case, "_" read as "-"): the
# data directories of the experiments (datasets/Med-EASi, datasets/mimic_cxr, datasets/mimic_iii) and the
# task directories of TextGrad's cache (logs/cache_textgrad/Med-EASi, mimic_cxr, mimic_iii).
DATASET_PATH_HINTS: Tuple[Tuple[str, str], ...] = (
    ("med-easi", MED_EASI),
    ("medeasi", MED_EASI),
    ("mimic-cxr", MIMIC_CXR),
    ("mimiccxr", MIMIC_CXR),
    ("mimic-iii", MIMIC_III),
    ("mimiciii", MIMIC_III),
)

# The raw MIMIC CSVs that the experiments split into train / val / test in file order
# (dspy_common.load_splits, stable_textgrad/tasks/mimic_*.py): their first rows are training examples.
RAW_MIMIC_CXR_FILES: Tuple[str, ...] = ("mimic_cxr_sectioned.csv", "mimic_cxr_sections.csv")
RAW_MIMIC_III_FILES: Tuple[str, ...] = tuple(f"{region.lower()}_test.csv" for region in AVAILABLE_REGIONS)
# The test splits the TextGrad scripts write to their cache (relative to the project root).
TEXTGRAD_TEST_SPLITS: Dict[str, str] = {
    MIMIC_CXR: "logs/cache_textgrad/mimic_cxr/test.csv",
    MIMIC_III: "logs/cache_textgrad/mimic_iii/<region>/test.csv",
}

# "Aggregation" column of the metrics table.
AGGREGATION_MEAN = "mean"            # the mean of the values of the examples
AGGREGATION_OVERALL = "all examples"  # one value computed over all the examples (bleu_corpus, sari, f1chexbert*)

_log = get_logger("evaluation.one_shot")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _normalized(name: Any) -> str:
    """A column name compared without its case and surrounding spaces."""
    return str(name).strip().lower()


# --------------------------------------------------------------------------- #
# Test data
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EvaluationData:
    """The examples of the evaluation: the first ``--data_amount`` usable rows of the CSV file."""

    path: str                  # absolute path of the CSV file
    input_column: str
    reference_column: str
    inputs: List[str]
    references: List[str]
    rows: List[int]            # data row of every example in the file (1-based, the header excluded)
    total_rows: int            # data rows of the file
    usable_rows: int           # rows with both an input and a reference
    dataset: Optional[str]     # med-easi / mimic-cxr / mimic-iii; None when unknown
    dataset_source: str        # where the dataset comes from


def resolve_test_data_path(path: str) -> str:
    """``path`` as given (relative to the current directory), else relative to the project root."""
    candidates = [path]
    if not os.path.isabs(path):
        candidates.append(os.path.join(PROJECT_ROOT, path))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    raise EvaluationError(f"test data file not found: {path} (current directory: {os.getcwd()}, "
                          f"project root: {PROJECT_ROOT})")


def _cell_text(value: Any) -> str:
    """A cell of the CSV as text (a missing cell -- None / NaN -- is empty)."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):  # not a scalar
        pass
    return str(value)


def _find_column(columns: Sequence[Any], name: str) -> Optional[Any]:
    """The column ``name`` of the CSV: that exact name, else the same name in another case / with spaces."""
    if name in columns:
        return name
    wanted = _normalized(name)
    for column in columns:
        if _normalized(column) == wanted:
            return column
    return None


def detect_columns(columns: Sequence[Any], input_column: Optional[str] = None,
                   reference_column: Optional[str] = None) -> Tuple[Any, Any]:
    """The input and reference columns of the CSV: the first pair of :data:`KNOWN_COLUMNS` the file has.

    ``--input_column`` / ``--reference_column`` replace the input / the reference of every pair.
    """
    if input_column and reference_column:
        candidates = [(input_column, reference_column)]
    else:
        candidates = [(input_column or source, reference_column or target) for source, target, _ in KNOWN_COLUMNS]
    for source, target in candidates:
        found_source, found_target = _find_column(columns, source), _find_column(columns, target)
        if found_source is not None and found_target is not None and found_source != found_target:
            return found_source, found_target
    tried = ", ".join(f"{source} -> {target}" for source, target in candidates)
    available = ", ".join(str(column) for column in columns) or "none"
    raise EvaluationError(f"cannot find the input / reference columns ({tried}) among the columns of the file "
                          f"({available}); pass --input_column / --reference_column")


def dataset_from_columns(input_column: Any, reference_column: Any) -> Optional[str]:
    """The dataset that the input / reference columns tell (``Expert`` / ``Simple``: med-easi), else ``None``."""
    pair = (_normalized(input_column), _normalized(reference_column))
    for source, target, dataset in KNOWN_COLUMNS:
        if dataset is not None and pair == (_normalized(source), _normalized(target)):
            return dataset
    return None


def dataset_from_path(path: str) -> Optional[str]:
    """The dataset named by the deepest component of ``path`` (the file name included) that names one."""
    parts = [part for part in os.path.normpath(path).split(os.sep) if part]
    for part in reversed(parts):
        normalized = part.lower().replace("_", "-")
        for hint, dataset in DATASET_PATH_HINTS:
            if hint in normalized:
                return dataset
    return None


def raw_split_warning(path: str) -> Optional[str]:
    """A warning when ``path`` is a raw MIMIC CSV that the experiments split into train / val / test."""
    filename = os.path.basename(path)
    if filename.lower() in RAW_MIMIC_CXR_FILES:
        dataset, sizes = MIMIC_CXR, MIMIC_CXR_SPLIT_SIZES
    elif filename.lower() in RAW_MIMIC_III_FILES:
        dataset, sizes = MIMIC_III, MIMIC_III_SPLIT_SIZES
    else:
        return None
    n_train, n_val, n_test = sizes
    return (f"{filename} is a raw {dataset} CSV: the experiments split its rows with both sections into "
            f"train / val / test ({n_train} / {n_val} / {n_test}) in file order, so its first rows are training "
            f"examples (the test split is the rows {n_train + n_val + 1}..{n_train + n_val + n_test} of them); "
            f"for the test split pass the test.csv of TextGrad's cache, {TEXTGRAD_TEST_SPLITS[dataset]}")


def load_test_data(path: str, data_amount: int, *, input_column: Optional[str] = None,
                   reference_column: Optional[str] = None, dataset: Optional[str] = None) -> EvaluationData:
    """The first ``data_amount`` usable rows of the CSV file ``path``, and its dataset.

    A row whose input or reference is missing or blank is skipped; fewer usable rows than
    ``data_amount`` is an error.  The dataset is ``dataset`` (``--dataset``), else the one named in the
    path of the file, else the one its columns tell, else ``None``.
    """
    path = resolve_test_data_path(path)
    try:
        # utf-8-sig: the MIMIC-III CSVs start with a BOM (plain UTF-8 is read the same way).  The default
        # dtypes and missing values, as the experiments (dspy_common, stable_textgrad/tasks/*.py) read the files.
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, ValueError) as error:  # ValueError: parser / UTF-8 decoding error, empty file
        raise EvaluationError(f"{path}: cannot read the CSV file ({describe_error(error)})") from error
    source, target = detect_columns(list(frame.columns), input_column, reference_column)
    strip = (_normalized(source), _normalized(target)) == STRIPPED_COLUMNS

    inputs: List[str] = []
    references: List[str] = []
    rows: List[int] = []
    usable = 0
    for row, (source_value, target_value) in enumerate(zip(frame[source].tolist(), frame[target].tolist()),
                                                        start=1):
        text, reference = _cell_text(source_value), _cell_text(target_value)
        if not text.strip() or not reference.strip():
            continue
        usable += 1
        if len(inputs) < data_amount:
            inputs.append(text.strip() if strip else text)
            references.append(reference.strip() if strip else reference)
            rows.append(row)
    if usable < data_amount:
        raise EvaluationError(f"--data_amount is {data_amount}, but {path} has only {usable} usable rows (with "
                              f"both an input and a reference; columns {source} -> {target}, {len(frame)} rows)")

    hints = (("the path of the file", dataset_from_path(path)),
             (f"the columns {source} / {target}", dataset_from_columns(source, target)))
    if dataset:
        name, origin = dataset, "--dataset"
    else:
        name, origin = next(((hinted, how) for how, hinted in hints if hinted is not None), (None, "unknown"))
    for how, hinted in hints:
        if name is not None and hinted is not None and hinted != name:
            _log.warning("the dataset is %s (%s), but %s tells %s", name, origin, how, hinted)
    return EvaluationData(path=path, input_column=str(source), reference_column=str(target), inputs=inputs,
                          references=references, rows=rows, total_rows=len(frame), usable_rows=usable,
                          dataset=name, dataset_source=origin)


# --------------------------------------------------------------------------- #
# LLM and metrics
# --------------------------------------------------------------------------- #
def choose_model(args: argparse.Namespace) -> ModelChoice:
    """The LLM of ``--model`` / ``--provider`` and ``--temperature`` (0 by default: there is no run log).

    :raises LLMClientError: the provider cannot be told from the model name (``split_model_name``), e.g. a
        bare model name without ``--provider``.
    """
    provider, model = split_model_name(args.model.strip(), args.provider)
    if args.temperature is None:  # TextGrad's engines decode greedily when no temperature is given
        temperature, temperature_source = 0.0, "default (no run log)"
    else:
        temperature, temperature_source = float(args.temperature), "--temperature"
    return ModelChoice(provider=provider, model=model, temperature=temperature, logged_name=args.model,
                       source="--model", temperature_source=temperature_source)


def setup_metrics(args: argparse.Namespace, dataset: Optional[str]) -> Tuple[MetricSuite, Tuple[str, ...]]:
    """The metrics (nothing loaded yet) and the further metrics: ``--metrics``, for ``auto`` those of the dataset."""
    if dataset is None and parse_metrics_spec(args.metrics) is None:
        raise EvaluationError(
            "cannot tell the dataset of the file from its path or its columns, so --metrics auto cannot choose the "
            f"metrics of the dataset: pass --dataset ({' / '.join(DATASET_NAMES)}) or --metrics ({LEXICAL} or a "
            f"comma-separated list of {', '.join(EXTRA_METRICS)})")
    try:  # without a dataset, BERTScore uses bert-score's default (roberta-large)
        extra_metrics = tuple(resolve_extra_metrics(args.metrics, dataset or ""))
        metrics = build_metric_suite(dataset or "", extra_metrics, device=args.metric_device,
                                     bertscore_model=args.bertscore_model, radgraph_model=args.radgraph_model)
    except (ValueError, MetricSetupError) as error:
        raise EvaluationError(f"cannot set up the metrics: {error}") from error
    return metrics, extra_metrics


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class OneShotResult:
    """What the tables show."""

    data: EvaluationData
    choice: ModelChoice
    metric_names: List[str]        # the metric groups (lexical, meteor, sari, ...)
    summary: Dict[str, float]      # the summary of evaluation.py
    overall_names: Set[str]        # the values computed over all the examples (not a mean)
    metric_errors: Dict[str, str]  # metric -> error, for those that failed while scoring
    truncated: int                 # responses cut at max_tokens
    filtered: int                  # responses filtered by the API
    empty: int                     # empty responses


def evaluate_one_shot(args: argparse.Namespace) -> OneShotResult:
    """Evaluate ``--prompt`` on the first ``--data_amount`` usable rows of ``--test_data_file``.

    A metric of the dataset that fails while scoring is left out (``metric_errors``); anything else that
    fails raises :class:`EvaluationError`, except the setup of the API client (the provider of ``--model``,
    a missing package or ``.env`` setting), which raises :class:`LLMClientError` before anything is sent.
    """
    data = load_test_data(args.test_data_file, args.data_amount, input_column=args.input_column,
                          reference_column=args.reference_column, dataset=args.dataset)
    choice = choose_model(args)
    num_threads = args.num_threads or DEFAULT_NUM_THREADS[choice.provider]
    min_interval = DEFAULT_MIN_INTERVAL[choice.provider] if args.min_interval is None else args.min_interval
    metrics, extra_metrics = setup_metrics(args, data.dataset)

    _log.info("test data  : %s", data.path)
    _log.info("examples   : the first %d of the %d usable rows (%d rows; columns %s -> %s)", len(data.inputs),
              data.usable_rows, data.total_rows, data.input_column, data.reference_column)
    _log.info("dataset    : %s (%s)", data.dataset or "unknown", data.dataset_source)
    _log.info("prompt     : --prompt (%d characters)", len(args.prompt))
    _log.info("LLM        : %s / %s (--model: %s), temperature %g (%s), max_tokens %d", choice.provider,
              choice.model, choice.logged_name, choice.temperature, choice.temperature_source, args.max_tokens)
    _log.info("requests   : %d thread(s), min interval %gs, %d retries, timeout %gs", num_threads, min_interval,
              args.max_retries, args.timeout)
    _log.info("metrics    : %s", metrics.describe())
    warning = raw_split_warning(data.path)
    if warning:
        _log.warning("%s", warning)
    if data.dataset is not None:
        for message in metric_warnings(extra_metrics, data.dataset):
            _log.warning("%s", message)
    _log.debug("prompt:\n%s", args.prompt)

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
        completions = generate_all(client, args.prompt, data.inputs, num_threads)
    except GenerationError as error:
        raise EvaluationError(f"the LLM call failed for {error}; the evaluation is stopped") from error

    responses = [completion.text for completion in completions]
    _log.info("scoring the %d responses: %s", len(responses), ", ".join(metrics.names))
    try:
        score_dicts, overall, metric_errors = metrics.score(data.inputs, data.references, responses)
    except Exception as error:  # BLEU / ROUGE are required
        raise EvaluationError(f"the lexical metrics (BLEU / ROUGE) failed: {describe_error(error)}") from error
    for name, message in metric_errors.items():
        _log.error("the metric %s failed and is left out of the table: %s", name, message)
    for index, (row, text, reference, completion, scores) in enumerate(
            zip(data.rows, data.inputs, data.references, completions, score_dicts)):
        _log.debug("[%d] data row %d: %s\n--- input ---\n%s\n--- reference ---\n%s\n--- response "
                   "(finish_reason: %s) ---\n%s", index, row, format_scores(scores), text, reference,
                   completion.finish_reason, completion.text)

    finish_reasons = Counter(str(completion.finish_reason) for completion in completions)
    truncated = sum(count for reason, count in finish_reasons.items() if reason in TRUNCATED_FINISH_REASONS)
    filtered = sum(count for reason, count in finish_reasons.items() if reason in FILTERED_FINISH_REASONS)
    empty = sum(1 for response in responses if not response.strip())
    if truncated:
        _log.warning("%d response(s) were cut at max_tokens=%d", truncated, args.max_tokens)
    if filtered:
        _log.warning("%d response(s) were filtered by the API", filtered)
    if empty:
        _log.warning("%d response(s) are empty", empty)
    return OneShotResult(data=data, choice=choice, metric_names=list(metrics.names),
                         summary=summarize(score_dicts, overall), overall_names=set(overall),
                         metric_errors=dict(metric_errors), truncated=truncated, filtered=filtered, empty=empty)


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def format_table(headers: Sequence[str], rows: Sequence[Sequence[str]], align: str) -> str:
    """A plain ASCII table; ``align`` holds ``l`` (left) or ``r`` (right) for every column."""
    widths = [max(len(cell) for cell in column) for column in zip(headers, *rows)]
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

    def line(cells: Sequence[str]) -> str:
        padded = (cell.rjust(width) if side == "r" else cell.ljust(width)
                  for cell, width, side in zip(cells, widths, align))
        return "| " + " | ".join(padded) + " |"

    return "\n".join([border, line(headers), border, *(line(row) for row in rows), border])


def settings_rows(result: OneShotResult, args: argparse.Namespace) -> List[Tuple[str, str]]:
    """The rows of the settings table."""
    data, choice = result.data, result.choice
    count = len(data.inputs)
    return [
        ("test data", data.path),
        ("examples", f"{count} (the first {count} of {data.usable_rows} usable rows)"),
        ("columns", f"{data.input_column} -> {data.reference_column}"),
        ("dataset", f"{data.dataset} ({data.dataset_source})" if data.dataset else "unknown"),
        ("prompt", f"--prompt ({len(args.prompt)} characters)"),
        ("model", f"{choice.provider} / {choice.model}"),
        ("temperature", f"{choice.temperature:g}"),
        ("max_tokens", str(args.max_tokens)),
        ("metrics", ", ".join(result.metric_names)),
    ]


def metric_rows(result: OneShotResult) -> List[Tuple[str, str, str, str]]:
    """The rows of the metrics table: label, key, aggregation and value (4 decimals), in the order of eval_metrics."""
    rows = []
    for name, value in order_metrics(result.summary).items():
        if _is_number(value):
            aggregation = AGGREGATION_OVERALL if name in result.overall_names else AGGREGATION_MEAN
            rows.append((METRIC_LABELS.get(name, name), name, aggregation, f"{value:.4f}"))
    return rows


def render_report(result: OneShotResult, args: argparse.Namespace) -> str:
    """The settings table, the metrics table, the failed metrics and notes on the responses."""
    lines = [
        "",
        "One-shot evaluation",
        format_table(("Setting", "Value"), settings_rows(result, args), "ll"),
        "",
        f"Metrics (n={len(result.data.inputs)})",
        format_table(("Metric", "Key", "Aggregation", "Value"), metric_rows(result), "lllr"),
    ]
    if result.metric_errors:
        lines += ["", "Failed metrics (left out of the table):"]
        lines += [f"  {name}: {message}" for name, message in result.metric_errors.items()]
    notes = []
    if result.truncated:
        notes.append(f"{result.truncated} response(s) were cut at max_tokens={args.max_tokens}")
    if result.filtered:
        notes.append(f"{result.filtered} response(s) were filtered by the API")
    if result.empty:
        notes.append(f"{result.empty} response(s) are empty")
    if notes:
        lines.append("")
        lines += [f"Note: {note}" for note in notes]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="One-shot evaluation of --prompt on the first --data_amount rows of --test_data_file (CSV) with "
                    "the LLM calls and the metrics of evaluation/evaluation.py (BLEU / ROUGE with Hugging Face "
                    "evaluate, plus the metrics of the dataset: METEOR, SARI, BERTScore, F1-CheXbert, F1-RadGraph), "
                    "without a run log, TextGrad or DSPy. The values of the metrics are printed as a table; nothing "
                    "is written.")

    group = parser.add_argument_group("data and prompt")
    group.add_argument("--test_data_file", required=True, metavar="CSV",
                       help="CSV file of the examples (UTF-8, with or without a BOM). Relative paths are taken from "
                            "the current directory, then from the project root. Input -> reference columns: the "
                            "first pair the file has among "
                            + ", ".join(f"{source} -> {target}" for source, target, _ in KNOWN_COLUMNS) + ".")
    group.add_argument("--data_amount", type=int, required=True, metavar="N",
                       help="Number of examples: the first N usable rows of the file (rows with a missing or blank "
                            "input / reference are skipped). More than the file has is an error.")
    group.add_argument("--prompt", required=True,
                       help="The prompt to evaluate, as text: the system message of every request (the input is "
                            "the user message). evaluation/run_evaluation_one-shot.sh passes it as "
                            "--prompt=\"$PROMPT\".")
    group.add_argument("--dataset", choices=DATASET_NAMES, default=None,
                       help="Dataset of the file: it chooses the metrics of --metrics auto and the BERTScore preset. "
                            "Default: the one named in the path of the file (Med-EASi / mimic_cxr / mimic_iii), "
                            "else the one of its columns (Expert / Simple: med-easi).")
    group.add_argument("--input_column", default=None,
                       help="Column of the inputs (default: see --test_data_file).")
    group.add_argument("--reference_column", default=None,
                       help="Column of the references (default: see --test_data_file).")

    group = parser.add_argument_group("LLM (there is no run log: --model is required)")
    group.add_argument("--model", "--evaluation_engine", dest="model", required=True,
                       help="A TextGrad engine name (async-litellm-vllm-<model>, azure-<model>, ollama-<model>, "
                            "bedrock-<model>), a DSPy model name (openai/<model>, azure/<model>, "
                            "ollama_chat/<model>) or, with --provider, the model name of the API.")
    group.add_argument("--provider", choices=PROVIDERS, default=None,
                       help="API of .env: litellm (vLLM behind LiteLLM), ngs (Azure OpenAI-compatible), ollama, "
                            "bedrock. Default: the provider of the model name.")
    group.add_argument("--temperature", type=float, default=None,
                       help="Sampling temperature (default: 0).")
    group.add_argument("--max_tokens", type=int, default=DEFAULT_MAX_TOKENS,
                       help="Maximum number of tokens of a response (default: %(default)s).")

    group = parser.add_argument_group("requests")
    group.add_argument("--num_threads", type=int, default=None,
                       help="Concurrent requests (default: "
                            + ", ".join(f"{name} {count}" for name, count in DEFAULT_NUM_THREADS.items()) + ").")
    group.add_argument("--max_retries", type=int, default=DEFAULT_MAX_RETRIES,
                       help="Retries of a request after a transient error (connection, timeout, 429, 5xx), "
                            f"waiting {RETRY_WAIT_MIN:g}s, then twice as long each time up to {RETRY_WAIT_MAX:g}s. "
                            "A request that still fails stops the evaluation (default: %(default)s).")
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
    parser.add_argument("--verbose", action="store_true",
                        help="Also print the prompt and every input / reference / response with its scores.")
    return parser


def validate_one_shot_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject invalid values before anything is read or sent (the options shared with evaluation.py as it does)."""
    validate_args(parser, args)
    if args.data_amount < 1:
        parser.error("--data_amount must be at least 1")
    if not args.prompt.strip():
        parser.error("--prompt must not be empty")
    if not args.model.strip():
        parser.error("--model must not be empty")
    for option, value in (("--input_column", args.input_column), ("--reference_column", args.reference_column)):
        if value is not None and not value.strip():
            parser.error(f"{option} must not be empty")
    if args.input_column and args.reference_column and \
            _normalized(args.input_column) == _normalized(args.reference_column):
        parser.error("--input_column and --reference_column must be different columns")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_one_shot_args(parser, args)
    if hasattr(sys.stdout, "reconfigure"):  # e.g. a cp932 Windows console must not fail on a prompt
        sys.stdout.reconfigure(errors="replace")
    setup_console_logging(args.verbose)

    start_time = time.time()
    try:
        result = evaluate_one_shot(args)
    except (EvaluationError, LLMClientError) as error:  # LLMClientError: setup of the API client (llm_client)
        _log.error("%s", error)
        return 1
    print(render_report(result, args), flush=True)
    elapsed = format_duration(time.time() - start_time)
    if result.metric_errors:
        _log.error("done in %s without %s (see the failed metrics above)", elapsed, ", ".join(result.metric_errors))
        return 1
    _log.info("done in %s", elapsed)
    return 0


if __name__ == "__main__":
    sys.exit(main())




