r"""Per-trial scores and paired bootstrap CIs of prompt optimization methods on one test set.

Every method has several optimized prompts, one per trial (seed) of its optimization.  This script
evaluates all of them on the same test examples and tells, with confidence intervals, how much better
the reference method (``--reference_method``, default ``STextGrad``) is than every other method.

``generate`` (LLM calls)
    Evaluates every prompt of ``--prompts_csv`` on the first ``--data_amount`` usable rows of
    ``--test_data_file`` with the LLM calls and the metrics of ``evaluation/evaluation_one-shot.py``
    (those of ``evaluation/evaluation.py``: the prompt is the system message, the input the user message;
    BLEU / ROUGE plus the metrics of the dataset), and writes the responses and the scores of every
    example to ``<output_dir>/prompts/<method>__trial-<trial>.json`` (one file per prompt), plus
    ``<output_dir>/manifest.json`` (the prompts of the CSV).  A prompt whose file is there already, from
    the same prompt, LLM, temperature, test examples and metrics, is skipped: an interrupted run goes on
    where it stopped.  A file from other settings is an error (``--overwrite`` evaluates those prompts
    again).
``analyze`` (no LLM; numpy only)
    Reads those files and writes to ``<output_dir>``

    - ``per_trial_scores.csv``: the score of every method and trial on the whole test set (per-seed scores),
    - ``method_summary.csv``: per method and metric, the mean and the sample standard deviation (ddof=1)
      over the trials, and the bootstrap CI of the mean,
    - ``paired_bootstrap.csv``: per metric, the difference reference method - other method, its paired
      bootstrap CI, its p-value and the p-value adjusted with Holm's method over the comparisons of the
      metric,
    - ``bootstrap_settings.json``: the settings of the analysis,

    and prints them as tables.  The scores are multiplied by ``--scale`` (default 100).

Prompts CSV (UTF-8, with or without a BOM): one row per prompt with the columns ``method``, ``trial`` and
``prompt`` (names compared without case; ``trail`` / ``seed`` / ``run`` are read as ``trial``; other
columns are ignored; spaces around the values are dropped)::

    method,trial,prompt
    Initial Prompt,,"Simplify the text written by a medical professional."
    STextGrad,1,"You are a medical content simplifier ..."
    STextGrad,2,"..."

A method with a single row (the initial prompt, which no trial optimizes) is evaluated once for every
trial of the other methods: its trials differ only by the sampling of the LLM.

Two-level paired bootstrap
--------------------------
Each of the ``--n_bootstrap`` iterations

1. draws N test examples with replacement, the same ones for every method (paired: how hard the drawn
   examples are cancels out of the differences),
2. draws, for every method separately, as many of its trials as it has, with replacement (trial k of two
   methods come from unrelated runs: they are not paired),
3. scores every method by the mean, over its drawn trials, of the metric on the drawn examples.

The point estimate of a difference is that of the means over the trials on the whole test set; its CI is
the percentile interval of the differences of the iterations, and its two-sided p-value
``min(1, 2 * min(P(d <= 0), P(d >= 0)))`` over the iterations (each probability with +1 smoothing:
``(1 + count) / (1 + n_bootstrap)``).  The CIs cover both the spread between optimization runs and the
sampling of the test examples.

Metrics computed over all the examples are computed again on every drawn set from statistics stored per
example: ``bleu_corpus`` from the matched / possible n-grams and the lengths of every example,
``f1chexbert`` (5 observations) / ``f1chexbert_14_micro`` (micro F1) from the CheXbert labels of every
response and reference.  The other metrics are means of their values per example (``sari`` too: the
corpus SARI of evaluate is the mean of the sentence SARIs).  On the whole test set these give the values
of the evaluation (``summary``); ``analyze`` stops if they do not (a warning only for ``sari``).
The macro F1-CheXbert values are not supported.

Examples (from the project root)::

    python evaluation/paired_bootstrap.py generate --prompts_csv optimized_prompts/med-easi_qwen.csv \
        --test_data_file datasets/Med-EASi/test.csv --data_amount 300 \
        --model async-litellm-vllm-qwen3:32B --temperature 0.1 \
        --output_dir evaluation/results/paired_bootstrap/med-easi/qwen3_32B/temperature-0.1
    python evaluation/paired_bootstrap.py analyze \
        --output_dir evaluation/results/paired_bootstrap/med-easi/qwen3_32B/temperature-0.1

``bash evaluation/run_paired_bootstrap.sh`` runs both with the settings written in that script.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Dict, List, Optional, Sequence, Tuple

# This script lives in <project root>/evaluation/ next to evaluation_one-shot.py (whose evaluation it
# reuses), evaluation.py and eval_metrics.py; api_config / llm_client / result_logging are in the project
# root, the dataset helpers in experiment_py/.  evaluation/ is put first, so that ``import evaluation`` is
# evaluation.py and never the evaluation/ directory of the project root.
EVALUATION_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(EVALUATION_DIR)
EXPERIMENT_DIR = os.path.join(PROJECT_ROOT, "experiment_py")
for _path in (PROJECT_ROOT, EXPERIMENT_DIR, EVALUATION_DIR):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import numpy as np  # noqa: E402

# datasets_common, eval_metrics (before its metrics are loaded), llm_client and result_logging import neither
# the metric packages nor the API SDKs: analyze needs numpy only.
from datasets_common import DATASET_NAMES  # noqa: E402
from eval_metrics import (  # noqa: E402
    AUTO,
    BLEU_MAX_ORDER,
    BLEU_STAT_KEYS,
    CHEXBERT_5_OBSERVATIONS,
    DEFAULT_METRIC_DEVICE,
    DEFAULT_RADGRAPH_MODEL,
    EXTRA_METRICS,
    LEXICAL,
    METRIC_LABELS,
    F1CheXbertScorer,
    LexicalScorer,
    MetricSetupError,
    order_metrics,
)
from llm_client import (  # noqa: E402
    DEFAULT_MAX_RETRIES,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MIN_INTERVAL,
    DEFAULT_NUM_THREADS,
    DEFAULT_TIMEOUT,
    PROVIDERS,
    LLMClientError,
)
from result_logging import (  # noqa: E402
    describe_error,
    format_duration,
    get_logger,
    now_iso,
    setup_console_logging,
    to_jsonable,
)


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
ONE_SHOT_SCRIPT = os.path.join(EVALUATION_DIR, "evaluation_one-shot.py")
ONE_SHOT_MODULE = "evaluation_one_shot"

FORMAT_VERSION = 1
PROMPT_RECORD_TYPE = "paired_bootstrap_prompt"
MANIFEST_TYPE = "paired_bootstrap_manifest"
STATUS_FINISHED = "finished"
STATUS_INCOMPLETE = "incomplete"  # a metric or the statistics of a corpus metric failed

PROMPTS_DIRNAME = "prompts"
MANIFEST_FILENAME = "manifest.json"
PER_TRIAL_FILENAME = "per_trial_scores.csv"
METHOD_SUMMARY_FILENAME = "method_summary.csv"
PAIRED_FILENAME = "paired_bootstrap.csv"
SETTINGS_FILENAME = "bootstrap_settings.json"

# Columns of the prompts CSV (names compared in lower case, the first one found is used).
METHOD_COLUMNS: Tuple[str, ...] = ("method",)
TRIAL_COLUMNS: Tuple[str, ...] = ("trial", "trail", "seed", "run")
PROMPT_COLUMNS: Tuple[str, ...] = ("prompt", "optimized_prompt", "optimized_instructions", "instruction")
DEFAULT_TRIAL = "1"  # the trial of a method that has a single prompt when no method has several

DEFAULT_REFERENCE_METHOD = "STextGrad"
DEFAULT_N_BOOTSTRAP = 10000
DEFAULT_SEED = 0
DEFAULT_CONFIDENCE = 0.95
DEFAULT_SCALE = 100.0
CHUNK_SIZE = 1000  # bootstrap iterations drawn at a time (memory: CHUNK_SIZE x N example counts)

# The metrics analyze reports by default, those of them that every result has.
DEFAULT_REPORT_METRICS: Tuple[str, ...] = ("sari", "bleu", "bleu_corpus", "meteor", "bertscore", "f1chexbert",
                                           "f1radgraph")

# How a metric is computed from the examples of a (drawn) test set.
MEAN = "mean"                # the mean of its values per example
CORPUS_BLEU = "corpus_bleu"  # BLEU from the summed statistics BLEU_STAT_KEYS
MICRO_F1 = "micro_f1"        # 2 TP / (2 TP + FP + FN) from the summed CheXbert labels
CORPUS_METRICS: Dict[str, str] = {
    "bleu_corpus": CORPUS_BLEU,
    "f1chexbert": MICRO_F1,
    "f1chexbert_14_micro": MICRO_F1,
}
UNSUPPORTED_METRICS: Tuple[str, ...] = ("f1chexbert_5_macro", "f1chexbert_14_macro")
# Allowed difference between a value computed from the per-example values / statistics on the whole test set
# and the value of the evaluation.
TOLERANCE = 1e-9
SARI_TOLERANCE = 1e-6

_log = get_logger("evaluation.paired_bootstrap")


class BootstrapError(Exception):
    """A problem with the prompts CSV, the result files or the options."""


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _normalized(name: Any) -> str:
    return str(name).strip().lower()


def _label(metric: str) -> str:
    return METRIC_LABELS.get(metric, metric)


def load_one_shot() -> ModuleType:
    """``evaluation/evaluation_one-shot.py`` as a module (its file name has a hyphen)."""
    module = sys.modules.get(ONE_SHOT_MODULE)
    if module is not None:
        return module
    spec = importlib.util.spec_from_file_location(ONE_SHOT_MODULE, ONE_SHOT_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {ONE_SHOT_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[ONE_SHOT_MODULE] = module  # dataclasses look their module up while the file runs
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(ONE_SHOT_MODULE, None)
        raise
    return module


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #
def resolve_input_path(path: str, what: str) -> str:
    """``path`` as given (relative to the current directory), else relative to the project root."""
    candidates = [path]
    if not os.path.isabs(path):
        candidates.append(os.path.join(PROJECT_ROOT, path))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    raise BootstrapError(f"{what} not found: {path} (current directory: {os.getcwd()}, project root: "
                         f"{PROJECT_ROOT})")


def write_json(path: str, payload: Any) -> None:
    """Write ``payload`` through a temporary file (never half-written)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(to_jsonable(payload), f, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp_path)
        raise


def read_json(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as error:
        raise BootstrapError(f"{path}: cannot read the file ({describe_error(error)})") from error


def _jsonable(value: Any) -> Any:
    """``value`` as it reads back from a JSON file (tuples become lists, ...)."""
    return json.loads(json.dumps(to_jsonable(value), ensure_ascii=False))


def _sha256(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _slug(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z.+-]+", "-", text).strip("-.") or "x"


def prompt_filename(method: str, trial: str) -> str:
    return f"{_slug(method)}__trial-{_slug(trial)}.json"


# --------------------------------------------------------------------------- #
# Prompts CSV
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PromptEntry:
    """One prompt to evaluate."""

    method: str
    trial: str
    prompt: str
    repeated: bool  # the single prompt of its method, evaluated for every trial of the other methods
    row: int        # data row of the CSV (1-based, the header excluded)

    @property
    def filename(self) -> str:
        return prompt_filename(self.method, self.trial)


def _find_column(fieldnames: Sequence[str], aliases: Sequence[str]) -> Optional[str]:
    by_name = {_normalized(name): name for name in fieldnames if name is not None}
    return next((by_name[alias] for alias in aliases if alias in by_name), None)


def read_prompts_csv(path: str) -> List[PromptEntry]:
    """The prompts of the CSV, method by method in the order of the file (see the module docstring)."""
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            method_column = _find_column(fieldnames, METHOD_COLUMNS)
            trial_column = _find_column(fieldnames, TRIAL_COLUMNS)
            prompt_column = _find_column(fieldnames, PROMPT_COLUMNS)
            if method_column is None or prompt_column is None:
                raise BootstrapError(
                    f"{path}: the prompts CSV needs a method column ({' / '.join(METHOD_COLUMNS)}) and a prompt "
                    f"column ({' / '.join(PROMPT_COLUMNS)}), plus a trial column ({' / '.join(TRIAL_COLUMNS)}) "
                    f"for the methods with several prompts; its columns: {', '.join(fieldnames) or 'none'}")
            rows: List[Tuple[int, str, str, str]] = []
            for number, row in enumerate(reader, start=1):
                method = " ".join(str(row.get(method_column) or "").split())
                trial = str(row.get(trial_column) or "").strip() if trial_column else ""
                prompt = str(row.get(prompt_column) or "").strip()
                if not (method or trial or prompt):
                    continue
                if not method:
                    raise BootstrapError(f"{path}: data row {number} has no method")
                if not prompt:
                    raise BootstrapError(f"{path}: data row {number} ({method}) has no prompt")
                rows.append((number, method, trial, prompt))
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise BootstrapError(f"{path}: cannot read the prompts CSV ({describe_error(error)})") from error
    if not rows:
        raise BootstrapError(f"{path}: the prompts CSV has no prompt")

    groups: Dict[str, List[Tuple[int, str, str]]] = {}
    for number, method, trial, prompt in rows:
        groups.setdefault(method, []).append((number, trial, prompt))
    trials: List[str] = []  # the trials of the methods with several prompts, in the order of the file
    for method, group in groups.items():
        if len(group) < 2:
            continue
        for number, trial, _ in group:
            if not trial:
                raise BootstrapError(f"{path}: data row {number}: {method} has several prompts, so every one of "
                                     f"them needs a trial")
        duplicates = sorted(trial for trial, count in Counter(trial for _, trial, _ in group).items() if count > 1)
        if duplicates:
            raise BootstrapError(f"{path}: {method} has several prompts for the trial(s) {', '.join(duplicates)}")
        trials.extend(trial for _, trial, _ in group if trial not in trials)

    entries: List[PromptEntry] = []
    for method, group in groups.items():
        if len(group) == 1 and trials:
            number, _, prompt = group[0]
            entries.extend(PromptEntry(method, trial, prompt, True, number) for trial in trials)
        else:
            entries.extend(PromptEntry(method, trial or DEFAULT_TRIAL, prompt, False, number)
                           for number, trial, prompt in group)

    owners: Dict[str, Tuple[str, str]] = {}
    for entry in entries:
        owner = owners.setdefault(entry.filename, (entry.method, entry.trial))
        if owner != (entry.method, entry.trial):
            raise BootstrapError(f"{path}: {owner[0]} trial {owner[1]} and {entry.method} trial {entry.trial} would "
                                 f"share the result file {entry.filename}; rename one of them")
    return entries


# --------------------------------------------------------------------------- #
# generate
# --------------------------------------------------------------------------- #
def generation_identity(entry: PromptEntry, data: Any, choice: Any, args: argparse.Namespace,
                        metric_names: Sequence[str]) -> Dict[str, Any]:
    """What a result file must have been computed from to be reused."""
    return _jsonable({
        "format_version": FORMAT_VERSION,
        "prompt_sha256": _sha256(entry.prompt),
        "provider": choice.provider,
        "model": choice.model,
        "temperature": choice.temperature,
        "max_tokens": args.max_tokens,
        "dataset": data.dataset,
        "rows": data.rows,
        "inputs_sha256": _sha256(data.inputs),
        "references_sha256": _sha256(data.references),
        "metrics": list(metric_names),
        "bertscore_model": args.bertscore_model,
        "radgraph_model": args.radgraph_model,
    })


def existing_state(path: str, identity: Dict[str, Any]) -> str:
    """``missing``, ``done`` (reusable), ``incomplete`` (same settings, a metric failed) or ``different``."""
    if not os.path.isfile(path):
        return "missing"
    try:
        record = read_json(path)
    except BootstrapError:
        return "different"
    if not isinstance(record, dict) or record.get("type") != PROMPT_RECORD_TYPE \
            or record.get("identity") != identity:
        return "different"
    return "done" if record.get("status") == STATUS_FINISHED else "incomplete"


def evaluate_prompt(one_shot: ModuleType, entry: PromptEntry, identity: Dict[str, Any], data: Any, choice: Any,
                    client: Any, metrics: Any, num_threads: int, args: argparse.Namespace,
                    chexbert: Optional[F1CheXbertScorer], observations: Optional[List[str]],
                    reference_labels: Optional[List[List[int]]]) -> Dict[str, Any]:
    """Generate the responses of ``entry.prompt``, score them and return the record of its result file."""
    start_time = time.time()
    try:
        completions = one_shot.generate_all(client, entry.prompt, data.inputs, num_threads)
    except one_shot.GenerationError as error:
        raise one_shot.EvaluationError(f"{entry.method} trial {entry.trial}: the LLM call failed for {error}; "
                                       f"the evaluation is stopped") from error
    responses = [completion.text for completion in completions]
    try:
        score_dicts, overall, metric_errors = metrics.score(data.inputs, data.references, responses)
        lexical = next(scorer for scorer in metrics.scorers if isinstance(scorer, LexicalScorer))
        bleu_statistics = lexical.bleu_statistics(data.references, responses)
    except Exception as error:  # BLEU / ROUGE are required
        raise one_shot.EvaluationError(f"{entry.method} trial {entry.trial}: the lexical metrics (BLEU / ROUGE) "
                                       f"failed: {describe_error(error)}") from error
    statistics_errors: Dict[str, str] = {}
    labels: Optional[List[List[int]]] = None
    if chexbert is not None and chexbert.name not in metric_errors:
        try:
            labels = chexbert.labels(responses)
        except Exception as error:
            statistics_errors[chexbert.name] = describe_error(error)
    for name, message in {**metric_errors, **statistics_errors}.items():
        _log.error("%s trial %s: %s failed: %s", entry.method, entry.trial, name, message)

    examples: List[Dict[str, Any]] = []
    for index, (row, completion, scores, statistics) in enumerate(zip(data.rows, completions, score_dicts,
                                                                      bleu_statistics)):
        example: Dict[str, Any] = {
            "index": index,  # position among the test examples
            "row": row,      # data row of the test CSV
            "response": completion.text,
            "finish_reason": completion.finish_reason,
            "metrics": order_metrics(scores),
            "bleu_statistics": statistics,
        }
        if labels is not None:
            example["chexbert_labels"] = labels[index]
        examples.append(example)

    finish_reasons = Counter(str(completion.finish_reason) for completion in completions)
    truncated = sum(count for reason, count in finish_reasons.items()
                    if reason in one_shot.TRUNCATED_FINISH_REASONS)
    if truncated:
        _log.warning("%s trial %s: %d response(s) were cut at max_tokens=%d", entry.method, entry.trial, truncated,
                     args.max_tokens)
    return {
        "type": PROMPT_RECORD_TYPE,
        "format_version": FORMAT_VERSION,
        "time": now_iso(),
        "status": STATUS_INCOMPLETE if metric_errors or statistics_errors else STATUS_FINISHED,
        "method": entry.method,
        "trial": entry.trial,
        "repeated_prompt": entry.repeated,
        "prompt": entry.prompt,
        "identity": identity,
        "test_data_file": data.path,
        "input_column": data.input_column,
        "reference_column": data.reference_column,
        "dataset": data.dataset,
        "n": len(examples),
        "model": {
            "provider": choice.provider,
            "name": choice.model,
            "logged_name": choice.logged_name,
            "temperature": choice.temperature,
            "max_tokens": args.max_tokens,
            "request_options": client.request_options,
        },
        "metrics": metrics.names,
        "metric_config": metrics.config(),
        "metric_errors": metric_errors,
        "statistics_errors": statistics_errors,
        "summary": one_shot.summarize(score_dicts, overall),
        "overall_metrics": sorted(overall),
        "bleu_statistic_keys": list(BLEU_STAT_KEYS),
        "chexbert_observations": observations if labels is not None else None,
        "reference_chexbert_labels": reference_labels if labels is not None else None,
        "finish_reasons": dict(finish_reasons),
        "seconds": round(time.time() - start_time, 3),
        "examples": examples,
    }


def run_generate(args: argparse.Namespace, one_shot: ModuleType) -> int:
    prompts_csv = resolve_input_path(args.prompts_csv, "prompts CSV")
    entries = read_prompts_csv(prompts_csv)
    data = one_shot.load_test_data(args.test_data_file, args.data_amount, input_column=args.input_column,
                                   reference_column=args.reference_column, dataset=args.dataset)
    choice = one_shot.choose_model(args)
    num_threads = args.num_threads or DEFAULT_NUM_THREADS[choice.provider]
    min_interval = DEFAULT_MIN_INTERVAL[choice.provider] if args.min_interval is None else args.min_interval
    metrics, extra_metrics = one_shot.setup_metrics(args, data.dataset)
    output_dir = os.path.abspath(args.output_dir)
    prompts_dir = os.path.join(output_dir, PROMPTS_DIRNAME)

    methods: Dict[str, List[PromptEntry]] = {}
    for entry in entries:
        methods.setdefault(entry.method, []).append(entry)
    _log.info("prompts    : %s (%d prompts: %s)", prompts_csv, len(entries), "; ".join(
        f"{method} x{len(group)}{' (one prompt, repeated)' if group[0].repeated else ''}"
        for method, group in methods.items()))
    _log.info("test data  : %s", data.path)
    _log.info("examples   : the first %d of the %d usable rows (columns %s -> %s)", len(data.inputs),
              data.usable_rows, data.input_column, data.reference_column)
    _log.info("dataset    : %s (%s)", data.dataset or "unknown", data.dataset_source)
    _log.info("LLM        : %s / %s (--model: %s), temperature %g (%s), max_tokens %d", choice.provider,
              choice.model, choice.logged_name, choice.temperature, choice.temperature_source, args.max_tokens)
    _log.info("metrics    : %s", metrics.describe())
    _log.info("output     : %s", output_dir)
    warning = one_shot.raw_split_warning(data.path)
    if warning:
        _log.warning("%s", warning)
    if data.dataset is not None:
        for message in one_shot.metric_warnings(extra_metrics, data.dataset):
            _log.warning("%s", message)

    plan: List[Tuple[PromptEntry, str, Dict[str, Any]]] = []
    identities: List[Dict[str, Any]] = []
    states: Counter = Counter()
    different: List[str] = []
    for entry in entries:
        path = os.path.join(prompts_dir, entry.filename)
        identity = generation_identity(entry, data, choice, args, metrics.names)
        identities.append(identity)
        state = existing_state(path, identity)
        states[state] += 1
        if state == "different" and not args.overwrite:
            different.append(entry.filename)
        elif state != "done":
            plan.append((entry, path, identity))
    if different:
        raise BootstrapError(
            f"{len(different)} result file(s) in {prompts_dir} come from another prompt, LLM, temperature, test "
            f"set or metrics ({', '.join(different[:5])}{', ...' if len(different) > 5 else ''}): pass --overwrite "
            f"to evaluate those prompts again, or use another --output_dir")

    # The identity of every prompt lets analyze reject a result file left from other settings (e.g. by an
    # interrupted --overwrite run).
    write_json(os.path.join(output_dir, MANIFEST_FILENAME), {
        "type": MANIFEST_TYPE,
        "format_version": FORMAT_VERSION,
        "time": now_iso(),
        "prompts_csv": prompts_csv,
        "test_data_file": data.path,
        "data_amount": args.data_amount,
        "dataset": data.dataset,
        "model": {"provider": choice.provider, "name": choice.model, "temperature": choice.temperature,
                  "max_tokens": args.max_tokens},
        "prompts": [{"method": entry.method, "trial": entry.trial, "repeated_prompt": entry.repeated,
                     "file": entry.filename, "identity": identity} for entry, identity in zip(entries, identities)],
    })
    if states["done"]:
        _log.info("%d prompt(s) already evaluated with these settings are skipped", states["done"])
    if states["different"] and args.overwrite:
        _log.info("%d result file(s) from other settings are replaced (--overwrite)", states["different"])
    if not plan:
        _log.info("every prompt is evaluated: run analyze")
        return 0

    client = one_shot.build_client(choice, max_tokens=args.max_tokens, timeout=args.timeout,
                                   max_retries=args.max_retries, min_interval=min_interval, env_file=args.env_file)
    _log.info("endpoint   : %s", client.endpoint)
    try:
        metrics.load()
    except MetricSetupError as error:
        raise one_shot.EvaluationError(f"cannot set up the metrics: {error}") from error
    chexbert = next((scorer for scorer in metrics.scorers if isinstance(scorer, F1CheXbertScorer)), None)
    observations: Optional[List[str]] = None
    reference_labels: Optional[List[List[int]]] = None
    if chexbert is not None:
        try:
            observations = chexbert.observations
            reference_labels = chexbert.labels(data.references)
        except Exception as error:
            raise one_shot.EvaluationError(f"cannot label the references with CheXbert: {describe_error(error)}") \
                from error

    incomplete: List[str] = []
    for position, (entry, path, identity) in enumerate(plan, start=1):
        _log.info("[%d/%d] %s, trial %s", position, len(plan), entry.method, entry.trial)
        record = evaluate_prompt(one_shot, entry, identity, data, choice, client, metrics, num_threads, args,
                                 chexbert, observations, reference_labels)
        write_json(path, record)
        _log.info("[%d/%d] %s, trial %s: %s", position, len(plan), entry.method, entry.trial,
                  one_shot.format_scores(record["summary"]))
        if record["status"] != STATUS_FINISHED:
            incomplete.append(entry.filename)
    if incomplete:
        _log.error("%d prompt(s) have a failed metric (evaluated again by the next generate): %s", len(incomplete),
                   ", ".join(incomplete))
        return 1
    _log.info("every prompt is evaluated: run analyze")
    return 0


# --------------------------------------------------------------------------- #
# analyze: results and metrics
# --------------------------------------------------------------------------- #
@dataclass
class PromptResult:
    method: str
    trial: str
    repeated: bool
    path: str
    record: Dict[str, Any]


@dataclass(frozen=True)
class MetricSpec:
    name: str
    kind: str                         # MEAN / CORPUS_BLEU / MICRO_F1
    observations: Tuple[str, ...] = ()  # MICRO_F1: the CheXbert observations


@dataclass
class MethodData:
    name: str
    trials: List[str]
    repeated: bool
    features: Dict[str, np.ndarray]  # metric -> trials x examples x features
    scores: Dict[str, np.ndarray]    # metric -> value of every trial on the whole test set


def load_results(output_dir: str) -> Tuple[Dict[str, Any], List[PromptResult]]:
    """The manifest of ``generate`` and the result file of each of its prompts, in its order."""
    manifest_path = os.path.join(output_dir, MANIFEST_FILENAME)
    if not os.path.isfile(manifest_path):
        raise BootstrapError(f"{manifest_path} not found: run generate with this --output_dir first")
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict) or manifest.get("type") != MANIFEST_TYPE:
        raise BootstrapError(f"{manifest_path} is not the manifest of paired_bootstrap.py generate")
    prompts_dir = os.path.join(output_dir, PROMPTS_DIRNAME)
    results: List[PromptResult] = []
    missing: List[str] = []
    incomplete: List[str] = []
    stale: List[str] = []
    for item in manifest.get("prompts") or []:
        path = os.path.join(prompts_dir, item["file"])
        if not os.path.isfile(path):
            missing.append(item["file"])
            continue
        record = read_json(path)
        if not isinstance(record, dict) or record.get("type") != PROMPT_RECORD_TYPE \
                or record.get("method") != item["method"] or str(record.get("trial")) != str(item["trial"]):
            raise BootstrapError(f"{path} is not the result of {item['method']} trial {item['trial']}")
        if "identity" in item and record.get("identity") != item["identity"]:
            stale.append(item["file"])
            continue
        if record.get("status") != STATUS_FINISHED:
            incomplete.append(item["file"])
        results.append(PromptResult(item["method"], str(item["trial"]), bool(item.get("repeated_prompt")), path,
                                    record))
    if missing or stale:
        problems = []
        if missing:
            problems.append(f"{len(missing)} have no result yet ({', '.join(missing)})")
        if stale:
            problems.append(f"{len(stale)} have a result from another prompt or other settings, e.g. left by an "
                            f"interrupted --overwrite run ({', '.join(stale)})")
        raise BootstrapError(f"of the prompts of {manifest_path}, {'; '.join(problems)}: run generate again")
    if not results:
        raise BootstrapError(f"{manifest_path} lists no prompt")
    if incomplete:
        _log.warning("a metric failed for %d prompt(s) (it is left out): %s", len(incomplete), ", ".join(incomplete))
    expected = {os.path.basename(result.path) for result in results}
    if os.path.isdir(prompts_dir):
        ignored = sorted(name for name in os.listdir(prompts_dir) if name.endswith(".json") and name not in expected)
        if ignored:
            _log.warning("%d result file(s) of prompts that are not in the manifest are ignored: %s", len(ignored),
                         ", ".join(ignored))
    return manifest, results


def check_same_test_set(results: Sequence[PromptResult]) -> int:
    """Every result must come from the same test examples and LLM; the number of examples."""
    keys = ("provider", "model", "temperature", "max_tokens", "dataset", "rows", "inputs_sha256",
            "references_sha256")
    first = results[0]
    for result in results:
        identity = result.record.get("identity") or {}
        different = [key for key in keys if identity.get(key) != (first.record.get("identity") or {}).get(key)]
        if different:
            raise BootstrapError(f"{result.path} differs from {first.path} in {', '.join(different)}: every prompt "
                                 f"must be evaluated on the same test examples with the same LLM")
        if len(result.record.get("examples") or []) != len(first.record.get("examples") or []):
            raise BootstrapError(f"{result.path} and {first.path} have different numbers of examples")
    count = len(first.record.get("examples") or [])
    if count < 2:
        raise BootstrapError(f"the results have {count} example(s): the bootstrap needs at least 2")
    return count


def _example_metric_names(record: Dict[str, Any]) -> set:
    """The per-example metrics that every example of ``record`` has."""
    examples = record.get("examples") or []
    names: Optional[set] = None
    for example in examples:
        present = {name for name, value in (example.get("metrics") or {}).items() if _is_number(value)}
        names = present if names is None else names & present
    return names or set()


def _has_bleu_statistics(record: Dict[str, Any]) -> bool:
    return all(len(example.get("bleu_statistics") or []) == len(BLEU_STAT_KEYS)
               for example in record.get("examples") or [])


def _has_chexbert_labels(record: Dict[str, Any]) -> bool:
    observations = record.get("chexbert_observations")
    references = record.get("reference_chexbert_labels")
    if not observations or not references or len(references) != len(record.get("examples") or []):
        return False
    return all(len(example.get("chexbert_labels") or []) == len(observations)
               for example in record.get("examples") or [])


def resolve_metric_specs(results: Sequence[PromptResult], requested: str) -> List[MetricSpec]:
    """The metrics to report: ``--report_metrics`` (``auto``: those of :data:`DEFAULT_REPORT_METRICS` that every
    result has)."""
    per_example = set.intersection(*(_example_metric_names(result.record) for result in results))
    bleu_ready = all(_has_bleu_statistics(result.record) for result in results)
    chexbert_ready = all(_has_chexbert_labels(result.record) for result in results)
    observations: Tuple[str, ...] = ()
    if chexbert_ready:
        observations = tuple(results[0].record["chexbert_observations"])
        if any(tuple(result.record["chexbert_observations"]) != observations for result in results):
            raise BootstrapError("the results label different CheXbert observations")
        if any(result.record["reference_chexbert_labels"] != results[0].record["reference_chexbert_labels"]
               for result in results):
            raise BootstrapError("the results have different CheXbert labels of the references")

    def spec(name: str) -> Optional[MetricSpec]:
        kind = CORPUS_METRICS.get(name)
        if kind == CORPUS_BLEU:
            return MetricSpec(name, kind) if bleu_ready else None
        if kind == MICRO_F1:
            if not chexbert_ready:
                return None
            chosen = tuple(CHEXBERT_5_OBSERVATIONS) if name == "f1chexbert" else observations
            if any(observation not in observations for observation in chosen):
                raise BootstrapError(f"the CheXbert labels do not cover {', '.join(chosen)}")
            return MetricSpec(name, kind, chosen)
        return MetricSpec(name, MEAN) if name in per_example else None

    available = sorted(per_example) + [name for name in CORPUS_METRICS if spec(name) is not None]
    if _normalized(requested) == AUTO:
        specs = [item for item in (spec(name) for name in DEFAULT_REPORT_METRICS) if item is not None]
        if not specs:
            raise BootstrapError(f"none of {', '.join(DEFAULT_REPORT_METRICS)} is in every result; choose among "
                                 f"{', '.join(available) or 'none'} with --report_metrics")
        return specs
    specs = []
    for name in (part.strip().lower() for part in requested.split(",")):
        if not name or any(item.name == name for item in specs):
            continue
        if name in UNSUPPORTED_METRICS:
            raise BootstrapError(f"--report_metrics: {name} (a macro F1) cannot be computed per drawn set; use "
                                 f"f1chexbert or f1chexbert_14_micro")
        item = spec(name)
        if item is None:
            raise BootstrapError(f"--report_metrics: {name} is not in every result (available: "
                                 f"{', '.join(available) or 'none'})")
        specs.append(item)
    if not specs:
        raise BootstrapError("--report_metrics names no metric")
    return specs


def metric_features(spec: MetricSpec, record: Dict[str, Any]) -> np.ndarray:
    """examples x features: what is summed over a drawn set of examples to compute the metric."""
    examples = record["examples"]
    if spec.kind == MEAN:
        return np.array([[float(example["metrics"][spec.name])] for example in examples], dtype=np.float64)
    if spec.kind == CORPUS_BLEU:
        return np.array([example["bleu_statistics"] for example in examples], dtype=np.float64)
    columns = [list(record["chexbert_observations"]).index(name) for name in spec.observations]
    hypotheses = np.array([example["chexbert_labels"] for example in examples], dtype=bool)[:, columns]
    references = np.array(record["reference_chexbert_labels"], dtype=bool)[:, columns]
    return np.stack([(hypotheses & references).sum(axis=1), (hypotheses & ~references).sum(axis=1),
                     (~hypotheses & references).sum(axis=1)], axis=1).astype(np.float64)


def corpus_bleu(sums: np.ndarray) -> np.ndarray:
    """BLEU from the statistics :data:`BLEU_STAT_KEYS` summed over the examples (last axis), as evaluate's
    ``bleu`` computes it (no smoothing); 0 without any token in the responses or in the references."""
    order = BLEU_MAX_ORDER
    matches, possible = sums[..., :order], sums[..., order:2 * order]
    length, reference_length = sums[..., 2 * order], sums[..., 2 * order + 1]
    precisions = np.where(possible > 0, matches / np.where(possible > 0, possible, 1.0), 0.0)
    log_precisions = np.log(np.where(precisions > 0, precisions, 1.0))
    geometric_mean = np.where(np.all(precisions > 0, axis=-1), np.exp((log_precisions / order).sum(axis=-1)), 0.0)
    valid = (length > 0) & (reference_length > 0)
    ratio = np.where(valid, length / np.where(reference_length > 0, reference_length, 1.0), 1.0)
    brevity_penalty = np.where(ratio > 1.0, 1.0, np.exp(1.0 - 1.0 / ratio))
    return np.where(valid, geometric_mean * brevity_penalty, 0.0)


def micro_f1(sums: np.ndarray) -> np.ndarray:
    """``2 TP / (2 TP + FP + FN)`` from (TP, FP, FN) summed over the examples (last axis); 0 without any."""
    true_positives = sums[..., 0]
    denominator = 2.0 * true_positives + sums[..., 1] + sums[..., 2]
    return np.where(denominator > 0, 2.0 * true_positives / np.where(denominator > 0, denominator, 1.0), 0.0)


def metric_values(spec: MetricSpec, sums: np.ndarray, count: int) -> np.ndarray:
    """The metric of drawn sets of ``count`` examples from their summed features (last axis)."""
    if spec.kind == MEAN:
        return sums[..., 0] / count
    if spec.kind == CORPUS_BLEU:
        return corpus_bleu(sums)
    return micro_f1(sums)


def check_against_summary(spec: MetricSpec, result: PromptResult, value: float) -> None:
    """The value on the whole test set must be that of the evaluation (``summary``)."""
    expected = (result.record.get("summary") or {}).get(spec.name)
    if not _is_number(expected):
        return
    difference = abs(value - float(expected))
    if spec.name == "sari":
        if difference > SARI_TOLERANCE:
            _log.warning("%s: the mean of the per-example SARI (%.8f) differs from the corpus SARI of the evaluation "
                         "(%.8f); the mean is used", result.path, value, expected)
    elif difference > TOLERANCE:
        raise BootstrapError(f"{result.path}: {spec.name} computed from the per-example values is {value:.10f}, but "
                             f"the evaluation computed {float(expected):.10f}")


def build_method_data(results: Sequence[PromptResult], specs: Sequence[MetricSpec], count: int) -> List[MethodData]:
    """The results grouped by method (in the order of the manifest), with their features and scores."""
    grouped: Dict[str, List[PromptResult]] = {}
    for result in results:
        grouped.setdefault(result.method, []).append(result)
    methods: List[MethodData] = []
    for name, group in grouped.items():
        features: Dict[str, np.ndarray] = {}
        scores: Dict[str, np.ndarray] = {}
        for spec in specs:
            stacked = np.stack([metric_features(spec, result.record) for result in group])  # trials x N x F
            values = metric_values(spec, stacked.sum(axis=1), count)
            for result, value in zip(group, values):
                check_against_summary(spec, result, float(value))
            features[spec.name] = stacked
            scores[spec.name] = values
        methods.append(MethodData(name, [result.trial for result in group], all(r.repeated for r in group),
                                  features, scores))
    return methods


# --------------------------------------------------------------------------- #
# analyze: bootstrap and statistics
# --------------------------------------------------------------------------- #
def run_bootstrap(methods: Sequence[MethodData], specs: Sequence[MetricSpec], count: int, n_bootstrap: int,
                  seed: int) -> Dict[str, Dict[str, np.ndarray]]:
    """Two-level paired bootstrap: metric -> method -> its score in every iteration.

    In an iteration every method is scored on the same drawn examples, each method on its own drawn trials;
    the draws of an iteration are shared by all the metrics.
    """
    rng = np.random.default_rng(seed)
    example_probabilities = np.full(count, 1.0 / count)
    flat = {spec.name: {method.name: method.features[spec.name].transpose(1, 0, 2).reshape(count, -1)
                        for method in methods} for spec in specs}
    draws = {spec.name: {method.name: np.empty(n_bootstrap) for method in methods} for spec in specs}
    for start in range(0, n_bootstrap, CHUNK_SIZE):
        size = min(CHUNK_SIZE, n_bootstrap - start)
        example_counts = rng.multinomial(count, example_probabilities, size=size).astype(np.float64)
        trial_weights = {}
        for method in methods:
            trials = len(method.trials)
            trial_weights[method.name] = rng.multinomial(trials, np.full(trials, 1.0 / trials),
                                                         size=size).astype(np.float64) / trials
        for spec in specs:
            for method in methods:
                sums = (example_counts @ flat[spec.name][method.name]).reshape(size, len(method.trials), -1)
                values = metric_values(spec, sums, count)  # size x trials
                draws[spec.name][method.name][start:start + size] = (trial_weights[method.name] * values).sum(axis=1)
    return draws


def percentile_interval(values: np.ndarray, confidence: float) -> Tuple[float, float]:
    alpha = 1.0 - confidence
    low, high = np.quantile(values, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def bootstrap_p_value(differences: np.ndarray) -> float:
    """Two-sided p-value of ``difference = 0`` from the bootstrap differences (+1 smoothing)."""
    total = differences.size + 1.0
    below = (1.0 + np.count_nonzero(differences <= 0)) / total
    above = (1.0 + np.count_nonzero(differences >= 0)) / total
    return float(min(1.0, 2.0 * min(below, above)))


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    """Holm's step-down adjustment of a family of p-values."""
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted = [1.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def find_method(methods: Sequence[MethodData], name: str) -> MethodData:
    wanted = " ".join(name.split()).lower()
    for method in methods:
        if method.name.lower() == wanted:
            return method
    raise BootstrapError(f"--reference_method {name!r} is not among the methods: "
                         f"{', '.join(method.name for method in methods)}")


# --------------------------------------------------------------------------- #
# analyze: outputs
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


def write_csv(path: str, headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    tmp_path = f"{path}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(rows)
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp_path)
        raise


def _csv_number(value: Optional[float]) -> str:
    return "" if value is None or not np.isfinite(value) else f"{value:.6f}"


def run_analyze(args: argparse.Namespace) -> int:
    output_dir = os.path.abspath(args.output_dir)
    manifest, results = load_results(output_dir)
    count = check_same_test_set(results)
    specs = resolve_metric_specs(results, args.report_metrics)
    methods = build_method_data(results, specs, count)
    reference = find_method(methods, args.reference_method)
    others = [method for method in methods if method is not reference]
    if not others:
        raise BootstrapError("there is no other method to compare the reference method with")
    scale, confidence = args.scale, args.confidence
    digits = 2 if scale >= 100 else 4
    model = manifest.get("model") or {}
    _log.info("results    : %s (%d prompts, %d methods, %d test examples)", output_dir, len(results), len(methods),
              count)
    _log.info("LLM        : %s / %s, temperature %s", model.get("provider"), model.get("name"),
              model.get("temperature"))
    _log.info("metrics    : %s", ", ".join(spec.name for spec in specs))
    _log.info("bootstrap  : %d iterations (seed %d), %g%% CIs, reference method %s", args.n_bootstrap, args.seed,
              100 * confidence, reference.name)

    draws = run_bootstrap(methods, specs, count, args.n_bootstrap, args.seed)

    # Per-trial scores.
    trial_rows: List[List[Any]] = []
    trial_table: List[List[str]] = []
    for method in methods:
        for position, trial in enumerate(method.trials):
            values = [float(method.scores[spec.name][position]) * scale for spec in specs]
            trial_rows.append([method.name, trial, method.repeated, count] + [_csv_number(value) for value in values])
            trial_table.append([method.name, trial] + [f"{value:.{digits}f}" for value in values])
    write_csv(os.path.join(output_dir, PER_TRIAL_FILENAME),
              ["method", "trial", "repeated_prompt", "n_examples"] + [spec.name for spec in specs], trial_rows)

    # Methods: mean / std over the trials, bootstrap CI of the mean.
    summary_rows: List[List[Any]] = []
    summary_table: List[List[str]] = []
    for method in methods:
        cells = [method.name, str(len(method.trials))]
        for spec in specs:
            values = method.scores[spec.name] * scale
            mean = float(values.mean())
            std = float(values.std(ddof=1)) if values.size > 1 else None
            low, high = percentile_interval(draws[spec.name][method.name] * scale, confidence)
            summary_rows.append([method.name, spec.name, len(method.trials), count, _csv_number(mean), _csv_number(std),
                                 _csv_number(low), _csv_number(high)])
            spread = f" ± {std:.{digits}f}" if std is not None else ""
            cells.append(f"{mean:.{digits}f}{spread} [{low:.{digits}f}, {high:.{digits}f}]")
        summary_table.append(cells)
    write_csv(os.path.join(output_dir, METHOD_SUMMARY_FILENAME),
              ["method", "metric", "n_trials", "n_examples", "mean", "std", "ci_low", "ci_high"], summary_rows)

    # Paired differences: reference - other, Holm over the comparisons of a metric.
    paired_rows: List[List[Any]] = []
    paired_table: List[List[str]] = []
    alpha = 1.0 - confidence
    for spec in specs:
        reference_mean = float(reference.scores[spec.name].mean())
        comparisons = []
        for other in others:
            differences = draws[spec.name][reference.name] - draws[spec.name][other.name]
            other_mean = float(other.scores[spec.name].mean())
            low, high = percentile_interval(differences, confidence)
            comparisons.append((other, other_mean, reference_mean - other_mean, low, high,
                                bootstrap_p_value(differences)))
        adjusted = holm_adjust([item[5] for item in comparisons])
        for (other, other_mean, delta, low, high, p_value), p_holm in zip(comparisons, adjusted):
            significant = p_holm < alpha
            paired_rows.append([spec.name, reference.name, other.name, len(reference.trials), len(other.trials), count,
                                _csv_number(reference_mean * scale), _csv_number(other_mean * scale),
                                _csv_number(delta * scale), _csv_number(low * scale), _csv_number(high * scale),
                                f"{p_value:.6f}", f"{p_holm:.6f}", significant])
            paired_table.append([_label(spec.name), f"{reference.name} - {other.name}", f"{delta * scale:+.{digits}f}",
                                 f"[{low * scale:+.{digits}f}, {high * scale:+.{digits}f}]", f"{p_value:.4f}",
                                 f"{p_holm:.4f}", "*" if significant else ""])
    write_csv(os.path.join(output_dir, PAIRED_FILENAME),
              ["metric", "method_a", "method_b", "n_trials_a", "n_trials_b", "n_examples", "mean_a", "mean_b", "delta",
               "ci_low", "ci_high", "p_value", "p_holm", "significant"], paired_rows)

    write_json(os.path.join(output_dir, SETTINGS_FILENAME), {
        "time": now_iso(),
        "output_dir": output_dir,
        "reference_method": reference.name,
        "metrics": [{"name": spec.name, "computation": spec.kind, "observations": list(spec.observations) or None}
                    for spec in specs],
        "n_bootstrap": args.n_bootstrap,
        "seed": args.seed,
        "confidence": confidence,
        "scale": scale,
        "p_value": "two-sided: min(1, 2 * min(P(d <= 0), P(d >= 0))) with (1 + count) / (1 + n_bootstrap); "
                   "Holm over the comparisons of a metric",
        "resampling": "two-level paired bootstrap: test examples shared by all methods, trials per method",
        "n_examples": count,
        "methods": [{"method": method.name, "trials": method.trials, "repeated_prompt": method.repeated}
                    for method in methods],
        "manifest": manifest,
        "versions": {"numpy": np.__version__, "python": sys.version.split()[0]},
    })

    labels = [_label(spec.name) for spec in specs]
    scale_note = f" (x{scale:g})" if scale != 1 else ""
    print("\n".join([
        "",
        f"Per-trial scores on the {count} test examples{scale_note}",
        format_table(["Method", "Trial"] + labels, trial_table, "ll" + "r" * len(specs)),
        "",
        f"Methods: mean ± std over the trials [{100 * confidence:g}% bootstrap CI]{scale_note}",
        format_table(["Method", "Trials"] + labels, summary_table, "lr" + "r" * len(specs)),
        "",
        f"Paired bootstrap ({args.n_bootstrap} iterations, {100 * confidence:g}% CI; * : Holm-adjusted p < {alpha:g})"
        f"{scale_note}",
        format_table(["Metric", "Comparison", "Delta", "CI", "p", "p (Holm)", ""], paired_table, "llrrrrl"),
        "",
        f"Written to {output_dir}: {PER_TRIAL_FILENAME}, {METHOD_SUMMARY_FILENAME}, {PAIRED_FILENAME}, "
        f"{SETTINGS_FILENAME}",
    ]), flush=True)
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate several optimized prompts per method on the same test examples (generate), then report "
                    "the per-trial scores and two-level paired bootstrap CIs of the differences between the methods "
                    "(analyze).")
    commands = parser.add_subparsers(dest="command", required=True, metavar="{generate,analyze}")

    generate = commands.add_parser(
        "generate", help="evaluate every prompt of --prompts_csv (LLM calls; resumable)",
        description="Evaluate every prompt of --prompts_csv on the first --data_amount usable rows of "
                    "--test_data_file with the LLM calls and the metrics of evaluation/evaluation_one-shot.py, and "
                    "write one result file per prompt to <output_dir>/prompts/. Prompts already evaluated with the "
                    "same settings are skipped.")
    group = generate.add_argument_group("prompts, data and output")
    group.add_argument("--prompts_csv", required=True, metavar="CSV",
                       help="CSV with the columns method, trial (or trail / seed / run) and prompt; a method with a "
                            "single row is evaluated once for every trial of the other methods.")
    group.add_argument("--output_dir", required=True,
                       help="Directory of the result files (prompts/, manifest.json) and of the outputs of analyze.")
    group.add_argument("--overwrite", action="store_true",
                       help="Evaluate again the prompts whose result file comes from another prompt, LLM, "
                            "temperature, test set or metrics (instead of stopping); those evaluated with the current "
                            "settings are still skipped.")
    group.add_argument("--test_data_file", required=True, metavar="CSV",
                       help="Test CSV, as for evaluation_one-shot.py (Expert -> Simple, findings -> impression or "
                            "x -> y columns).")
    group.add_argument("--data_amount", type=int, required=True, metavar="N",
                       help="Number of test examples: the first N usable rows of the file.")
    group.add_argument("--dataset", choices=DATASET_NAMES, default=None,
                       help="Dataset of the file (default: from its path or columns).")
    group.add_argument("--input_column", default=None, help="Column of the inputs (default: automatic).")
    group.add_argument("--reference_column", default=None, help="Column of the references (default: automatic).")

    group = generate.add_argument_group("LLM")
    group.add_argument("--model", "--evaluation_engine", dest="model", required=True,
                       help="A TextGrad engine name (async-litellm-vllm-<model>, ...), a DSPy model name "
                            "(openai/<model>, ...) or, with --provider, the model name of the API.")
    group.add_argument("--provider", choices=PROVIDERS, default=None,
                       help="API of .env (default: the provider of the model name).")
    group.add_argument("--temperature", type=float, default=None, help="Sampling temperature (default: 0).")
    group.add_argument("--max_tokens", type=int, default=DEFAULT_MAX_TOKENS,
                       help="Maximum number of tokens of a response (default: %(default)s).")
    group.add_argument("--num_threads", type=int, default=None, help="Concurrent requests (default: per provider).")
    group.add_argument("--max_retries", type=int, default=DEFAULT_MAX_RETRIES,
                       help="Retries of a request after a transient error (default: %(default)s).")
    group.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                       help="Seconds per request (default: %(default)s).")
    group.add_argument("--min_interval", type=float, default=None,
                       help="Minimum seconds between the starts of two requests (default: per provider).")
    group.add_argument("--env_file", default=None, help="API settings (default: .env of the project root).")

    group = generate.add_argument_group("metrics (see evaluation/eval_metrics.py)")
    group.add_argument("--metrics", type=str.lower, default=AUTO,
                       help=f"Further metrics: {AUTO} (default: those of the dataset), {LEXICAL} or a comma-separated "
                            f"list of {', '.join(EXTRA_METRICS)}.")
    group.add_argument("--metric_device", type=str.lower, default=DEFAULT_METRIC_DEVICE,
                       help="Device of BERTScore / F1-CheXbert / F1-RadGraph: cpu (default), cuda, cuda:N or auto.")
    group.add_argument("--bertscore_model", default=None, help="BERTScore model instead of the preset of the dataset.")
    group.add_argument("--radgraph_model", default=DEFAULT_RADGRAPH_MODEL,
                       help="model_type of F1-RadGraph (default: %(default)s).")
    generate.add_argument("--verbose", action="store_true", help="Also print the debug messages.")

    analyze = commands.add_parser(
        "analyze", help="per-trial scores and paired bootstrap CIs from the result files (no LLM)",
        description="Read the result files of generate in --output_dir and write per_trial_scores.csv, "
                    "method_summary.csv, paired_bootstrap.csv and bootstrap_settings.json there.")
    analyze.add_argument("--output_dir", required=True, help="--output_dir of generate.")
    analyze.add_argument("--reference_method", default=DEFAULT_REFERENCE_METHOD,
                         help="Method compared with every other one (default: %(default)s).")
    analyze.add_argument("--report_metrics", default=AUTO,
                         help=f"Comma-separated metrics to report, e.g. sari,bleu,bleu_corpus,meteor,bertscore "
                              f"(default {AUTO}: those of {', '.join(DEFAULT_REPORT_METRICS)} that every result has). "
                              f"Any per-example metric of the results, bleu_corpus, f1chexbert or f1chexbert_14_micro.")
    analyze.add_argument("--n_bootstrap", type=int, default=DEFAULT_N_BOOTSTRAP,
                         help="Bootstrap iterations (default: %(default)s).")
    analyze.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed of the draws (default: %(default)s).")
    analyze.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE,
                         help="Confidence level of the CIs; 1 - confidence is the level of the tests "
                              "(default: %(default)s).")
    analyze.add_argument("--scale", type=float, default=DEFAULT_SCALE,
                         help="Factor of the scores in the outputs, which are on the 0..1 scale (default: %(default)s).")
    analyze.add_argument("--verbose", action="store_true", help="Also print the debug messages.")
    return parser


def validate_generate_args(parser: argparse.ArgumentParser, args: argparse.Namespace, one_shot: ModuleType) -> None:
    one_shot.validate_args(parser, args)
    if args.data_amount < 1:
        parser.error("--data_amount must be at least 1")
    if not args.model.strip():
        parser.error("--model must not be empty")


def validate_analyze_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.n_bootstrap < 1:
        parser.error("--n_bootstrap must be at least 1")
    if not 0.0 < args.confidence < 1.0:
        parser.error("--confidence must be between 0 and 1")
    if not args.scale > 0:
        parser.error("--scale must be positive")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # e.g. a cp932 Windows console must not fail on a prompt
        sys.stdout.reconfigure(errors="replace")
    setup_console_logging(args.verbose)
    start_time = time.time()
    if args.command == "generate":
        one_shot = load_one_shot()
        validate_generate_args(parser, args, one_shot)
        try:
            code = run_generate(args, one_shot)
        except (one_shot.EvaluationError, BootstrapError, LLMClientError) as error:
            _log.error("%s", error)
            return 1
    else:
        validate_analyze_args(parser, args)
        try:
            code = run_analyze(args)
        except BootstrapError as error:
            _log.error("%s", error)
            return 1
    _log.info("done in %s", format_duration(time.time() - start_time))
    return code


if __name__ == "__main__":
    sys.exit(main())
