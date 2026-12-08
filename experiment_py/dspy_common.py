r"""Data loading, metric and run-log helpers of the DSPy prompt-optimization scripts.

``dspy_copro.py`` / ``dspy_miprov2.py`` / ``dspy_gepa.py`` share ``--dataset`` /
``--region`` (defined in ``datasets_common.py``, which the TextGrad scripts use
as well) plus ``--data_dir`` (see :func:`add_dataset_arguments`):

``med-easi`` -> task ``Med-EASi``
    Simplify a text written by a medical professional: the ``Expert`` ->
    ``Simple`` columns of ``datasets/Med-EASi/{train,validation,test}.csv``
    (1397 / 197 / 300 examples).
``mimic-cxr`` -> task ``mimic_cxr``
    Summarize the ``findings`` section of a chest X-ray radiology report into an
    ``impression``: the first 1400 rows of
    ``datasets/mimic_cxr/mimic_cxr_sectioned.csv`` that have both sections,
    split 1000 / 200 / 200 train / val / test in file order.
``mimic-iii`` -> task ``mimic_iii`` (default region ``MR_abdomen``) / ``mimic_iii_<region>``
    Summarize the ``findings`` section of a radiology report of ``--region``
    into an ``impression``: the first 1061 rows of
    ``datasets/mimic_iii/<region>/<region>_test.csv`` that have both sections,
    split 700 / 161 / 200 in file order.  Every region is split out of its
    ``_test.csv`` file, so a region with too few rows there fails to load.

The dataset definitions (task names, regions, starting prompts, input / output
descriptions, the wording of GEPA's feedback) live in ``datasets_common.py``;
the names the DSPy scripts use are re-exported here.  This module adds what only
the DSPy scripts need: the raw data directory (:func:`resolve_dataset`,
``--data_dir``), the splits (:func:`load_splits`) and the DSPy side of the run
log shared with the TextGrad scripts (see ``result_logging.py``):
:func:`percent_to_unit` (DSPy's ``Evaluate`` percentages -> the 0..1 scale of
the run log), :func:`lm_description` (``run_start.models``),
:func:`log_evaluation` (``eval`` lines of the scripts' own evaluations),
:func:`batch_record` (every candidate evaluation the optimizer makes -- DSPy's
``EvaluationResult.results`` -- as ``extra.batch`` of its ``round`` line:
prompt, input, reference, response, reasoning, metric score and GEPA's
feedback of every example, aligned by position like the ``extra.batch`` of the
TextGrad rounds, see :func:`evaluation_rows` / :func:`example_index_map`),
:func:`render_prompt` (the messages the adapter sends, i.e. the full prompt
used), :func:`run_log_events_path` (the event log ``<output>_events.jsonl``)
and :func:`enable_lm_events` / :func:`make_lm_event_callback` (every LM call as
an ``event`` line of the event log, with ``--log_events all``).

LM disk cache: :func:`enable_disk_cache_closer` /
:func:`make_disk_cache_closer_callback` close the SQLite connections of DSPy's
short-lived worker threads to the disk cache after each of their LM calls
(:func:`close_thread_disk_cache`); otherwise they pile up until a run fails
with ``Too many open files``.  The scripts enable it right after configuring
the cache.

Token budget (matched compute, ``token_budget.py``): :func:`enable_token_meter`
/ :func:`make_token_meter_callback` charge every LM call to the token meter of
the run before it is sent -- under role ``task`` / phase ``evaluation`` while a
candidate is evaluated, else under the role of the optimizer's proposal LM /
phase ``proposal`` -- so that a run with ``--token_budget`` /
``--token_budget_from`` stops at its budget (``token_budget.TokenBudgetExceeded``);
:func:`report_instructions` keeps the best instructions so far in
``run.final``, i.e. what such a run reports.  The scripts open their run with
``token_budget.MeteredRunLog`` and exclude their final test evaluations
(``token_budget.excluded``).

The metric is the one of ``metrics_common.py`` selected with ``--metric``
(``metrics_common.add_metric_arguments``; ``new``, the default, is the metric
of the dataset -- Med-EASi: SARI, MIMIC-CXR: the mean of ROUGE, F1-RadGraph
and F1-CheXbert, MIMIC-III: the mean of ROUGE and F1-RadGraph --, ``old`` the
mean of BLEU-1..4 / ROUGE-1/2/L), shared with the TextGrad scripts: the
scripts build its ``metrics_common.Scorer`` (``scorer_from_args``) and pass it
to :func:`build_average_metric` (the metric of COPRO / MIPROv2; GEPA wraps the
same scores with textual feedback in ``dspy_gepa.build_metric``) and
:func:`eval_dataset` (the scripts' own validation / test evaluations, which
:func:`log_evaluation` writes); :func:`summarize_scores` is re-exported from
there.

The splits are those of the TextGrad tasks
(``stable_textgrad/tasks/{med_easi,mimic_cxr,mimic_iii}.py``), so the
DSPy and the TextGrad experiments optimize and evaluate on the same examples.
They are re-implemented here instead of being imported, so the DSPy environment
does not need TextGrad: keep both in sync.  (TextGrad writes its splits to CSV
files in its cache and reads them back, which can only make a difference for
degenerate cells such as a bare ``NA``.)

The task name is the ``{task}`` part of the result file names of the scripts.

This is a helper module, not an experiment: it has no runner in ``bash_scripts/``.
It does not import ``dspy`` at import time (the scripts set ``DSPY_CACHEDIR``
before DSPy is imported; only :func:`make_lm_event_callback` /
:func:`enable_lm_events` / :func:`close_thread_disk_cache` /
:func:`make_disk_cache_closer_callback` / :func:`enable_disk_cache_closer` /
:func:`make_token_meter_callback` /
:func:`enable_token_meter` / :func:`render_prompt` import it when called):
:func:`load_splits` returns plain ``(input, target)`` pairs, which the scripts
turn into ``dspy.Example`` objects.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from tqdm import tqdm

# ``datasets_common`` / ``metrics_common`` live next to this file, ``result_logging`` in the project root.
_SCRIPT_DIR: str = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT: str = os.path.dirname(_SCRIPT_DIR)
for _path in (_PROJECT_ROOT, _SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from result_logging import (  # noqa: E402
    LOG_EVENTS_ALL,
    RunLog,
    RunLogger,
    prepare_events_log,
    to_jsonable,
    to_serializable,
)
# The metric shared with the TextGrad scripts (summarize_scores is re-exported).
from metrics_common import AVERAGE_KEY, Scorer, summarize_scores  # noqa: E402
# The token meter of the run (matched compute; token_budget imports neither DSPy nor TextGrad).
from token_budget import SPLIT_TRAIN, SPLIT_VAL, charge_messages, get_meter, record_output  # noqa: E402

# Dataset definitions shared with the TextGrad scripts, re-exported for the DSPy scripts.
from datasets_common import (  # noqa: E402
    AVAILABLE_REGIONS,
    DATASET_NAMES,
    DATASET_TASKS,
    DEFAULT_REGION,
    IMPRESSION_DESC,
    IMPRESSION_FEEDBACK,
    MED_EASI,
    MED_EASI_FEEDBACK,
    MIMIC_CXR,
    MIMIC_III,
    REGION_PHRASES,
    DatasetConfig,
    FeedbackWording,
    describe_region,
    resolve_task_name,
    validate_dataset_args,
)
from datasets_common import add_dataset_arguments as _add_common_dataset_arguments  # noqa: E402
from datasets_common import resolve_dataset as _resolve_common_dataset  # noqa: E402

__all__ = [
    # re-exported from datasets_common
    "AVAILABLE_REGIONS",
    "DATASET_NAMES",
    "DATASET_TASKS",
    "DEFAULT_REGION",
    "IMPRESSION_DESC",
    "IMPRESSION_FEEDBACK",
    "MED_EASI",
    "MED_EASI_FEEDBACK",
    "MIMIC_CXR",
    "MIMIC_III",
    "REGION_PHRASES",
    "DatasetConfig",
    "FeedbackWording",
    "describe_region",
    "resolve_task_name",
    "validate_dataset_args",
    # DSPy data loading
    "DEFAULT_DATA_DIRS",
    "MED_EASI_SPLIT_FILES",
    "MIMIC_CXR_SPLIT_SIZES",
    "MIMIC_III_SPLIT_SIZES",
    "SPLIT_NAMES",
    "Pair",
    "Splits",
    "add_dataset_arguments",
    "load_splits",
    "resolve_data_dir",
    "resolve_dataset",
    # metric (metrics_common.py; summarize_scores is re-exported from there)
    "build_average_metric",
    "eval_dataset",
    "summarize_scores",
    # run log (result_logging.py)
    "INPUT_FIELD",
    "OUTPUT_FIELD",
    "REASONING_FIELD",
    "batch_record",
    "enable_lm_events",
    "evaluation_rows",
    "example_index_map",
    "lm_description",
    "log_evaluation",
    "make_lm_event_callback",
    "percent_to_unit",
    "render_prompt",
    "run_log_events_path",
    # LM disk cache (dspy.cache)
    "close_thread_disk_cache",
    "enable_disk_cache_closer",
    "make_disk_cache_closer_callback",
    # token budget (token_budget.py)
    "TOKEN_PHASE_EVALUATION",
    "TOKEN_PHASE_PROPOSAL",
    "TOKEN_ROLE_TASK",
    "enable_token_meter",
    "make_token_meter_callback",
    "report_instructions",
]

# Project root (= parent of experiment_py/), used to resolve relative data paths.
PROJECT_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (input text, target text) of one example, and the (train, val, test) splits.
Pair = Tuple[Any, Any]
Splits = Tuple[List[Pair], List[Pair], List[Pair]]


# --------------------------------------------------------------------------- #
# Raw data locations and splits (DSPy only)
# --------------------------------------------------------------------------- #
# Default ``--data_dir`` of each dataset (the first existing one is used).
DEFAULT_DATA_DIRS: Dict[str, Tuple[str, ...]] = {
    MED_EASI: ("datasets/Med-EASi",),
    MIMIC_CXR: ("datasets/mimic_cxr",),
    # ``mimiciii`` is the directory name used before the rename to ``mimic_iii``
    # (datasets/ is git-ignored, so an existing checkout may still have it).
    MIMIC_III: ("datasets/mimic_iii", "datasets/mimiciii"),
}

SPLIT_NAMES: Tuple[str, ...] = ("train", "val", "test")

# Med-EASi ships its own splits ("validation.csv"; "val.csv" / "dev.csv" are common aliases).
MED_EASI_SPLIT_FILES: Dict[str, Tuple[str, ...]] = {
    "train": ("train.csv",),
    "val": ("validation.csv", "val.csv", "dev.csv"),
    "test": ("test.csv",),
}

# (train, val, test) sizes carved out of the raw MIMIC CSVs in file order
# (``_N_TRAIN`` / ``_N_VAL`` / ``_N_TEST`` of stable_textgrad/tasks/mimic_cxr.py and mimic_iii.py).
MIMIC_CXR_SPLIT_SIZES: Tuple[int, int, int] = (1000, 200, 200)
MIMIC_III_SPLIT_SIZES: Tuple[int, int, int] = (700, 161, 200)


def resolve_dataset(name: str, region: Optional[str] = None, data_dir: Optional[str] = None) -> DatasetConfig:
    """Resolve ``--dataset`` / ``--region`` / ``--data_dir``.

    :func:`datasets_common.resolve_dataset` (task, region, starting prompt,
    descriptions, wording) plus the raw data directory ``data_dir``.  The data
    directory must exist: it is resolved here so that a wrong path fails before
    any LM is called.  ``region`` defaults to :data:`DEFAULT_REGION` for
    ``mimic-iii`` and must be ``None`` for the other datasets.  For
    ``mimic-iii``, ``data_dir`` may be the ``mimic_iii`` directory or a region
    directory.
    """
    dataset = _resolve_common_dataset(name, region)
    candidates = (data_dir,) if data_dir else DEFAULT_DATA_DIRS[name]
    resolved_dir = _resolve_first_dir(candidates)
    if dataset.region is not None:
        resolved_dir = _region_dir(resolved_dir, dataset.region)
    return replace(dataset, data_dir=resolved_dir)


# --------------------------------------------------------------------------- #
# Paths (relative to the cwd or the project root, case-insensitive)
# --------------------------------------------------------------------------- #
def _find_child(parent: str, name: str) -> Optional[str]:
    """The real child path of ``parent`` matching ``name`` (case-insensitive)."""
    candidate = os.path.join(parent, name)
    if os.path.exists(candidate):
        return candidate
    try:
        entries = os.listdir(parent)
    except OSError:
        return None
    lowered = name.lower()
    for entry in entries:
        if entry.lower() == lowered:
            return os.path.join(parent, entry)
    return None


def _resolve_relative(base: str, relative: str) -> Optional[str]:
    """Walk ``relative`` below ``base``, matching every component case-insensitively."""
    current = base
    for part in relative.replace("\\", "/").split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            current = os.path.dirname(current)
            continue
        found = _find_child(current, part)
        if found is None:
            return None
        current = found
    return current if os.path.isdir(current) else None


def resolve_data_dir(data_dir: str) -> str:
    """Absolute path of the directory ``data_dir``.

    Handles the two usual mistakes: running a script from a directory other than
    the project root (relative paths are tried against the current directory,
    then the project root) and a wrong letter case (``Datasets/med-easi`` also
    finds ``datasets/Med-EASi`` on a case-sensitive filesystem).
    """
    if os.path.isdir(data_dir):
        return os.path.abspath(data_dir)
    if os.path.isabs(data_dir):
        # Walk down from the drive root on Windows, from / on POSIX.
        anchor = os.path.splitdrive(data_dir)[0] + os.sep
        resolved = _resolve_relative(anchor, os.path.relpath(data_dir, anchor))
        if resolved:
            return os.path.abspath(resolved)
    else:
        for base in (os.getcwd(), PROJECT_ROOT):
            resolved = _resolve_relative(base, data_dir)
            if resolved:
                return os.path.abspath(resolved)
    raise FileNotFoundError(
        f"data directory not found: {data_dir!r}\n"
        f"  cwd          : {os.getcwd()}\n"
        f"  project root : {PROJECT_ROOT}\n"
        "Pass --data_dir with an absolute path or a path relative to the project root."
    )


def _resolve_first_dir(candidates: Sequence[str]) -> str:
    """:func:`resolve_data_dir` of the first existing candidate (else the error of the first one)."""
    errors: List[FileNotFoundError] = []
    for candidate in candidates:
        try:
            return resolve_data_dir(candidate)
        except FileNotFoundError as error:
            errors.append(error)
    raise errors[0]


def _region_dir(root: str, region: str) -> str:
    """``root/<region>`` if it exists, else ``root`` itself (``--data_dir`` may be a region directory)."""
    region_dir = _find_child(root, region)
    if region_dir is not None and os.path.isdir(region_dir):
        return os.path.abspath(region_dir)
    return root


def _find_file(directory: str, names: Sequence[str], what: str) -> str:
    """Path of the first existing file among ``names`` in ``directory`` (case-insensitive)."""
    for name in names:
        path = _find_child(directory, name)
        if path is not None and os.path.isfile(path):
            return path
    try:
        available = sorted(os.listdir(directory))
    except OSError:
        available = []
    raise FileNotFoundError(
        f"{what} not found in {directory!r} "
        f"(looked for: {', '.join(names)}; available: {', '.join(available) or 'nothing'})"
    )


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _load_med_easi(data_dir: str) -> Splits:
    """``Expert`` -> ``Simple`` pairs of Med-EASi's own train / validation / test CSVs."""
    splits = []
    for split in SPLIT_NAMES:
        frame = pd.read_csv(_find_file(data_dir, MED_EASI_SPLIT_FILES[split], f"Med-EASi {split} split"))
        splits.append([(row["Expert"], row["Simple"]) for _, row in frame.iterrows()])
    return splits[0], splits[1], splits[2]


def _load_mimic_cxr(data_dir: str) -> Splits:
    """``findings`` -> ``impression`` pairs of MIMIC-CXR (as stable_textgrad/tasks/mimic_cxr.py)."""
    path = _find_file(data_dir, ("mimic_cxr_sectioned.csv", "mimic_cxr_sections.csv"), "MIMIC-CXR CSV")
    raw = pd.read_csv(path)
    return _split_sections(raw[["study", "findings", "impression"]], MIMIC_CXR_SPLIT_SIZES, path)


def _load_mimic_iii(data_dir: str, region: str) -> Splits:
    r"""``findings`` -> ``impression`` pairs of a MIMIC-III region (as stable_textgrad/tasks/mimic_iii.py).

    The raw files are written with a BOM (``utf-8-sig``); decoding them as plain
    UTF-8 would turn the first column into ``"\ufefffindings"``.
    """
    path = _find_file(data_dir, (f"{region}_test.csv", "test.csv"), f"MIMIC-III {region} CSV")
    raw = pd.read_csv(path, encoding="utf-8-sig")
    return _split_sections(raw[["findings", "impression"]], MIMIC_III_SPLIT_SIZES, path)


def _split_sections(frame: pd.DataFrame, sizes: Tuple[int, int, int], source: str) -> Splits:
    """TextGrad's MIMIC split: rows without a missing value or a blank section, in file order.

    ``dropna`` covers every column of ``frame`` (MIMIC-CXR keeps ``study``, as
    TextGrad does); the first ``sum(sizes)`` rows are cut into (train, val, test)
    and both sections are stripped.
    """
    frame = frame.dropna()
    frame = frame[(frame["findings"].str.strip() != "") & (frame["impression"].str.strip() != "")]
    frame = frame.reset_index(drop=True)
    n_train, n_val, n_test = sizes
    total = n_train + n_val + n_test
    if len(frame) < total:
        raise ValueError(f"need at least {total} valid rows, but only {len(frame)} found in {source}")
    pairs = [(row["findings"].strip(), row["impression"].strip()) for _, row in frame[:total].iterrows()]
    return pairs[:n_train], pairs[n_train:n_train + n_val], pairs[n_train + n_val:]


def load_splits(dataset: DatasetConfig, max_train: Optional[int] = None, max_val: Optional[int] = None,
                max_test: Optional[int] = None) -> Splits:
    """Train / val / test ``(input, target)`` pairs of ``dataset``.

    ``max_*`` keep only the first N examples of a split (smoke tests).  The splits
    are computed on the full data first, so the kept examples are the same as in
    a full run.  Every split must keep at least one example.  ``dataset`` must
    come from :func:`resolve_dataset` (which sets ``data_dir``).
    """
    data_dir = dataset.data_dir
    if data_dir is None:
        raise ValueError(f"{dataset.describe()} has no data_dir; resolve it with dspy_common.resolve_dataset")
    if dataset.name == MED_EASI:
        splits = _load_med_easi(data_dir)
    elif dataset.name == MIMIC_CXR:
        splits = _load_mimic_cxr(data_dir)
    elif dataset.name == MIMIC_III:
        splits = _load_mimic_iii(data_dir, dataset.region or DEFAULT_REGION)
    else:
        raise ValueError(f"unknown dataset {dataset.name!r}")

    limited = []
    for split, pairs, limit in zip(SPLIT_NAMES, splits, (max_train, max_val, max_test)):
        if limit is not None:
            if limit < 1:
                raise ValueError(f"the {split} split limit must be at least 1 (got {limit})")
            pairs = pairs[:limit]
        if not pairs:
            raise ValueError(f"the {split} split of {dataset.name} is empty ({data_dir})")
        limited.append(pairs)
    return limited[0], limited[1], limited[2]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def add_dataset_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """``--dataset`` / ``--region`` (``datasets_common.py``) and ``--data_dir`` (shared by the DSPy scripts).

    ``--region`` without ``--dataset mimic-iii`` is rejected by
    :func:`validate_dataset_args` (re-exported from ``datasets_common.py``).
    """
    _add_common_dataset_arguments(parser)
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Directory of the raw data (default: "
                             + ", ".join(f"{dirs[0]} for {name}" for name, dirs in DEFAULT_DATA_DIRS.items())
                             + "; for mimic-iii it may also be a region directory). Relative paths are "
                               "resolved against the current directory, then the project root.")
    return parser


# --------------------------------------------------------------------------- #
# Run log (format shared with the TextGrad scripts, see result_logging.py)
# --------------------------------------------------------------------------- #
def percent_to_unit(value: Any) -> Optional[float]:
    """A score of DSPy's ``Evaluate`` (percent, 0..100) on the 0..1 scale of the run log (``None`` stays).

    DSPy rounds its percentages to 2 decimals, so rounding the result to 6
    decimals only removes float noise (``17.15 / 100`` -> ``0.1715``).
    """
    if value is None:
        return None
    try:
        return round(float(value) / 100.0, 6)
    except (TypeError, ValueError):
        return None


def lm_description(provider: str, model: str, temperature: Optional[float], max_tokens: Optional[int] = None,
                   **extra: Any) -> Dict[str, Any]:
    """One ``run_start.models`` entry of a DSPy LM (the TextGrad scripts list their engines the same way)."""
    return {"name": model, "provider": provider, "temperature": temperature, "max_tokens": max_tokens, **extra}


def log_evaluation(run: RunLog, *, split: str, prompt_kind: str, instructions: Sequence[str],
                   score_dicts: Sequence[Dict[str, Any]], inputs: Sequence[Any], references: Sequence[Any],
                   responses: Sequence[Any], primary: str = AVERAGE_KEY,
                   example_fields: Optional[Sequence[Optional[Dict[str, Any]]]] = None) -> Dict[str, Any]:
    """Write one evaluation as an ``eval`` line of the run log and return the line.

    ``score_dicts`` are the per-example score dicts of the run's
    ``metrics_common.Scorer`` (``--metric old``: ``bleu_1`` ... ``rouge_l``;
    ``--metric new``: e.g. ``sari`` or ``rouge_1`` ... ``f1radgraph``; always
    with their ``average``), e.g. from :func:`eval_dataset`: the example
    ``score`` is ``primary``, the full dict is kept as the example's ``metrics``
    and ``summary`` holds the mean of every metric.  ``example_fields`` adds
    further per-example fields (e.g. the ChainOfThought ``reasoning``).
    """
    summary = summarize_scores(score_dicts)
    return run.log_eval(split=split, prompt_kind=prompt_kind, instructions=list(instructions),
                        scores=[scores.get(primary) for scores in score_dicts], metrics=list(score_dicts),
                        inputs=inputs, references=references, responses=responses,
                        example_fields=example_fields, summary=summary, score=summary.get(primary))


# Field names of the scripts' signature (``input_text`` -> [``reasoning``] -> ``text_generation``).
INPUT_FIELD = "input_text"
OUTPUT_FIELD = "text_generation"
REASONING_FIELD = "reasoning"  # added by dspy.ChainOfThought


def example_index_map(**splits: Optional[Sequence[Any]]) -> Dict[int, Tuple[str, int]]:
    """``id(example)`` -> ``(split, index)`` for the examples of every split (``train=..., val=...``).

    The optimizers evaluate the very ``dspy.Example`` objects they were given
    (MIPROv2 / GEPA draw their minibatches from them), so the identity of an
    evaluated example tells which example of which split it is.
    """
    mapping: Dict[int, Tuple[str, int]] = {}
    for split, examples in splits.items():
        for index, example in enumerate(examples or []):
            mapping.setdefault(id(example), (split, index))
    return mapping


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """``obj.<name>`` of a DSPy Example / Prediction, ``default`` when it is missing or ``None``."""
    try:
        value = getattr(obj, name)
    except (AttributeError, KeyError):
        return default
    return default if value is None else value


# --------------------------------------------------------------------------- #
# Metric / evaluation (the metric of metrics_common.py, shared with the TextGrad scripts)
# --------------------------------------------------------------------------- #
def build_average_metric(scorer: Scorer):
    """The DSPy metric of COPRO / MIPROv2: the ``average`` (0..1) of ``scorer`` (the ``Scorer`` of ``--metric``).

    The returned ``metric(example, prediction, trace=None)`` scores the
    ``text_generation`` of ``prediction`` against the one of ``example``, with
    the ``input_text`` of ``example`` as the source (SARI needs it); a missing
    field counts as an empty text and ``trace`` is unused.  GEPA needs a
    five-argument metric with textual feedback (``dspy_gepa.build_metric``),
    which reports the same scores.
    """

    def average_metric(example: Any, prediction: Any, trace: Any = None) -> float:
        return scorer(_field(example, OUTPUT_FIELD, ""), _field(prediction, OUTPUT_FIELD, ""),
                      source=_field(example, INPUT_FIELD, ""))[AVERAGE_KEY]

    return average_metric


def eval_dataset(program: Any, dataset: Sequence[Any], max_samples: Optional[int] = None,
                 desc: str = "Evaluating", *, scorer: Scorer
                 ) -> Tuple[List[Dict[str, float]], List[Any], List[Any], List[Any], List[Any]]:
    """Run ``program`` on the examples of ``dataset`` one at a time and score every response with ``scorer``.

    The scripts' own validation / test evaluations (outside DSPy's
    ``Evaluate``); the progress bar shows the running mean ``average``.  A
    failed prediction is scored as an empty response.  ``max_samples`` keeps
    only the first N examples.  ``scorer`` is the ``metrics_common.Scorer`` of
    ``--metric``; the input of the example is its source.

    :return: the per-example score dicts of ``scorer``, the inputs, the
        references, the responses and the ChainOfThought reasonings (``None``
        where there is none), aligned by position: the arguments of
        :func:`log_evaluation`.
    """
    samples = dataset if max_samples is None else dataset[:max_samples]
    score_list: List[Dict[str, float]] = []
    x_list: List[Any] = []
    y_list: List[Any] = []
    response_list: List[Any] = []
    reasoning_list: List[Any] = []
    total = 0.0
    with tqdm(total=len(samples), desc=desc, ncols=100) as progress:
        for example in samples:
            source = getattr(example, INPUT_FIELD)
            reference = getattr(example, OUTPUT_FIELD)
            reasoning = None
            try:
                prediction = program(**{INPUT_FIELD: source})
                response = getattr(prediction, OUTPUT_FIELD, "")
                reasoning = getattr(prediction, REASONING_FIELD, None)
            except Exception as error:  # keep the evaluation loop alive
                response = ""
                print(f"[warn] prediction failed: {error}")
            scores = scorer(reference, response, source=source)
            score_list.append(scores)
            x_list.append(source)
            y_list.append(reference)
            response_list.append(response)
            reasoning_list.append(reasoning)
            total += scores[AVERAGE_KEY]
            progress.update(1)
            progress.set_description(f"{desc} (avg: {total / len(score_list):.6f})")
    return score_list, x_list, y_list, response_list, reasoning_list


def evaluation_rows(results: Optional[Sequence[Any]], index_map: Optional[Dict[int, Tuple[str, int]]] = None
                    ) -> Dict[str, List[Any]]:
    """The per-example columns of :meth:`RunLog.log_eval` from DSPy ``EvaluationResult.results``.

    Every result is ``(example, prediction, score)``.  ``prediction`` may be
    GEPA's ``(prediction, trace)`` pair (trace capture) or a ``FailedPrediction``
    (unparsable LM output, kept as ``raw_completion``); ``score`` a number or
    GEPA's ``dspy.Prediction(score=..., feedback=...)``.  Besides ``inputs`` /
    ``references`` / ``responses`` / ``scores`` the ``example_fields`` hold
    ``dataset_split`` / ``dataset_index`` (from ``index_map``), ``reasoning``
    (ChainOfThought) and ``feedback`` (GEPA's textual feedback).
    """
    rows: Dict[str, List[Any]] = {"inputs": [], "references": [], "responses": [], "scores": [], "example_fields": []}
    for example, prediction, score in results or []:
        fields: Dict[str, Any] = {}
        if index_map is not None and id(example) in index_map:
            fields["dataset_split"], fields["dataset_index"] = index_map[id(example)]
        if isinstance(prediction, tuple) and len(prediction) == 2:  # GEPA's (prediction, trace)
            prediction = prediction[0]
        if hasattr(prediction, "completion_text"):  # FailedPrediction: the output could not be parsed
            response = ""
            fields["format_failure"] = True
            fields["raw_completion"] = to_serializable(prediction.completion_text)
        else:
            response = _field(prediction, OUTPUT_FIELD, "")
            reasoning = _field(prediction, REASONING_FIELD)
            if reasoning is not None:
                fields["reasoning"] = to_serializable(reasoning)
        if not isinstance(score, (int, float)) and _field(score, "score") is not None:  # GEPA's metric output
            feedback = _field(score, "feedback")
            if feedback is not None:
                fields["feedback"] = to_serializable(feedback)
            score = _field(score, "score")
        try:
            score = None if score is None else float(score)
        except (TypeError, ValueError):
            score = None
        rows["inputs"].append(to_serializable(_field(example, INPUT_FIELD, "")))
        rows["references"].append(to_serializable(_field(example, OUTPUT_FIELD, "")))
        rows["responses"].append(to_serializable(response))
        rows["scores"].append(score)
        rows["example_fields"].append(fields)
    return rows


def render_prompt(program: Any) -> Optional[List[Any]]:
    """The messages the adapter sends for ``program``, one list per predictor, the input left as ``{input_text}``.

    The system message holds the field descriptions, the output structure and
    the instructions, the user message the (placeholder) input, so this is the
    complete prompt the LM receives for every example of an evaluation.
    ``None`` when the adapter cannot format it (a rendering problem never stops
    the run).
    """
    import dspy  # imported here: see the module docstring

    adapter = dspy.settings.adapter or dspy.ChatAdapter()
    rendered = []
    try:
        for predictor in program.predictors():
            inputs = {name: "{" + name + "}" for name in predictor.signature.input_fields}
            rendered.append(adapter.format(predictor.signature, list(predictor.demos or []), inputs))
    except Exception:  # best effort only
        return None
    return to_jsonable(rendered)


def _batch_prompt(instructions: Sequence[str]) -> Any:
    """``prompt`` of a batch: the instructions of the single predictor, the list of them for several."""
    items = [str(item) for item in instructions or []]
    if not items:
        return None
    return items[0] if len(items) == 1 else items


def batch_record(results: Optional[Sequence[Any]], *, instructions: Sequence[str],
                 rendered_prompt: Optional[List[Any]] = None,
                 index_map: Optional[Dict[int, Tuple[str, int]]] = None,
                 examples: bool = True) -> Dict[str, Any]:
    """The evaluation of a round's candidate: ``extra.batch`` of its ``round`` line.

    The DSPy counterpart of the ``extra.batch`` of the TextGrad rounds: every
    list has one entry per evaluated example, aligned by position, and the keys
    follow the order of the computation:

    ``size``
        Number of evaluated examples.
    ``split`` / ``dataset_indices``
        Where the examples come from (``train`` / ``val``) and their positions in
        that split (``index_map``, see :func:`example_index_map`; ``None`` when
        unknown).  ``dataset_splits`` (one per example) only when they come from
        several splits.
    ``prompt`` / ``rendered_prompt``
        The evaluated instructions (a list for several predictors) and the
        messages the adapter sends (:func:`render_prompt`), i.e. the full prompt.
    ``inputs`` / ``references`` / ``responses`` / ``reasonings``
        The inputs, their references, the responses of the candidate and their
        ChainOfThought reasonings (``None`` where there is none).
    ``raw_completions``
        The raw outputs that could not be parsed (``None`` for the others);
        only when there are some.
    ``metric_scores``
        The metric of every response (0..1, unrounded).
    ``feedbacks``
        GEPA: the metric's textual feedback on every response, i.e. what the
        reflection LM reads to propose the next instructions; only when present.
    ``mean_metric_score``
        The mean of ``metric_scores`` (the ``score`` of the round), not DSPy's
        rounded percentage.

    ``results`` is DSPy's ``EvaluationResult.results`` (see
    :func:`evaluation_rows`).  ``examples=False`` (``--log_examples none``)
    keeps only ``size`` / ``split`` / ``prompt`` / ``rendered_prompt`` /
    ``mean_metric_score``.
    """
    rows = evaluation_rows(results, index_map)
    fields = rows["example_fields"]
    scores = rows["scores"]
    values = [score for score in scores if score is not None]
    splits = [field.get("dataset_split") for field in fields]
    distinct_splits = set(splits)
    indices = [field.get("dataset_index") for field in fields]

    record: Dict[str, Any] = {
        "size": len(scores),
        "split": next(iter(distinct_splits)) if len(distinct_splits) == 1 else None,
    }
    if examples:
        if len(distinct_splits) > 1:
            record["dataset_splits"] = splits
        record["dataset_indices"] = None if all(index is None for index in indices) else indices
    record["prompt"] = _batch_prompt(instructions)
    record["rendered_prompt"] = rendered_prompt
    if examples:
        record["inputs"] = rows["inputs"]
        record["references"] = rows["references"]
        record["responses"] = rows["responses"]
        record["reasonings"] = [field.get("reasoning") for field in fields]
        if any(field.get("format_failure") for field in fields):
            record["raw_completions"] = [field.get("raw_completion") for field in fields]
        record["metric_scores"] = scores
        if any("feedback" in field for field in fields):
            record["feedbacks"] = [field.get("feedback") for field in fields]
    record["mean_metric_score"] = sum(values) / len(values) if values else None
    return record


def run_log_events_path(run_log_path: str, log_events: str) -> Optional[str]:
    """``events_path`` of a DSPy script's :class:`RunLog`: the event log ``<output>_events.jsonl``.

    :func:`result_logging.prepare_events_log` for ``--log_events``: the path with
    ``all``; with ``none`` ``None``, and the event log of an earlier run with the
    same output is removed.
    """
    return prepare_events_log(run_log_path, log_events == LOG_EVENTS_ALL)


def _is_secret(name: str) -> bool:
    """LM keyword arguments that must not be written to the run log (credentials)."""
    lowered = name.lower()
    return (lowered.startswith("api_") or lowered.endswith("token")
            or any(word in lowered for word in ("key", "secret", "password", "auth")))


def make_lm_event_callback(run_logger: RunLogger):
    """A DSPy callback that writes every LM call as an ``event`` line (``source: "dspy"``).

    One line per call, written when the call returns (from DSPy's worker threads;
    the writer is thread-safe) to the event log of the run (the run logger's
    ``events_path``, see :func:`run_log_events_path`): ``model``, ``messages`` /
    ``prompt``, ``lm_kwargs`` (credentials removed), ``outputs``, ``seconds``
    and ``exception`` on failure, plus the context fields of the run logger
    (``phase``; ``round`` while a round's candidate is evaluated).  Register it
    with :func:`enable_lm_events`.
    """
    from dspy.utils.callback import BaseCallback  # imported here: see the module docstring

    class LMEventCallback(BaseCallback):
        def __init__(self) -> None:
            self._pending: Dict[str, Tuple[float, Any, Dict[str, Any]]] = {}
            self._lock = threading.Lock()

        def on_lm_start(self, call_id, instance, inputs):
            with self._lock:
                self._pending[call_id] = (time.perf_counter(), instance, dict(inputs or {}))

        def on_lm_end(self, call_id, outputs, exception=None):
            with self._lock:
                started, instance, inputs = self._pending.pop(call_id, (None, None, {}))
            lm_kwargs = {**dict(getattr(instance, "kwargs", None) or {}), **dict(inputs.get("kwargs") or {})}
            payload: Dict[str, Any] = {
                "source": "dspy",
                "level": "INFO" if exception is None else "ERROR",
                "logger": "dspy.lm",
                "message": "LM call",
                "model": getattr(instance, "model", None),
                "lm_kwargs": {key: value for key, value in lm_kwargs.items() if not _is_secret(key)},
                "messages": inputs.get("messages"),
                "prompt": inputs.get("prompt"),
                "outputs": outputs,
                "seconds": None if started is None else round(time.perf_counter() - started, 3),
            }
            if exception is not None:
                payload["exception"] = f"{type(exception).__name__}: {exception}"
            run_logger.write("event", payload)

    return LMEventCallback()


def enable_lm_events(run: RunLog, log_events: str) -> bool:
    """With ``--log_events all``: add :func:`make_lm_event_callback` to DSPy's global callbacks.

    Global callbacks also see the LM calls of copied LMs, of the reflection /
    prompt LMs and of DSPy's worker threads.  The lines go to the event log, so
    open the run with ``RunLog(..., events_path=run_log_events_path(path,
    log_events))``.  Returns whether the events are on.
    """
    if log_events != LOG_EVENTS_ALL:
        return False
    import dspy  # the scripts import DSPy before calling this

    callbacks = list(dspy.settings.get("callbacks", None) or [])
    callbacks.append(make_lm_event_callback(run.logger))
    dspy.configure(callbacks=callbacks)
    return True


# --------------------------------------------------------------------------- #
# LM disk cache (dspy.cache): the SQLite connections of DSPy's worker threads
# --------------------------------------------------------------------------- #
def close_thread_disk_cache() -> None:
    """Close the SQLite connections the calling thread holds to DSPy's disk cache (a no-op without one)."""
    import dspy  # the scripts import DSPy before calling this

    disk_cache = getattr(getattr(dspy, "cache", None), "disk_cache", None)
    close = getattr(disk_cache, "close", None)  # a dict when the disk cache is disabled
    if callable(close):
        close()


def make_disk_cache_closer_callback():
    """A DSPy callback that closes a worker thread's disk-cache connections after each of its LM calls.

    DSPy's disk cache (``diskcache.FanoutCache``, 16 SQLite shards) opens a
    connection per shard *and per thread*, which only that thread can close.
    DSPy's ``Evaluate`` (``ParallelExecutor``) starts new worker threads for
    every evaluation -- for each training batch of COPRO, each minibatch of
    MIPROv2, each GEPA evaluation -- and the connections of a finished thread
    are only released by a full garbage collection (since Python 3.11 an
    ``sqlite3`` connection references itself through its statement cache),
    which is rare in these large processes: their database / WAL file
    descriptors pile up until the run fails with ``OSError: [Errno 24] Too
    many open files`` (fastest when the answers come from the cache).
    ``on_lm_end`` runs in the thread of the call, after its cache lookup /
    store, so a worker thread reconnects at its next call instead (cheap next
    to an LM call); the main thread lives as long as the process and keeps its
    connections.
    """
    from dspy.utils.callback import BaseCallback  # imported here: see the module docstring

    class DiskCacheCloserCallback(BaseCallback):
        def on_lm_end(self, call_id, outputs, exception=None):
            if threading.current_thread() is not threading.main_thread():
                close_thread_disk_cache()

    return DiskCacheCloserCallback()


def enable_disk_cache_closer() -> None:
    """Add :func:`make_disk_cache_closer_callback` to DSPy's global callbacks (once, before ``compile``).

    Global callbacks also see the LM calls of copied LMs, of the prompt /
    reflection LMs and of DSPy's worker threads, and the scripts keep them
    when they add their round trackers with ``dspy.context(callbacks=...)``.
    """
    import dspy  # the scripts import DSPy before calling this

    callbacks = list(dspy.settings.get("callbacks", None) or [])
    callbacks.append(make_disk_cache_closer_callback())
    dspy.configure(callbacks=callbacks)


# --------------------------------------------------------------------------- #
# Token budget (matched compute, token_budget.py)
# --------------------------------------------------------------------------- #
# Phases / role of the LM calls in the token usage (``by_phase`` / ``by_role``, make_token_meter_callback).
TOKEN_PHASE_EVALUATION = "evaluation"  # while a candidate is evaluated (DSPy's Evaluate)
TOKEN_PHASE_PROPOSAL = "proposal"      # between evaluations: instruction proposals, reflection, bootstrapping
TOKEN_ROLE_TASK = "task"               # the task LM answering the examples of an evaluation


def _chat_template_kwargs(lm_kwargs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The ``chat_template_kwargs`` an LM call sends (in ``extra_body`` or at the top level), ``None`` for none."""
    extra_body = lm_kwargs.get("extra_body")
    for source in (extra_body if isinstance(extra_body, dict) else {}, lm_kwargs):
        kwargs = source.get("chat_template_kwargs")
        if isinstance(kwargs, dict):
            return dict(kwargs)
    return None


def make_token_meter_callback(proposal_role: str = "prompt", valset: Optional[Sequence[Any]] = None):
    """A DSPy callback that charges every LM call to the token meter of the process (``token_budget``).

    The counterpart of :func:`make_lm_event_callback`, registered globally by
    :func:`enable_token_meter`, so that it sees every LM call: of the task LM
    and of the prompt / reflection LM, of their copies, from every thread.

    ``on_lm_start`` charges the request before it is sent
    (``token_budget.charge_messages``): its ``messages`` -- or its ``prompt``,
    which DSPy's LM sends as the user message -- with the
    ``chat_template_kwargs`` the call sends (none for the scripts' LMs).  DSPy
    runs the start callbacks before the LM looks up its cache, so a cached
    answer is charged like a fresh one, and the retries inside the LM are not
    charged again.  A request beyond the budget raises
    ``token_budget.TokenBudgetExceeded``, a ``BaseException``: DSPy's callback
    wrapper and its ``ParallelExecutor`` only catch ``Exception``, so the LM
    is not called and the run stops wherever it is.  ``on_lm_end`` records the
    output tokens of the response (every output when ``n`` > 1).  A call that
    fails stays charged: it was sent (e.g. a reflection prompt beyond the
    context window).  Inside ``token_budget.excluded()`` the calls are
    recorded separately and never refused.

    Role / phase: the callback follows DSPy's ``Evaluate`` calls
    (``on_evaluate_start`` / ``on_evaluate_end``).  A call made while a
    candidate is evaluated is charged under role :data:`TOKEN_ROLE_TASK` and
    phase :data:`TOKEN_PHASE_EVALUATION`, every other one -- instruction
    proposals, reflection, bootstrapping -- under ``proposal_role`` (the
    ``run_start.models`` key of that LM: ``prompt`` for MIPROv2 / COPRO,
    ``reflection`` for GEPA) and :data:`TOKEN_PHASE_PROPOSAL`.  The optimizers
    evaluate one candidate at a time, so a process-wide count of the running
    evaluations tells them apart, in DSPy's worker threads as well.

    Split (``by_split`` of the token usage): a call made while a candidate is
    evaluated on examples of ``valset`` only (the same example objects, as the
    optimizers pass them -- MIPROv2's minibatches and full evaluations, GEPA's
    full validations) is filed under ``val``, every other charged call --
    evaluations on the training set, proposals, reflection -- under ``train``.
    Inside ``token_budget.excluded()`` the meter files them under ``test``.
    """
    from dspy.utils.callback import BaseCallback  # imported here: see the module docstring

    val_ids = frozenset(id(example) for example in (valset or ()))

    def evaluation_split(instance, inputs) -> str:
        devset = (inputs or {}).get("devset")
        if devset is None:
            devset = getattr(instance, "devset", None)
        example_ids = {id(example) for example in (devset or ())}
        return SPLIT_VAL if example_ids and example_ids <= val_ids else SPLIT_TRAIN

    class TokenMeterCallback(BaseCallback):
        def __init__(self) -> None:
            self._charges: Dict[str, Any] = {}
            self._evaluations: Dict[str, str] = {}  # call_id of a running evaluation -> its split
            self._lock = threading.Lock()

        def on_evaluate_start(self, call_id, instance, inputs):
            split = evaluation_split(instance, inputs)
            with self._lock:
                self._evaluations[call_id] = split

        def on_evaluate_end(self, call_id, outputs, exception=None):
            # Also called when the evaluation is interrupted (e.g. by TokenBudgetExceeded).
            with self._lock:
                self._evaluations.pop(call_id, None)

        def on_lm_start(self, call_id, instance, inputs):
            inputs = dict(inputs or {})
            with self._lock:
                splits = set(self._evaluations.values())
            evaluating = bool(splits)
            lm_kwargs = {**dict(getattr(instance, "kwargs", None) or {}), **dict(inputs.get("kwargs") or {})}
            messages = inputs.get("messages")
            # TokenBudgetExceeded propagates from here: the call is not made.
            charge = charge_messages(
                messages if messages else inputs.get("prompt"),
                role=TOKEN_ROLE_TASK if evaluating else proposal_role,
                phase=TOKEN_PHASE_EVALUATION if evaluating else TOKEN_PHASE_PROPOSAL,
                source=f"{type(instance).__name__}.__call__",
                model=getattr(instance, "model", None),
                template_kwargs=_chat_template_kwargs(lm_kwargs),
                split=SPLIT_VAL if splits == {SPLIT_VAL} else SPLIT_TRAIN,
            )
            if charge is not None:
                with self._lock:
                    self._charges[call_id] = charge

        def on_lm_end(self, call_id, outputs, exception=None):
            with self._lock:
                charge = self._charges.pop(call_id, None)
            record_output(charge, outputs)

    return TokenMeterCallback()


def enable_token_meter(proposal_role: str = "prompt", valset: Optional[Sequence[Any]] = None) -> bool:
    """With a token meter installed (``token_budget.configure_token_meter``): meter every LM call of the run.

    :func:`make_token_meter_callback` goes first among DSPy's global callbacks:
    global callbacks also see the LM calls of copied LMs, of the reflection /
    prompt LMs and of DSPy's worker threads (the scripts add their round
    trackers with ``dspy.context(callbacks=...)`` on top of them), and being
    first, a refused request reaches no other callback (e.g. no event line for
    a request that was never sent).  Call it before ``compile``.  Returns
    whether the LM calls are metered (not without a meter).

    :param proposal_role: the role of the LM calls made outside the candidate
        evaluations (see :func:`make_token_meter_callback`).
    :param valset: the validation examples passed to the optimizer: the
        evaluations on them are filed under the split ``val`` (see
        :func:`make_token_meter_callback`).
    """
    if get_meter() is None:
        return False
    import dspy  # the scripts import DSPy before calling this

    callbacks = list(dspy.settings.get("callbacks", None) or [])
    callbacks.insert(0, make_token_meter_callback(proposal_role, valset))
    dspy.configure(callbacks=callbacks)
    return True


def report_instructions(run: Optional[RunLog], instructions: Sequence[Any], *, score: Optional[float] = None,
                        split: Optional[str] = None, extra: Optional[Dict[str, Any]] = None) -> None:
    """Make ``instructions`` the prompt ``run`` reports if it stops before its end (``run.final``).

    A run stopped by its token budget (``token_budget.TokenBudgetExceeded``)
    -- or by an error -- writes its ``run_end`` line with whatever
    ``run.final`` holds.  The round trackers of the scripts call this whenever
    a candidate becomes the best one so far (the one the optimizer would
    return if it stopped now), so that a stopped run reports it with its
    ``score`` on ``split`` -- never a candidate whose evaluation did not
    finish.  ``optimized_instructions`` is the instruction of the single
    predictor, as ``RunLog.finish`` writes it (the list for several);
    ``extra`` is merged into ``final["extra"]``.  ``run.finish`` replaces all
    of it with the optimizer's result.
    """
    items = [to_serializable(item) for item in instructions or []]
    if run is None or not items:
        return
    run.final["optimized_instructions"] = items[0] if len(items) == 1 else items
    run.final.update(best_score=score, best_score_split=split)
    if extra:
        run.final["extra"] = {**dict(run.final.get("extra") or {}), **extra}

