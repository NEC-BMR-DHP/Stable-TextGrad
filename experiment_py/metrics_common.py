"""The metrics of the experiments: the automatic metric and the LLM-as-a-judge.

The automatic metric is selected with ``--metric`` (:func:`add_metric_arguments`):

``new`` (the default) -- :func:`compute_scores_new`, the metric of the dataset
    ``med-easi``: SARI; ``mimic-cxr``: the mean of ROUGE (the mean of
    ROUGE-1/2/L), F1-RadGraph and F1-CheXbert; ``mimic-iii``: the mean of ROUGE
    (the mean of ROUGE-1/2/L) and F1-RadGraph.
``old`` -- :func:`compute_scores_old`, the mean of BLEU-1..4 and ROUGE-1/2/L
    (every dataset), the metric of the experiments before ``--metric`` existed:
    its values, the feedback of GEPA and the run-log file names are unchanged.

This is the single definition used by every experiment script, so that all the
methods optimize, validate and report exactly the same score:

* the DSPy scripts (``dspy_copro.py`` / ``dspy_miprov2.py`` / ``dspy_gepa.py``)
  -- through ``dspy_common.build_average_metric`` (the metric of COPRO /
  MIPROv2), ``dspy_common.eval_dataset`` (the validation / test evaluations of
  the scripts) and the feedback metric of GEPA (``dspy_gepa.build_metric``);
* the TextGrad scripts (``textgrad_*.py``) -- ``textgrad_common.load_task_data``
  makes :meth:`Scorer.average_score` the automatic metric
  (``TaskData.score_fn``) of every task that has one: the validation revert of
  the w-revert-metric scripts, the prompt scores of TSGD-M and the
  ``metric_scores`` of the training rounds.  The tasks of
  ``stable_textgrad/tasks/*.py`` still return their own
  ``evaluate_with_auto_metrics`` (the old formula); the experiments do not use
  it any more.

Every script turns ``--metric`` / ``--metric_device`` into a :class:`Scorer`
(:func:`build_scorer` / :func:`scorer_from_args`) before its first LLM call:
the models of the new metric are loaded then, so that a missing package or
model stops the run before any request.  Whatever the metric, the score of an
example is the :data:`AVERAGE_KEY` (``average``) of its score dict, so the run
logs keep their format; ``run_start.config.metric`` (:meth:`Scorer.describe`)
tells which metric it is, and the run logs of the new metric get
:func:`metric_filename_suffix` (``_metric-new``) in their file name, so that
they never overwrite those of the old one.

Per example, :func:`compute_scores_old` returns

``bleu_1`` .. ``bleu_4``
    NLTK ``sentence_bleu`` of the whitespace tokens with the *individual*
    n-gram weights ``(1, 0, 0, 0)`` .. ``(0, 0, 0, 1)`` (not cumulative BLEU)
    and ``SmoothingFunction().method1``;
``rouge_1`` / ``rouge_2`` / ``rouge_l``
    the F-measure of ``rouge_score``'s ``RougeScorer`` (``rouge1`` /
    ``rouge2`` / ``rougeL``, ``use_stemmer=True``);
``average``
    their mean (0..1, :data:`AVERAGE_KEY`).

The keys always come in this order (:data:`SCORE_KEYS`): the per-example
``metrics`` of the run logs keep it, the feedback of GEPA lists the metrics in
it (the feedback is part of the reflection prompt, hence of the LM cache keys)
and the mean is summed in it, so the values are exactly those of the former
copies (``compute_scores`` of the DSPy scripts, ``evaluate_with_auto_metrics``
of the TextGrad tasks).

Per example, :func:`compute_scores_new` returns (in the order of
:func:`new_score_keys`, all 0..1)

``sari`` (med-easi)
    Hugging Face ``evaluate``'s ``sari`` (sentence SARI of Xu et al. 2016;
    lowercased, 13a tokenizer) with the input of the example as the source,
    divided by 100;
``rouge_1`` / ``rouge_2`` / ``rouge_l`` and ``rouge_mean`` (mimic-cxr / mimic-iii)
    the ROUGE F-measures of :func:`compute_scores_old` and their mean, the
    ROUGE term;
``f1radgraph`` (mimic-cxr / mimic-iii)
    the partial reward (entities and relations) of
    ``radgraph.F1RadGraph(reward_level="all", model_type="radgraph")``;
``f1chexbert`` (mimic-cxr)
    the F1 of the 14 CheXbert labels of the response against those of the
    reference (``F1CheXbert.get_label``, ``rrg`` mode: positive or uncertain
    -> 1); 1.0 when neither of them has a positive label;
``average``
    the mean of the terms of the dataset (:data:`NEW_METRIC_TERMS`; the ROUGE
    term counts once).

An empty response scores 0 everywhere.  SARI and F1-RadGraph are computed as
in the final evaluation (``evaluation/eval_metrics.py``), whose F1-CheXbert is
a micro F1 over all the examples together, whereas a training metric needs a
value per example.  The packages of the new metric (``evaluate`` with
``sacrebleu`` / ``sacremoses``, ``radgraph``, ``f1chexbert`` and ``torch``,
all in ``requirements.txt``) are only imported when it is used, and its models
run on ``--metric_device`` (default ``cpu``: vLLM keeps most of the GPU
memory).  The calls of every model are serialized by a lock (the DSPy
optimizers score in several threads at once), and the scores of a (source,
reference, response) are cached, as are the CheXbert labels of a text, so that
the responses the LM cache repeats are not scored twice.

The LLM-as-a-judge (:class:`LLMJudge`) asks an LLM whether a generated text is
similar to the ground truth and reads its 0/1 verdict -- without TextGrad: the
LLM call is the ``generate(system_prompt, user_message) -> text`` function it
is given (``textgrad_vanilla_w-revert-judge.py`` passes the
``ChatClient.complete`` of ``llm_client.py``, the API clients shared with
``evaluation/evaluation.py``).  :func:`judge_spec` defines the judge of every
dataset: the question of TextGrad's ``*_LLM-as-a-judge`` tasks
(``stable_textgrad/tasks/__init__.py``), copied verbatim -- typos
included -- so that the messages are exactly those TextGrad's
``MultiFieldTokenParsedEvaluation`` sends:

system prompt
    :data:`JUDGE_SYSTEM_PROMPT` (the default of TextGrad's ``MultiFieldEvaluation``);
user message (:func:`format_judge_prompt`)
    the evaluation instruction, then ``**<role description>**: <text>`` for the
    input, the ground truth and the generated text, one per line;
verdict (:func:`parse_judge_verdict`)
    the integer between the :data:`JUDGE_PARSE_TAGS`
    (``<ACCURACY> 1 </ACCURACY>``), read as TextGrad's ``parse_output`` + ``int``.

The training loss of that script stays TextGrad's own judge of the task (TextGrad
back-propagates it); ``textgrad_common.check_judge_loss`` checks, before
anything is sent, that both ask the same question, so keep :func:`judge_spec`
and the TextGrad tasks in sync.  TODO(judge-failures): an output without a
parsable verdict raises ``ValueError``, as it did with TextGrad, and currently
aborts the caller's run -- see :func:`parse_judge_verdict`.

A text may be a string, a TextGrad ``Variable`` (its ``value`` is used) or
``None`` (an empty text, like a failed prediction); anything else is converted
with ``str``.  The module imports neither DSPy nor TextGrad (at import time
only ``nltk``, ``rouge_score`` and ``datasets_common``, which needs the
standard library only), so both environments use it and it can be imported
before them.

This is a helper module, not an experiment: it has no runner in ``bash_scripts/``.
"""

from __future__ import annotations

import argparse
import functools
import importlib
import os
import re
import shutil
import sys
import threading
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score import rouge_scorer

# Dataset definitions shared by the DSPy and the TextGrad scripts (standard library only).
from datasets_common import MED_EASI, MIMIC_CXR, MIMIC_III, DatasetConfig

__all__ = [
    "AVERAGE_KEY",
    "BLEU_KEYS",
    "BLEU_WEIGHTS",
    "DEFAULT_METRIC",
    "DEFAULT_METRIC_DEVICE",
    "F1CHEXBERT_KEY",
    "F1RADGRAPH_KEY",
    "JUDGE_PARSE_TAGS",
    "JUDGE_SYSTEM_PROMPT",
    "METRIC_CHOICES",
    "METRIC_KEYS",
    "METRIC_NEW",
    "METRIC_OLD",
    "NEW_METRIC_TERMS",
    "ROUGE_KEYS",
    "ROUGE_MEAN_KEY",
    "ROUGE_TYPES",
    "SARI_KEY",
    "SCORE_KEYS",
    "JudgeGenerate",
    "JudgeResult",
    "JudgeSpec",
    "LLMJudge",
    "MetricSetupError",
    "Scorer",
    "add_metric_arguments",
    "as_text",
    "average_score",
    "build_scorer",
    "compute_scores_new",
    "compute_scores_old",
    "format_judge_prompt",
    "judge_spec",
    "metric_filename_suffix",
    "new_score_keys",
    "parse_judge_verdict",
    "resolve_metric_device",
    "scorer_from_args",
    "summarize_scores",
    "validate_metric_device",
]

# BLEU-1..4 and the NLTK ``weights`` of each: the individual n-gram scores, not cumulative BLEU.
BLEU_KEYS: Tuple[str, ...] = ("bleu_1", "bleu_2", "bleu_3", "bleu_4")
BLEU_WEIGHTS: Tuple[Tuple[int, ...], ...] = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
# Our key -> the rouge type of ``rouge_score``.
ROUGE_TYPES: Dict[str, str] = {"rouge_1": "rouge1", "rouge_2": "rouge2", "rouge_l": "rougeL"}
# ROUGE-1 / ROUGE-2 / ROUGE-L, in this order (reported by both metrics).
ROUGE_KEYS: Tuple[str, ...] = tuple(ROUGE_TYPES)
# The seven metrics of compute_scores_old, in the order in which they are computed, reported and averaged.
METRIC_KEYS: Tuple[str, ...] = BLEU_KEYS + ROUGE_KEYS
# The score of an example, whatever the metric (``score`` / ``summary.average`` of the run logs).
AVERAGE_KEY: str = "average"
# Every key of a :func:`compute_scores_old` dict, in order.
SCORE_KEYS: Tuple[str, ...] = METRIC_KEYS + (AVERAGE_KEY,)


def as_text(value: Any) -> str:
    """The text that is scored: ``value.value`` of a TextGrad ``Variable``, ``""`` for ``None``, else ``str``."""
    value = getattr(value, "value", value)
    return "" if value is None else str(value)


def compute_scores_old(reference: Any, prediction: Any) -> Dict[str, float]:
    """The old metric: BLEU-1..4, ROUGE-1/2/L and their ``average`` (all 0..1) of ``prediction`` against ``reference``.

    Formerly ``compute_scores`` (``--metric old``).  The keys are
    :data:`SCORE_KEYS`, in that order.  ``reference`` comes first, as in the
    former ``compute_scores(ref_text, pred_text)`` of the DSPy scripts.
    """
    ref_text, pred_text = as_text(reference), as_text(prediction)
    ref_tokens, pred_tokens = ref_text.split(), pred_text.split()
    smoothing = SmoothingFunction().method1
    scores: Dict[str, float] = {
        key: sentence_bleu([ref_tokens], pred_tokens, weights=weights, smoothing_function=smoothing)
        for key, weights in zip(BLEU_KEYS, BLEU_WEIGHTS)
    }
    # A new scorer per call (cheap), as before: DSPy evaluates the metric in several threads at once.
    rouge = rouge_scorer.RougeScorer(list(ROUGE_TYPES.values()), use_stemmer=True).score(ref_text, pred_text)
    for key, rouge_type in ROUGE_TYPES.items():
        scores[key] = rouge[rouge_type].fmeasure
    # Summed in METRIC_KEYS order, like the former copies (the same floating-point result).
    scores[AVERAGE_KEY] = sum(scores[key] for key in METRIC_KEYS) / len(METRIC_KEYS)
    return scores


def average_score(prediction: Any, ground_truth_answer: Any) -> float:
    """The ``average`` of :func:`compute_scores_old`: the old metric as a TextGrad ``score_fn``.

    Called like ``evaluate_with_auto_metrics`` of ``stable_textgrad/tasks/*.py``
    (``score_fn(prediction=..., ground_truth_answer=...)``).  The TextGrad
    scripts score with :meth:`Scorer.average_score` of ``--metric`` instead
    (see ``textgrad_common.load_task_data``), which for ``--metric old``
    returns the same values.
    """
    return compute_scores_old(ground_truth_answer, prediction)[AVERAGE_KEY]


def summarize_scores(score_dicts: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Mean of every metric of the per-example score dicts (``{}`` for no example)."""
    if not score_dicts:
        return {}
    return {
        key: sum(float(scores[key]) for scores in score_dicts) / len(score_dicts)
        for key in score_dicts[0]
    }


# --------------------------------------------------------------------------- #
# The metric of a run: --metric new (compute_scores_new) / old (compute_scores_old)
# --------------------------------------------------------------------------- #
METRIC_NEW = "new"  # compute_scores_new: the metric of the dataset
METRIC_OLD = "old"  # compute_scores_old: the mean of BLEU-1..4 and ROUGE-1/2/L
METRIC_CHOICES: Tuple[str, ...] = (METRIC_NEW, METRIC_OLD)
DEFAULT_METRIC: str = METRIC_NEW
# Appended to the run-log file names; the old metric keeps the historical names.
METRIC_FILENAME_SUFFIXES: Dict[str, str] = {METRIC_NEW: "_metric-new", METRIC_OLD: ""}

# The models of the new metric run on the CPU by default: vLLM keeps most of the memory of its GPU
# (as the default --metric_device of evaluation/evaluation.py).
DEFAULT_METRIC_DEVICE = "cpu"
_DEVICE_PATTERN = re.compile(r"^(auto|cpu|cuda(:\d+)?)$")
# Where the packages of the new metric are listed (installation hints).
REQUIREMENTS_FILE = "requirements.txt"

# The values of compute_scores_new besides rouge_1 / rouge_2 / rouge_l and the average.
SARI_KEY = "sari"
ROUGE_MEAN_KEY = "rouge_mean"
F1RADGRAPH_KEY = "f1radgraph"
F1CHEXBERT_KEY = "f1chexbert"
# The terms whose mean is the ``average`` of compute_scores_new, per dataset (the ROUGE term counts once).
NEW_METRIC_TERMS: Dict[str, Tuple[str, ...]] = {
    MED_EASI: (SARI_KEY,),
    MIMIC_CXR: (ROUGE_MEAN_KEY, F1RADGRAPH_KEY, F1CHEXBERT_KEY),
    MIMIC_III: (ROUGE_MEAN_KEY, F1RADGRAPH_KEY),
}
# The terms computed by a model (torch, --metric_device).
MODEL_TERMS: Tuple[str, ...] = (F1RADGRAPH_KEY, F1CHEXBERT_KEY)

# How the score is computed, in words (run_start.config.metric, the feedback of GEPA).
OLD_METRIC_DESCRIPTION = "mean of BLEU-1..4 and ROUGE-1/2/L"
NEW_METRIC_DESCRIPTIONS: Dict[str, str] = {
    MED_EASI: ("SARI, which rewards the words correctly kept, added and deleted with respect to the original "
               "input and the reference"),
    MIMIC_CXR: ("mean of ROUGE (the mean of ROUGE-1/2/L), F1-RadGraph (agreement of the clinical entities and "
                "relations) and F1-CheXbert (agreement of 14 chest X-ray observations)"),
    MIMIC_III: ("mean of ROUGE (the mean of ROUGE-1/2/L) and F1-RadGraph (agreement of the clinical entities "
                "and relations)"),
}

# RadGraph: the model of the final evaluation (DEFAULT_RADGRAPH_MODEL of evaluation/eval_metrics.py) and
# the position of the partial reward among the rewards of ``reward_level="all"``: (simple, partial, complete).
RADGRAPH_MODEL = "radgraph"
_RADGRAPH_PARTIAL = 1
# CheXbert: the labels of F1CheXbert.get_label (the 14 observations of CheXpert, "No Finding" included).
CHEXBERT_NUM_LABELS = 14
# The checkpoint F1CheXbert loads from <CACHE_DIR of the f1chexbert package>/chexbert.pth, a file of this
# Hugging Face Hub repository (see _ensure_chexbert_checkpoint).
CHEXBERT_REPO_ID = "StanfordAIMI/RRG_scorers"
CHEXBERT_CHECKPOINT = "chexbert.pth"

# Cache sizes: the scores of a (dataset, device, source, reference, response); the CheXbert labels of a text.
_SCORE_CACHE_SIZE = 16384
_LABEL_CACHE_SIZE = 32768
# The example Scorer.load scores to check the models before the first LLM call.
_WARM_UP_TEXT = "No acute cardiopulmonary process."


class MetricSetupError(RuntimeError):
    """The new metric cannot be set up: a missing package, ``evaluate`` module or model."""


def _describe_error(error: BaseException) -> str:
    """``"<ExceptionType>: <message>"`` (as ``result_logging.describe_error``)."""
    message = str(error)
    return f"{type(error).__name__}: {message}" if message else type(error).__name__


def _import(module: str, package: str) -> Any:
    """``import <module>``; a :class:`MetricSetupError` with an installation hint if it is missing."""
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise MetricSetupError(f"--metric {METRIC_NEW} needs the package {package!r} ({_describe_error(error)}); "
                               f"pip install -r {REQUIREMENTS_FILE}") from error


def _load_hint(error: BaseException) -> str:
    """A hint for a usual failure of loading a checkpoint (as in evaluation/eval_metrics.py)."""
    if "weights_only" in str(error):
        return ("; torch>=2.6 loads checkpoints with weights_only=True by default: for these trusted "
                "checkpoints (Hugging Face Hub, StanfordAIMI) set TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1")
    return ""


def _ensure_chexbert_checkpoint(module: Any) -> None:
    """Put CheXbert's checkpoint where ``f1chexbert`` loads it from, unless it is there.

    As in evaluation/eval_metrics.py: f1chexbert (0.0.2) downloads it with
    ``hf_hub_download(cache_dir=CACHE_DIR, force_filename=...)``, an argument that huggingface_hub no
    longer honours, so the file lands in the Hub cache layout under ``CACHE_DIR`` (or the package only
    prints the error) and loading ``CACHE_DIR/chexbert.pth`` fails.  The same download (a cache hit when
    the package already made it) is linked -- or copied -- to that path.
    """
    package = sys.modules.get(getattr(module.F1CheXbert, "__module__", ""), module)
    cache_dir = getattr(package, "CACHE_DIR", None)
    if not isinstance(cache_dir, str) or not cache_dir:  # another layout: the package downloads it itself
        return
    checkpoint = os.path.join(cache_dir, CHEXBERT_CHECKPOINT)
    if os.path.isfile(checkpoint):
        return
    hub = _import("huggingface_hub", "huggingface_hub")
    try:
        source = os.path.realpath(hub.hf_hub_download(repo_id=CHEXBERT_REPO_ID, filename=CHEXBERT_CHECKPOINT,
                                                      cache_dir=cache_dir))
    except Exception as error:
        raise MetricSetupError(f"cannot download CheXbert's checkpoint {CHEXBERT_CHECKPOINT} of the Hugging Face "
                               f"Hub repository {CHEXBERT_REPO_ID} to {cache_dir} ({_describe_error(error)})") \
            from error
    try:
        os.link(source, checkpoint)
    except FileExistsError:  # put there by another process meanwhile
        pass
    except OSError:  # no hard link (e.g. another file system): a copy, renamed into place
        temporary = f"{checkpoint}.{os.getpid()}.tmp"
        try:
            shutil.copyfile(source, temporary)
            os.replace(temporary, checkpoint)
        except OSError as error:
            raise MetricSetupError(f"cannot copy CheXbert's checkpoint {source} to {checkpoint} "
                                   f"({_describe_error(error)})") from error


def _versions(*packages: str) -> Dict[str, Optional[str]]:
    """``{package: installed version}`` (``None`` when it is not installed)."""
    versions: Dict[str, Optional[str]] = {}
    for package in packages:
        versions[package] = None
        for name in (package, package.replace("-", "_")):
            try:
                versions[package] = importlib_metadata.version(name)
                break
            except importlib_metadata.PackageNotFoundError:
                continue
    return versions


def _is_sequence(value: Any) -> bool:
    return hasattr(value, "__len__") and hasattr(value, "__getitem__") and not isinstance(value, (str, bytes, dict))


def _check_metric(metric: Optional[str]) -> str:
    """``metric`` normalized (``None``: :data:`DEFAULT_METRIC`).

    :raises ValueError: neither ``new`` nor ``old``.
    """
    value = (metric or DEFAULT_METRIC).strip().lower()
    if value not in METRIC_CHOICES:
        raise ValueError(f"unknown metric {metric!r} (choose from {', '.join(METRIC_CHOICES)})")
    return value


def _dataset_name(dataset: Union[str, DatasetConfig]) -> str:
    """The ``--dataset`` name of ``dataset`` (a :class:`DatasetConfig` or the name itself).

    :raises ValueError: a dataset without a new metric.
    """
    name: Any = getattr(dataset, "name", dataset)
    if not isinstance(name, str) or name not in NEW_METRIC_TERMS:
        raise ValueError(f"unknown dataset {name!r} (choose from {', '.join(NEW_METRIC_TERMS)})")
    return name


def metric_filename_suffix(metric: Optional[str]) -> str:
    """``_metric-new`` for the new metric; ``""`` for the old one and for ``None`` (a script without ``--metric``).

    Appended to the run-log file names, so that the runs of the two metrics
    never overwrite each other; the old metric keeps the historical names.
    """
    return "" if metric is None else METRIC_FILENAME_SUFFIXES[_check_metric(metric)]


def new_score_keys(dataset: Union[str, DatasetConfig]) -> Tuple[str, ...]:
    """Every key of a :func:`compute_scores_new` dict of ``dataset``, in order."""
    terms = NEW_METRIC_TERMS[_dataset_name(dataset)]
    rouge = ROUGE_KEYS if ROUGE_MEAN_KEY in terms else ()
    return rouge + terms + (AVERAGE_KEY,)


# --------------------------------------------------------------------------- #
# --metric_device
# --------------------------------------------------------------------------- #
def validate_metric_device(device: Optional[str]) -> str:
    """``--metric_device`` normalized: ``cpu``, ``cuda``, ``cuda:N`` or ``auto``.

    :raises ValueError: anything else.
    """
    value = (device or "").strip().lower()
    if not _DEVICE_PATTERN.match(value):
        raise ValueError(f"invalid metric device {device!r} (cpu, cuda, cuda:N or auto)")
    return value


def resolve_metric_device(device: Optional[str]) -> str:
    """``auto`` -> ``cuda`` when a GPU is visible, else ``cpu``; any other device as it is."""
    value = validate_metric_device(device)
    if value != "auto":
        return value
    torch = _import("torch", "torch")
    return "cuda" if torch.cuda.is_available() else "cpu"


def _cuda_index(device: str) -> int:
    """RadGraph's ``cuda`` argument: -1 for the CPU, else the index of the GPU."""
    if device == "cpu":
        return -1
    _, _, index = device.partition(":")
    return int(index) if index else 0


def _metric_device_argument(value: str) -> str:
    """The argparse ``type`` of ``--metric_device``."""
    try:
        return validate_metric_device(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


# --------------------------------------------------------------------------- #
# The scorers of the new metric: loaded once per process, at their first use
# --------------------------------------------------------------------------- #
_LOAD_LOCK = threading.Lock()  # one load at a time
_sari_entry: Optional[Tuple[Any, threading.Lock]] = None  # (evaluate's sari, its lock)
_RADGRAPH: Dict[str, Tuple[Any, threading.Lock, str]] = {}  # device -> (F1RadGraph, its lock, device used)
_CHEXBERT: Dict[str, Tuple[Any, threading.Lock]] = {}  # device -> (F1CheXbert, its lock)


def _load_sari() -> Tuple[Any, threading.Lock]:
    """Hugging Face ``evaluate``'s ``sari`` (as ``SariScorer`` of evaluation/eval_metrics.py) and its lock."""
    global _sari_entry
    with _LOAD_LOCK:
        entry = _sari_entry
        if entry is None:
            evaluate = _import("evaluate", "evaluate")
            try:
                metric = evaluate.load("sari", keep_in_memory=True)
            except ImportError as error:  # a requirement of the module itself: sacrebleu / sacremoses
                raise MetricSetupError(f"evaluate's 'sari' needs a missing package ({_describe_error(error)}); "
                                       f"pip install -r {REQUIREMENTS_FILE}") from error
            except Exception as error:  # e.g. the Hub cannot be reached and the module is not cached yet
                raise MetricSetupError(f"cannot load evaluate's 'sari' ({_describe_error(error)})") from error
            entry = (metric, threading.Lock())
            _sari_entry = entry
        return entry


def _load_radgraph(device: str) -> Tuple[Any, threading.Lock, str]:
    """``radgraph.F1RadGraph`` on ``device`` (as ``F1RadGraphScorer`` of evaluation/eval_metrics.py) and its lock."""
    with _LOAD_LOCK:
        entry = _RADGRAPH.get(device)
        if entry is None:
            module = _import("radgraph", "radgraph")
            kwargs: Dict[str, Any] = {"reward_level": "all", "model_type": RADGRAPH_MODEL}
            device_used = device
            try:
                try:
                    scorer = module.F1RadGraph(cuda=_cuda_index(device), **kwargs)
                except TypeError as error:  # a version without the cuda argument
                    if "cuda" not in str(error):
                        raise
                    device_used = "the default of the radgraph package (no cuda argument)"
                    scorer = module.F1RadGraph(**kwargs)
            except Exception as error:
                raise MetricSetupError(f"cannot load RadGraph ({RADGRAPH_MODEL}): {_describe_error(error)}"
                                       f"{_load_hint(error)}") from error
            entry = (scorer, threading.Lock(), device_used)
            _RADGRAPH[device] = entry
        return entry


def _load_chexbert(device: str) -> Tuple[Any, threading.Lock]:
    """``f1chexbert.F1CheXbert`` on ``device`` and its lock."""
    with _LOAD_LOCK:
        entry = _CHEXBERT.get(device)
        if entry is None:
            module = _import("f1chexbert", "f1chexbert")
            _ensure_chexbert_checkpoint(module)
            try:
                scorer = module.F1CheXbert(device=device)
            except Exception as error:
                raise MetricSetupError(f"cannot load CheXbert ({_describe_error(error)}){_load_hint(error)}") \
                    from error
            if callable(getattr(scorer, "eval", None)):
                scorer.eval()  # inference mode (no dropout), whatever the package version does
            entry = (scorer, threading.Lock())
            _CHEXBERT[device] = entry
        return entry


def _sari(source: str, reference: str, prediction: str) -> float:
    """Sentence SARI of ``prediction`` (0..1), ``source`` being the input of the example."""
    metric, lock = _load_sari()
    with lock:  # an evaluate module is not thread-safe
        result = metric.compute(sources=[source], predictions=[prediction], references=[[reference]])
    return float(result["sari"]) / 100.0  # evaluate reports 0..100


def _rouge_fmeasures(reference: str, prediction: str) -> Dict[str, float]:
    """ROUGE-1/2/L F-measures, computed as in :func:`compute_scores_old`."""
    rouge = rouge_scorer.RougeScorer(list(ROUGE_TYPES.values()), use_stemmer=True).score(reference, prediction)
    return {key: float(rouge[rouge_type].fmeasure) for key, rouge_type in ROUGE_TYPES.items()}


def _radgraph_partial(rewards: Any) -> float:
    """The partial reward of the single example of F1RadGraph's ``reward_list`` (``reward_level="all"``).

    ``reward_level="all"`` gives the three lists (simple, partial, complete); a
    list of ``(simple, partial, complete)`` per example is accepted as well (as
    ``_radgraph_levels`` of evaluation/eval_metrics.py does).
    """
    if _is_sequence(rewards) and len(rewards) == 3 and all(
            _is_sequence(level) and len(level) == 1 for level in rewards):
        return float(rewards[_RADGRAPH_PARTIAL][0])
    if _is_sequence(rewards) and len(rewards) == 1 and _is_sequence(rewards[0]) and len(rewards[0]) == 3:
        return float(rewards[0][_RADGRAPH_PARTIAL])
    raise RuntimeError("unexpected rewards of F1RadGraph: expected the simple / partial / complete rewards of "
                       "one example")


def _f1radgraph(reference: str, prediction: str, device: str) -> float:
    """F1-RadGraph (the partial reward: entities and relations) of ``prediction`` against ``reference``."""
    scorer, lock, _ = _load_radgraph(device)
    torch = _import("torch", "torch")
    with lock, torch.no_grad():
        # -> (mean_reward, reward_list, hypothesis_annotation_lists, reference_annotation_lists)
        output = scorer(hyps=[prediction], refs=[reference])
    if not _is_sequence(output) or len(output) < 2:
        raise RuntimeError(f"unexpected output of F1RadGraph ({type(output).__name__})")
    return _radgraph_partial(output[1])


def _positive(label: Any) -> int:
    """1 for a positive (or uncertain) label of ``get_label``'s ``rrg`` mode, else 0."""
    try:
        return 1 if float(label) > 0 else 0
    except (TypeError, ValueError):  # a blank label ('')
        return 0


@functools.lru_cache(maxsize=_LABEL_CACHE_SIZE)
def _chexbert_labels(device: str, text: str) -> Tuple[int, ...]:
    """The 14 CheXbert labels of ``text`` (``get_label``, ``rrg`` mode: positive or uncertain -> 1, else 0)."""
    scorer, lock = _load_chexbert(device)
    torch = _import("torch", "torch")
    with lock, torch.no_grad():
        labels = scorer.get_label(text)
    values = tuple(_positive(label) for label in labels)
    if len(values) != CHEXBERT_NUM_LABELS:
        raise RuntimeError(f"F1CheXbert.get_label returned {len(values)} labels, expected {CHEXBERT_NUM_LABELS}")
    return values


def _f1chexbert(reference: str, prediction: str, device: str) -> float:
    """F1 of the CheXbert labels of ``prediction`` against those of ``reference``; 1.0 when neither has one."""
    # F1CheXbert strips the reports before labelling them as well.
    reference_labels = _chexbert_labels(device, reference.strip())
    prediction_labels = _chexbert_labels(device, prediction.strip())
    pairs = list(zip(reference_labels, prediction_labels))
    true_positives = sum(1 for ref, hyp in pairs if ref and hyp)
    false_positives = sum(1 for ref, hyp in pairs if hyp and not ref)
    false_negatives = sum(1 for ref, hyp in pairs if ref and not hyp)
    denominator = 2 * true_positives + false_positives + false_negatives
    return 1.0 if denominator == 0 else 2.0 * true_positives / denominator


@functools.lru_cache(maxsize=_SCORE_CACHE_SIZE)
def _new_scores(dataset: str, device: str, source: str, reference: str,
                prediction: str) -> Tuple[Tuple[str, float], ...]:
    """The ``(key, value)`` pairs of :func:`compute_scores_new` (cached: the LM cache repeats responses)."""
    keys = new_score_keys(dataset)
    if not prediction.strip():  # nothing generated: 0 everywhere (SARI would still credit the deletions)
        return tuple((key, 0.0) for key in keys)
    terms = NEW_METRIC_TERMS[dataset]
    scores: Dict[str, float] = {}
    if SARI_KEY in terms:
        scores[SARI_KEY] = _sari(source, reference, prediction)
    if ROUGE_MEAN_KEY in terms:
        scores.update(_rouge_fmeasures(reference, prediction))
        scores[ROUGE_MEAN_KEY] = sum(scores[key] for key in ROUGE_KEYS) / len(ROUGE_KEYS)
    if F1RADGRAPH_KEY in terms:
        scores[F1RADGRAPH_KEY] = _f1radgraph(reference, prediction, device)
    if F1CHEXBERT_KEY in terms:
        scores[F1CHEXBERT_KEY] = _f1chexbert(reference, prediction, device)
    scores[AVERAGE_KEY] = sum(scores[term] for term in terms) / len(terms)
    return tuple((key, float(scores[key])) for key in keys)


def compute_scores_new(reference: Any, prediction: Any, *, source: Any = None,
                       dataset: Union[str, DatasetConfig], device: str = DEFAULT_METRIC_DEVICE) -> Dict[str, float]:
    """The new metric of ``dataset`` (all 0..1): its values and their ``average``.

    ``med-easi``: ``sari`` (``source``, the input of the example, is required);
    ``mimic-cxr``: ``rouge_1`` / ``rouge_2`` / ``rouge_l``, their mean
    ``rouge_mean``, ``f1radgraph`` and ``f1chexbert``; ``mimic-iii``: the same
    without ``f1chexbert``.  ``average`` is the mean of the terms of
    :data:`NEW_METRIC_TERMS` (``rouge_mean`` is one term).  The keys are
    :func:`new_score_keys`, in that order; an empty ``prediction`` scores 0
    everywhere.  ``reference`` comes first, as in :func:`compute_scores_old`.
    The models run on ``device`` (``cpu`` / ``cuda`` / ``cuda:N`` / ``auto``) and
    are loaded at their first use (:meth:`Scorer.load` loads them beforehand).

    :raises ValueError: an unknown dataset or device, or no ``source`` for med-easi.
    :raises MetricSetupError: a package, the ``evaluate`` module or a model of the metric is missing.
    """
    name = _dataset_name(dataset)
    terms = NEW_METRIC_TERMS[name]
    if SARI_KEY in terms:
        if source is None:
            raise ValueError(f"the new metric of {name} (SARI) needs the source text (the input) of the example")
        source_text = as_text(source)
    else:
        source_text = ""  # unused: keeps the cache independent of it
    model_device = resolve_metric_device(device) if any(term in MODEL_TERMS for term in terms) else ""
    return dict(_new_scores(name, model_device, source_text, as_text(reference), as_text(prediction)))


# --------------------------------------------------------------------------- #
# The scorer of a run (--metric / --metric_device)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Scorer:
    """The automatic metric of a run: ``--metric`` for one dataset (see :func:`build_scorer`).

    ``scorer(reference, prediction, source=...)`` scores one example with
    :func:`compute_scores_old` (``source`` unused) or :func:`compute_scores_new`;
    the score the optimizers use is its :data:`AVERAGE_KEY`
    (:meth:`average_score`).  Thread-safe.
    """

    metric: str                          # METRIC_NEW / METRIC_OLD
    dataset: str                         # --dataset: med-easi / mimic-cxr / mimic-iii
    device: str = DEFAULT_METRIC_DEVICE  # the device of the models of the new metric

    def __post_init__(self) -> None:
        object.__setattr__(self, "metric", _check_metric(self.metric))
        object.__setattr__(self, "dataset", _dataset_name(self.dataset))
        object.__setattr__(self, "device", validate_metric_device(self.device))

    # ------------------------------------------------------------------ scoring
    def __call__(self, reference: Any, prediction: Any, source: Any = None) -> Dict[str, float]:
        """The score dict of one example (keys: :attr:`score_keys`)."""
        if self.metric == METRIC_OLD:
            return compute_scores_old(reference, prediction)
        return compute_scores_new(reference, prediction, source=source, dataset=self.dataset, device=self.device)

    def average_score(self, prediction: Any, ground_truth_answer: Any, source: Any = None) -> float:
        """The ``average`` of one example: ``TaskData.score_fn`` of the TextGrad scripts.

        Called like :func:`average_score` (``score_fn(prediction=...,
        ground_truth_answer=..., source=...)``); ``source`` is the input of the
        example (SARI needs it).
        """
        return self(ground_truth_answer, prediction, source=source)[AVERAGE_KEY]

    # ------------------------------------------------------------------ description
    @property
    def terms(self) -> Tuple[str, ...]:
        """The values whose mean is the ``average``."""
        return METRIC_KEYS if self.metric == METRIC_OLD else NEW_METRIC_TERMS[self.dataset]

    @property
    def score_keys(self) -> Tuple[str, ...]:
        """Every key of a score dict, in order."""
        return SCORE_KEYS if self.metric == METRIC_OLD else new_score_keys(self.dataset)

    @property
    def metric_keys(self) -> Tuple[str, ...]:
        """Every key but the ``average`` (the breakdown in the feedback of GEPA)."""
        return tuple(key for key in self.score_keys if key != AVERAGE_KEY)

    @property
    def description(self) -> str:
        """How the score is computed, in words."""
        return OLD_METRIC_DESCRIPTION if self.metric == METRIC_OLD else NEW_METRIC_DESCRIPTIONS[self.dataset]

    @property
    def uses_models(self) -> bool:
        """Whether the metric runs a model (F1-RadGraph / F1-CheXbert) on :attr:`device`."""
        return self.metric == METRIC_NEW and any(term in MODEL_TERMS for term in self.terms)

    @property
    def filename_suffix(self) -> str:
        """:func:`metric_filename_suffix` of the metric."""
        return metric_filename_suffix(self.metric)

    def summary(self) -> str:
        """One line for the console, e.g. ``new (mimic-iii): mean of ROUGE (...) and F1-RadGraph (...); models on cpu``."""
        line = f"{self.metric} ({self.dataset}): {self.description}"
        return f"{line}; models on {self.device}" if self.uses_models else line

    def describe(self) -> Dict[str, Any]:
        """``run_start.config.metric``: which metric the scores of the run log are and how they are computed."""
        info: Dict[str, Any] = {
            "name": self.metric,
            "dataset": self.dataset,
            "description": self.description,
            "score": AVERAGE_KEY,
            "terms": list(self.terms),
            "keys": list(self.score_keys),
        }
        if self.metric == METRIC_OLD:
            info["implementation"] = {
                "bleu": "NLTK sentence_bleu on whitespace tokens, individual n-gram weights, "
                        "SmoothingFunction().method1",
                "rouge": "rouge_score RougeScorer (rouge1 / rouge2 / rougeL F-measure, use_stemmer=True)",
                "versions": _versions("nltk", "rouge_score"),
            }
            return info
        terms = self.terms
        implementation: Dict[str, Any] = {}
        if SARI_KEY in terms:
            implementation[SARI_KEY] = {
                "implementation": "Hugging Face evaluate 'sari' (sentence SARI of Xu et al. 2016; lowercased, "
                                  "13a tokenizer) / 100",
                "source": "the input of the example",
                "versions": _versions("evaluate", "sacrebleu", "sacremoses"),
            }
        if ROUGE_MEAN_KEY in terms:
            implementation[ROUGE_MEAN_KEY] = {
                "implementation": "mean of rouge_1 / rouge_2 / rouge_l (rouge_score RougeScorer F-measure, "
                                  "use_stemmer=True, as the old metric)",
                "versions": _versions("rouge_score"),
            }
        if F1RADGRAPH_KEY in terms:
            radgraph = _RADGRAPH.get(self.device)
            implementation[F1RADGRAPH_KEY] = {
                "implementation": f"radgraph.F1RadGraph(reward_level='all', model_type='{RADGRAPH_MODEL}')",
                "value": "partial reward (entities and relations) of the example",
                "device": radgraph[2] if radgraph is not None else self.device,
                "versions": _versions("radgraph", "torch", "transformers"),
            }
        if F1CHEXBERT_KEY in terms:
            implementation[F1CHEXBERT_KEY] = {
                "implementation": "f1chexbert.F1CheXbert.get_label (rrg mode: positive or uncertain -> 1)",
                "value": f"F1 of the {CHEXBERT_NUM_LABELS} CheXbert labels of the response against those of the "
                         "reference; 1.0 when neither of them has a positive label",
                "device": self.device,
                "versions": _versions("f1chexbert", "torch", "transformers"),
            }
        info["implementation"] = implementation
        info["empty_response"] = "0 for every value"
        return info

    # ------------------------------------------------------------------ setup
    def load(self) -> "Scorer":
        """Load the ``evaluate`` module / models of the new metric now and score one example with them.

        Called by :func:`build_scorer`, i.e. before the first LLM call, so that
        a missing package or model stops the run before any request.  Nothing
        to load for the old metric.

        :raises MetricSetupError: a package, the ``evaluate`` module or a model
            cannot be loaded or used.
        """
        if self.metric == METRIC_OLD:
            return self
        terms = self.terms
        if SARI_KEY in terms:
            _load_sari()
        if F1RADGRAPH_KEY in terms:
            _load_radgraph(self.device)
        if F1CHEXBERT_KEY in terms:
            _load_chexbert(self.device)
        try:  # an example, so that a model that loads but cannot score fails now as well
            self(_WARM_UP_TEXT, _WARM_UP_TEXT, source=_WARM_UP_TEXT)
        except MetricSetupError:
            raise
        except Exception as error:
            raise MetricSetupError(f"--metric {METRIC_NEW} ({self.dataset}) cannot score an example: "
                                   f"{_describe_error(error)}{_load_hint(error)}") from error
        return self


def build_scorer(metric: Optional[str], dataset: Union[str, DatasetConfig],
                 device: Optional[str] = DEFAULT_METRIC_DEVICE, *, load: bool = True) -> Scorer:
    """The :class:`Scorer` of ``--metric`` / ``--metric_device`` for ``dataset``.

    ``metric`` ``None`` is :data:`DEFAULT_METRIC`.  ``auto`` is resolved here
    when the metric runs a model.  With ``load`` (the default) the models are
    loaded and tried on one example (:meth:`Scorer.load`): build it before the
    first LLM call.

    :raises ValueError: an unknown metric, dataset or device.
    :raises MetricSetupError: ``load``, and a package or a model of the new metric is missing.
    """
    metric = _check_metric(metric)
    name = _dataset_name(dataset)
    device = validate_metric_device(device or DEFAULT_METRIC_DEVICE)
    if metric == METRIC_NEW and any(term in MODEL_TERMS for term in NEW_METRIC_TERMS[name]):
        device = resolve_metric_device(device)
    elif device == "auto":
        device = DEFAULT_METRIC_DEVICE  # no model to run
    scorer = Scorer(metric=metric, dataset=name, device=device)
    return scorer.load() if load else scorer


def scorer_from_args(args: Any, dataset: Union[str, DatasetConfig], *, load: bool = True) -> Scorer:
    """:func:`build_scorer` with the ``--metric`` / ``--metric_device`` of ``args`` (their defaults when missing)."""
    return build_scorer(getattr(args, "metric", None), dataset, getattr(args, "metric_device", None), load=load)


def add_metric_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """``--metric`` / ``--metric_device``: the automatic metric the run optimizes, validates and reports."""
    parser.add_argument(
        "--metric", type=str.lower, default=DEFAULT_METRIC, choices=METRIC_CHOICES,
        help=(f"Automatic metric (default: {DEFAULT_METRIC}). {METRIC_NEW}: the metric of the dataset -- med-easi: "
              "SARI; mimic-cxr: mean of ROUGE (the mean of ROUGE-1/2/L), F1-RadGraph and F1-CheXbert; mimic-iii: "
              "mean of ROUGE and F1-RadGraph -- and the run log name ends with _metric-new. "
              f"{METRIC_OLD}: the former metric, the mean of BLEU-1..4 and ROUGE-1/2/L (run log names unchanged)."))
    parser.add_argument(
        "--metric_device", type=_metric_device_argument, default=DEFAULT_METRIC_DEVICE,
        help=("Device of the models of --metric new (F1-RadGraph / F1-CheXbert): cpu, cuda, cuda:N or auto "
              f"(default: {DEFAULT_METRIC_DEVICE}; vLLM keeps most of the GPU memory). Unused otherwise."))
    return parser


# --------------------------------------------------------------------------- #
# LLM-as-a-judge: a 0/1 verdict, without TextGrad
# --------------------------------------------------------------------------- #
# System prompt of the judge: the default of TextGrad's ``MultiFieldEvaluation``
# (frameworks/textgrad/textgrad/loss.py), which the ``*_LLM-as-a-judge`` tasks do not override.
JUDGE_SYSTEM_PROMPT: str = "You are an evaluation system that compares two variables."
# The verdict is the integer between these tags: ``<ACCURACY> 1 </ACCURACY>``.
JUDGE_PARSE_TAGS: Tuple[str, str] = ("<ACCURACY>", "</ACCURACY>")

# The questions of the ``*_LLM-as-a-judge`` tasks of stable_textgrad/tasks/__init__.py,
# copied verbatim -- typos included ("similar as the the ground truth") -- because the judge must send
# exactly the messages of TextGrad's judge (``textgrad_common.check_judge_loss`` compares them).
_JUDGE_ANSWER_FORMAT = (
    "Say only 1 (yes) or 0 (no). Return your response within <ACCURACY> </ACCURACY> tags. "
    "e.g.<ACCURACY> 0 </ACCURACY> or <ACCURACY> 1 </ACCURACY>"
)
_MED_EASI_JUDGE_QUESTION = (
    "Below is a text written by a medical professional, the ground truth simplified medical text, and "
    "simplified medical text generated by the language model. Is the simplified medical text generated by "
    "the language model similar as the the ground truth simplified medical text? "
)
# Role descriptions of the ground truth and of the generated text (the input's is ``DatasetConfig.input_desc``).
_MED_EASI_REFERENCE_ROLE = "ground truth simplified medical text"
_MED_EASI_PREDICTION_ROLE = "simplified medical text generated by the language model"
_IMPRESSION_REFERENCE_ROLE = "ground truth impression written by a radiologist"
_IMPRESSION_PREDICTION_ROLE = "impression generated by the language model"
# Characters of a judge output quoted in an error message.
_ERROR_TEXT_LIMIT = 500


def _impression_judge_question(input_desc: str) -> str:
    """The question of the summarization datasets (MIMIC-CXR / MIMIC-III) about an input ``input_desc``."""
    return (f"Below is the {input_desc}, the ground truth impression, and the impression generated by the "
            "language model. Is the impression generated by the language model similar as the ground truth "
            "impression? ")


def _shorten(text: str, limit: int = _ERROR_TEXT_LIMIT) -> str:
    """``text``, cut after ``limit`` characters (for error messages)."""
    return text if len(text) <= limit else f"{text[:limit]}... ({len(text)} characters)"


@dataclass(frozen=True)
class JudgeSpec:
    """The question an LLM-as-a-judge asks and how its answer is read (see :func:`judge_spec`)."""

    instruction: str                         # the evaluation instruction, at the start of the user message
    role_descriptions: Tuple[str, str, str]  # of the input, the ground truth and the generated text
    system_prompt: str = JUDGE_SYSTEM_PROMPT
    parse_tags: Tuple[str, str] = JUDGE_PARSE_TAGS

    def as_dict(self) -> Dict[str, Any]:
        """The fields as JSON values, named as in ``run_start.config.loss`` of the TextGrad run logs."""
        return {
            "evaluation_instruction": self.instruction,
            "system_prompt": self.system_prompt,
            "role_descriptions": list(self.role_descriptions),
            "parse_tags": list(self.parse_tags),
        }


def judge_spec(dataset: DatasetConfig) -> JudgeSpec:
    """The LLM-as-a-judge of ``dataset`` (``datasets_common.resolve_dataset``; MIMIC-III per region).

    The question of TextGrad's ``<task>_LLM-as-a-judge`` task of the dataset.
    The input is described by ``dataset.input_desc`` (the input role description
    of the TextGrad tasks), e.g. ``"findings section of a chest X-ray radiology
    report"``.

    :raises ValueError: no judge is defined for the dataset.
    """
    if dataset.name == MED_EASI:
        return JudgeSpec(instruction=_MED_EASI_JUDGE_QUESTION + _JUDGE_ANSWER_FORMAT,
                         role_descriptions=(dataset.input_desc, _MED_EASI_REFERENCE_ROLE,
                                            _MED_EASI_PREDICTION_ROLE))
    if dataset.name in (MIMIC_CXR, MIMIC_III):
        return JudgeSpec(instruction=_impression_judge_question(dataset.input_desc) + _JUDGE_ANSWER_FORMAT,
                         role_descriptions=(dataset.input_desc, _IMPRESSION_REFERENCE_ROLE,
                                            _IMPRESSION_PREDICTION_ROLE))
    raise ValueError(f"no LLM-as-a-judge is defined for the dataset {dataset.name!r}")


def format_judge_prompt(spec: JudgeSpec, input_text: Any, reference: Any, prediction: Any) -> str:
    """The user message of the judge: the instruction, then every text under its role description.

    One line per text, ``**<role description>**: <text>``, after the
    instruction -- the string that TextGrad's ``MultiFieldEvaluation`` builds
    (its ``format_string``, filled in by ``FormattedLLMCall``).
    """
    lines = [spec.instruction]
    for role, text in zip(spec.role_descriptions, (input_text, reference, prediction)):
        lines.append(f"**{role}**: {as_text(text)}")
    return "\n".join(lines)


def parse_judge_verdict(output: Any, tags: Sequence[str] = JUDGE_PARSE_TAGS) -> int:
    """The verdict of a judge output, e.g. ``1`` for ``"... <ACCURACY> 1 </ACCURACY>"``.

    The rule of TextGrad's ``MultiFieldTokenParsedEvaluation.parse_output``
    followed by ``int``: the text after the first opening tag, up to the next
    closing (or opening) tag, stripped, as an integer.

    TODO(judge-failures): the handling of an output without a verdict is kept as
    it was with TextGrad and is to be revised later.  Currently:

    * an output without the opening tag, or without an integer between the
      tags, raises :class:`ValueError` (TextGrad raised ``IndexError`` /
      ``ValueError``);
    * ``textgrad_vanilla_w-revert-judge.py`` lets that error abort the whole run
      when it judges the validation / test sets (see TODO(judge-failures) of its
      ``judge_dataset``); only the verdicts of the training losses
      (``textgrad_common.parse_verdict``) become ``None`` instead;
    * any integer is accepted: a ``2`` or a ``-1`` is not rejected and enters
      the accuracy as it is.

    Possible fixes: count such an output as 0 (wrong) with a warning, or record
    ``None`` and leave it out of the mean; reject the integers other than 0 / 1.

    :param output: the answer of the judge (a string, or anything with a ``value``; see :func:`as_text`).
    :param tags: the opening and the closing tag (:data:`JUDGE_PARSE_TAGS`).
    :raises ValueError: no verdict can be read; the message quotes (the start of) the output.
    """
    text = as_text(output)
    opening, closing = tags
    if opening not in text:
        raise ValueError(f"the judge output has no {opening} tag: {_shorten(text)!r}")
    content = text.split(opening)[1].split(closing)[0].strip()
    try:
        return int(content)
    except ValueError:
        raise ValueError(f"the judge output has no integer between {opening} and {closing} "
                         f"(found {_shorten(content)!r}): {_shorten(text)!r}") from None


# ``generate(system_prompt, user_message) -> answer text``: the LLM call of an :class:`LLMJudge`, e.g.
# ``lambda system_prompt, user_message: client.complete(system_prompt, user_message).text`` with an
# ``llm_client.ChatClient``.
JudgeGenerate = Callable[[str, str], str]


@dataclass(frozen=True)
class JudgeResult:
    """One verdict of an :class:`LLMJudge`."""

    verdict: int   # parse_judge_verdict(output): 1 (similar) / 0 (not similar)
    output: str    # the answer of the LLM
    prompt: str    # the user message that was sent (format_judge_prompt)


class LLMJudge:
    """An LLM-as-a-judge that does not depend on TextGrad: the question of ``spec``, asked with ``generate``.

    :param spec: the question and the tags (:func:`judge_spec`).
    :param generate: the LLM call (:data:`JudgeGenerate`).  The TextGrad script
        judges several examples at once, so it must be thread-safe
        (``llm_client.ChatClient.complete`` is).
    """

    def __init__(self, spec: JudgeSpec, generate: JudgeGenerate):
        self.spec = spec
        self._generate = generate

    def judge(self, input_text: Any, reference: Any, prediction: Any) -> JudgeResult:
        """The verdict on ``prediction`` (generated from ``input_text``) against ``reference``.

        :raises ValueError: the answer holds no verdict (:func:`parse_judge_verdict`;
            TODO(judge-failures)).
        :raises Exception: whatever ``generate`` raises, e.g. a request that still
            failed after the retries of ``llm_client``.
        """
        prompt = format_judge_prompt(self.spec, input_text, reference, prediction)
        output = as_text(self._generate(self.spec.system_prompt, prompt))
        return JudgeResult(verdict=parse_judge_verdict(output, self.spec.parse_tags), output=output, prompt=prompt)
