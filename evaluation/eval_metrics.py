r"""Metrics of the final evaluation (``evaluation/evaluation.py``).

Every evaluation scores the responses with Hugging Face ``evaluate``
(``evaluate.load(<name>, keep_in_memory=True)``), whatever the dataset:

``bleu`` / ``bleu_1`` .. ``bleu_4`` / ``bleu_corpus``
    ``evaluate``'s ``bleu`` with its defaults (13a tokenizer, up to 4-grams, no
    smoothing).  Per example, ``bleu`` is the sentence BLEU and ``bleu_n`` the
    individual n-gram BLEU (``brevity_penalty * precisions[n - 1]``, the
    counterpart of NLTK's one-hot ``weights``); ``bleu_corpus`` is the corpus
    BLEU of all the examples (one ``compute``; summary only).  An empty response
    or reference scores 0 (``bleu`` would divide by zero).
``rouge_1`` / ``rouge_2`` / ``rouge_l``
    ``evaluate``'s ``rouge`` (``rouge_score``, Porter stemmer,
    ``use_aggregator=False``): the F-measure of every example.  The summary
    holds their mean (the aggregator of ``rouge`` bootstraps, so its value would
    change from run to run).
``average``
    The mean of BLEU-1..4 and ROUGE-1/2/L above.
``average_nltk``
    The same mean computed as in the experiments (NLTK ``sentence_bleu`` on
    whitespace tokens with ``SmoothingFunction().method1`` and ``rouge_score``;
    ``compute_scores`` of the DSPy scripts, ``stable_textgrad/tasks/*.py``), i.e. the
    metric the prompt was optimized for: comparable with the scores of the run
    log.

plus the metrics of the dataset (:data:`DATASET_METRICS`, ``--metrics auto``):

``meteor`` -- every dataset
    ``evaluate``'s ``meteor`` (NLTK's ``meteor_score``: exact, stem and WordNet
    synonym matches, default parameters ``alpha=0.9``, ``beta=3``,
    ``gamma=0.5``).  One ``compute`` per example; the summary holds their mean.
    The NLTK data it needs (``wordnet``, ``punkt`` / ``punkt_tab``,
    ``omw-1.4``) is downloaded when the module is loaded.
``sari`` -- med-easi
    ``evaluate``'s ``sari`` (sentence SARI of Xu et al. 2016 on lowercased,
    13a-tokenized texts), the input of the example being the source.  One
    ``compute`` per example; the summary holds the ``compute`` of all the
    examples (the mean of the sentence SARIs).  Divided by 100 (0..1).
``bertscore`` / ``bertscore_precision`` / ``bertscore_recall`` -- every dataset
    ``evaluate``'s ``bertscore`` (``bert_score``): F1 / precision / recall of
    every example with the preset of the dataset (:data:`BERTSCORE_PRESETS`):
    ``roberta-large`` for med-easi (bert-score's default: 17 layers, no
    rescaling), the setting of RadSum23 (ViLMedic) for mimic-cxr / mimic-iii:
    ``distilbert-base-uncased``, 5 layers, rescaled with bert-score's baseline
    (rescaled scores can be negative).
``f1chexbert`` (+ ``f1chexbert_5_macro`` / ``f1chexbert_14_micro`` / ``f1chexbert_14_macro``) -- mimic-cxr
    ``f1chexbert.F1CheXbert``: the CheXbert labels of the responses against
    those of the references; ``f1chexbert`` is the micro-averaged F1 of the 5
    observations :data:`CHEXBERT_5_OBSERVATIONS`.  Computed over all the
    examples together (summary only, no per-example value).
``f1radgraph`` / ``f1radgraph_simple`` / ``f1radgraph_complete`` -- mimic-cxr / mimic-iii
    ``radgraph.F1RadGraph(reward_level="all", model_type="radgraph")``: the
    RadGraph rewards of every example, ``f1radgraph`` being the partial one
    (entities and relations).

Every value is on the 0..1 scale.  The ``evaluate`` modules come from the
Hugging Face Hub (cached after the first use), as do the models of BERTScore,
CheXbert and RadGraph.  :meth:`MetricSuite.load` loads them all before the LLM
is called, so a missing package or model stops the evaluation before any
request.  The packages (all listed in ``requirements.txt``) are only imported
when their metric is used.  A metric of the dataset that
fails while scoring is reported by :meth:`MetricSuite.score` instead of
stopping the evaluation (the lexical metrics are required).
"""

from __future__ import annotations

import importlib
import os
import re
import shutil
import sys
import warnings
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type

# ``result_logging`` lives in the project root, ``datasets_common`` in <project root>/experiment_py/
# (standard library only).
_PROJECT_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EXPERIMENT_DIR: str = os.path.join(_PROJECT_ROOT, "experiment_py")
for _path in (_PROJECT_ROOT, _EXPERIMENT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from datasets_common import MED_EASI, MIMIC_CXR, MIMIC_III  # noqa: E402
from result_logging import describe_error, get_logger  # noqa: E402

_log = get_logger("evaluation.metrics")


# --------------------------------------------------------------------------- #
# Metric selection
# --------------------------------------------------------------------------- #
AUTO = "auto"          # --metrics auto: the metrics of the dataset
LEXICAL = "lexical"    # BLEU / ROUGE / average: always computed (--metrics lexical: nothing else)
METEOR = "meteor"
SARI = "sari"
BERTSCORE = "bertscore"
F1CHEXBERT = "f1chexbert"
F1RADGRAPH = "f1radgraph"
EXTRA_METRICS: Tuple[str, ...] = (METEOR, SARI, BERTSCORE, F1CHEXBERT, F1RADGRAPH)
# The metrics that run a model (torch, --metric_device).
MODEL_METRICS: Tuple[str, ...] = (BERTSCORE, F1CHEXBERT, F1RADGRAPH)

DATASET_METRICS: Dict[str, Tuple[str, ...]] = {
    MED_EASI: (METEOR, SARI, BERTSCORE),
    MIMIC_CXR: (METEOR, BERTSCORE, F1CHEXBERT, F1RADGRAPH),
    MIMIC_III: (METEOR, BERTSCORE, F1RADGRAPH),
}
# The datasets a metric is meant for (a warning otherwise): SARI scores simplifications,
# CheXbert labels chest X-ray observations, RadGraph annotates radiology reports.
METRIC_DATASETS: Dict[str, Tuple[str, ...]] = {
    SARI: (MED_EASI,),
    F1CHEXBERT: (MIMIC_CXR,),
    F1RADGRAPH: (MIMIC_CXR, MIMIC_III),
}

# The model-based metrics run on the CPU by default: vLLM keeps 90% of the memory of its GPU.
DEFAULT_METRIC_DEVICE = "cpu"
_DEVICE_PATTERN = re.compile(r"^(auto|cpu|cuda(:\d+)?)$")

# Where the packages are listed (installation hints).
REQUIREMENTS_FILE = "requirements.txt"



# --------------------------------------------------------------------------- #
# Lexical metrics (always computed)
# --------------------------------------------------------------------------- #
BLEU_MAX_ORDER = 4
BLEU_KEYS: Tuple[str, ...] = ("bleu",) + tuple(f"bleu_{order}" for order in range(1, BLEU_MAX_ORDER + 1))
# The statistics of one example from which ``bleu_corpus`` of any set of examples is computed
# (:meth:`LexicalScorer.bleu_statistics`): the matched and the possible n-grams of the orders 1..4, the
# length of the response and that of the reference (13a tokens).
BLEU_STAT_KEYS: Tuple[str, ...] = (
    tuple(f"matches_{order}" for order in range(1, BLEU_MAX_ORDER + 1))
    + tuple(f"possible_{order}" for order in range(1, BLEU_MAX_ORDER + 1))
    + ("response_length", "reference_length")
)
# Our name -> the rouge type of rouge_score / evaluate's rouge.
ROUGE_TYPES: Dict[str, str] = {"rouge_1": "rouge1", "rouge_2": "rouge2", "rouge_l": "rougeL"}
# ``average`` (and ``average_nltk``) is the mean of these: the metric the experiments optimize.
AVERAGED_METRICS: Tuple[str, ...] = ("bleu_1", "bleu_2", "bleu_3", "bleu_4", "rouge_1", "rouge_2", "rouge_l")
# NLTK ``weights`` of BLEU-1..4 in the experiments (average_nltk).
NLTK_BLEU_WEIGHTS: Tuple[Tuple[float, ...], ...] = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))


# --------------------------------------------------------------------------- #
# BERTScore / F1-CheXbert / F1-RadGraph
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class BertScoreSettings:
    """Arguments of ``evaluate``'s ``bertscore`` (those of ``bert_score.BERTScorer``)."""

    preset: str
    model_type: str
    num_layers: Optional[int]   # None: bert-score's default for the model
    rescale_with_baseline: bool
    idf: bool = False
    lang: str = "en"            # also selects the baseline file of the rescaling
    batch_size: int = 64


# bert-score's default for English: roberta-large, 17 layers, no idf, no rescaling.
BERTSCORE_DEFAULT = BertScoreSettings(preset="bert-score default", model_type="roberta-large", num_layers=None,
                                      rescale_with_baseline=False)
# RadSum23 (BioNLP 2023 shared task on radiology report summarization), as ViLMedic computes it.
BERTSCORE_RADSUM23 = BertScoreSettings(preset="RadSum23 (ViLMedic)", model_type="distilbert-base-uncased",
                                       num_layers=5, rescale_with_baseline=True)
BERTSCORE_PRESETS: Dict[str, BertScoreSettings] = {
    MED_EASI: BERTSCORE_DEFAULT,
    MIMIC_CXR: BERTSCORE_RADSUM23,
    MIMIC_III: BERTSCORE_RADSUM23,
}

# The 5 observations of the reported F1-CheXbert.
CHEXBERT_5_OBSERVATIONS: Tuple[str, ...] = ("Cardiomegaly", "Edema", "Consolidation", "Atelectasis",
                                            "Pleural Effusion")
# Summary key -> (position of the classification report in the output of F1CheXbert -- 2: the 14
# observations, 3: the 5 above --, average of the report).
CHEXBERT_VALUES: Dict[str, Tuple[int, str]] = {
    "f1chexbert": (3, "micro avg"),
    "f1chexbert_5_macro": (3, "macro avg"),
    "f1chexbert_14_micro": (2, "micro avg"),
    "f1chexbert_14_macro": (2, "macro avg"),
}
# The checkpoint F1CheXbert loads from <CACHE_DIR of the f1chexbert package>/chexbert.pth, a file of this
# Hugging Face Hub repository (see _ensure_chexbert_checkpoint).
CHEXBERT_REPO_ID = "StanfordAIMI/RRG_scorers"
CHEXBERT_CHECKPOINT = "chexbert.pth"

DEFAULT_RADGRAPH_MODEL = "radgraph"
# Key -> position of the reward in ``reward_level="all"``: (simple, partial, complete).
RADGRAPH_VALUES: Tuple[Tuple[str, int], ...] = (
    ("f1radgraph_simple", 0),
    ("f1radgraph", 1),
    ("f1radgraph_complete", 2),
)


# --------------------------------------------------------------------------- #
# Labels and order of the metrics (console, summary)
# --------------------------------------------------------------------------- #
METRIC_LABELS: Dict[str, str] = {
    "bleu": "BLEU",
    "bleu_1": "BLEU-1",
    "bleu_2": "BLEU-2",
    "bleu_3": "BLEU-3",
    "bleu_4": "BLEU-4",
    "bleu_corpus": "BLEU (corpus)",
    "rouge_1": "ROUGE-1",
    "rouge_2": "ROUGE-2",
    "rouge_l": "ROUGE-L",
    "average": "average",
    "average_nltk": "average (NLTK)",
    "meteor": "METEOR",
    "sari": "SARI",
    "bertscore": "BERTScore",
    "bertscore_precision": "BERTScore-P",
    "bertscore_recall": "BERTScore-R",
    "f1chexbert": "F1-CheXbert",
    "f1chexbert_5_macro": "F1-CheXbert (5, macro)",
    "f1chexbert_14_micro": "F1-CheXbert (14, micro)",
    "f1chexbert_14_macro": "F1-CheXbert (14, macro)",
    "f1radgraph": "F1-RadGraph",
    "f1radgraph_simple": "F1-RadGraph (simple)",
    "f1radgraph_complete": "F1-RadGraph (complete)",
}
_METRIC_ORDER: Dict[str, int] = {name: position for position, name in enumerate(METRIC_LABELS)}


def metric_sort_key(name: str) -> Tuple[int, str]:
    """The metrics of :data:`METRIC_LABELS` in their order, then the others by name."""
    return _METRIC_ORDER.get(name, len(_METRIC_ORDER)), name


def order_metrics(scores: Dict[str, Any]) -> Dict[str, Any]:
    """``scores`` with its keys in the order of :func:`metric_sort_key`."""
    return {name: scores[name] for name in sorted(scores, key=metric_sort_key)}


# --------------------------------------------------------------------------- #
# Options
# --------------------------------------------------------------------------- #
def parse_metrics_spec(spec: Optional[str]) -> Optional[Tuple[str, ...]]:
    """``--metrics``: ``None`` for ``auto``, ``()`` for ``lexical``, else the metrics listed (comma-separated).

    BLEU / ROUGE are always computed, so ``lexical`` in a list changes nothing.

    :raises ValueError: an unknown metric.
    """
    value = (spec or AUTO).strip().lower()
    if value == AUTO:
        return None
    names: List[str] = []
    for part in value.split(","):
        name = part.strip()
        if not name or name == LEXICAL:
            continue
        if name not in EXTRA_METRICS:
            raise ValueError(f"unknown metric {name!r} (use {AUTO}, {LEXICAL} or a comma-separated list of "
                             f"{', '.join(EXTRA_METRICS)})")
        if name not in names:
            names.append(name)
    return tuple(names)


def resolve_extra_metrics(spec: Optional[str], dataset_name: str) -> Tuple[str, ...]:
    """The metrics computed besides BLEU / ROUGE: those of ``--metrics``, for ``auto`` those of the dataset."""
    names = parse_metrics_spec(spec)
    return DATASET_METRICS.get(dataset_name, ()) if names is None else names


def metric_warnings(names: Sequence[str], dataset_name: str) -> List[str]:
    """A message for every metric of ``names`` that is not meant for the dataset."""
    messages = []
    for name in names:
        datasets = METRIC_DATASETS.get(name)
        if datasets and dataset_name not in datasets:
            messages.append(f"{name} is meant for {' / '.join(datasets)}, not for {dataset_name}")
    return messages


def validate_device(device: Optional[str]) -> str:
    """``--metric_device`` normalized: ``cpu``, ``cuda``, ``cuda:N`` or ``auto``.

    :raises ValueError: anything else.
    """
    value = (device or "").strip().lower()
    if not _DEVICE_PATTERN.match(value):
        raise ValueError(f"invalid device {device!r} (cpu, cuda, cuda:N or auto)")
    return value


def resolve_device(device: str) -> str:
    """``auto`` -> ``cuda`` when a GPU is visible, else ``cpu``; any other device as it is."""
    device = validate_device(device)
    if device != "auto":
        return device
    torch = _import("torch", "torch")
    return "cuda" if torch.cuda.is_available() else "cpu"


def _cuda_index(device: str) -> int:
    """RadGraph's ``cuda`` argument: -1 for the CPU, else the index of the GPU."""
    if device == "cpu":
        return -1
    _, _, index = device.partition(":")
    return int(index) if index else 0


# --------------------------------------------------------------------------- #
# Packages
# --------------------------------------------------------------------------- #
class MetricSetupError(RuntimeError):
    """A metric cannot be set up: missing package, ``evaluate`` module or model."""


def _import(module: str, package: str) -> Any:
    """``import <module>``, a :class:`MetricSetupError` with an installation hint if it is missing."""
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise MetricSetupError(f"the package {package!r} is missing ({describe_error(error)}); "
                               f"pip install -r {REQUIREMENTS_FILE}") from error


def package_version(*names: str) -> Optional[str]:
    """The installed version of the first distribution found among ``names`` (``None`` if none is)."""
    from importlib import metadata

    for name in names:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return None


def _versions(*packages: str) -> Dict[str, Optional[str]]:
    """``{package: version}`` for ``metric_config``."""
    return {package: package_version(package, package.replace("-", "_")) for package in packages}


def load_hf_metric(name: str) -> Any:
    """``evaluate.load(name, keep_in_memory=True)`` (no cache file per ``compute``)."""
    evaluate = _import("evaluate", "evaluate")
    try:
        return evaluate.load(name, keep_in_memory=True)
    except ImportError as error:  # a requirement of the module itself, e.g. sacremoses for "sari"
        raise MetricSetupError(f"evaluate's {name!r} needs a missing package ({describe_error(error)}); "
                               f"pip install -r {REQUIREMENTS_FILE}") from error
    except Exception as error:  # e.g. the Hub cannot be reached and the module is not cached yet
        raise MetricSetupError(f"cannot load evaluate's {name!r} ({describe_error(error)})") from error


def _load_hint(error: BaseException) -> str:
    """A hint for a usual failure of loading a checkpoint."""
    if "weights_only" in str(error):
        return ("; torch>=2.6 loads checkpoints with weights_only=True by default: for these trusted "
                "checkpoints (Hugging Face Hub, StanfordAIMI) set TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1")
    return ""


def _ensure_chexbert_checkpoint(module: Any) -> None:
    """Put CheXbert's checkpoint where ``f1chexbert`` loads it from, unless it is there.

    f1chexbert (0.0.2) downloads it with ``hf_hub_download(cache_dir=CACHE_DIR, force_filename=...)``, an
    argument that huggingface_hub no longer honours: the file lands in the Hub cache layout under
    ``CACHE_DIR`` (or the call fails and the package only prints the error), and loading
    ``CACHE_DIR/chexbert.pth`` fails.  The same download (a cache hit when the package already made it) is
    linked -- or copied -- to that path.
    """
    package = sys.modules.get(getattr(module.F1CheXbert, "__module__", ""), module)
    cache_dir = getattr(package, "CACHE_DIR", None)
    if not isinstance(cache_dir, str) or not cache_dir:  # another layout: the package downloads it itself
        return
    checkpoint = os.path.join(cache_dir, CHEXBERT_CHECKPOINT)
    if os.path.isfile(checkpoint):
        return
    hub = _import("huggingface_hub", "huggingface_hub")
    _log.info("getting %s (%s) into %s", CHEXBERT_CHECKPOINT, CHEXBERT_REPO_ID, cache_dir)
    try:
        source = os.path.realpath(hub.hf_hub_download(repo_id=CHEXBERT_REPO_ID, filename=CHEXBERT_CHECKPOINT,
                                                      cache_dir=cache_dir))
    except Exception as error:
        raise MetricSetupError(f"cannot download CheXbert's checkpoint {CHEXBERT_CHECKPOINT} of the Hugging Face "
                               f"Hub repository {CHEXBERT_REPO_ID} to {cache_dir} ({describe_error(error)})") \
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
                                   f"({describe_error(error)})") from error


def _undefined_metric_warning() -> Type[Warning]:
    """scikit-learn's warning about an F1 without any true / predicted label (counted as 0)."""
    try:
        from sklearn.exceptions import UndefinedMetricWarning
    except ImportError:  # f1chexbert depends on scikit-learn
        return UserWarning
    return UndefinedMetricWarning


def _is_sequence(value: Any) -> bool:
    return hasattr(value, "__len__") and hasattr(value, "__getitem__") and not isinstance(value, (str, bytes, dict))


# --------------------------------------------------------------------------- #
# Scorers
# --------------------------------------------------------------------------- #
@dataclass
class MetricResult:
    """The values of one metric: per example (one dict per example, or none) and over all the examples."""

    per_example: List[Dict[str, float]] = field(default_factory=list)
    overall: Dict[str, float] = field(default_factory=dict)


class MetricScorer:
    """One metric: :meth:`load` before the LLM is called, :meth:`score` once every response is there."""

    name = ""
    required = False  # a failure of a required metric while scoring stops the evaluation

    def describe(self) -> str:
        return self.name

    def load(self) -> None:
        """Load the ``evaluate`` modules / models (downloading them if needed)."""

    def score(self, sources: Sequence[str], references: Sequence[str], responses: Sequence[str]) -> MetricResult:
        raise NotImplementedError

    def config(self) -> Dict[str, Any]:
        """Entries of ``metric_config``: how the values are computed."""
        return {}


class LexicalScorer(MetricScorer):
    """BLEU / ROUGE with ``evaluate``, their ``average``, and ``average_nltk`` (the metric of the experiments)."""

    name = LEXICAL
    required = True

    def __init__(self) -> None:
        self._bleu: Any = None
        self._rouge: Any = None
        self._nltk_bleu: Any = None
        self._nltk_smoothing: Any = None
        self._nltk_rouge: Any = None

    def describe(self) -> str:
        return "BLEU / ROUGE (Hugging Face evaluate) + average_nltk"

    def load(self) -> None:
        self._bleu = load_hf_metric("bleu")
        self._rouge = load_hf_metric("rouge")
        try:  # the implementation of the experiments (average_nltk)
            from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
            from rouge_score import rouge_scorer
        except ImportError as error:
            raise MetricSetupError(f"average_nltk needs nltk and rouge_score ({describe_error(error)}); "
                                   f"pip install -r {REQUIREMENTS_FILE}") from error
        self._nltk_bleu = sentence_bleu
        self._nltk_smoothing = SmoothingFunction().method1
        self._nltk_rouge = rouge_scorer.RougeScorer(list(ROUGE_TYPES.values()), use_stemmer=True)

    def _sentence_bleu(self, reference: str, response: str) -> Dict[str, float]:
        """``bleu`` and ``bleu_1`` .. ``bleu_4`` of one example."""
        zeros = {key: 0.0 for key in BLEU_KEYS}
        if not response.strip() or not reference.strip():
            return zeros
        try:
            result = self._bleu.compute(predictions=[response], references=[[reference]], max_order=BLEU_MAX_ORDER)
        except ZeroDivisionError:  # no token left after the 13a tokenization
            return zeros
        brevity_penalty = float(result["brevity_penalty"])
        scores = {"bleu": float(result["bleu"])}
        for order, precision in enumerate(result["precisions"][:BLEU_MAX_ORDER], start=1):
            scores[f"bleu_{order}"] = brevity_penalty * float(precision)
        return scores

    def _corpus_bleu(self, references: Sequence[str], responses: Sequence[str]) -> float:
        """The corpus BLEU of all the examples."""
        if not any(response.strip() for response in responses) or not any(ref.strip() for ref in references):
            return 0.0
        try:
            result = self._bleu.compute(predictions=list(responses), references=[[ref] for ref in references],
                                        max_order=BLEU_MAX_ORDER)
        except ZeroDivisionError:
            return 0.0
        return float(result["bleu"])

    def _token_count(self, text: str) -> int:
        """The number of 13a tokens of ``text`` (``translation_length`` of ``text`` scored against itself)."""
        if not text.strip():
            return 0
        try:
            result = self._bleu.compute(predictions=[text], references=[[text]], max_order=BLEU_MAX_ORDER)
        except ZeroDivisionError:  # no token left after the 13a tokenization
            return 0
        return int(result["translation_length"])

    def bleu_statistics(self, references: Sequence[str], responses: Sequence[str]) -> List[List[int]]:
        """The statistics :data:`BLEU_STAT_KEYS` of every example.

        Summed over any set of the examples, they give its ``bleu_corpus`` (evaluate's ``bleu`` sums the same
        counts over the examples): the matched n-grams of an example are ``precisions[n - 1]`` times its possible
        ones, ``max(0, response length - n + 1)``.  An example whose response or reference has no token matches
        nothing; its lengths still count.
        """
        statistics: List[List[int]] = []
        for reference, response in zip(references, responses):
            result = None
            if response.strip() and reference.strip():
                try:
                    result = self._bleu.compute(predictions=[response], references=[[reference]],
                                                max_order=BLEU_MAX_ORDER)
                except ZeroDivisionError:
                    result = None
            if result is None:
                length, reference_length = self._token_count(response), self._token_count(reference)
            else:
                length, reference_length = int(result["translation_length"]), int(result["reference_length"])
            possible = [max(0, length - order + 1) for order in range(1, BLEU_MAX_ORDER + 1)]
            if result is None:
                matches = [0] * BLEU_MAX_ORDER
            else:
                matches = [int(round(float(precision) * count))
                           for precision, count in zip(result["precisions"][:BLEU_MAX_ORDER], possible)]
            statistics.append(matches + possible + [length, reference_length])
        return statistics

    def _nltk_average(self, reference: str, response: str) -> float:
        """``average`` as ``compute_scores`` of the DSPy scripts / stable_textgrad/tasks/*.py computes it."""
        reference_tokens, response_tokens = reference.split(), response.split()
        values = [
            float(self._nltk_bleu([reference_tokens], response_tokens, weights=weights,
                                  smoothing_function=self._nltk_smoothing))
            for weights in NLTK_BLEU_WEIGHTS
        ]
        rouge = self._nltk_rouge.score(reference, response)
        values.extend(float(rouge[rouge_type].fmeasure) for rouge_type in ROUGE_TYPES.values())
        return sum(values) / len(values)

    def score(self, sources: Sequence[str], references: Sequence[str], responses: Sequence[str]) -> MetricResult:
        rouge = self._rouge.compute(predictions=list(responses), references=list(references),
                                    rouge_types=list(ROUGE_TYPES.values()), use_stemmer=True, use_aggregator=False)
        per_example: List[Dict[str, float]] = []
        for index, (reference, response) in enumerate(zip(references, responses)):
            scores = self._sentence_bleu(reference, response)
            for name, rouge_type in ROUGE_TYPES.items():
                value = rouge[rouge_type][index]
                scores[name] = float(getattr(value, "fmeasure", value))  # a Score with older evaluate versions
            scores["average"] = sum(scores[name] for name in AVERAGED_METRICS) / len(AVERAGED_METRICS)
            scores["average_nltk"] = self._nltk_average(reference, response)
            per_example.append(scores)
        return MetricResult(per_example=per_example, overall={"bleu_corpus": self._corpus_bleu(references, responses)})

    def config(self) -> Dict[str, Any]:
        return {
            "bleu": {
                "implementation": "Hugging Face evaluate 'bleu'",
                "tokenizer": "13a (default)",
                "max_order": BLEU_MAX_ORDER,
                "smooth": False,
                "bleu": "sentence BLEU of the example",
                "bleu_n": "individual n-gram BLEU of the example: brevity_penalty * precisions[n - 1]",
                "bleu_corpus": "corpus BLEU of all the examples (one compute; summary only)",
                "empty": "an empty response or reference scores 0",
                "versions": _versions("evaluate"),
            },
            "rouge": {
                "implementation": "Hugging Face evaluate 'rouge' (rouge_score)",
                "rouge_types": list(ROUGE_TYPES.values()),
                "use_stemmer": True,
                "use_aggregator": False,
                "value": "F-measure of the example; summary: the mean over the examples",
                "versions": _versions("evaluate", "rouge_score"),
            },
            "average": list(AVERAGED_METRICS),
            "average_nltk": {
                "description": "the metric of the experiments (compute_scores of the DSPy scripts, "
                               "stable_textgrad/tasks/*.py): mean of BLEU-1..4 (NLTK sentence_bleu on whitespace tokens, "
                               "SmoothingFunction().method1) and ROUGE-1/2/L (rouge_score, use_stemmer=True, "
                               "F-measure)",
                "versions": _versions("nltk", "rouge_score"),
            },
        }


class SariScorer(MetricScorer):
    """SARI with ``evaluate``'s ``sari``; the input of the example is the source."""

    name = SARI

    def __init__(self) -> None:
        self._sari: Any = None

    def describe(self) -> str:
        return "SARI (Hugging Face evaluate)"

    def load(self) -> None:
        self._sari = load_hf_metric("sari")

    def _compute(self, sources: Sequence[str], predictions: Sequence[str], references: Sequence[str]) -> float:
        result = self._sari.compute(sources=list(sources), predictions=list(predictions),
                                    references=[[reference] for reference in references])
        return float(result["sari"]) / 100.0  # evaluate reports 0..100

    def score(self, sources: Sequence[str], references: Sequence[str], responses: Sequence[str]) -> MetricResult:
        per_example = [{"sari": self._compute([source], [response], [reference])}
                       for source, reference, response in zip(sources, references, responses)]
        return MetricResult(per_example=per_example, overall={"sari": self._compute(sources, responses, references)})

    def config(self) -> Dict[str, Any]:
        return {
            "sari": {
                "implementation": "Hugging Face evaluate 'sari' (sentence SARI of Xu et al. 2016; lowercased, "
                                  "13a tokenizer)",
                "sources": "the input of the example",
                "references": "the reference of the example",
                "scale": "0..1 (the value of evaluate / 100)",
                "summary": "one compute over all the examples (= the mean of the sentence SARIs)",
                "versions": _versions("evaluate", "sacrebleu", "sacremoses"),
            },
        }


class MeteorScorer(MetricScorer):
    """METEOR with ``evaluate``'s ``meteor`` (NLTK's ``meteor_score``), one ``compute`` per example."""

    name = METEOR

    def __init__(self) -> None:
        self._meteor: Any = None

    def describe(self) -> str:
        return "METEOR (Hugging Face evaluate)"

    def _compute(self, reference: str, response: str) -> float:
        if not response.strip() or not reference.strip():  # nothing to align: 0
            return 0.0
        result = self._meteor.compute(predictions=[response], references=[reference])
        return float(result["meteor"])

    def load(self) -> None:
        # evaluate.load downloads the NLTK data of the module (wordnet, punkt / punkt_tab, omw-1.4);
        # a first compute checks that it is usable before the LLM is called.
        self._meteor = load_hf_metric("meteor")
        try:
            self._compute("warm-up check", "warm-up check")
        except LookupError as error:  # NLTK data missing, e.g. no access to the NLTK downloader
            raise MetricSetupError(f"METEOR needs NLTK data that is missing ({describe_error(error)}); "
                                   "python -m nltk.downloader wordnet punkt punkt_tab omw-1.4") from error
        except Exception as error:
            raise MetricSetupError(f"cannot use evaluate's 'meteor' ({describe_error(error)})") from error

    def score(self, sources: Sequence[str], references: Sequence[str], responses: Sequence[str]) -> MetricResult:
        return MetricResult(per_example=[{"meteor": self._compute(reference, response)}
                                         for reference, response in zip(references, responses)])

    def config(self) -> Dict[str, Any]:
        return {
            "meteor": {
                "implementation": "Hugging Face evaluate 'meteor' (nltk.translate.meteor_score: exact, stem and "
                                  "WordNet synonym matches)",
                "parameters": {"alpha": 0.9, "beta": 3, "gamma": 0.5},
                "value": "METEOR of the example (one compute per example); summary: the mean over the examples",
                "empty": "an empty response or reference scores 0",
                "versions": _versions("evaluate", "nltk"),
            },
        }


class BertScoreScorer(MetricScorer):
    """BERTScore with ``evaluate``'s ``bertscore`` and the preset of the dataset."""

    name = BERTSCORE

    def __init__(self, settings: BertScoreSettings, device: str) -> None:
        self.settings = settings
        self.device = device
        self._bertscore: Any = None
        self._hashcode: Optional[str] = None

    def describe(self) -> str:
        settings = self.settings
        layers = f", {settings.num_layers} layers" if settings.num_layers is not None else ""
        rescaled = ", rescaled" if settings.rescale_with_baseline else ""
        return (f"BERTScore (Hugging Face evaluate: {settings.model_type}{layers}{rescaled}; {settings.preset}; "
                f"{self.device})")

    def _compute(self, predictions: Sequence[str], references: Sequence[str]) -> Dict[str, Any]:
        settings = self.settings
        return self._bertscore.compute(
            predictions=list(predictions),
            references=list(references),
            lang=settings.lang,
            model_type=settings.model_type,
            num_layers=settings.num_layers,
            idf=settings.idf,
            rescale_with_baseline=settings.rescale_with_baseline,
            device=self.device,
            batch_size=settings.batch_size,
        )

    def load(self) -> None:
        self._bertscore = load_hf_metric("bertscore")
        # evaluate's bertscore builds its BERTScorer -- and downloads the model -- at the first
        # compute: do it now, before the LLM is called.
        try:
            result = self._compute(["warm-up"], ["warm-up"])
        except Exception as error:
            raise MetricSetupError(f"cannot load the BERTScore model {self.settings.model_type!r} "
                                   f"({describe_error(error)}){_load_hint(error)}") from error
        self._hashcode = result.get("hashcode")

    def score(self, sources: Sequence[str], references: Sequence[str], responses: Sequence[str]) -> MetricResult:
        result = self._compute(responses, references)
        return MetricResult(per_example=[
            {"bertscore": float(f1), "bertscore_precision": float(precision), "bertscore_recall": float(recall)}
            for precision, recall, f1 in zip(result["precision"], result["recall"], result["f1"])
        ])

    def config(self) -> Dict[str, Any]:
        settings = self.settings
        return {
            "bertscore": {
                "implementation": "Hugging Face evaluate 'bertscore' (bert_score.BERTScorer)",
                "preset": settings.preset,
                "model_type": settings.model_type,
                "num_layers": settings.num_layers if settings.num_layers is not None
                else "bert-score's default for the model",
                "idf": settings.idf,
                "rescale_with_baseline": settings.rescale_with_baseline,
                "lang": settings.lang,
                "batch_size": settings.batch_size,
                "device": self.device,
                "hashcode": self._hashcode,
                "values": "bertscore: F1, bertscore_precision / bertscore_recall; summary: the means",
                "versions": _versions("evaluate", "bert-score", "torch", "transformers"),
            },
        }


class F1CheXbertScorer(MetricScorer):
    """F1-CheXbert with the ``f1chexbert`` package (over all the examples together)."""

    name = F1CHEXBERT

    def __init__(self, device: str) -> None:
        self.device = device
        self._scorer: Any = None

    def describe(self) -> str:
        return f"F1-CheXbert (f1chexbert: 5 observations, micro F1; {self.device})"

    def load(self) -> None:
        module = _import("f1chexbert", "f1chexbert")
        _ensure_chexbert_checkpoint(module)
        try:
            self._scorer = module.F1CheXbert(device=self.device)
        except Exception as error:
            raise MetricSetupError(f"cannot load CheXbert ({describe_error(error)}){_load_hint(error)}") from error

    def score(self, sources: Sequence[str], references: Sequence[str], responses: Sequence[str]) -> MetricResult:
        with warnings.catch_warnings():
            # An observation that neither the references nor the responses mention has no F1 (counted as 0).
            warnings.simplefilter("ignore", _undefined_metric_warning())
            output = self._scorer(hyps=list(responses), refs=list(references))
        if not _is_sequence(output) or len(output) < 4:
            raise RuntimeError(f"unexpected output of F1CheXbert ({type(output).__name__})")
        return MetricResult(overall={
            key: float(output[position][average]["f1-score"]) for key, (position, average) in CHEXBERT_VALUES.items()
        })

    @property
    def observations(self) -> List[str]:
        """The 14 observations of :meth:`labels`, in their order."""
        names = getattr(self._scorer, "target_names", None)
        if names is None:
            raise RuntimeError("this version of f1chexbert has no F1CheXbert.target_names")
        return [str(name) for name in names]

    def labels(self, texts: Sequence[str]) -> List[List[int]]:
        """The 14 CheXbert labels of every text (1: the observation is present or uncertain, 0: otherwise).

        :meth:`score` labels the responses and the references the same way (``F1CheXbert.get_label`` of the
        stripped text), so the true / false positives and the false negatives of these labels, summed over any
        set of the examples, give its micro F1 ``2 TP / (2 TP + FP + FN)`` (``f1chexbert``: over the 5
        observations :data:`CHEXBERT_5_OBSERVATIONS`; ``f1chexbert_14_micro``: over the 14).
        """
        get_label = getattr(self._scorer, "get_label", None)
        if get_label is None:
            raise RuntimeError("this version of f1chexbert has no F1CheXbert.get_label")
        return [[int(value) for value in get_label(text.strip())] for text in texts]

    def config(self) -> Dict[str, Any]:
        observations = getattr(self._scorer, "target_names_5", None)
        return {
            "f1chexbert": {
                "implementation": "f1chexbert.F1CheXbert (CheXbert labels of the responses vs. those of the "
                                  "references)",
                "f1chexbert": "micro-averaged F1 of the 5 observations over all the examples (summary only)",
                "observations_5": [str(name) for name in observations] if observations is not None
                else list(CHEXBERT_5_OBSERVATIONS),
                "also": [key for key in CHEXBERT_VALUES if key != "f1chexbert"],
                "device": self.device,
                "versions": _versions("f1chexbert", "torch", "transformers"),
            },
        }


def _radgraph_levels(rewards: Any, count: int) -> List[List[Any]]:
    """The (simple, partial, complete) rewards of the examples from F1RadGraph's ``reward_list``.

    ``reward_level="all"`` gives three lists, one per level; a list of
    ``(simple, partial, complete)`` per example is accepted as well.
    """
    if _is_sequence(rewards) and len(rewards) == 3 and all(
            _is_sequence(level) and len(level) == count for level in rewards):
        return [list(level) for level in rewards]
    if _is_sequence(rewards) and len(rewards) == count and all(
            _is_sequence(item) and len(item) == 3 for item in rewards):
        return [[item[level] for item in rewards] for level in range(3)]
    raise RuntimeError(f"unexpected rewards of F1RadGraph: expected the simple / partial / complete rewards of "
                       f"the {count} examples")


class F1RadGraphScorer(MetricScorer):
    """F1-RadGraph with the ``radgraph`` package (``reward_level="all"``)."""

    name = F1RADGRAPH

    def __init__(self, model_type: str, device: str) -> None:
        self.model_type = model_type
        self.device = device
        self._device_used = device
        self._scorer: Any = None

    def describe(self) -> str:
        return f"F1-RadGraph (radgraph: {self.model_type}, partial reward; {self.device})"

    def load(self) -> None:
        module = _import("radgraph", "radgraph")
        kwargs: Dict[str, Any] = {"reward_level": "all", "model_type": self.model_type}
        try:
            try:
                self._scorer = module.F1RadGraph(cuda=_cuda_index(self.device), **kwargs)
            except TypeError as error:  # a version without the cuda argument
                if "cuda" not in str(error):
                    raise
                self._device_used = "the default of the radgraph package (no cuda argument)"
                self._scorer = module.F1RadGraph(**kwargs)
        except Exception as error:
            raise MetricSetupError(f"cannot load RadGraph ({self.model_type}): {describe_error(error)}"
                                   f"{_load_hint(error)}") from error

    def score(self, sources: Sequence[str], references: Sequence[str], responses: Sequence[str]) -> MetricResult:
        # -> (mean_reward, reward_list, hypothesis_annotation_lists, reference_annotation_lists)
        output = self._scorer(hyps=list(responses), refs=list(references))
        if not _is_sequence(output) or len(output) < 2:
            raise RuntimeError(f"unexpected output of F1RadGraph ({type(output).__name__})")
        levels = _radgraph_levels(output[1], len(responses))
        return MetricResult(per_example=[
            {key: float(levels[level][index]) for key, level in RADGRAPH_VALUES} for index in range(len(responses))
        ])

    def config(self) -> Dict[str, Any]:
        return {
            "f1radgraph": {
                "implementation": "radgraph.F1RadGraph",
                "model_type": self.model_type,
                "reward_level": "all",
                "f1radgraph": "partial reward (entities and relations)",
                "f1radgraph_simple": "simple reward (entities)",
                "f1radgraph_complete": "complete reward (entities with all their relations)",
                "device": self._device_used,
                "versions": _versions("radgraph", "torch", "transformers"),
            },
        }


# --------------------------------------------------------------------------- #
# Suite
# --------------------------------------------------------------------------- #
class MetricSuite:
    """The metrics of one evaluation: the lexical ones, then those of the dataset."""

    def __init__(self, scorers: Sequence[MetricScorer]) -> None:
        self.scorers = list(scorers)

    @property
    def names(self) -> List[str]:
        return [scorer.name for scorer in self.scorers]

    def describe(self) -> str:
        return "; ".join(scorer.describe() for scorer in self.scorers)

    def load(self) -> None:
        """Load every metric (:class:`MetricSetupError` for the first that cannot be loaded)."""
        for scorer in self.scorers:
            _log.info("loading %s", scorer.describe())
            try:
                scorer.load()
            except MetricSetupError:
                raise
            except Exception as error:  # anything else the packages raise while loading
                raise MetricSetupError(f"{scorer.name}: {describe_error(error)}{_load_hint(error)}") from error

    def score(self, sources: Sequence[str], references: Sequence[str], responses: Sequence[str]
              ) -> Tuple[List[Dict[str, float]], Dict[str, float], Dict[str, str]]:
        """``(per-example values, values over all the examples, {metric: error})``.

        A metric that is not required and fails is left out and reported in the
        errors; a required one (BLEU / ROUGE) raises.
        """
        count = len(responses)
        per_example: List[Dict[str, float]] = [{} for _ in range(count)]
        overall: Dict[str, float] = {}
        errors: Dict[str, str] = {}
        for scorer in self.scorers:
            try:
                result = scorer.score(sources, references, responses)
                if result.per_example and len(result.per_example) != count:
                    raise RuntimeError(f"{len(result.per_example)} per-example values for {count} examples")
            except Exception as error:
                if scorer.required:
                    raise
                errors[scorer.name] = describe_error(error)
                continue
            for scores, values in zip(per_example, result.per_example):
                scores.update(values)
            overall.update(result.overall)
        return per_example, overall, errors

    def config(self) -> Dict[str, Any]:
        """``metric_config`` of the result: how every metric is computed."""
        config: Dict[str, Any] = {}
        for scorer in self.scorers:
            config.update(scorer.config())
        return config


def bertscore_settings(dataset_name: str, model: Optional[str] = None) -> BertScoreSettings:
    """The BERTScore preset of the dataset; ``model`` (``--bertscore_model``) replaces its model."""
    settings = BERTSCORE_PRESETS.get(dataset_name, BERTSCORE_DEFAULT)
    if model and model != settings.model_type:
        settings = replace(settings, preset=f"{settings.preset} with --bertscore_model", model_type=model,
                           num_layers=None)
    return settings


def build_metric_suite(dataset_name: str, extra_metrics: Sequence[str], *, device: str = DEFAULT_METRIC_DEVICE,
                       bertscore_model: Optional[str] = None,
                       radgraph_model: str = DEFAULT_RADGRAPH_MODEL) -> MetricSuite:
    """The lexical metrics plus ``extra_metrics`` (nothing is loaded yet: see :meth:`MetricSuite.load`).

    :raises ValueError: an unknown metric or device.
    :raises MetricSetupError: ``device="auto"`` without torch.
    """
    if any(name in MODEL_METRICS for name in extra_metrics):
        device = resolve_device(device)
    scorers: List[MetricScorer] = [LexicalScorer()]
    for name in extra_metrics:
        if name == METEOR:
            scorers.append(MeteorScorer())
        elif name == SARI:
            scorers.append(SariScorer())
        elif name == BERTSCORE:
            scorers.append(BertScoreScorer(bertscore_settings(dataset_name, bertscore_model), device))
        elif name == F1CHEXBERT:
            scorers.append(F1CheXbertScorer(device))
        elif name == F1RADGRAPH:
            scorers.append(F1RadGraphScorer(radgraph_model or DEFAULT_RADGRAPH_MODEL, device))
        else:
            raise ValueError(f"unknown metric {name!r} (choose from {', '.join(EXTRA_METRICS)})")
    return MetricSuite(scorers)

