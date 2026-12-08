import os
import pandas as pd
from ..cache_utils import get_cache_dir
from textgrad.tasks.base import Dataset
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer


# Project root (``.../NAACL-27``) so that the raw CSV can be found even when the
# script is launched from another working directory.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# ``datasets/<_DATASET_NAME>/<region>/<region>_<split>.csv``
_DATASET_NAME = "mimic_iii"

# Directory names accepted for the *raw* data, in priority order.  ``mimiciii``
# is the spelling used before the rename; ``datasets/`` is git-ignored, so an
# existing checkout keeps that directory until it is renamed by hand and we
# should not break it.
_RAW_DIR_NAMES = (_DATASET_NAME, "mimiciii")

# Env vars pointing at the raw data, in priority order (legacy spelling last).
_DATA_DIR_ENV_VARS = ("MIMIC_III_DATA_DIR", "MIMICIII_DATA_DIR")

# The only region wired up for now.  The class already takes a ``region``
# argument, so the remaining RadSum23 / MIMIC-III regions (CT_abdomen-pelvis,
# CT_chest, CT_head, CT_neck, CT_sinus, CT_spine, MR_head, MR_neck, MR_pelvis,
# MR_spine) can be enabled later without touching the rest of the pipeline.
DEFAULT_REGION = "MR_abdomen"

# ``MR_abdomen`` ships a test split only (~1061 report pairs), so the splits are
# carved out of that single file: the first 1050 valid rows become 700/161/200.
_N_TRAIN, _N_VAL, _N_TEST = 700, 161, 200

# Human readable phrase used in the task description / role descriptions.
_REGION_PHRASES = {
    "CT_abdomen-pelvis": "an abdomen-pelvis CT",
    "CT_chest": "a chest CT",
    "CT_head": "a head CT",
    "CT_neck": "a neck CT",
    "CT_sinus": "a sinus CT",
    "CT_spine": "a spine CT",
    "MR_abdomen": "an abdominal MRI",
    "MR_head": "a head MRI",
    "MR_neck": "a neck MRI",
    "MR_pelvis": "a pelvic MRI",
    "MR_spine": "a spine MRI",
}

# Every region known to this module (= the directory names under
# ``datasets/mimic_iii/``), e.g. for an argparse ``choices=``.  Only
# ``DEFAULT_REGION`` is fully wired up so far: every region is still split out
# of ``<region>_test.csv`` (see the TODO in ``MimicIII._check_or_download_dataset``).
AVAILABLE_REGIONS = tuple(_REGION_PHRASES)


def describe_region(region: str = DEFAULT_REGION) -> str:
    """Return a phrase such as ``"an abdominal MRI radiology report"``."""
    phrase = _REGION_PHRASES.get(region)
    if phrase is None:
        phrase = f"a {region.replace('_', ' ')}"
    return f"{phrase} radiology report"


def _find_child(parent: str, name: str):
    """Return the real child path of ``parent`` matching ``name`` (case-insensitive)."""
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


def resolve_raw_data_dir(region: str = DEFAULT_REGION) -> str:
    """Locate the directory holding the raw MIMIC-III CSV of ``region``.

    Order: ``$MIMIC_III_DATA_DIR`` -> ``<cwd>/datasets/mimic_iii/<region>`` ->
    ``<project root>/datasets/mimic_iii/<region>`` (directory names are matched
    case-insensitively, so ``Datasets`` works too).  ``$MIMIC_III_DATA_DIR`` may
    point either at the ``mimic_iii`` directory or directly at a region folder.

    The pre-rename spellings (``datasets/mimiciii`` and ``$MIMICIII_DATA_DIR``)
    are still accepted as a fallback, since ``datasets/`` is git-ignored and is
    therefore not renamed by pulling this change.
    """
    for env_var in _DATA_DIR_ENV_VARS:
        env_dir = os.environ.get(env_var)
        if env_dir and os.path.isdir(env_dir):
            region_dir = _find_child(env_dir, region)
            if region_dir is not None and os.path.isdir(region_dir):
                return region_dir
            return env_dir

    tried = []
    for base in (os.getcwd(), _PROJECT_ROOT):
        datasets_dir = _find_child(base, "datasets")
        for raw_name in _RAW_DIR_NAMES:
            tried.append(os.path.join(base, "datasets", raw_name, region))
            if datasets_dir is None:
                continue
            dataset_dir = _find_child(datasets_dir, raw_name)
            if dataset_dir is None:
                continue
            region_dir = _find_child(dataset_dir, region)
            if region_dir is not None and os.path.isdir(region_dir):
                return region_dir

    raise FileNotFoundError(
        f"raw {_DATASET_NAME}/{region} data not found. Tried: {tried}. "
        f"Run the script from the project root ({_PROJECT_ROOT}) or set MIMIC_III_DATA_DIR."
    )


def _read_source(data_dir: str, *names):
    r"""Read the first existing CSV among ``names`` (case-insensitive).

    The raw files are written with a BOM (``utf-8-sig``); decoding them as plain
    UTF-8 would turn the first column into ``"\ufefffindings"``.
    """
    for name in names:
        path = _find_child(data_dir, name)
        if path is not None and os.path.isfile(path):
            return pd.read_csv(path, encoding="utf-8-sig")
    raise FileNotFoundError(f"none of {names} found in {data_dir}")


def evaluate_with_auto_metrics(prediction, ground_truth_answer):
    """
    Calculate BLEU-1, BLEU-2, BLEU-3, BLEU-4, ROUGE-1, ROUGE-2, ROUGE-L
    and return their average value.
    """
    pred_text = prediction.value if hasattr(prediction, 'value') else str(prediction)
    ref_text = ground_truth_answer.value if hasattr(ground_truth_answer, 'value') else str(ground_truth_answer)

    # Tokenize texts
    pred_tokens = pred_text.split()
    ref_tokens = ref_text.split()

    # Calculate BLEU scores (1-gram to 4-gram)
    smoothing = SmoothingFunction().method1
    bleu_1 = sentence_bleu([ref_tokens], pred_tokens, weights=(1, 0, 0, 0), smoothing_function=smoothing)
    bleu_2 = sentence_bleu([ref_tokens], pred_tokens, weights=(0, 1, 0, 0), smoothing_function=smoothing)
    bleu_3 = sentence_bleu([ref_tokens], pred_tokens, weights=(0, 0, 1, 0), smoothing_function=smoothing)
    bleu_4 = sentence_bleu([ref_tokens], pred_tokens, weights=(0, 0, 0, 1), smoothing_function=smoothing)

    # Calculate ROUGE scores
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    rouge_scores = scorer.score(ref_text, pred_text)

    rouge_1 = rouge_scores['rouge1'].fmeasure
    rouge_2 = rouge_scores['rouge2'].fmeasure
    rouge_l = rouge_scores['rougeL'].fmeasure

    # Calculate average of all metrics
    all_scores = [bleu_1, bleu_2, bleu_3, bleu_4, rouge_1, rouge_2, rouge_l]
    average_score = sum(all_scores) / len(all_scores)

    return average_score


class MimicIII(Dataset):
    def __init__(self, task_name: str = _DATASET_NAME, root: str = None, split: str = "train",
                 region: str = DEFAULT_REGION, *args, **kwargs):
        """
        Radiology report summarization task built from the MIMIC-III part of
        RadSum23 (``datasets/mimic_iii/<region>/<region>_test.csv``), where the
        ``findings`` section is the input and the ``impression`` section is the
        target summary.

        ``MR_abdomen`` only ships a test split, so the first 1050 rows that have
        both sections are used, split into 700/150/200 train/val/test examples.

        Args:
            task_name (string): Name of the dataset directory used for caching.
            root (string): Root directory of the dataset
            split (string, optional): The dataset split, supports ``"train"`` (default), ``"val"`` and ``"test"``.
            region (string, optional): MIMIC-III region such as ``"MR_abdomen"`` (default).
        """
        if root is None:
            root = get_cache_dir()
        self.root = root
        self.split = split
        self.task_name = task_name
        self.region = region
        self._check_or_download_dataset()
        assert split in ["train", "val", "test"]
        data_path = os.path.join(self.root, self.task_name, self.region, f"{self.split}.csv")
        self.data = pd.read_csv(data_path, index_col=0)
        self._task_description = (
            f"Summarize the findings section of {describe_region(self.region)} into a concise impression."
        )

    def get_task_description(self):
        return self._task_description

    def _check_or_download_dataset(self):
        cache_dir = os.path.join(self.root, self.task_name, self.region)
        data_path = os.path.join(cache_dir, f"{self.split}.csv")
        if os.path.exists(data_path):
            return
        os.makedirs(cache_dir, exist_ok=True)

        # Separate to train, val, test
        raw_dir = resolve_raw_data_dir(self.region)
        # TODO: regions other than MR_abdomen also ship ``<region>_train.csv`` /
        # ``<region>_validate.csv``; read those directly instead of carving the
        # three splits out of the test file when they are available.
        data_raw = _read_source(raw_dir, f"{self.region}_test.csv", "test.csv")

        # Keep only the rows that have both sections; the original order is preserved.
        data_raw = data_raw[["findings", "impression"]].dropna()
        data_raw = data_raw[
            (data_raw["findings"].str.strip() != "") & (data_raw["impression"].str.strip() != "")
        ]
        data_raw = data_raw.reset_index(drop=True)

        total = _N_TRAIN + _N_VAL + _N_TEST
        if len(data_raw) < total:
            raise ValueError(
                f"need at least {total} valid rows, but only {len(data_raw)} found in {raw_dir}"
            )
        data_raw = data_raw[:total]

        def to_examples(frame):
            return [
                {"x": row["findings"].strip(), "y": row["impression"].strip()}
                for _, row in frame.iterrows()
            ]

        train_examples = to_examples(data_raw[:_N_TRAIN])
        val_examples = to_examples(data_raw[_N_TRAIN:_N_TRAIN + _N_VAL])
        test_examples = to_examples(data_raw[_N_TRAIN + _N_VAL:total])

        train_path = os.path.join(cache_dir, "train.csv")
        with open(train_path, "w") as f:
            pd.DataFrame(train_examples).to_csv(f)
        val_path = os.path.join(cache_dir, "val.csv")
        with open(val_path, "w") as f:
            pd.DataFrame(val_examples).to_csv(f)
        test_path = os.path.join(cache_dir, "test.csv")
        with open(test_path, "w") as f:
            pd.DataFrame(test_examples).to_csv(f)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        return row["x"], row["y"]

    def __len__(self):
        return len(self.data)

    def get_default_task_instruction(self):
        return self._task_description


