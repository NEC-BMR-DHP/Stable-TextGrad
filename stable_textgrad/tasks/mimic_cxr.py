import os
import pandas as pd
from ..cache_utils import get_cache_dir
from textgrad.tasks.base import Dataset
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer


# Project root (``.../NAACL-27``) so that the raw CSV can be found even when the
# script is launched from another working directory.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Only the first 1400 valid rows of the raw CSV are used, split as follows.
_N_TRAIN, _N_VAL, _N_TEST = 1000, 200, 200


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


def resolve_raw_data_dir(task_name: str) -> str:
    """Locate the directory holding the raw MIMIC-CXR CSV.

    Order: ``$MIMIC_CXR_DATA_DIR`` -> ``<cwd>/datasets/<task>`` -> ``<project root>/datasets/<task>``
    (the directory name is matched case-insensitively, so ``Datasets`` works too).
    """
    env_dir = os.environ.get("MIMIC_CXR_DATA_DIR")
    if env_dir and os.path.isdir(env_dir):
        return env_dir

    tried = []
    for base in (os.getcwd(), _PROJECT_ROOT):
        datasets_dir = _find_child(base, "datasets")
        tried.append(os.path.join(base, "datasets", task_name))
        if datasets_dir is None:
            continue
        task_dir = _find_child(datasets_dir, task_name)
        if task_dir is not None and os.path.isdir(task_dir):
            return task_dir

    raise FileNotFoundError(
        f"raw {task_name} data not found. Tried: {tried}. "
        f"Run the script from the project root ({_PROJECT_ROOT}) or set MIMIC_CXR_DATA_DIR."
    )


def _read_source(data_dir: str, *names):
    """Read the first existing CSV among ``names`` (case-insensitive)."""
    for name in names:
        path = _find_child(data_dir, name)
        if path is not None and os.path.isfile(path):
            return pd.read_csv(path)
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


class MimicCXR(Dataset):
    def __init__(self, task_name: str, root: str = None, split: str = "train", *args, **kwargs):
        """
        Radiology report summarization task built from ``mimic_cxr_sectioned.csv``
        (MIMIC-CXR / RadSum23), where the ``findings`` section is the input and the
        ``impression`` section is the target summary.

        Only the first 1400 rows that have both a ``findings`` and an ``impression``
        section are used, split into 1000/200/200 train/val/test examples.

        Args:
            root (string): Root directory of the dataset
            split (string, optional): The dataset split, supports ``"train"`` (default), ``"val"`` and ``"test"``.
        """
        if root is None:
            root = get_cache_dir()
        self.root = root
        self.split = split
        self.task_name = task_name
        self._check_or_download_dataset()
        assert split in ["train", "val", "test"]
        data_path = os.path.join(self.root, self.task_name, f"{self.split}.csv")
        self.data = pd.read_csv(data_path, index_col=0)
        self._task_description = (
            "Summarize the findings section of a chest X-ray radiology report into a concise impression."
        )

    def get_task_description(self):
        return self._task_description

    def _check_or_download_dataset(self):
        data_path = os.path.join(self.root, self.task_name, f"{self.split}.csv")
        if os.path.exists(data_path):
            return
        os.makedirs(os.path.join(self.root, self.task_name), exist_ok=True)

        # Separate to train, val, test
        raw_dir = resolve_raw_data_dir(self.task_name)
        data_raw = _read_source(raw_dir, "mimic_cxr_sectioned.csv", "mimic_cxr_sections.csv")

        # Keep only the rows that have both sections; the original order is preserved.
        data_raw = data_raw[["study", "findings", "impression"]].dropna()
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

        train_path = os.path.join(self.root, self.task_name, "train.csv")
        with open(train_path, "w") as f:
            pd.DataFrame(train_examples).to_csv(f)
        val_path = os.path.join(self.root, self.task_name, "val.csv")
        with open(val_path, "w") as f:
            pd.DataFrame(val_examples).to_csv(f)
        test_path = os.path.join(self.root, self.task_name, "test.csv")
        with open(test_path, "w") as f:
            pd.DataFrame(test_examples).to_csv(f)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        return row["x"], row["y"]

    def __len__(self):
        return len(self.data)

    def get_default_task_instruction(self):
        return self._task_description

