import os
import pandas as pd
import textgrad as tg
from ..cache_utils import get_cache_dir
from textgrad.tasks.base import Dataset
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer


# Project root (``.../NAACL-27``) so that the raw CSVs can be found even when the
# script is launched from another working directory.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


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
    """Locate the directory holding the raw Med-EASi CSVs.

    Order: ``$MED_EASI_DATA_DIR`` -> ``<cwd>/datasets/<task>`` -> ``<project root>/datasets/<task>``
    (the directory name is matched case-insensitively, so ``Datasets`` works too).
    """
    env_dir = os.environ.get("MED_EASI_DATA_DIR")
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
        f"Run the script from the project root ({_PROJECT_ROOT}) or set MED_EASI_DATA_DIR."
    )


def _read_split(data_dir: str, *names):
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


class MedEASi(Dataset):
    def __init__(self, task_name: str, root: str =None, split: str ="train", *args, **kwargs):
        """
        Tasks from Med-EASi (Medical dataset for Elaborative and Abstractive Simplification)
        <https://huggingface.co/datasets/Sumit-SaH/Med-EASi>

        The train, val, test splits were constructed from 1397/197/300 examples.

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
        assert split in ["train", "val", "test"]  # Use "val" instead of "validation".
        data_path = os.path.join(self.root, self.task_name, f"{self.split}.csv")
        self.data = pd.read_csv(data_path, index_col=0)
        self._task_description = "Simplify the text written by a medical professional."

    def get_task_description(self):
        return self._task_description

    def _check_or_download_dataset(self):
        data_path = os.path.join(self.root, self.task_name, f"{self.split}.csv")
        if os.path.exists(data_path):
            return
        os.makedirs(os.path.join(self.root, self.task_name), exist_ok=True)

        # Separate to train, val, test
        raw_dir = resolve_raw_data_dir(self.task_name)
        data_train = _read_split(raw_dir, "train.csv")
        data_validation = _read_split(raw_dir, "validation.csv", "val.csv", "dev.csv")
        data_test = _read_split(raw_dir, "test.csv")

        train_examples = [{"x": row["Expert"], "y": row["Simple"]} for _, row in data_train.iterrows()]
        val_examples = [{"x": row["Expert"], "y": row["Simple"]} for _, row in data_validation.iterrows()]
        test_examples = [{"x": row["Expert"], "y": row["Simple"]} for _, row in data_test.iterrows()]

        # train_examples = [{"x": row["Expert"], "y": row["Simple"]} for _, row in data_test[:12].iterrows()]
        # val_examples = [{"x": row["Expert"], "y": row["Simple"]} for _, row in data_test[12:24].iterrows()]
        # test_examples = [{"x": row["Expert"], "y": row["Simple"]} for _, row in data_test[24:36].iterrows()]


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
        print()
        return row["x"], row["y"]

    def __len__(self):
        return len(self.data)

    def get_default_task_instruction(self):
        return self._task_description
