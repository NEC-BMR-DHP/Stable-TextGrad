r"""Datasets shared by the DSPy and the TextGrad prompt-optimization scripts.

Every experiment script selects its dataset with ``--dataset`` (plus
``--region`` for MIMIC-III, see :func:`add_dataset_arguments`), and
:func:`resolve_dataset` turns them into a :class:`DatasetConfig` that holds
everything that depends on the dataset:

``med-easi`` -> task ``Med-EASi``
    Simplify a text written by a medical professional (Med-EASi).
``mimic-cxr`` -> task ``mimic_cxr``
    Summarize the ``findings`` section of a chest X-ray radiology report into an
    ``impression`` (MIMIC-CXR / RadSum23).
``mimic-iii`` -> task ``mimic_iii`` (default region ``MR_abdomen``) / ``mimic_iii_<region>``
    Summarize the ``findings`` section of a radiology report of ``--region``
    into an ``impression`` (MIMIC-III / RadSum23).

Task names
    The DSPy scripts use the task name as is (``Med-EASi``,
    ``mimic_iii_CT_chest``).  A TextGrad script fixes a *variant*, the suffix
    of TextGrad's ``load_task`` names (``proposal`` / ``baseline`` /
    ``LLM-as-a-judge`` / ``TSGD-M``), which :func:`resolve_task_name` appends:
    ``Med-EASi_proposal``, ``mimic_iii_CT_chest_proposal``.  Either way the
    task name is the ``{task}`` part of the result file names and is stored as
    ``task`` (next to ``dataset`` / ``region``) in the ``run_start`` line of the
    run log.

The definitions (task names, regions, starting prompts, input descriptions)
are those of the TextGrad tasks
(``stable_textgrad/tasks/{med_easi,mimic_cxr,mimic_iii}.py`` and
the ``role_descriptions`` in ``stable_textgrad/tasks/__init__.py``), so the DSPy and
the TextGrad experiments optimize and evaluate on the same examples.  They are
written out here instead of being imported, so the DSPy environment does not
need TextGrad: keep both in sync (the TextGrad scripts compare the MIMIC-III
regions with ``stable_textgrad/tasks/mimic_iii.py`` before they start, see
``textgrad_common.validate_dataset_args``).

Framework-specific parts live elsewhere: ``dspy_common.py`` locates and
reads the raw CSV files of the DSPy scripts (``--data_dir``,
``load_splits``); ``textgrad_common.py`` adds the flags of a fixed TextGrad
variant and loads the data with TextGrad's own ``load_task``.

This is a helper module, not an experiment: it has no runner in
``bash_scripts/``.  It only uses the standard library (it imports neither
``dspy`` nor ``textgrad`` nor ``pandas``), so both environments can import it.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


# --------------------------------------------------------------------------- #
# Dataset definitions
# --------------------------------------------------------------------------- #
MED_EASI = "med-easi"
MIMIC_CXR = "mimic-cxr"
MIMIC_III = "mimic-iii"

# ``--dataset`` -> task name (TextGrad's task name without its ``_<variant>`` suffix).
DATASET_TASKS: Dict[str, str] = {
    MED_EASI: "Med-EASi",
    MIMIC_CXR: "mimic_cxr",
    MIMIC_III: "mimic_iii",
}
DATASET_NAMES: Tuple[str, ...] = tuple(DATASET_TASKS)

# MIMIC-III regions (= the directory names under datasets/mimic_iii/) and the
# phrase describing their reports (``DEFAULT_REGION`` / ``_REGION_PHRASES`` of
# stable_textgrad/tasks/mimic_iii.py).
DEFAULT_REGION = "MR_abdomen"
REGION_PHRASES: Dict[str, str] = {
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
AVAILABLE_REGIONS: Tuple[str, ...] = tuple(REGION_PHRASES)

# Description of the output field of the summarization datasets.
IMPRESSION_DESC = "concise impression summarizing the findings"


# --------------------------------------------------------------------------- #
# Dataset-specific wording
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FeedbackWording:
    """Dataset-specific words of the textual feedback of ``dspy_gepa.py``'s metric.

    The feedback reads "The <output_name> scored ...", "Reference <example_name>:",
    "Generated <example_name>:", then ``guidance`` and, for an empty answer,
    "The <missing_output> output is missing or empty ...".
    """

    output_name: str
    example_name: str
    guidance: str
    missing_output: str


# Med-EASi's wording is the one GEPA has always used: keep it unchanged.
MED_EASI_FEEDBACK = FeedbackWording(
    output_name="simplified text",
    example_name="simplification",
    guidance="Use clear, everyday language while preserving medical facts, qualifiers, and essential details.",
    missing_output="simplified-text",
)
IMPRESSION_FEEDBACK = FeedbackWording(
    output_name="impression",
    example_name="impression",
    guidance=(
        "Summarize the findings concisely, as a radiologist's impression would, keeping the "
        "clinically important findings, pertinent negatives, and qualifiers."
    ),
    missing_output="impression",
)

# Role description of the system prompt optimized by the TextGrad
# w-revert-metric scripts (``DatasetConfig.system_prompt_role``).  It is part of
# every backward / optimizer prompt, so Med-EASi's wording -- the one these
# scripts have always used -- must stay as is (results stay comparable).  The
# summarization datasets use the same sentence for their own input and output
# (see :func:`impression_system_prompt_role`).
SIMPLIFICATION_SYSTEM_PROMPT_ROLE = (
    "system prompt to the language model to generate simplified medical text "
    "from a medical professional's text."
)


def impression_system_prompt_role(input_desc: str) -> str:
    """The system-prompt role of a summarization dataset whose input is ``input_desc``.

    E.g. ``"system prompt to the language model to generate a concise impression
    from the findings section of a chest X-ray radiology report."``
    """
    return f"system prompt to the language model to generate a concise impression from the {input_desc}."


# --------------------------------------------------------------------------- #
# Resolution
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DatasetConfig:
    """One ``--dataset`` choice, resolved for its ``--region`` (and a TextGrad variant)."""

    name: str                 # --dataset: med-easi / mimic-cxr / mimic-iii
    task: str                 # {task} of the result file names: Med-EASi / mimic_cxr / mimic_iii[_<region>]
                              # (TextGrad: + _<variant>, i.e. the load_task name)
    region: Optional[str]     # MIMIC-III region; None for the other datasets
    starting_prompt: str      # TextGrad's task description (default --baseline_instructions of the DSPy scripts)
    input_desc: str           # description of the input (TextGrad's input role description)
    output_desc: str          # description of the output field of the DSPy signatures
    feedback: FeedbackWording  # wording of dspy_gepa.py's textual feedback
    system_prompt_role: str   # role description of the system prompt of the TextGrad w-revert-metric scripts
    data_dir: Optional[str] = None  # raw data directory; set by dspy_common.resolve_dataset (DSPy only)

    def describe(self) -> str:
        """E.g. ``"mimic-iii (task: mimic_iii, region: MR_abdomen)"``."""
        region = f", region: {self.region}" if self.region else ""
        return f"{self.name} (task: {self.task}{region})"

    def results_fields(self) -> Dict[str, Optional[str]]:
        """``dataset`` / ``task`` / ``region`` as stored in the ``run_start`` line of every run log."""
        return {"dataset": self.name, "task": self.task, "region": self.region}


def describe_region(region: str = DEFAULT_REGION) -> str:
    """A phrase such as ``"an abdominal MRI radiology report"``."""
    phrase = REGION_PHRASES.get(region)
    if phrase is None:
        phrase = f"a {region.replace('_', ' ')}"
    return f"{phrase} radiology report"


def resolve_task_name(name: str, region: Optional[str] = None, variant: Optional[str] = None) -> str:
    """Task name of dataset ``name`` (and its MIMIC-III ``region``).

    The default region keeps ``mimic_iii`` so that the result file names do not
    change; any other region becomes ``mimic_iii_<region>`` (e.g.
    ``mimic_iii_CT_chest``).  A TextGrad ``variant`` is appended as
    ``_<variant>``, which gives TextGrad's ``load_task`` names
    (``Med-EASi_proposal``, ``mimic_iii_proposal``, ``mimic_iii_CT_chest_proposal``).
    """
    if name not in DATASET_TASKS:
        raise ValueError(f"unknown dataset {name!r} (choose from {', '.join(DATASET_NAMES)})")
    task = DATASET_TASKS[name]
    if name == MIMIC_III and region not in (None, DEFAULT_REGION):
        task = f"{task}_{region}"
    if variant:
        task = f"{task}_{variant}"
    return task


def resolve_dataset(name: str, region: Optional[str] = None, variant: Optional[str] = None) -> DatasetConfig:
    """Resolve ``--dataset`` / ``--region`` (and the ``variant`` of a TextGrad script).

    ``region`` defaults to :data:`DEFAULT_REGION` for ``mimic-iii`` and must be
    ``None`` for the other datasets.  Nothing is read from disk: the DSPy
    scripts locate the raw data with ``dspy_common.resolve_dataset``, the
    TextGrad scripts load it with TextGrad's ``load_task``.
    """
    if name not in DATASET_TASKS:
        raise ValueError(f"unknown dataset {name!r} (choose from {', '.join(DATASET_NAMES)})")
    if region is not None and name != MIMIC_III:
        raise ValueError(f"a region is only valid with the {MIMIC_III} dataset (got {name})")

    if name == MED_EASI:
        return DatasetConfig(
            name=name,
            task=resolve_task_name(name, variant=variant),
            region=None,
            starting_prompt="Simplify the text written by a medical professional.",
            input_desc="text written by a medical professional",
            output_desc="simplified medical text",
            feedback=MED_EASI_FEEDBACK,
            system_prompt_role=SIMPLIFICATION_SYSTEM_PROMPT_ROLE,
        )
    if name == MIMIC_CXR:
        input_desc = "findings section of a chest X-ray radiology report"
        return DatasetConfig(
            name=name,
            task=resolve_task_name(name, variant=variant),
            region=None,
            starting_prompt=(
                "Summarize the findings section of a chest X-ray radiology report into a concise impression."
            ),
            input_desc=input_desc,
            output_desc=IMPRESSION_DESC,
            feedback=IMPRESSION_FEEDBACK,
            system_prompt_role=impression_system_prompt_role(input_desc),
        )

    region = region or DEFAULT_REGION
    report = describe_region(region)
    input_desc = f"findings section of {report}"
    return DatasetConfig(
        name=name,
        task=resolve_task_name(name, region, variant),
        region=region,
        starting_prompt=f"Summarize the findings section of {report} into a concise impression.",
        input_desc=input_desc,
        output_desc=IMPRESSION_DESC,
        feedback=IMPRESSION_FEEDBACK,
        system_prompt_role=impression_system_prompt_role(input_desc),
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def add_dataset_arguments(parser: argparse.ArgumentParser, variant: Optional[str] = None) -> argparse.ArgumentParser:
    """``--dataset`` / ``--region`` (shared by the DSPy and the TextGrad scripts).

    ``variant`` (TextGrad) only changes the task names listed in the help.
    """
    tasks = {name: resolve_task_name(name, variant=variant) for name in DATASET_NAMES}
    region_task = resolve_task_name(MIMIC_III, "<region>", variant)
    parser.add_argument("--dataset", type=str, required=True, choices=DATASET_NAMES,
                        help="Dataset to optimize the prompt on ("
                             + ", ".join(f"{name} -> task {task}" for name, task in tasks.items())
                             + "). The splits and the starting prompt are those of the TextGrad task.")
    parser.add_argument("--region", type=str, default=None, choices=AVAILABLE_REGIONS, metavar="REGION",
                        help=f"MIMIC-III region, only valid with --dataset {MIMIC_III} (default: "
                             f"{DEFAULT_REGION}; any other region runs the task {region_task}). "
                             f"One of: {', '.join(AVAILABLE_REGIONS)}. NOTE: every region is split out of "
                             "<region>_test.csv (see the TODO in stable_textgrad/tasks/mimic_iii.py), so a region "
                             "with too few rows there fails to load.")
    return parser


def validate_dataset_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    """Reject ``--region`` without ``--dataset mimic-iii`` before any API call."""
    if args.region is not None and args.dataset != MIMIC_III:
        parser.error(f"--region is only valid with --dataset {MIMIC_III} (got --dataset {args.dataset})")
    return args

