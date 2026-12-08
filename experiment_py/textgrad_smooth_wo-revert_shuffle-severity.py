"""Smooth-TextGrad ablation with shuffled severity tags (wo-revert, shuffle-severity).

Same as ``textgrad_smooth_wo-revert.py`` (``tg.aggregate_proposal`` /
``run_batch_backward_proposal`` on the ``*_proposal`` tasks, no validation
loop) except that every severity tag ``[MAJOR]`` / ``[MINOR]`` /
``[INSIGNIFICANT]`` written by the backward LLM is replaced by a random one,
drawn independently for every tag::

    p = rng.random()
    label = MAJOR if p < major_frac else MINOR if p < major_frac + minor_frac else INSIGNIFICANT

The rest of the feedback is unchanged, so the tags follow the given
distribution but no longer say how severe the problem is.  Both feedback
stages of ``run_batch_backward_proposal`` are shuffled, each with its own
distribution (``P([INSIGNIFICANT]) = 1 - major_frac - minor_frac``):

``response`` (B stage, loss -> response; ``--response_major_frac`` / ``--response_minor_frac``)
    the shuffled feedback is also what the C stage is asked to address;
``prompt`` (C stage, response -> system prompt; ``--prompt_major_frac`` / ``--prompt_minor_frac``)
    the shuffled feedback is what the reduce (``REDUCE_MEAN_SYSTEM_PROMPT_PROPOSAL``)
    summarizes for the optimizer.

The reduced summary the optimizer receives is not shuffled again.  The tags are
drawn with their own generator (``--shuffle_seed``, default ``--seed``), so the
minibatches (NumPy's global generator) are those of the full method with the
same ``--seed``.  Only the batched backward of the ``async`` engines can be
shuffled; other engines are rejected.

One script for every dataset; ``--dataset`` (plus ``--region`` for MIMIC-III)
selects the ``load_task`` task, always the ``*_proposal`` variant:

``med-easi`` -> ``Med-EASi_proposal``
``mimic-cxr`` -> ``mimic_cxr_proposal``
``mimic-iii`` -> ``mimic_iii_proposal`` / ``mimic_iii_<region>_proposal``

The run log has the format of ``textgrad_smooth_wo-revert.py``;
``extra.batch.gradients`` (with its ``severity`` fields and
``extra.batch.total_loss.severity_counts``) holds the *shuffled* feedback,
i.e. what the method actually used.  In addition:

``run_start.config.severity_shuffle``
    ``stages`` (per stage the probability of every label), ``shuffle_seed``
    and the tag ``pattern``.
``extra.severity_shuffle`` of every ``round``
    per stage (``response`` / ``prompt``): ``num_feedback``, ``num_untagged``
    (feedback without any tag), ``original_counts`` / ``shuffled_counts``
    (every tag of the step, not only the leading ones) and ``per_sample`` (per
    sample of the minibatch, aligned with ``extra.batch``, the
    ``{"from", "to"}`` of each of its tags).

The fractions are part of the file name, so runs with other distributions in
the same output directory do not overwrite each other.

Usage examples are in ``bash_scripts/run_textgrad_smooth_wo-revert_shuffle-severity.sh``,
which takes the dataset as its first argument (``med-easi`` (default) /
``mimic-cxr`` / ``mimic-iii``) and holds the fractions, e.g.
``bash bash_scripts/run_textgrad_smooth_wo-revert_shuffle-severity.sh mimic-cxr``.
"""

from __future__ import annotations

import argparse
import functools
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence

# ``textgrad_common`` lives next to this script, ``result_logging`` in the project root.
SCRIPT_DIR: str = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT: str = os.path.dirname(SCRIPT_DIR)
for _path in (PROJECT_ROOT, SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# textgrad_common must be imported before textgrad (it replaces TextGrad's own log file).
from textgrad_common import (  # noqa: E402
    SEVERITY_LABELS,
    SEVERITY_PATTERN,
    VARIANT_PROPOSAL,
    AfterStep,
    Method,
    StepTimer,
    add_dataset_arguments,
    add_training_arguments,
    resolve_dataset,
    result_filename,
    run_wo_revert_experiment,
    update_round,
    use_batched_calls,
    validate_common_args,
    validate_dataset_args,
)
import stable_textgrad as tg  # noqa: E402
from stable_textgrad.autograd import run_batch_backward_proposal  # noqa: E402
from stable_textgrad.autograd.batch_backward import STAGE_BACKWARD_PROMPT, STAGE_BACKWARD_RESPONSE  # noqa: E402
from result_logging import (  # noqa: E402
    add_cache_arguments,
    add_log_event_arguments,
    add_output_arguments,
    add_subset_arguments,
    add_temperature_arguments,
    add_verbosity_arguments,
    get_logger,
    setup_console_logging,
)
from token_budget import add_token_budget_arguments  # noqa: E402

METHOD_NAME = "textgrad_smooth_wo-revert_shuffle-severity"
# The load_task variant is fixed (see the module docstring); --dataset / --region select the task.
VARIANT = VARIANT_PROPOSAL
DEFAULT_OUTPUT_DIR = "./experiment_results/textgrad_proposal_ablation"
RESULT_SUFFIX = "_ablation_shuffle_severity"
RESULT_SUFFIX_END = "_without_eval"

# The stages of run_batch_backward_proposal that are shuffled -> their key in the CLI flags, in
# run_start.config.severity_shuffle / extra.severity_shuffle and in extra.batch.gradients.
STAGE_KEYS: Dict[str, str] = {STAGE_BACKWARD_RESPONSE: "response", STAGE_BACKWARD_PROMPT: "prompt"}
_FRACTION_TOLERANCE = 1e-9

log = get_logger(METHOD_NAME)


@dataclass(frozen=True)
class SeverityDistribution:
    """The probabilities of the labels a tag is replaced with (``INSIGNIFICANT``: the rest)."""

    major: float
    minor: float

    @property
    def insignificant(self) -> float:
        return max(0.0, 1.0 - self.major - self.minor)

    def draw(self, rng: random.Random) -> str:
        p = rng.random()
        if p < self.major:
            return "MAJOR"
        if p < self.major + self.minor:
            return "MINOR"
        return "INSIGNIFICANT"

    def as_dict(self) -> Dict[str, float]:
        return {"MAJOR": self.major, "MINOR": self.minor, "INSIGNIFICANT": self.insignificant}


def _label_counts(labels: Iterable[str]) -> Dict[str, int]:
    counts = {label: 0 for label in SEVERITY_LABELS}
    for label in labels:
        counts[label] += 1
    return counts


class SeverityShuffler:
    """``gradient_transform`` of ``run_batch_backward_proposal``: redraws every severity tag of a feedback.

    :param distributions: per stage key (:data:`STAGE_KEYS` values) the distribution of the new labels.
    :param seed: seed of the generator of the new labels (independent of ``random`` / NumPy).

    The changes are collected until :meth:`pop_step` (once per training step).
    """

    def __init__(self, distributions: Dict[str, SeverityDistribution], seed: int):
        self.distributions = dict(distributions)
        self.seed = seed
        self._rng = random.Random(seed)
        self._pending: Dict[str, Dict[int, List[Dict[str, str]]]] = {}

    def __call__(self, stage: str, index: int, text: str) -> str:
        key = STAGE_KEYS[stage]
        distribution = self.distributions[key]
        changes: List[Dict[str, str]] = []

        def replace(match) -> str:
            label = distribution.draw(self._rng)
            changes.append({"from": match.group(1).upper(), "to": label})
            return f"[{label}]"

        shuffled = SEVERITY_PATTERN.sub(replace, text) if isinstance(text, str) else text
        self._pending.setdefault(key, {})[index] = changes
        return shuffled

    def pop_step(self) -> Dict[str, Any]:
        """The changes since the last call, per stage (``extra.severity_shuffle`` of a round)."""
        record: Dict[str, Any] = {}
        for key in STAGE_KEYS.values():
            samples = self._pending.get(key, {})
            size = max(samples) + 1 if samples else 0
            per_sample = [samples.get(index, []) for index in range(size)]
            changes = [change for sample in per_sample for change in sample]
            record[key] = {
                "num_feedback": len(samples),
                "num_untagged": sum(1 for sample in samples.values() if not sample),
                "original_counts": _label_counts(change["from"] for change in changes),
                "shuffled_counts": _label_counts(change["to"] for change in changes),
                "per_sample": per_sample,
            }
        self._pending = {}
        return record

    def config(self) -> Dict[str, Any]:
        """``run_start.config.severity_shuffle``."""
        return {
            "stages": {key: distribution.as_dict() for key, distribution in self.distributions.items()},
            "shuffle_seed": self.seed,
            "pattern": SEVERITY_PATTERN.pattern,
        }


def build_shuffler(args: argparse.Namespace) -> SeverityShuffler:
    distributions = {
        key: SeverityDistribution(major=getattr(args, f"{key}_major_frac"), minor=getattr(args, f"{key}_minor_frac"))
        for key in STAGE_KEYS.values()
    }
    return SeverityShuffler(distributions, seed=args.shuffle_seed)


def build_method(shuffler: SeverityShuffler) -> Method:
    return Method(
        name=METHOD_NAME,
        aggregate=tg.aggregate_proposal,
        batch_backward=functools.partial(run_batch_backward_proposal, gradient_transform=shuffler),
    )


def make_after_step(shuffler: SeverityShuffler) -> AfterStep:
    """Adds the tag changes of the step to its round (``extra.severity_shuffle``)."""

    def after_step(record: Dict[str, Any], timer: StepTimer) -> None:
        if not record.get("extra", {}).get("did_batch"):
            raise RuntimeError("the backward pass of this step was not batched, so its severity tags were not "
                               "shuffled (the engine has no batch_generate)")
        changes = shuffler.pop_step()
        update_round(record, {"extra": {"severity_shuffle": changes}})
        log.info("severity shuffle: %s", " | ".join(
            f"{key} {_describe_counts(changes[key]['original_counts'])} -> "
            f"{_describe_counts(changes[key]['shuffled_counts'])}" for key in STAGE_KEYS.values()))

    return after_step


def _describe_counts(counts: Dict[str, int]) -> str:
    return "/".join(str(counts[label]) for label in SEVERITY_LABELS)


def result_suffix(args: argparse.Namespace) -> str:
    """``_ablation_shuffle_severity_response-<major>-<minor>_prompt-<major>-<minor>[_shuffle-seed-<S>]_without_eval``."""
    fractions = "".join(f"_{key}-{getattr(args, f'{key}_major_frac'):g}-{getattr(args, f'{key}_minor_frac'):g}"
                        for key in STAGE_KEYS.values())
    seed = "" if args.shuffle_seed == args.seed else f"_shuffle-seed-{args.shuffle_seed}"
    return f"{RESULT_SUFFIX}{fractions}{seed}{RESULT_SUFFIX_END}"


def add_shuffle_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    group = parser.add_argument_group(
        "severity shuffle",
        "Every severity tag of the feedback is replaced by MAJOR with probability <stage>_major_frac, MINOR with "
        "<stage>_minor_frac and INSIGNIFICANT otherwise (1 - major - minor).")
    for key, what in (("response", "the feedback on the responses (B stage, loss -> response)"),
                      ("prompt", "the feedback on the system prompt (C stage, response -> system prompt)")):
        for label in ("major", "minor"):
            group.add_argument(f"--{key}_{label}_frac", type=float, required=True,
                               help=f"Probability of [{label.upper()}] for the tags of {what}.")
    group.add_argument("--shuffle_seed", type=int, default=None,
                       help="Seed of the generator of the new tags (default: --seed).")
    return parser


def validate_shuffle_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    for key in STAGE_KEYS.values():
        fractions = {f"--{key}_{label}_frac": getattr(args, f"{key}_{label}_frac") for label in ("major", "minor")}
        for flag, value in fractions.items():
            if not (math.isfinite(value) and 0.0 <= value <= 1.0):
                parser.error(f"{flag} must be in [0, 1] (got {value})")
        if sum(fractions.values()) > 1.0 + _FRACTION_TOLERANCE:
            parser.error(f"{' + '.join(fractions)} must be <= 1 (got {sum(fractions.values()):g})")
    if args.shuffle_seed is None:
        args.shuffle_seed = args.seed
    if not use_batched_calls(args.evaluation_engine):
        parser.error(f"--evaluation_engine {args.evaluation_engine}: only the batched backward of the async "
                     "engines (async-*) shuffles the severity tags")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Smooth-TextGrad ablation with shuffled severity tags (wo-revert, shuffle-severity).")
    add_dataset_arguments(parser, VARIANT)
    add_training_arguments(parser, evaluation_help="Engine of the task model, the loss, the backward pass "
                                                   "and the optimizer (an async-* engine).")
    add_shuffle_arguments(parser)
    add_subset_arguments(parser)
    add_cache_arguments(parser)
    add_temperature_arguments(parser)
    add_output_arguments(parser, default_output_dir=DEFAULT_OUTPUT_DIR,
                         default_filename=f"results_<task>_<engine>_epoch-<E>_batch-<B>{RESULT_SUFFIX}"
                                          "_response-<major>-<minor>_prompt-<major>-<minor>[_shuffle-seed-<S>]"
                                          f"{RESULT_SUFFIX_END}[_metric-new].jsonl")
    add_log_event_arguments(parser)
    add_token_budget_arguments(parser)
    add_verbosity_arguments(parser)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    start_time = time.time()
    setup_console_logging(args.verbose)
    validate_common_args(parser, args)
    validate_dataset_args(parser, args)
    validate_shuffle_args(parser, args)

    shuffler = build_shuffler(args)
    dataset = resolve_dataset(args.dataset, args.region, VARIANT)
    run_wo_revert_experiment(
        args,
        build_method(shuffler),
        dataset=dataset,
        filename=result_filename(dataset.task, args.evaluation_engine, args, suffix=result_suffix(args)),
        extra_config={"severity_shuffle": shuffler.config()},
        start_time=start_time,
        after_step=make_after_step(shuffler),
    )


if __name__ == "__main__":
    main()
