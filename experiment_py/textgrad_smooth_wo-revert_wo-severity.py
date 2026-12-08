"""Smooth-TextGrad ablation without gradient magnitude accumulation (wo-revert, wo-gma).

Same as ``textgrad_smooth_wo-revert.py`` but without the gradient magnitude
accumulation (GMA): the per-sample losses are combined with ``tg.aggregate`` /
``run_batch_backward`` instead of ``tg.aggregate_proposal`` /
``run_batch_backward_proposal``.  The run log has the same format.

One script for every dataset; ``--dataset`` (plus ``--region`` for MIMIC-III)
selects the ``load_task`` task (the datasets are defined in
``datasets_common.py``).  As in ``textgrad_smooth_wo-revert.py`` the variant is
always ``*_proposal`` (Smooth-TextGrad's ``WeightedTextLoss``), so that only the
aggregation differs:

``med-easi`` -> ``Med-EASi_proposal``
``mimic-cxr`` -> ``mimic_cxr_proposal``
``mimic-iii`` -> ``mimic_iii_proposal`` / ``mimic_iii_<region>_proposal``

The training loop is shared with the other wo-revert scripts
(``textgrad_common.run_wo_revert_experiment``).  Every run writes its run log
``<output>.jsonl`` (``run_start`` / ``round`` / ``run_end`` lines, format
shared with the DSPy scripts) and, only with ``--log_events all``, the event
log ``<output>_events.jsonl`` (TextGrad's ``event`` lines); see
``textgrad_smooth_wo-revert.py`` and ``result_logging.py``.  As there, every
``round`` holds the whole training step in ``extra.batch`` (prompt, inputs,
references, responses, losses, total loss, gradients) and
``extra.batch.gradients.reduce`` tells how many of the per-sample gradients the
reduce of ``tg.aggregate`` actually used.

Usage examples are in ``bash_scripts/run_textgrad_smooth_wo-revert_wo-gma.sh``,
which takes the dataset as its first argument (``med-easi`` (default) /
``mimic-cxr`` / ``mimic-iii``), e.g.
``bash bash_scripts/run_textgrad_smooth_wo-revert_wo-gma.sh mimic-cxr``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Optional, Sequence

# ``textgrad_common`` lives next to this script, ``result_logging`` in the project root.
SCRIPT_DIR: str = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT: str = os.path.dirname(SCRIPT_DIR)
for _path in (PROJECT_ROOT, SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# textgrad_common must be imported before textgrad (it replaces TextGrad's own log file).
from textgrad_common import (  # noqa: E402
    VARIANT_PROPOSAL,
    Method,
    add_dataset_arguments,
    add_training_arguments,
    resolve_dataset,
    result_filename,
    run_wo_revert_experiment,
    validate_common_args,
    validate_dataset_args,
)
import stable_textgrad as tg  # noqa: E402
from stable_textgrad.autograd import run_batch_backward  # noqa: E402
from result_logging import (  # noqa: E402
    add_cache_arguments,
    add_log_event_arguments,
    add_output_arguments,
    add_subset_arguments,
    add_temperature_arguments,
    add_verbosity_arguments,
    setup_console_logging,
)
from token_budget import add_token_budget_arguments  # noqa: E402

METHOD = Method(
    name="textgrad_smooth_wo-revert_wo-gma",
    aggregate=tg.aggregate,
    batch_backward=run_batch_backward,
)
# The load_task variant is fixed (see the module docstring); --dataset / --region select the task.
VARIANT = VARIANT_PROPOSAL
DEFAULT_OUTPUT_DIR = "./experiment_results/textgrad_proposal_ablation"
RESULT_SUFFIX = "_ablation_without_gradients_magnitudes_accumulation_without_eval"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Smooth-TextGrad ablation without gradient magnitude accumulation (wo-revert, wo-gma).")
    add_dataset_arguments(parser, VARIANT)
    add_training_arguments(parser, evaluation_help="Engine of the task model, the loss, the backward pass "
                                                   "and the optimizer.")
    add_subset_arguments(parser)
    add_cache_arguments(parser)
    add_temperature_arguments(parser)
    add_output_arguments(parser, default_output_dir=DEFAULT_OUTPUT_DIR,
                         default_filename=f"results_<task>_<engine>_epoch-<E>_batch-<B>{RESULT_SUFFIX}"
                                          "[_metric-new].jsonl")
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

    dataset = resolve_dataset(args.dataset, args.region, VARIANT)
    run_wo_revert_experiment(
        args,
        METHOD,
        dataset=dataset,
        filename=result_filename(dataset.task, args.evaluation_engine, args, suffix=RESULT_SUFFIX),
        start_time=start_time,
    )


if __name__ == "__main__":
    main()
