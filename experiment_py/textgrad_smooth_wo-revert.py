"""Smooth-TextGrad prompt optimization (wo-revert: no validation loop).

One script for every dataset; ``--dataset`` (plus ``--region`` for MIMIC-III)
selects the ``load_task`` task.  The datasets are defined in
``datasets_common.py``, shared with the DSPy scripts:

``med-easi`` -> ``Med-EASi_proposal``
    Simplify a text written by a medical professional (Med-EASi, see
    ``stable_textgrad/tasks/med_easi.py``).
``mimic-cxr`` -> ``mimic_cxr_proposal``
    Summarize the ``findings`` section of a chest X-ray radiology report into
    an ``impression`` (MIMIC-CXR / RadSum23, see ``stable_textgrad/tasks/mimic_cxr.py``).
``mimic-iii`` -> ``mimic_iii_proposal`` / ``mimic_iii_<region>_proposal``
    Summarize the ``findings`` section of a radiology report into an
    ``impression`` (MIMIC-III / RadSum23, see ``stable_textgrad/tasks/mimic_iii.py``).
    ``--region`` selects the region; the default ``MR_abdomen`` keeps the task
    name ``mimic_iii_proposal``, any other region runs
    ``mimic_iii_<region>_proposal``.

The task variant is always ``*_proposal``: Smooth-TextGrad is built on its
``WeightedTextLoss`` together with ``tg.aggregate_proposal`` /
``run_batch_backward_proposal``, so the other variants (``*_baseline``, ...)
cannot be selected.

A single engine (``--evaluation_engine``) is the task model and also computes
the loss, the backward pass and the update; ``async`` engines batch the loss
and backward calls.  The training loop is shared with the other wo-revert
scripts (``textgrad_common.run_wo_revert_experiment``).

Every run writes its run log ``<output>.jsonl`` (format shared with the DSPy
scripts, see ``result_logging.py``), streamed while the run is in progress:
``run_start`` (``dataset`` / ``task`` / ``region``, ``args``, ``models``, the
starting prompt, the loss settings in ``config.loss``), one ``round`` per
training step and ``run_end`` (status, ``optimized_instructions`` = the last
prompt).  Every ``round`` has the new prompt as ``instructions`` and the whole
step in ``extra.batch``, one list entry per example of the minibatch, aligned
by position: ``prompt`` (the current prompt, used for the forward pass),
``dataset_indices``, ``inputs``, ``references`` (the ground truths),
``responses``, ``losses`` (the textual loss of every response),
``metric_scores``, ``total_loss`` (``text``: the aggregated losses;
``mean_metric_score`` / ``severity_counts``: its numeric summary) and
``gradients`` (``response``: loss -> response, ``prompt``: response -> prompt
before the reduce -- per example, with their severity tag --, ``reduced``: what
the optimizer received, ``reduce``, ``optimizer_feedback``); then
``did_batch``, ``prompt_after``, ``accepted`` and the timings, e.g.
``jq -c 'select(.type == "round") | .extra.batch' <output>.jsonl``.

TextGrad's internal log (every LLM forward / backward / optimizer call with its
full text, formerly ``logs/cache_textgrad/<timestamp>.jsonl``) is not written
by default; with ``--log_events all`` it goes to the event log
``<output>_events.jsonl`` next to the run log, as ``event`` lines carrying the
``round`` they belong to.

Usage examples are in ``bash_scripts/run_textgrad_smooth_wo-revert.sh``, a single
runner for every dataset that takes the dataset as its first argument
(``med-easi`` (default) / ``mimic-cxr`` / ``mimic-iii``), e.g.
``bash bash_scripts/run_textgrad_smooth_wo-revert.sh mimic-cxr``.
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
from stable_textgrad.autograd import run_batch_backward_proposal  # noqa: E402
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
    name="textgrad_smooth_wo-revert",
    aggregate=tg.aggregate_proposal,
    batch_backward=run_batch_backward_proposal,
)
# The load_task variant is fixed (see the module docstring); --dataset / --region select the task.
VARIANT = VARIANT_PROPOSAL
DEFAULT_OUTPUT_DIR = "./experiment_results/textgrad_proposal"
RESULT_SUFFIX = "_without_eval"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Optimize a prompt with Smooth-TextGrad (wo-revert).")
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


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    validate_common_args(parser, args)
    validate_dataset_args(parser, args)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    start_time = time.time()
    setup_console_logging(args.verbose)
    validate_args(parser, args)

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
