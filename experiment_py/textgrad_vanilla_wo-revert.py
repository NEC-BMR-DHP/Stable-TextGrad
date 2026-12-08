"""Vanilla TextGrad prompt optimization (wo-revert: no validation loop).

One script for every dataset; ``--dataset`` (plus ``--region`` for MIMIC-III)
selects the ``load_task`` task (the datasets are defined in
``datasets_common.py``):

``med-easi`` -> ``Med-EASi_baseline``
``mimic-cxr`` -> ``mimic_cxr_baseline``
``mimic-iii`` -> ``mimic_iii_baseline`` / ``mimic_iii_<region>_baseline``

The task variant is always ``*_baseline``: vanilla TextGrad's textual loss
(``MultiFieldTokenParsedEvaluation``, "what is the difference between the
ground truth and the generated text?").  It is the task the runner has always
passed (the old ``--task`` default ``Med-EASi_proposal`` was not used).

The per-sample losses are concatenated with ``tg.sum``; ``async`` engines run
the batched backward ``run_batch_backward`` (its system-prompt gradients are
reduced to one), the others the sequential ``total_loss.backward()``.  A single
engine (``--evaluation_engine``) is the task model and also computes the loss,
the backward pass and the update.  The training loop is shared with the other
wo-revert scripts (``textgrad_common.run_wo_revert_experiment``).

Every run writes its run log ``<output>.jsonl`` (format shared with the DSPy
scripts, see ``result_logging.py``), streamed while the run is in progress:
``run_start`` (``dataset`` / ``task`` / ``region``, ``args``, ``models``, the
starting prompt, the loss settings in ``config.loss``), ``round`` (the new
prompt as ``instructions``; in ``extra.batch`` the whole training step, one
list entry per example: the current ``prompt``, ``dataset_indices``,
``inputs``, ``references``, ``responses``, ``losses``, ``metric_scores``,
``total_loss`` and ``gradients`` -- per example the feedback on its response
and on the prompt, then what the optimizer received, how it was reduced and
the feedback text of the update --; then ``prompt_after`` and the timings) and
``run_end`` (status, ``optimized_instructions`` = the last prompt).  TextGrad's
internal log is only written with ``--log_events all``, to the event log
``<output>_events.jsonl`` next to it.

Usage examples are in ``bash_scripts/run_textgrad_vanilla_wo-revert.sh``, which
takes the dataset as its first argument (``med-easi`` (default) / ``mimic-cxr``
/ ``mimic-iii``), e.g. ``bash bash_scripts/run_textgrad_vanilla_wo-revert.sh mimic-cxr``.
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
    VARIANT_BASELINE,
    Method,
    add_dataset_arguments,
    add_legacy_arguments,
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
    name="textgrad_vanilla_wo-revert",
    aggregate=tg.sum,
    batch_backward=run_batch_backward,
)
# The load_task variant is fixed (see the module docstring); --dataset / --region select the task.
VARIANT = VARIANT_BASELINE
DEFAULT_OUTPUT_DIR = "./experiment_results/textgrad_baseline"
RESULT_SUFFIX = "_without_eval"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Optimize a prompt with vanilla TextGrad (wo-revert).")
    add_dataset_arguments(parser, VARIANT)
    add_training_arguments(parser, evaluation_help="Engine of the task model, the loss, the backward pass "
                                                   "and the optimizer.")
    add_legacy_arguments(parser)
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
