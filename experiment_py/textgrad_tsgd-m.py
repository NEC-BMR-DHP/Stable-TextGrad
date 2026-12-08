"""TextGrad TSGD-M (textual SGD with sampling-based momentum) prompt optimization.

One script for every dataset; ``--dataset`` (plus ``--region`` for MIMIC-III)
selects the ``load_task`` task (the datasets are defined in
``datasets_common.py``):

``med-easi`` -> ``Med-EASi_TSGD-M``
``mimic-cxr`` -> ``mimic_cxr_TSGD-M``
``mimic-iii`` -> ``mimic_iii_TSGD-M`` / ``mimic_iii_<region>_TSGD-M``

The task variant is always ``*_TSGD-M`` (TextGrad's textual difference loss for
the gradients, the automatic metric of ``--metric`` -- ``metrics_common.py``,
shared with every experiment: ``new`` (the default) the metric of the dataset,
i.e. SARI for Med-EASi, the mean of ROUGE (the mean of ROUGE-1/2/L),
F1-RadGraph and F1-CheXbert for MIMIC-CXR, the mean of ROUGE and F1-RadGraph
for MIMIC-III, with its models on ``--metric_device``; ``old`` the mean of
BLEU-1..4 / ROUGE-1/2/L -- for scoring the prompts).  The run log name of
``--metric new`` ends with ``_metric-new``.

Implements Algorithm 2 of *Scaling Textual Gradients via Sampling-Based Momentum*
(Ding et al., CAIS '26) on top of TextGrad; the algorithm itself lives in
``stable_textgrad/optimizer/tsgd_m.py``.

One iteration
    1. forward pass, textual loss and backward pass on a training minibatch
       (exactly like the other TextGrad scripts) -> textual gradient of the current prompt;
    2. ``TSGDMOptimizer.step()``: draw one fresh *validation minibatch*, score the current
       prompt and a Gumbel-Top-K shortlist of the *historical* prompts on it (their running
       mean over minibatches is the momentum weight) and generate the next prompt from the
       shortlist -- ``--generation promptwise`` (one ordinary TGD update of the best
       shortlisted (prompt, gradient) pair) or ``--generation blockwise`` (blocks of
       ``--block_size`` tokens, each written from a uniformly drawn shortlisted pair).
The prompt that is reported is chosen on the *full* validation set (``--final_selection``);
the full validation set is evaluated every ``--full_val_every`` iterations.

``--optimizer tgd`` / ``--optimizer tgd_momentum`` run plain TextGrad (no validation revert)
resp. TextGrad-Momentum (the last ``--momentum_k`` prompts are concatenated into the update
context) through the very same loop and the same full-validation model selection, so that they
are directly comparable with TSGD-M.

Every run writes its run log ``<output>.jsonl`` (format shared with the DSPy
scripts, see ``result_logging.py``), streamed while the run is in progress;
only with ``--log_events all`` also the event log ``<output>_events.jsonl``
next to it (TextGrad's internal log of every LLM call as ``event`` lines
carrying their ``round``).  The run log:

``run_start``
    ``dataset`` / ``task`` / ``region``, ``args``, ``models``, the starting prompt, the variant and
    the loss settings (``config.loss``).
``eval``
    Every validation of a prompt, with the inputs, references, responses and scores of its examples
    (``--log_examples none`` keeps only the mean): the full validations (``extra.eval_type:
    full_eval``; ``score`` = mean metric of one prompt on the whole validation set) and, with
    ``--optimizer tsgd_m``, the minibatch validations of every iteration (``extra.eval_type:
    minibatch`` with ``val_indices`` / ``dataset_index``; the current prompt is ``prompt_kind:
    current``, the shortlisted historical prompts and extra children ``candidate``).
    ``extra.pid`` = the prompt's id in the pool.
``round``
    The new prompt (``instructions``; ``score`` = its full-validation score when it was
    validated in that round), ``best_score_so_far`` (best full-validation score) and in
    ``extra``: ``batch`` -- the whole training step, one list entry per example: the current
    ``prompt``, ``dataset_indices``, ``inputs``, ``references``, ``responses``, ``losses``,
    ``metric_scores``, ``total_loss`` and ``gradients`` (per example the feedback on its response
    and on the prompt, the system-prompt gradients after the backward pass, how they were reduced
    and the feedback text of the current prompt -- the gradient TSGD-M stores for it) --, then
    ``prompt_after``, timings and the TSGD-M details (shortlist, scores, chosen parent,
    generation, ``update_sources``: the historical (prompt, gradient) pairs the new prompt was
    generated from).
``candidates``
    The prompt pool with all scores (``final: false`` snapshots without the prompt texts every
    ``--checkpoint_every`` rounds and at full validations, so an aborted run keeps its pool;
    the final one with the texts, the full-validation history and the selection).
``run_end``
    ``optimized_instructions`` = the selected prompt (``--final_selection``; this is what
    ``evaluation/evaluation.py`` evaluates), ``best_score`` = its full-validation score.

Token budget (matched compute, ``token_budget.py``; ``--token_budget`` / ``--token_budget_from`` /
``--token_counter``): every request of the engines is counted in input tokens
(``textgrad_common.create_engine``, roles ``evaluation`` / ``test``) under the phase of the iteration
it belongs to -- ``forward``, ``loss``, the backward stages (``backward_response`` /
``backward_prompt`` / ``reduce``; ``backward`` for the sequential fallback), ``optimizer``,
``minibatch_validation`` (TSGD-M's validation minibatches, inside the update) and
``full_validation``.  All of them take part in the method (the model selection included), so all are
charged.  Every ``round`` records its usage in ``extra.tokens`` (its increment and the running total)
and ``run_end`` the usage of the run in ``extra.token_usage``.  With a budget, the request that would
exceed it is not sent and the run stops: the ``before_end`` hook still writes the final pool and makes
the final selection among the prompts scored until then.

Usage examples are in ``bash_scripts/run_textgrad_tsgd-m.sh`` (smoke test:
``bash_scripts_smoke/run_textgrad_tsgd-m_smoke.sh``); both take the dataset as their
first argument (``med-easi`` (default) / ``mimic-cxr`` / ``mimic-iii``), e.g.
``bash bash_scripts/run_textgrad_tsgd-m.sh mimic-cxr``.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from tqdm import tqdm

# ``textgrad_common`` lives next to this script, ``result_logging`` in the project root.
SCRIPT_DIR: str = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT: str = os.path.dirname(SCRIPT_DIR)
for _path in (PROJECT_ROOT, SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# textgrad_common must be imported before textgrad (it replaces TextGrad's own log file).
from textgrad_common import (  # noqa: E402
    ENV_FILE,
    QA_SYSTEM_PROMPT_ROLE,
    ROLE_EVALUATION,
    ROLE_TEST,
    VARIANT_TSGD_M,
    ExperimentRun,
    StepOutputs,
    add_dataset_arguments,
    batch_dataset_indices,
    batch_record,
    collect_step_gradients,
    configure_cache,
    create_engine,
    describe_loss,
    describe_round_tokens,
    epoch_batches,
    load_api_env,
    load_task_data,
    log_events_enabled,
    log_run_summary,
    materialize_examples,
    optimizer_feedback,
    resolve_dataset,
    resolve_output,
    sample_loss_info,
    set_seed,
    trace_gradient_reduce,
    validate_dataset_args,
)
import stable_textgrad as tg  # noqa: E402
from stable_textgrad.autograd import run_batch_backward  # noqa: E402
from stable_textgrad.optimizer import TextualGradientDescentwithMomentum  # noqa: E402
from stable_textgrad.optimizer.tsgd_m import PromptPool, TSGDMOptimizer  # noqa: E402
from stable_textgrad.tasks import DataLoader  # noqa: E402
from metrics_common import AVERAGE_KEY, add_metric_arguments, metric_filename_suffix  # noqa: E402
from result_logging import (  # noqa: E402
    PHASE_FULL_VALIDATION,
    PHASE_OPTIMIZE,
    RUN_LOG_EXTENSION,
    add_cache_arguments,
    add_log_event_arguments,
    add_log_example_arguments,
    add_output_arguments,
    add_subset_arguments,
    add_temperature_arguments,
    add_verbosity_arguments,
    get_logger,
    log_examples_enabled,
    resolve_test_temperature,
    sanitize_for_filename,
    serialize_args,
    setup_console_logging,
    to_serializable,
    validate_temperatures,
)
# The token meter of the run (matched compute; token_budget imports neither TextGrad nor DSPy).
from token_budget import (  # noqa: E402
    ROUND_TOKENS_KEY,
    add_token_budget_arguments,
    configure_token_meter,
    meter_phase,
    validate_token_budget_args,
)

# Identifies this experiment in the run log (run_start.method).
# Same convention as the other scripts: {framework}_{method}[_{option}...].
METHOD_NAMES = {
    "tsgd_m": "textgrad_tsgd-m",
    "tgd": "textgrad_vanilla_wo-revert_full-val-selection",
    "tgd_momentum": "textgrad_momentum_full-val-selection",
}

# Phases of the token meter (``by_phase`` of the token usage) of one iteration; the stages of the batched
# backward are named by run_batch_backward (backward_response / backward_prompt / reduce).
METER_PHASE_FORWARD = "forward"
METER_PHASE_LOSS = "loss"
METER_PHASE_BACKWARD = "backward"                          # the sequential fallback (total_loss.backward())
METER_PHASE_OPTIMIZER = "optimizer"                        # the update (TSGD-M: besides its minibatch validation)
METER_PHASE_MINIBATCH_VALIDATION = "minibatch_validation"  # TSGD-M's validation minibatch (score_fn)
METER_PHASE_FULL_VALIDATION = PHASE_FULL_VALIDATION        # the full validations (model selection)

# The load_task variant is fixed (see the module docstring); --dataset / --region select the task.
VARIANT = VARIANT_TSGD_M

# Role description of the optimized system prompt (identical to the Smooth-TextGrad scripts so
# that the results stay comparable).
DEFAULT_ROLE_DESCRIPTION = QA_SYSTEM_PROMPT_ROLE

log = get_logger()


# --------------------------------------------------------------------------- #
# Generation / scoring helpers
# --------------------------------------------------------------------------- #
def generate_many(engine, system_prompt, inputs, num_threads, use_batch):
    """Responses of ``engine`` to every input under one shared system prompt."""
    if use_batch and hasattr(engine, "batch_generate"):
        return list(engine.batch_generate(inputs, system_prompt=system_prompt))
    if num_threads > 1 and len(inputs) > 1:
        with ThreadPoolExecutor(max_workers=min(num_threads, len(inputs))) as executor:
            return list(executor.map(lambda x: engine(x, system_prompt=system_prompt), inputs))
    return [engine(x, system_prompt=system_prompt) for x in inputs]


@dataclass
class PromptScores:
    """The responses of the task model under one prompt and their per-example metric."""

    prompt: str
    responses: List[Any]
    scores: List[float]

    @property
    def mean(self) -> float:
        return float(np.mean(self.scores)) if self.scores else 0.0


def score_prompts_detailed(engine, eval_fn_score, prompts, examples, num_threads, use_batch) -> List[PromptScores]:
    """Responses and automatic metric of each prompt on ``examples``.

    ``eval_fn_score`` is ``data.score_fn``, i.e. the ``average`` of the metric
    of ``--metric`` (see ``textgrad_common.load_task_data``); the input of the
    example is its source.
    """
    inputs = [x for x, _ in examples]
    references = [y for _, y in examples]
    results = []
    for prompt in prompts:
        responses = generate_many(engine, prompt, inputs, num_threads, use_batch)
        per_example = [
            float(eval_fn_score(prediction=response, ground_truth_answer=reference, source=source))
            for source, response, reference in zip(inputs, responses, references)
        ]
        results.append(PromptScores(prompt=prompt, responses=list(responses), scores=per_example))
    return results


def score_prompts(engine, eval_fn_score, prompts, examples, num_threads, use_batch):
    """Mean automatic metric (``average`` of the metric of ``--metric``) of each prompt on ``examples``."""
    return [result.mean for result in
            score_prompts_detailed(engine, eval_fn_score, prompts, examples, num_threads, use_batch)]


def run_forward_and_loss(model, eval_fn_text, batch_x, batch_y, x_role, y_role, forward_batch, loss_batch):
    """Forward pass with the current prompt and the textual loss of every sample.

    The requests are counted under the token meter phases ``forward`` and ``loss``.
    """
    x_vars = [tg.Variable(x, requires_grad=False, role_description=x_role) for x in batch_x]
    y_vars = [tg.Variable(y, requires_grad=False, role_description=y_role) for y in batch_y]

    with meter_phase(METER_PHASE_FORWARD):
        if forward_batch:
            responses = model.batch_forward(x_vars)
        else:
            responses = [model(x_var) for x_var in x_vars]

    with meter_phase(METER_PHASE_LOSS):
        if loss_batch:
            losses = eval_fn_text.batch_forward([[x, y, r] for x, y, r in zip(x_vars, y_vars, responses)])
        else:
            losses = [eval_fn_text([x, y, r]) for x, y, r in zip(x_vars, y_vars, responses)]
    return x_vars, y_vars, responses, losses


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Optimize a prompt with TSGD-M (textual SGD with sampling-based momentum).")
    add_dataset_arguments(parser, VARIANT)
    parser.add_argument("--evaluation_engine", type=str, default="azure-claude-v4.5sonnet",
                        help="Engine of the backward pass, the textual loss and the prompt update (the optimizer). "
                             "Blockwise generation needs (async-)litellm-vllm-*.")
    parser.add_argument("--test_engine", type=str, default=None,
                        help="Engine of the task model whose system prompt is optimized (forward pass and "
                             "validation). Default: --evaluation_engine.")
    parser.add_argument("--batch_size", type=int, default=5, help="Training minibatch size m (paper: 5).")
    parser.add_argument("--max_epochs", type=int, default=2, help="Number of epochs (paper: 2).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_validation", action="store_true", help="(unused, kept for CLI compatibility)")
    parser.add_argument("--do_not_run_larger_model", action="store_true",
                        help="(unused, kept for CLI compatibility)")
    parser.add_argument("--num_threads", type=int, default=32,
                        help="Threads used to generate validation responses with engines that have no batch API.")
    parser.add_argument("--env_file", type=str, default=ENV_FILE,
                        help="Config file holding the API settings for every provider.")
    parser.add_argument("--role_description", type=str, default=DEFAULT_ROLE_DESCRIPTION,
                        help="Role description of the optimized system prompt (it is part of every update prompt).")
    parser.add_argument("--disable_batch", action="store_true",
                        help="Never use the engines' batch_generate (default: use it whenever the engine has one, "
                             "e.g. (async-)litellm-vllm-*).")
    add_metric_arguments(parser)  # --metric / --metric_device: the automatic metric that scores the prompts

    group = parser.add_argument_group("optimizer")
    group.add_argument("--optimizer", choices=["tsgd_m", "tgd", "tgd_momentum"], default="tsgd_m",
                       help="tsgd_m: TSGD-M. tgd: plain TextGrad without validation revert. tgd_momentum: TextGrad "
                            "with the last --momentum_k prompts concatenated. tgd/tgd_momentum use the same "
                            "full-validation model selection as TSGD-M.")
    group.add_argument("--generation", choices=["promptwise", "blockwise"], default="promptwise",
                       help="TSGD-M: one TGD update of the best shortlisted prompt, or blockwise generation.")
    group.add_argument("--momentum_k", type=int, default=5,
                       help="Shortlist size K of the Gumbel-Top-K trick (TSGD-M) / window size (tgd_momentum).")
    group.add_argument("--val_minibatch_size", type=int, default=16,
                       help="Size a of the validation minibatch drawn in every iteration.")
    group.add_argument("--val_scope", choices=["mini", "full"], default="mini",
                       help="mini: minibatch validation (TSGD-M). full: evaluate on the whole validation set "
                            "every iteration (ablation).")
    group.add_argument("--val_estimator", choices=["running_mean", "single"], default="running_mean",
                       help="running_mean: average over all minibatches a prompt was scored on (TSGD-M). "
                            "single: latest minibatch only (ablation).")
    group.add_argument("--selection", choices=["gumbel_topk", "gumbel_max", "argmax"], default="gumbel_topk",
                       help="Shortlist rule: Gumbel-Top-K (TSGD-M), Gumbel-Max (K=1) or the best running mean.")
    group.add_argument("--exploit", choices=["fresh_argmax", "gumbel_max"], default="fresh_argmax",
                       help="promptwise only: best score on the shared fresh minibatch (TSGD-M) or Gumbel-Max "
                            "on the running means (ablation).")
    group.add_argument("--gumbel_beta", type=float, default=1.0,
                       help="Inverse temperature of the softmax the shortlist is drawn from.")
    group.add_argument("--score_scale", type=float, default=100.0,
                       help="Scores (0..1) are multiplied by this before the softmax (100: beta acts on "
                            "percentage points).")
    group.add_argument("--block_size", type=int, default=50, help="blockwise: tokens per block b.")
    group.add_argument("--max_gen_tokens", type=int, default=2000, help="blockwise: generation budget per update.")
    group.add_argument("--num_candidates", type=int, default=1,
                       help="Children generated per iteration (c); c > 1 keeps the best on the validation "
                            "minibatch.")
    group.add_argument("--show_full_variable", action="store_true",
                       help="Show the full historical prompt in the update prompt instead of TextGrad's "
                            "'first/last 10 words' view.")
    group.add_argument("--full_val_every", type=int, default=4,
                       help="Evaluate the current prompt (and the best running mean) on the full validation set "
                            "every N iterations (0: only at the start and at the end).")
    group.add_argument("--final_selection", choices=["full_val", "running_mean", "last"], default="full_val",
                       help="How the reported prompt is chosen. With running_mean/last, --full_val_every 0 "
                            "avoids the (then only informative) full validations.")
    group.add_argument("--checkpoint_every", type=int, default=20,
                       help="Write a snapshot of the prompt pool (a 'candidates' line without the prompt texts) "
                            "every N iterations (0: only at full validations); the final pool is written at the "
                            "end, also when the run is aborted.")

    add_subset_arguments(parser)
    add_cache_arguments(parser)
    add_temperature_arguments(parser, include_test_engine=True)
    add_output_arguments(parser, default_output_dir="./experiment_results/textgrad_tsgd-m",
                         default_filename="results_<task>_<engine>_<variant>_epoch-<E>_batch-<B>_seed-<S>"
                                          "[_metric-new].jsonl")
    add_log_event_arguments(parser)
    add_log_example_arguments(parser)
    add_token_budget_arguments(parser)
    add_verbosity_arguments(parser)
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.batch_size < 1:
        parser.error("--batch_size must be >= 1")
    if args.momentum_k < 1:
        parser.error("--momentum_k must be >= 1")
    if args.val_minibatch_size < 1:
        parser.error("--val_minibatch_size must be >= 1")
    if args.num_candidates < 1:
        parser.error("--num_candidates must be >= 1")
    if args.block_size < 1 or args.max_gen_tokens < 1:
        parser.error("--block_size and --max_gen_tokens must be >= 1")
    if args.full_val_every < 0 or args.checkpoint_every < 0:
        parser.error("--full_val_every and --checkpoint_every must be >= 0")
    if math.isnan(args.gumbel_beta) or args.gumbel_beta < 0:
        parser.error("--gumbel_beta must be >= 0 (inf allowed)")
    if not (args.score_scale > 0):
        parser.error("--score_scale must be > 0")
    if args.temperature == 0 and args.optimizer == "tsgd_m":
        log.warning("--temperature 0: updates generated from the same historical (prompt, gradient) pair are "
                    "(nearly) identical, so the prompt pool barely grows. Use a temperature > 0.")


def variant_name(args: argparse.Namespace) -> str:
    if args.optimizer == "tsgd_m":
        scope = "full" if args.val_scope == "full" else str(args.val_minibatch_size)
        return f"tsgd-m-{args.generation}-k{args.momentum_k}-a{scope}"
    if args.optimizer == "tgd_momentum":
        return f"tgd-momentum-k{args.momentum_k}"
    return "tgd"


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    start_time = time.time()
    setup_console_logging(args.verbose)
    validate_temperatures(parser, args)
    validate_args(parser, args)
    validate_dataset_args(parser, args)
    validate_token_budget_args(parser, args)
    test_temperature = resolve_test_temperature(args)
    dataset = resolve_dataset(args.dataset, args.region, VARIANT)
    log.info("method: %s (%s) / dataset: %s", METHOD_NAMES[args.optimizer], variant_name(args), dataset.describe())

    set_seed(args.seed)
    # Independent random streams: validation minibatches / (Gumbel noise, block sources).  They do not
    # touch the global numpy generator that shuffles the training data.
    val_seed, optimizer_seed = np.random.SeedSequence(args.seed).spawn(2)
    rng_val = np.random.default_rng(val_seed)

    configure_cache(args)
    load_api_env(args.env_file)
    configure_token_meter(args)  # before the first request: the tokenizer of the counter is loaded here

    # The temperature becomes the engine default, so it also applies to the backward engine,
    # the optimizer and the evaluation calls below.  Every request of the engines is charged to
    # the token meter of the run under the engine's run_start.models key.
    llm_api_eval = create_engine(args.evaluation_engine, args.temperature, "evaluation (backward / loss / update)",
                                 role=ROLE_EVALUATION)
    tg.set_backward_engine(llm_api_eval, override=True)
    test_engine_name = args.test_engine or args.evaluation_engine
    if test_engine_name == args.evaluation_engine and test_temperature == args.temperature:
        llm_api_test = llm_api_eval
        log.info("test engine (task model): same as the evaluation engine")
    else:
        llm_api_test = create_engine(test_engine_name, test_temperature, "test (task model)", role=ROLE_TEST)

    if args.optimizer == "tsgd_m" and args.generation == "blockwise" and not hasattr(llm_api_eval, "continue_generate"):
        parser.error("--generation blockwise needs an --evaluation_engine that can continue a partially written "
                     "assistant message ((async-)litellm-vllm-*). Use --generation promptwise for this engine.")

    # Load the data and the evaluation functions (score_fn: the average of the metric of --metric, whose
    # models are loaded here, before the first LLM call)
    data = load_task_data(dataset, llm_api_eval, args)
    if data.score_fn is None:
        raise ValueError(f"task {dataset.task!r} has no automatic metric (TSGD-M scores prompts with it)")
    eval_fn_text, eval_fn_score = data.loss_fn, data.score_fn
    x_role, y_role = data.roles

    train_loader = DataLoader(data.train_set, batch_size=args.batch_size, shuffle=True)
    val_examples = materialize_examples(data.val_set)

    def can_batch(engine):
        return (not args.disable_batch) and hasattr(engine, "batch_generate")

    forward_batch = can_batch(llm_api_test)
    loss_batch = can_batch(llm_api_eval) and hasattr(eval_fn_text, "batch_forward")
    backward_batch = can_batch(llm_api_eval)
    log.info("batched calls: forward=%s loss=%s backward=%s", forward_batch, loss_batch, backward_batch)

    # Output: the run log <result>.jsonl (the single output file); --metric new appends _metric-new
    path = resolve_output(
        args,
        f"results_{dataset.task}_{sanitize_for_filename(args.evaluation_engine)}_{variant_name(args)}"
        f"_epoch-{args.max_epochs}_batch-{args.batch_size}_seed-{args.seed}{metric_filename_suffix(args.metric)}"
        f"{RUN_LOG_EXTENSION}",
    )

    # Set system prompt along with the task model (the forward pass uses the *test* engine)
    system_prompt = tg.Variable(data.starting_prompt, requires_grad=True, role_description=args.role_description)
    model = tg.BlackboxLLM(llm_api_test, system_prompt)

    # ------------------------------------------------------------------ validation helpers
    # ``indices``: the current validation minibatch; ``evaluations``: the (indices, PromptScores) of
    # every minibatch evaluation of the current iteration, written as ``eval`` lines after it.
    val_state: Dict[str, Any] = {"indices": [], "evaluations": []}
    all_val_indices = list(range(len(val_examples)))
    write_examples = log_examples_enabled(args)

    def sample_minibatch():
        """A fresh validation minibatch B_val (shared by all evaluations of one iteration)."""
        n_val = len(val_examples)
        if args.val_scope == "full" or args.val_minibatch_size >= n_val:
            indices = list(range(n_val))
        else:
            indices = sorted(int(i) for i in rng_val.choice(n_val, size=args.val_minibatch_size, replace=False))
        val_state["indices"] = indices
        return [val_examples[i] for i in indices]

    def score_fn(prompts, minibatch):
        with meter_phase(METER_PHASE_MINIBATCH_VALIDATION):
            results = score_prompts_detailed(llm_api_test, eval_fn_score, prompts, minibatch,
                                             num_threads=args.num_threads, use_batch=forward_batch)
        val_state["evaluations"].extend((list(val_state["indices"]), result) for result in results)
        return [result.mean for result in results]

    def log_prompt_scores(run: ExperimentRun, result: PromptScores, indices: Sequence[int], *, prompt_kind: str,
                          round_index: Optional[int], extra: Dict[str, Any]):
        """One validation of a prompt as an ``eval`` line (per example unless ``--log_examples none``)."""
        common = dict(split="val", prompt_kind=prompt_kind, instructions=[result.prompt], score=result.mean,
                      summary={AVERAGE_KEY: result.mean}, round_index=round_index, extra=extra)
        if not write_examples:
            return run.log_eval(n=len(result.scores), **common)
        examples = [val_examples[i] for i in indices]
        return run.log_eval(scores=result.scores, inputs=[x for x, _ in examples],
                            references=[y for _, y in examples], responses=list(result.responses),
                            example_fields=[{"dataset_index": int(i)} for i in indices], **common)

    def write_minibatch_evaluations(run: ExperimentRun, prompt_before: str, step: int) -> None:
        """The minibatch evaluations of iteration ``step`` (current prompt, shortlist, children)."""
        evaluations, val_state["evaluations"] = val_state["evaluations"], []
        for indices, result in evaluations:
            record = pool.find(result.prompt)
            log_prompt_scores(run, result, indices,
                              prompt_kind="current" if result.prompt == prompt_before else "candidate",
                              round_index=run.num_rounds,
                              extra={"eval_type": "minibatch", "pid": None if record is None else record.pid,
                                     "global_step": int(step), "val_indices": list(indices)})

    # ------------------------------------------------------------------ optimizer
    if args.optimizer == "tsgd_m":
        optimizer = TSGDMOptimizer(
            parameters=[system_prompt],
            engine=llm_api_eval,
            sample_minibatch=sample_minibatch,
            score_fn=score_fn,
            momentum_k=args.momentum_k,
            beta=args.gumbel_beta,
            score_scale=args.score_scale,
            selection=args.selection,
            exploit=args.exploit,
            val_estimator=args.val_estimator,
            generation=args.generation,
            block_size=args.block_size,
            max_gen_tokens=args.max_gen_tokens,
            num_candidates=args.num_candidates,
            show_full_variable=args.show_full_variable,
            seed=optimizer_seed,
        )
        pool = optimizer.pool
    else:
        pool = PromptPool(estimator=args.val_estimator)  # only used for the model selection
        pool.add(data.starting_prompt, parent_id=None, step=0)
        if args.optimizer == "tgd_momentum":
            optimizer = TextualGradientDescentwithMomentum(
                engine=llm_api_eval, parameters=[system_prompt], momentum_window=args.momentum_k)
        else:
            optimizer = tg.TextualGradientDescent(engine=llm_api_eval, parameters=[system_prompt])

    do_full_val = args.final_selection == "full_val" or args.full_val_every > 0
    validation_history: List[Dict[str, Any]] = []

    def current_pid():
        return pool.find(system_prompt.get_value()).pid

    def full_validate(run: ExperimentRun, pids, step, round_index=None):
        """Score prompts on the *whole* validation set (once per prompt); returns the new history entries.

        Every validation is also written as an ``eval`` line (``split: val``, ``extra.pid``,
        ``extra.eval_type: full_eval``, with the per-example texts unless ``--log_examples none``):
        ``prompt_kind`` is ``baseline`` for the initial prompt, ``current`` for the prompt in effect
        and ``candidate`` for another prompt of the pool (the best running mean).
        """
        targets = []
        for pid in pids:
            if pid not in targets and pool.get(pid).full_val_score is None:
                targets.append(pid)
        if not targets:
            return []
        with meter_phase(METER_PHASE_FULL_VALIDATION):
            results = score_prompts_detailed(llm_api_test, eval_fn_score, [pool.get(pid).text for pid in targets],
                                             val_examples, num_threads=args.num_threads, use_batch=forward_batch)
        current = current_pid()
        entries = []
        for pid, result in zip(targets, results):
            score = result.mean
            record = pool.get(pid)
            record.full_val_score = float(score)
            record.full_val_step = int(step)
            entries.append({"global_step": int(step), "pid": int(pid), "score": float(score),
                            "n_val": len(val_examples)})
            if pid == current:
                kind = "baseline" if step == 0 else "current"
            else:
                kind = "candidate"
            log_prompt_scores(run, result, all_val_indices, prompt_kind=kind, round_index=round_index,
                              extra={"pid": int(pid), "global_step": int(step), "eval_type": "full_eval"})
            log.info("[full validation] step %d: prompt %d -> %.4f (%d examples)",
                     step, pid, score, len(val_examples))
        validation_history.extend(entries)
        return entries

    def full_val_targets():
        pids = [current_pid()]
        if args.optimizer == "tsgd_m":
            pids.append(pool.select_final("running_mean").pid)  # the prompt with the best running mean
        return pids

    def best_full_val_score():
        scores = [record.full_val_score for record in pool if record.full_val_score is not None]
        return max(scores) if scores else None

    # ------------------------------------------------------------------ prompt pool / final selection
    def write_pool(run: ExperimentRun, final_snapshot: bool):
        """The prompt pool as a ``candidates`` line (the final one with the prompt texts); returns the selection."""
        selected = pool.select_final(args.final_selection, current_pid=current_pid())
        info = {
            "final_selection": args.final_selection,
            "selected_prompt_id": selected.pid,
            "selected_full_val_score": selected.full_val_score,
            "selected_running_mean": selected.mean_score,
            "last_prompt": system_prompt.get_value(),
        }
        candidates = [
            {
                "id": row["pid"],
                "instructions": [row["text"]] if final_snapshot else [],
                "score": row["full_val_score"],
                "eval_split": "val",
                "extra": {key: value for key, value in row.items() if key not in ("pid", "text", "full_val_score")},
            }
            for row in pool.to_list(include_text=final_snapshot)
        ]
        run.log_candidates(candidates, extra={**info, "validation_history": validation_history}, final=final_snapshot)
        return selected, info

    final: Dict[str, Any] = {}

    def write_final_selection(run: ExperimentRun) -> None:
        """``before_end`` hook (also for an aborted run): final pool, selected prompt -> ``run_end``."""
        selected, info = write_pool(run, final_snapshot=True)
        final["selected"] = selected
        run.final.update(
            optimized_instructions=selected.text,  # evaluation/evaluation.py evaluates it
            best_score=selected.full_val_score,
            best_score_split="val" if selected.full_val_score is not None else None,
            extra=info,
        )

    def update_sources(step_info: Dict[str, Any], step: int) -> List[Dict[str, Any]]:
        """The historical (prompt, gradient) pairs TSGD-M generated the new prompt from.

        promptwise: the parent ``pi*``; blockwise: every shortlisted prompt a block was written
        from.  ``gradient_step`` is the iteration (= round) whose ``extra.batch.gradients.optimizer_feedback``
        holds that gradient; a gradient of an earlier iteration is repeated as ``gradient_text``.
        """
        if args.generation == "blockwise":
            pids = sorted({int(pid) for candidate in step_info.get("candidates") or []
                           for pid in candidate.get("block_sources") or []})
        else:
            pids = [] if step_info.get("parent_pid") is None else [int(step_info["parent_pid"])]
        rows = []
        for pid in pids:
            record = pool.get(pid)
            row: Dict[str, Any] = {"pid": pid, "gradient_step": record.gradient_step}
            if record.gradient_step != step:
                row["gradient_text"] = to_serializable(record.gradient_text)
            rows.append(row)
        return rows

    steps_per_epoch = math.ceil(len(data.train_set) / args.batch_size)
    total_steps = steps_per_epoch if args.max_steps is None else min(steps_per_epoch, args.max_steps)
    global_step = 0

    with ExperimentRun(method=METHOD_NAMES[args.optimizer], path=path, start_time=start_time,
                       log_events=log_events_enabled(args)) as run:
        run.before_end = lambda error: write_final_selection(run)
        run.state["prompt"].append(system_prompt.get_value())
        run.start(
            args=serialize_args(args),
            baseline_instructions=to_serializable(data.starting_prompt),
            dataset=dataset.results_fields(),
            models={"evaluation": {"name": args.evaluation_engine, "temperature": args.temperature},
                    "test": {"name": test_engine_name, "temperature": test_temperature}},
            dataset_sizes=data.sizes,
            config={"variant": variant_name(args), "optimizer": args.optimizer,
                    "batched_calls": {"forward": forward_batch, "loss": loss_batch, "backward": backward_batch},
                    "loss": describe_loss(eval_fn_text), "metric": data.metric_config()},
        )

        if do_full_val:
            with run.phase(PHASE_FULL_VALIDATION):
                # the initial prompt is a candidate for the final selection, too
                full_validate(run, [current_pid()], 0)

        for epoch in range(args.max_epochs):
            with tqdm(epoch_batches(train_loader, args.max_steps), total=total_steps, desc=f"Epoch {epoch}",
                      ncols=100, dynamic_ncols=False) as progress:
                for steps, (batch_x, batch_y) in enumerate(progress):
                    step_start = time.time()
                    tokens_before = run.token_snapshot()
                    dataset_indices = batch_dataset_indices(train_loader)
                    run.logger.set_context(phase=PHASE_OPTIMIZE, epoch=epoch, step=steps, round=run.num_rounds)
                    progress.set_postfix(step=f"{steps + 1}/{total_steps}", pool=len(pool))

                    prompt_before = system_prompt.get_value()
                    previous_pid = current_pid()
                    optimizer.zero_grad()

                    # ---- forward pass + textual loss on the training minibatch
                    t0 = time.time()
                    x_vars, y_vars, responses, losses = run_forward_and_loss(
                        model, eval_fn_text, batch_x, batch_y, x_role, y_role, forward_batch, loss_batch)
                    t1 = time.time()
                    total_loss = tg.sum(losses)

                    # ---- backward: textual gradient of the current prompt (the reduce of the batched
                    # backward is traced, so that the per-sample gradients are kept)
                    did_batch = False
                    with trace_gradient_reduce(system_prompt) as trace:
                        if backward_batch:
                            did_batch = run_batch_backward(
                                losses=losses,
                                responses=responses,
                                system_prompt=system_prompt,
                                backward_engine=llm_api_eval,
                                # token meter phases backward_response / backward_prompt / reduce
                                stage_timer=meter_phase,
                            )
                        if not did_batch:
                            with meter_phase(METER_PHASE_BACKWARD):
                                total_loss.backward()  # sequential fallback
                    t2 = time.time()
                    log.info("[step %d] forward+loss %.1fs, backward %.1fs (%d gradient(s), batched backward: %s)",
                             global_step, t1 - t0, t2 - t1, len(system_prompt.gradients), did_batch)

                    # Train-time losses and gradients, persisted in the round's ``extra.batch``.
                    step_outputs = StepOutputs(inputs=list(x_vars), targets=list(y_vars),
                                               responses=list(responses), losses=list(losses))
                    step_gradients = collect_step_gradients(system_prompt, step_outputs, trace)
                    extra: Dict[str, Any] = {
                        "global_step": global_step,
                        # batch.gradients.optimizer_feedback: the gradient text of the current prompt, i.e.
                        # what TSGD-M stores for it (extra.tsgd_m.update_sources tells which one was used)
                        "batch": batch_record(prompt_before, step_outputs, total_loss, step_gradients,
                                              loss_info=sample_loss_info(data, step_outputs),
                                              feedback=optimizer_feedback(optimizer, system_prompt),
                                              dataset_indices=dataset_indices),
                        "did_batch": did_batch,
                    }

                    # ---- optimizer step: the next prompt
                    t3 = time.time()
                    if args.optimizer == "tsgd_m":
                        with meter_phase(METER_PHASE_OPTIMIZER):
                            step_info = dict(optimizer.step())
                        step_info["val_indices"] = list(val_state["indices"])
                        step_info["update_sources"] = update_sources(step_info, global_step)
                        extra["tsgd_m"] = step_info
                        write_minibatch_evaluations(run, prompt_before, global_step)
                        child = step_info["child"]
                        log.info("[step %d] TSGD-M: pool=%d shortlist=%s parent=%s -> child=%s (new=%s)",
                                 global_step, step_info["pool_size"], [row["pid"] for row in step_info["shortlist"]],
                                 step_info["parent_pid"], child["pid"], child["is_new"])
                    else:
                        with meter_phase(METER_PHASE_OPTIMIZER):
                            optimizer.step()
                        pool.add(system_prompt.get_value(), parent_id=previous_pid, step=global_step + 1)
                    t4 = time.time()
                    log.info("[step %d] optimizer %.1fs", global_step, t4 - t3)
                    log.debug("updated prompt:\n%s", system_prompt.get_value())
                    global_step += 1

                    # The new prompt is the round's candidate; it has a score when it is validated now.
                    record: Dict[str, Any] = {
                        "instructions": [to_serializable(system_prompt.get_value())],
                        "score": None, "best_score_so_far": None,
                        "eval_type": None, "eval_split": None, "eval_size": None,
                        "extra": extra,
                    }

                    # ---- model selection data: full validation every N iterations
                    if do_full_val and args.full_val_every > 0 and global_step % args.full_val_every == 0:
                        with run.phase(PHASE_FULL_VALIDATION):
                            entries = full_validate(run, full_val_targets(), global_step, round_index=run.num_rounds)
                        extra["full_validation"] = entries
                        child_pid = current_pid()
                        child_entry = next((entry for entry in entries if entry["pid"] == child_pid), None)
                        if child_entry is not None:
                            record.update(score=child_entry["score"], eval_type="full_eval", eval_split="val",
                                          eval_size=child_entry["n_val"])
                    record["best_score_so_far"] = best_full_val_score()

                    run.state["prompt"].append(system_prompt.get_value())
                    extra["prompt_after"] = to_serializable(system_prompt.get_value())
                    extra["pool_size"] = len(pool)
                    extra["timings"] = {
                        "forward_loss": round(t1 - t0, 3),
                        "backward": round(t2 - t1, 3),
                        "optimizer": round(t4 - t3, 3),
                    }
                    step_seconds = time.time() - step_start
                    extra["step_seconds"] = step_seconds
                    # The token usage of the iteration (its full validation included) and the running total.
                    tokens = run.round_tokens(tokens_before)
                    if tokens is not None:
                        extra[ROUND_TOKENS_KEY] = tokens
                        log.info("[step %d] %s", global_step - 1, describe_round_tokens(tokens, run.token_meter))
                    run.log_round(**record)  # streamed to the run log, so it survives a crash
                    progress.set_postfix(step=f"{steps + 1}/{total_steps}", pool=len(pool), sec=f"{step_seconds:.1f}")

                    if "full_validation" in extra or (
                            args.checkpoint_every > 0 and global_step % args.checkpoint_every == 0):
                        write_pool(run, final_snapshot=False)
            if args.max_steps is not None and steps_per_epoch > args.max_steps:
                log.info("epoch %d stopped after %d of %d steps (--max_steps)", epoch, args.max_steps, steps_per_epoch)

        run.logger.clear_context()
        if do_full_val:
            with run.phase(PHASE_FULL_VALIDATION):
                full_validate(run, full_val_targets(), global_step)
        run.finish()  # writes the final pool and the selected prompt (write_final_selection)

    selected = final["selected"]
    log.info("pool size: %d prompt(s) after %d iteration(s)", len(pool), global_step)
    log.info("selected prompt: #%d (%s); full-val=%s; running mean=%s",
             selected.pid, args.final_selection, selected.full_val_score, selected.mean_score)
    log_run_summary(run, selected.text)


if __name__ == "__main__":
    main()

