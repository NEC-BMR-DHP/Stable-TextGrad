#!/usr/bin/env bash
# Run from the project root so that relative paths (experiment_py/, datasets/,
# experiment_results/, logs/, .env) resolve regardless of the current directory.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
# Output-directory layout shared by every runner (RESULTS_ROOT, run_output_dir, ...).
if ! source bash_scripts/common_paths.sh; then
  echo "[run] aborting: bash_scripts/common_paths.sh could not be loaded (Windows CRLF line endings? sed -i 's/\r\$//' bash_scripts/*.sh)" >&2
  exit 1
fi

# DSPy GEPA prompt optimization on Med-EASi / MIMIC-CXR / MIMIC-III.
#
# Usage:
#   bash bash_scripts/run_dspy_gepa.sh [<dataset>]
#     <dataset>: med-easi (default) | mimic-cxr | mimic-iii
#   e.g. bash bash_scripts/run_dspy_gepa.sh mimic-cxr
# Without an argument the usage and the available datasets are printed to stderr
# and the default med-easi is run; an unknown dataset prints them as well and
# exits with status 1. The other settings (PROVIDER / MODEL / TEMPERATURE /
# BATCH_SIZES / SEEDS) are set below.
# Run on the remote server with the project's DSPy environment activated.
# Follow the README installation steps if the dependencies are not installed.
# The pinned upstream DSPy package declares the compatible GEPA dependency.
# First check the pipeline with:
#   bash bash_scripts_smoke/run_dspy_gepa_smoke.sh [<dataset>]
#
# experiment_py/dspy_gepa.py serves every dataset; DATASET below (= the first
# argument) is passed as --dataset and selects the task (= <task> below). The
# splits and starting prompts are those of the TextGrad experiments (see
# experiment_py/datasets_common.py and experiment_py/dspy_common.py):
#   med-easi  -> Med-EASi
#       Simplify a text written by a medical professional (Med-EASi).
#   mimic-cxr -> mimic_cxr
#       MIMIC-CXR (RadSum23) findings -> impression summarization. The dataset is
#       built from datasets/mimic_cxr/mimic_cxr_sectioned.csv: the first 1400 rows
#       that have both sections, split 1000/200/200 train/val/test.
#   mimic-iii -> mimic_iii
#       MIMIC-III (RadSum23) findings -> impression summarization. The dataset is
#       built from datasets/mimic_iii/MR_abdomen/MR_abdomen_test.csv: the first
#       1061 rows that have both sections, split 700/161/200 train/val/test.
#       The region defaults to MR_abdomen; add --region <region> (e.g. --region
#       CT_chest) to the python call below to run the mimic_iii_<region> task
#       instead. NOTE: as in TextGrad, every region is split out of
#       <region>_test.csv, so a region with too few rows there fails to load.
# The reflection feedback of the metric is worded for the dataset (simplification
# for Med-EASi, unchanged; impression for MIMIC-CXR / MIMIC-III).
# Override the starting prompt with --baseline_instructions "..." in the python call
# (pass "" to keep the signature's instructions).
#
# GEPA evolves instructions only (no MIPROv2 demo/candidate/trial flags).
# Specify exactly ONE budget: --auto light|medium|heavy, --max_full_evals N,
# or --max_metric_calls N. These count optimization example evaluations,
# not reflection requests.
# The last optimizer iteration may exceed the requested metric-call budget.
# BATCH below is passed as --reflection_minibatch_size: the number of training
# examples shown to the reflection LM per iteration (not the val-set size).
# When the reflection prompt exceeds the reflection LM's context window (e.g. 100
# examples with qwen3:32B on vLLM, --max-model-len 32768), only the first examples
# of the (shuffled) minibatch are shown instead of skipping the iteration; the whole
# minibatch is still evaluated. extra.reflection of the candidates / run_end lines
# records how many examples every proposal used (ContextFittingProposer in
# experiment_py/dspy_gepa.py).
#
# Reflection uses the task LM by default. To use a stronger reflection model,
# add these flags to the python call below (credentials still come from .env):
#   --reflection_provider ngs --reflection_model azure/claude-v4.5sonnet \
#   --reflection_temperature 1.0 --reflection_max_tokens 8192
#
# Each run writes its run log into its --output_dir (see the output directory below)
#   results_<task>_<model>_gepa_<budget>_batch-<BATCH>.jsonl
# (same format as the TextGrad experiments, see result_logging.py),
# streamed live, one JSON object per line with a "type": run_start (dataset / task /
# region, args, task + reflection models) / round (every optimizer evaluation, including
# the seed validation and the minibatches: instructions, score, best_score_so_far,
# eval_type, eval_split; in "extra.batch" the evaluated examples, one list entry per
# example: prompt, rendered_prompt, split, dataset_indices, inputs, references, responses,
# reasonings, metric_scores, feedbacks (what the reflection LM reads), mean_metric_score) /
# candidates (accepted candidates with parent indices and validation scores, proposed
# instructions, gepa_stats) / run_end (optimized_instructions, best_score = best
# validation score).
# The test split is not evaluated here (its size is only recorded in run_start.dataset_sizes.test);
# evaluate the run log with evaluation/evaluation.py afterwards (see the end of this file).
# Scores are on the original metric's 0..1 scale, not percentages.
# --log_events all also writes every LM call (task + reflection) as an "event" line to the
# event log <output>_events.jsonl next to it (the calls of a round's evaluation carry its "round").
# Round batches: jq -c 'select(.type == "round") | .extra.batch' <file>
# Summary:       python result_logging.py <file> [--rounds]
# LM cache: ./logs/cache_dspy (override with DSPY_CACHEDIR or --cache_dir,
# disable for both task and reflection LMs with --disable_cache).
# --gepa_log_dir optionally enables native checkpoints; reusing it resumes a
# run. Leave it unset for independent experiments. The run log covers the current run.
# --save_program optionally saves the optimized DSPy program as JSON.
#
# TEMPERATURE below is passed as --temperature: the task-model sampling temperature
# (script default: 0.5). Reflection inherits it unless --reflection_temperature is
# specified. The result file names do not contain the temperature, so it is part of
# the output directory (temperature-<TEMPERATURE>, see below) instead.
#
# BATCH_SIZES and SEEDS below define the runs: every batch size in BATCH_SIZES
# (outer loop, passed as --reflection_minibatch_size) is run once per seed in SEEDS
# (inner loop, passed as --seed). The seed fixes random / NumPy and GEPA's own
# sampling (minibatches, candidate selection); it does not seed the LLM sampling.
# Each run writes to its own output directory (batch-<BATCH>_seed-<SEED>, see below;
# the result file names do not contain the seed).
# NOTE: the LM cache is keyed on the request (prompt, model, sampling settings), not
# on the seed, so identical LLM calls across seeds reuse the cached answer. Add
# --cache_dir "./logs/cache_dspy/seed-${SEED}" (or --disable_cache) to the python
# call if the seeds must not share the cache.
#
# Output directory (layout shared by every runner, see bash_scripts/common_paths.sh):
# each run (batch size, seed) writes to its own directory, passed as --output_dir:
#   experiment_results/<DATASET>/<MODEL>/temperature-<TEMPERATURE>/batch-<BATCH>_seed-<SEED>/<METHOD>
# with METHOD below (= run_start.method), next to the runs of the other methods (TextGrad,
# the other DSPy optimizers) with the same dataset, model, temperature, batch size and
# seed. <MODEL> is MODEL without its provider prefix (model_dir_name in common_paths.sh),
# e.g. openai/medgemma-27b-text-it -> medgemma-27b-text-it, the same directory as the
# TextGrad engine async-litellm-vllm-medgemma-27b-text-it.
# NOTE: <BATCH> is --reflection_minibatch_size here (training examples shown to the
# reflection LM per iteration), the closest counterpart of TextGrad's training minibatch.
#
# With PROVIDER=litellm, bash_scripts/check_litellm.sh first checks once that LiteLLM
# is reachable (the script stops otherwise, and also when check_litellm.sh itself
# fails, e.g. because it was saved with Windows CRLF line endings). Other providers /
# models, e.g.:
#   PROVIDER="ngs"     MODEL="azure/claude-v4.5sonnet"
#   PROVIDER="litellm" MODEL="openai/qwen3:32B"
#   PROVIDER="ollama"  MODEL="ollama_chat/qwen3:32B"
#
# Other DSPy runners (same arguments and output layout):
#   bash bash_scripts/run_dspy_copro.sh [<dataset>]
#   bash bash_scripts/run_dspy_miprov2.sh [<dataset>]


# Datasets accepted by --dataset. Keep in sync with DATASET_NAMES in
# experiment_py/datasets_common.py and with print_usage below.
AVAILABLE_DATASETS=(med-easi mimic-cxr mimic-iii)

DATASET="${1:-med-easi}"
PROVIDER="litellm"
MODEL="openai/qwen3:32B"
#MODEL="openai/medgemma-27b-text-it"
TEMPERATURE=0.1
# Automatic evaluation metrics (--metric, experiment_py/metrics_common.py):
#   new = dataset-specific metrics: med-easi uses SARI; mimic-cxr averages ROUGE (itself the mean of ROUGE-1/2/L),
#         F1-RadGraph, and F1-CheXbert; mimic-iii averages ROUGE and F1-RadGraph. Run log names end in _metric-new.
#   old = the original mean of BLEU-1..4 and ROUGE-1/2/L (run log names are unchanged).
# METRIC_DEVICE: device for the F1-RadGraph / F1-CheXbert models used by new (cpu / cuda / cuda:N / auto).
# Both can be overridden via environment variables (e.g. METRIC=old METRIC_DEVICE=cuda:1 bash <this-script> mimic-cxr).
METRIC="${METRIC:-new}"
METRIC_DEVICE="${METRIC_DEVICE:-cpu}"
BATCH_SIZES=(100)
SEEDS=(44)
# Method directory (= run_start.method) and root of the output layout (see above).
METHOD="dspy_gepa"
OUTPUT_ROOT="${RESULTS_ROOT}"

# Usage and the available datasets (printed to stderr).
print_usage() {
  cat >&2 <<'EOF'
Usage: bash bash_scripts/run_dspy_gepa.sh [<dataset>]
Available datasets (passed as --dataset; default: med-easi):
  med-easi   -> Med-EASi
  mimic-cxr  -> mimic_cxr
  mimic-iii  -> mimic_iii
e.g. bash bash_scripts/run_dspy_gepa.sh mimic-cxr
PROVIDER / MODEL / TEMPERATURE / BATCH_SIZES / SEEDS are set in the script.
METRIC (new | old; default: new) / METRIC_DEVICE (default: cpu) can also be set in the environment, e.g. METRIC=old.
EOF
}

# At most one argument, which must be one of AVAILABLE_DATASETS. Without an
# argument the available datasets are shown and the default med-easi is run.
if [[ $# -gt 1 ]]; then
  echo "[run] expected at most one dataset, got $#: $*" >&2
  print_usage
  exit 1
fi
DATASET_OK=0
for CANDIDATE in "${AVAILABLE_DATASETS[@]}"; do
  [[ "${DATASET}" == "${CANDIDATE}" ]] && DATASET_OK=1
done
if [[ ${DATASET_OK} -eq 0 ]]; then
  echo "[run] unknown dataset: '${DATASET}'" >&2
  print_usage
  exit 1
fi
if [[ $# -eq 0 ]]; then
  echo "[run] no dataset given, running the default: ${DATASET}" >&2
  print_usage
fi

# If LiteLLM is down, each request fails after --max_retries retries,
# and the sweep continues with those failures scored as empty responses.
# Check connectivity once before starting the experiment and abort if the check fails (PROVIDER=litellm only).
# Use the check_litellm.sh exit code to distinguish causes: 1 = LiteLLM is unreachable;
# any other nonzero code = the script itself failed (e.g. CRLF syntax errors return 2).
# Don't misreport a script failure as "LiteLLM is unreachable."
if [[ "${PROVIDER}" == "litellm" ]]; then
  bash bash_scripts/check_litellm.sh
  CHECK_RC=$?
  if [[ ${CHECK_RC} -eq 1 ]]; then
    echo "[run] aborting: LiteLLM is unreachable (see the diagnostics above)." >&2
    exit 1
  elif [[ ${CHECK_RC} -ne 0 ]]; then
    echo "[run] aborting: bash_scripts/check_litellm.sh itself failed (exit code ${CHECK_RC}), so LiteLLM was NOT checked." >&2
    if grep -q $'\r' bash_scripts/check_litellm.sh 2>/dev/null; then
      echo "[run] it has Windows (CRLF) line endings. Convert them to LF with:" >&2
      echo "        sed -i 's/\r\$//' bash_scripts/*.sh" >&2
    fi
    exit 1
  fi
fi

# Token budget (see bash_scripts/common_paths.sh): TOKEN_BUDGET_FROM=<budget file> | auto in the
# environment limits every run to a number of input tokens (--token_budget_from); with auto,
# TOKEN_BUDGET_BATCH (required: BATCH is --reflection_minibatch_size here) selects the batch size of
# the Smooth-TextGrad run (same dataset / model / temperature / seed) whose budget the runs get.
# Such runs write to ${METHOD}_token-budget[-from-batch-<TOKEN_BUDGET_BATCH>]; the test evaluation
# is not charged. GEPA's own budget (--auto below) still applies: to let GEPA use the whole token
# budget, raise it (e.g. --max_metric_calls instead of --auto).
require_token_budget_batch run_dspy_gepa.sh || exit 1

for BATCH in "${BATCH_SIZES[@]}"; do
  for SEED in "${SEEDS[@]}"; do
    RUN_DIR="$(run_output_dir "${OUTPUT_ROOT}" "${DATASET}" "${MODEL}" "${TEMPERATURE}" "${BATCH}" "${SEED}" "$(token_budget_method "${METHOD}")")" || exit 1
    token_budget_args "${DATASET}" "${MODEL}" "${TEMPERATURE}" "${BATCH}" "${SEED}" "${METRIC}" || exit 1
    python experiment_py/dspy_gepa.py \
      --dataset "${DATASET}" \
      --metric "${METRIC}" \
      --metric_device "${METRIC_DEVICE}" \
      --provider "${PROVIDER}" \
      --model "${MODEL}" \
      --temperature "${TEMPERATURE}" \
      --max_tokens 4096 \
      --max_retries 3 \
      --adapter chat \
      --auto medium \
      --reflection_minibatch_size "${BATCH}" \
      --candidate_selection_strategy pareto \
      --num_threads 8 \
      --seed "${SEED}" \
      --output_dir "${RUN_DIR}" \
      ${TOKEN_BUDGET_ARGS[@]+"${TOKEN_BUDGET_ARGS[@]}"}
  done
done
# This experiment does not evaluate the test split; it only records its size in run_start.dataset_sizes.test.
# Final evaluation: python evaluation/evaluation.py --run_log <run log .jsonl> (evaluates run_end.optimized_instructions on the first run_start.dataset_sizes.test examples from the test split, defaults to the LLM and temperature in run_start.models, and writes <stem>_res.jsonl under evaluation/results/). For multiple logs: bash evaluation/run_final_evaluation.sh <run log>...
