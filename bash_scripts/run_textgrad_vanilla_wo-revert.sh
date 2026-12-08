#!/usr/bin/env bash
# Run from the project root so that relative paths (experiment_py/, datasets/,
# experiment_results/, .env) resolve regardless of the current directory.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
# Output-directory layout shared by every runner (RESULTS_ROOT, run_output_dir, ...).
if ! source bash_scripts/common_paths.sh; then
  echo "[run] aborting: bash_scripts/common_paths.sh could not be loaded (Windows CRLF line endings? sed -i 's/\r\$//' bash_scripts/*.sh)" >&2
  exit 1
fi

# Vanilla TextGrad WITHOUT validation revert (wo-revert) on Med-EASi / MIMIC-CXR / MIMIC-III.
# Single engine: --evaluation_engine runs the task model, the loss, the backward
# pass and the optimizer.
#
# Usage:
#   bash bash_scripts/run_textgrad_vanilla_wo-revert.sh [<dataset>]
#     <dataset>: med-easi (default) | mimic-cxr | mimic-iii
#   e.g. bash bash_scripts/run_textgrad_vanilla_wo-revert.sh mimic-cxr
# Without an argument the usage and the available datasets are printed to stderr
# and the default med-easi is run; an unknown dataset prints them as well and
# exits with status 1. The other settings (ENGINE / TEMPERATURE / BATCH_SIZES /
# SEEDS) are set below.
#
# experiment_py/textgrad_vanilla_wo-revert.py serves every dataset; DATASET below
# (= the first argument) is passed as --dataset and selects the task (= <task> below).
# The variant is always *_baseline (vanilla TextGrad's textual difference loss); see
# run_textgrad_smooth_wo-revert.sh for the datasets and their splits:
#   med-easi  -> Med-EASi_baseline
#   mimic-cxr -> mimic_cxr_baseline
#   mimic-iii -> mimic_iii_baseline  (add --region <region> to the python call below
#                                     to run mimic_iii_<region>_baseline instead)
#
# Each run writes its run log <output>.jsonl (same format as the DSPy experiments, see
# result_logging.py), streamed live. One JSON object per line with a "type":
#   run_start (dataset / task / region, args, models, starting prompt) /
#   round (new prompt as "instructions"; the whole training step in "extra.batch": prompt,
#          dataset_indices, inputs, references, responses, losses, metric_scores, total_loss,
#          gradients; then prompt_after and the timings) /
#   run_end (status finished/aborted, optimized_instructions = the last prompt).
#   No event log by default; only with --log_events all TextGrad's internal log of every LLM
#   call goes to <output>_events.jsonl next to it ("event" lines with their "round").
#   Rounds only:  jq -c 'select(.type == "round")' <file>
#   Step batches: jq -c 'select(.type == "round") | .extra.batch' <file>
#   Summary:      python result_logging.py <file> [--rounds]
# By default <output> = <--output_dir>/results_<task>_<engine>_epoch-<E>_batch-<B>_without_eval.jsonl
# Override with --output <full path>.
#
# Shared CLI flags (identical to experiment_py/dspy_miprov2.py):
#   --output / --output_dir / --log_events / --env_file
#   --cache_dir / --disable_cache          (on-disk LM cache)
#   --max_train_samples / --max_val_samples / --max_test_samples / --max_steps
#   --verbose                              (also print losses / gradients / prompts in full;
#                                           they are always in the run log)
#
# TEMPERATURE below is passed as --temperature (script default: 0.5, matching
# the DSPy experiments). It is handed to tg.get_engine, so it applies to the
# forward pass, the backward engine, the optimizer and the evaluation calls.
# Cache entries are keyed per temperature.
#
# BATCH_SIZES and SEEDS below define the runs: every batch size in BATCH_SIZES
# (outer loop, passed as --batch_size) is run once per seed in SEEDS (inner loop,
# passed as --seed; it fixes how the training set is shuffled into mini-batches).
# Output directory (layout shared by every runner, see bash_scripts/common_paths.sh):
# each run (batch size, seed) writes to its own directory, passed as --output_dir:
#   experiment_results/<DATASET>/<MODEL>/temperature-<TEMPERATURE>/batch-<BATCH>_seed-<SEED>/<METHOD>
# with METHOD below (= run_start.method), next to the runs of the other methods with the
# same dataset, model, temperature, batch size and seed. <MODEL> is the model behind
# ENGINE, e.g. async-litellm-vllm-qwen3:32B -> qwen3_32B.
#
# When ENGINE contains "litellm", bash_scripts/check_litellm.sh first checks once
# that LiteLLM is reachable (the script stops otherwise) and LITELLM_PREFLIGHT=strict
# makes the engines abort as soon as LiteLLM cannot be reached; other engines skip
# both, as the DSPy runners do for PROVIDER != litellm.
#
# Vanilla TextGrad WITH validation revert has its own runners (same dataset argument):
#   bash bash_scripts/run_textgrad_vanilla_w-revert-metric.sh [<dataset>]   (automatic metrics)
#   bash bash_scripts/run_textgrad_vanilla_w-revert-judge.sh [<dataset>]    (LLM-as-a-judge)


# Datasets accepted by --dataset. Keep in sync with DATASET_NAMES in
# experiment_py/datasets_common.py and with print_usage below.
AVAILABLE_DATASETS=(med-easi mimic-cxr mimic-iii)

DATASET="${1:-med-easi}"
ENGINE="async-litellm-vllm-qwen3:32B"
TEMPERATURE=0.5
# Automatic evaluation metrics (--metric, experiment_py/metrics_common.py):
#   new = dataset-specific metrics: med-easi uses SARI; mimic-cxr averages ROUGE (itself the mean of ROUGE-1/2/L),
#         F1-RadGraph, and F1-CheXbert; mimic-iii averages ROUGE and F1-RadGraph. Run log names end in _metric-new.
#   old = the original mean of BLEU-1..4 and ROUGE-1/2/L (run log names are unchanged).
#   For wo-revert, this metric is recorded only in each round's metric_scores, not used for optimization.
# METRIC_DEVICE: device for the F1-RadGraph / F1-CheXbert models used by new (cpu / cuda / cuda:N / auto).
# Both can be overridden via environment variables (e.g. METRIC=old METRIC_DEVICE=cuda:1 bash <this-script> mimic-cxr).
METRIC="${METRIC:-new}"
METRIC_DEVICE="${METRIC_DEVICE:-cpu}"
BATCH_SIZES=(128 64 32 16 8 4 2)
SEEDS=(42)
# Method directory (= run_start.method) and root of the output layout (see above).
METHOD="textgrad_vanilla_wo-revert"
OUTPUT_ROOT="${RESULTS_ROOT}"
# Token budget (matched compute, see bash_scripts/common_paths.sh): TOKEN_BUDGET_FROM=<budget file>
# or TOKEN_BUDGET_FROM=auto (the budget of the Smooth-TextGrad run with the same dataset / model /
# temperature / batch size / seed) in the environment limits every run to a number of input tokens
# (--token_budget_from); such runs write to ${METHOD}_token-budget. Without it nothing changes.
# To let the runs use the whole budget, raise --max_epochs below.

# Usage and the available datasets (printed to stderr).
print_usage() {
  cat >&2 <<'EOF'
Usage: bash bash_scripts/run_textgrad_vanilla_wo-revert.sh [<dataset>]
Available datasets (passed as --dataset; default: med-easi):
  med-easi   -> Med-EASi_baseline
  mimic-cxr  -> mimic_cxr_baseline
  mimic-iii  -> mimic_iii_baseline
e.g. bash bash_scripts/run_textgrad_vanilla_wo-revert.sh mimic-cxr
ENGINE / TEMPERATURE / BATCH_SIZES / SEEDS are set in the script.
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
  if [[ "${DATASET}" == "${CANDIDATE}" ]]; then DATASET_OK=1; fi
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

# If LiteLLM is down, each request is retried up to 5 times for up to 60 seconds per retry,
# and the entire sweep can finish with empty strings written to the results.
# Only if the engine name contains litellm (equivalent to PROVIDER=litellm in the DSPy runners),
# check connectivity once before starting the experiment and abort if the check fails.
# Use the check_litellm.sh exit code to distinguish causes: 1 = LiteLLM is unreachable;
# any other nonzero code = the script itself failed (e.g. CRLF syntax errors return 2).
# Don't misreport a script failure as "LiteLLM is unreachable."
if [[ "${ENGINE}" == *litellm* ]]; then
  CHECK_RC=0
  bash bash_scripts/check_litellm.sh || CHECK_RC=$?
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
  # Have the engine check /models each time too, and raise an exception immediately if it is unreachable.
  export LITELLM_PREFLIGHT=strict
fi

for BATCH in "${BATCH_SIZES[@]}"; do
  for SEED in "${SEEDS[@]}"; do
    RUN_DIR="$(run_output_dir "${OUTPUT_ROOT}" "${DATASET}" "${ENGINE}" "${TEMPERATURE}" "${BATCH}" "${SEED}" "$(token_budget_method "${METHOD}")")" || exit 1
    token_budget_args "${DATASET}" "${ENGINE}" "${TEMPERATURE}" "${BATCH}" "${SEED}" "${METRIC}" || exit 1
    python experiment_py/textgrad_vanilla_wo-revert.py \
      --dataset "${DATASET}" \
      --metric "${METRIC}" \
      --metric_device "${METRIC_DEVICE}" \
      --evaluation_engine "${ENGINE}" \
      --batch_size "${BATCH}" \
      --seed "${SEED}" \
      --temperature "${TEMPERATURE}" \
      --max_epochs 1 \
      --output_dir "${RUN_DIR}" \
      ${TOKEN_BUDGET_ARGS[@]+"${TOKEN_BUDGET_ARGS[@]}"}
  done
done
# This experiment does not evaluate the test split; it only records its size in run_start.dataset_sizes.test.
# Final evaluation: python evaluation/evaluation.py --run_log <run log .jsonl> (evaluates run_end.optimized_instructions on the first run_start.dataset_sizes.test examples from the test split, defaults to the LLM and temperature in run_start.models, and writes <stem>_res.jsonl under evaluation/results/). For multiple logs: bash evaluation/run_final_evaluation.sh <run log>...
