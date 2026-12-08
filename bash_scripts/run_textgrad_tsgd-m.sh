#!/usr/bin/env bash
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
# Load the shared output directory layout for all runners (RESULTS_ROOT, run_output_dir, etc.).
if ! source bash_scripts/common_paths.sh; then
  echo "[run] aborting: bash_scripts/common_paths.sh could not be loaded (Windows CRLF line endings? sed -i 's/\r\$//' bash_scripts/*.sh)" >&2
  exit 1
fi
# TextGrad TSGD-M (textual SGD with sampling-based momentum) on Med-EASi / MIMIC-CXR / MIMIC-III.
#
# Usage:
#   bash bash_scripts/run_textgrad_tsgd-m.sh [<dataset>]
#     <dataset>: med-easi (default) | mimic-cxr | mimic-iii
#   e.g. bash bash_scripts/run_textgrad_tsgd-m.sh mimic-cxr
# With no argument, print usage and available datasets to stderr and run the default, med-easi.
# For an unknown dataset, print the same information and exit with code 1.
# Pass the dataset as --dataset; it determines <task> (the variant is always *_TSGD-M):
#   med-easi  -> Med-EASi_TSGD-M
#   mimic-cxr -> mimic_cxr_TSGD-M
#   mimic-iii -> mimic_iii_TSGD-M (adding --region <region> to the Python command below gives
#                                  mimic_iii_<region>_TSGD-M)
# Smoke test on a small dataset: bash bash_scripts_smoke/run_textgrad_tsgd-m_smoke.sh [<dataset>]
#
# Output: run log <output>.jsonl (same format as DSPy runners; see result_logging.py).
#       Each row's "type": run_start / eval (full validation score) / round (new prompt and full validation score;
#       extra.batch contains the full training step: prompt / dataset_indices / inputs / references / responses /
#       losses / metric_scores / total_loss / gradients; extra contains TSGD-M details) /
#       candidates (prompt pool snapshots without text every --checkpoint_every steps,
#       then a final version with text) / run_end (optimized_instructions = the selected prompt).
#       No event log is written by default. Only with --log_events all are TextGrad's internal logs
#       (event rows, each with a round) written to the adjacent <output>_events.jsonl file.
#       Read only round rows: jq -c 'select(.type == "round")' <file>
#       View each step's batch: jq -c 'select(.type == "round") | .extra.batch' <file>
#       Summarize: python result_logging.py <file> [--rounds]
# Output directory (shared layout; see bash_scripts/common_paths.sh): for each (BATCH, SEED), pass
#       experiment_results/<DATASET>/<MODEL>/temperature-<TEMPERATURE>/batch-<BATCH>_seed-<SEED>/<METHOD>
#       as --output_dir. Results sit alongside results from other methods (TextGrad variants and DSPy)
#       for the same dataset, model, temperature, batch size, and seed. <MODEL> is the model name from ENGINE
#       (e.g. async-litellm-vllm-qwen3:32B -> qwen3_32B), and <METHOD> is METHOD below (= run_start.method).
#       The file name distinguishes TSGD-M variants (promptwise / blockwise, k, a) and seeds.
# --verbose also prints the full gradients and prompts to the console (the run log always keeps them).
# Only if ENGINE contains litellm (equivalent to PROVIDER=litellm in the DSPy runners),
# check LiteLLM connectivity once with bash_scripts/check_litellm.sh before starting.
# LITELLM_PREFLIGHT=strict makes the engine fail immediately if it cannot reach LiteLLM either.


# Datasets accepted by --dataset. Keep in sync with DATASET_NAMES in
# experiment_py/datasets_common.py and with print_usage below.
AVAILABLE_DATASETS=(med-easi mimic-cxr mimic-iii)

DATASET="${1:-med-easi}"
# TextGrad engine name (not the DSPy MODEL name such as openai/medgemma-27b-text-it).
ENGINE="async-litellm-vllm-qwen3:32B"
#ENGINE="async-litellm-vllm-medgemma-27b-text-it"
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
SEEDS=(43 44)
# Method directory (= run_start.method) and output layout root (see the output directory above).
# When switching to --optimizer tgd / tgd_momentum, also set METHOD to textgrad_vanilla_wo-revert_full-val-selection /
# textgrad_momentum_full-val-selection, respectively (see METHOD_NAMES in experiment_py/textgrad_tsgd-m.py).
METHOD="textgrad_tsgd-m"
OUTPUT_ROOT="${RESULTS_ROOT}"

# Usage and the available datasets (printed to stderr).
print_usage() {
  cat >&2 <<'EOF'
Usage: bash bash_scripts/run_textgrad_tsgd-m.sh [<dataset>]
Available datasets (passed as --dataset; default: med-easi):
  med-easi   -> Med-EASi_TSGD-M
  mimic-cxr  -> mimic_cxr_TSGD-M
  mimic-iii  -> mimic_iii_TSGD-M
e.g. bash bash_scripts/run_textgrad_tsgd-m.sh mimic-cxr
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
# An empty ENGINE would silently skip the LiteLLM check below and only fail later in run_output_dir.
if [[ -z "${ENGINE}" ]]; then
  echo "[run] ENGINE is empty: set it in this script to a TextGrad engine name, e.g." \
       "ENGINE=\"async-litellm-vllm-medgemma-27b-text-it\" (MODEL is not used by this runner)" >&2
  exit 1
fi

# If LiteLLM is down, each request is retried up to 5 times for up to 60 seconds per retry,
# and the entire sweep can finish with empty strings written to the results.
# Use the check_litellm.sh exit code to distinguish causes: 1 = LiteLLM is unreachable;
# any other nonzero code = the script itself failed (e.g. CRLF syntax errors return 2).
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
    # Token budget (see bash_scripts/common_paths.sh): TOKEN_BUDGET_FROM=<budget file> | auto (the
    # Smooth-TextGrad run with the same dataset / model / temperature / batch size / seed) in the
    # environment adds --token_budget_from and writes to ${METHOD}_token-budget. Every request is
    # charged (TSGD-M's minibatch and full validations included); a stopped run still makes its
    # final selection (--final_selection). To use the whole budget, raise --max_epochs.
    token_budget_args "${DATASET}" "${ENGINE}" "${TEMPERATURE}" "${BATCH}" "${SEED}" "${METRIC}" || exit 1
    python experiment_py/textgrad_tsgd-m.py \
      --dataset "${DATASET}" \
      --metric "${METRIC}" \
      --metric_device "${METRIC_DEVICE}" \
      --evaluation_engine "${ENGINE}" \
      --batch_size "${BATCH}" \
      --max_epochs 1 \
      --generation promptwise \
      --momentum_k 5 \
      --val_minibatch_size 64 \
      --temperature "${TEMPERATURE}" \
      --seed "${SEED}" \
      --output_dir "${RUN_DIR}" \
      ${TOKEN_BUDGET_ARGS[@]+"${TOKEN_BUDGET_ARGS[@]}"}
  done
done
# Baselines: --optimizer tgd / --optimizer tgd_momentum --momentum_k 5 (also update METHOD; see the settings above).
# Ablations: --selection gumbel_max|argmax, --val_estimator single, --val_scope full, --exploit gumbel_max
# This experiment does not evaluate the test split; it only records its size in run_start.dataset_sizes.test.
# Final evaluation: python evaluation/evaluation.py --run_log <run log .jsonl> (evaluates run_end.optimized_instructions on the first run_start.dataset_sizes.test examples from the test split, defaults to the LLM and temperature in run_start.models, and writes <stem>_res.jsonl under evaluation/results/). For multiple logs: bash evaluation/run_final_evaluation.sh <run log>...
