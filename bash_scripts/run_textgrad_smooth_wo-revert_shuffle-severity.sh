#!/usr/bin/env bash
# Run from the project root so that relative paths (experiment_py/, datasets/,
# experiment_results/, .env) resolve regardless of the current directory.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
# Output-directory layout shared by every runner (RESULTS_ROOT, run_output_dir, ...).
if ! source bash_scripts/common_paths.sh; then
  echo "[run] aborting: bash_scripts/common_paths.sh could not be loaded (Windows CRLF line endings? sed -i 's/\r\$//' bash_scripts/*.sh)" >&2
  exit 1
fi

# Smooth-TextGrad ablation with SHUFFLED severity tags (shuffle-severity), WITHOUT
# validation revert (wo-revert), on Med-EASi / MIMIC-CXR / MIMIC-III.
# Single engine: --evaluation_engine runs the task model, the loss, the backward
# pass and the optimizer (it must be an async-* engine: only the batched backward
# shuffles the tags).
#
# The full method (run_textgrad_smooth_wo-revert.sh), except that every severity tag
# [MAJOR] / [MINOR] / [INSIGNIFICANT] the backward LLM writes is replaced by a random
# one, drawn independently for every tag (the rest of the feedback is unchanged):
#   p = random()
#   MAJOR if p < MAJOR_FRAC, else MINOR if p < MAJOR_FRAC + MINOR_FRAC, else INSIGNIFICANT
# so the tags keep the given distribution but no longer say how severe the problem is.
# Both feedback stages are shuffled, each with its own distribution (set below):
#   RESPONSE_*_FRAC  stage B, loss -> response (this feedback is also what stage C addresses)
#   PROMPT_*_FRAC    stage C, response -> system prompt (the feedback the reduce summarizes
#                    for the optimizer; the reduced summary is not shuffled again)
# P([INSIGNIFICANT]) = 1 - MAJOR_FRAC - MINOR_FRAC. The tags are drawn with their own
# generator (--shuffle_seed, default: --seed), so the mini-batches are those of the full
# method with the same seed.
#
# Usage:
#   bash bash_scripts/run_textgrad_smooth_wo-revert_shuffle-severity.sh [<dataset>]
#     <dataset>: med-easi (default) | mimic-cxr | mimic-iii
#   e.g. bash bash_scripts/run_textgrad_smooth_wo-revert_shuffle-severity.sh mimic-cxr
# Without an argument the usage and the available datasets are printed to stderr
# and the default med-easi is run; an unknown dataset prints them as well and
# exits with status 1. The other settings (ENGINE / TEMPERATURE / BATCH_SIZES /
# SEEDS / the fractions) are set below.
#
# experiment_py/textgrad_smooth_wo-revert_shuffle-severity.py serves every dataset;
# DATASET below (= the first argument) is passed as --dataset and selects the task
# (= <task> below). As in run_textgrad_smooth_wo-revert.sh (see there for the datasets
# and their splits), the variant is always *_proposal:
#   med-easi  -> Med-EASi_proposal
#   mimic-cxr -> mimic_cxr_proposal
#   mimic-iii -> mimic_iii_proposal  (add --region <region> to the python call below
#                                     to run mimic_iii_<region>_proposal instead)
#
# Each run writes its run log <output>.jsonl (same format as the DSPy experiments, see
# result_logging.py), streamed live. One JSON object per line with a "type":
#   run_start / round (new prompt as "instructions"; the whole training step in "extra.batch":
#   prompt, dataset_indices, inputs, references, responses, losses, metric_scores, total_loss,
#   gradients -- with the SHUFFLED tags, i.e. the feedback the method used; then prompt_after and
#   the timings) / run_end (status, optimized_instructions = the last prompt).
#   In addition: run_start.config.severity_shuffle (the distributions, the seed) and, in every
#   round, extra.severity_shuffle: per stage (response / prompt) original_counts /
#   shuffled_counts of all the tags of the step and per_sample [{from, to}, ...].
#   No event log by default; only with --log_events all TextGrad's internal log of every LLM
#   call goes to <output>_events.jsonl next to it ("event" lines with their "round").
#   Rounds only:  jq -c 'select(.type == "round")' <file>
#   Tag changes:  jq -c 'select(.type == "round") | .extra.severity_shuffle | map_values(del(.per_sample))' <file>
#   Summary:      python result_logging.py <file> [--rounds]
# By default <output> = <--output_dir>/results_<task>_<engine>_epoch-<E>_batch-<B>
#                       _ablation_shuffle_severity_response-<major>-<minor>_prompt-<major>-<minor>
#                       _without_eval[_metric-new].jsonl
# (the fractions are part of the name, so runs with other distributions in the same
# directory do not overwrite each other). Override with --output <full path>.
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
# Cache entries are keyed per temperature, so switching it never reuses
# responses sampled at another temperature. Stage B sends the same prompts as the full
# method, so with a shared LM cache it reuses the full method's feedback of the same
# seed / temperature; everything after the shuffle differs.
#
# BATCH_SIZES and SEEDS below define the runs: every batch size in BATCH_SIZES
# (outer loop, passed as --batch_size) is run once per seed in SEEDS (inner loop,
# passed as --seed; it fixes how the training set is shuffled into mini-batches).
# Output directory (layout shared by every runner, see bash_scripts/common_paths.sh):
# each run (batch size, seed) writes to its own directory, passed as --output_dir:
#   experiment_results/<DATASET>/<MODEL>/temperature-<TEMPERATURE>/batch-<BATCH>_seed-<SEED>/<METHOD>
# with METHOD below (= run_start.method), next to the runs of the other methods with the
# same dataset, model, temperature, batch size and seed (e.g. textgrad_smooth_wo-revert,
# the full method of this ablation). <MODEL> is the model behind ENGINE, e.g.
# async-litellm-vllm-qwen3:32B -> qwen3_32B.
#
# When ENGINE contains "litellm", bash_scripts/check_litellm.sh first checks once
# that LiteLLM is reachable (the script stops otherwise, and also when
# check_litellm.sh itself fails, e.g. because it was saved with Windows CRLF line
# endings), and LITELLM_PREFLIGHT=strict makes the engines abort as soon as
# LiteLLM cannot be reached. Other engines skip both, as the DSPy runners do for
# PROVIDER != litellm.


# Datasets accepted by --dataset. Keep in sync with DATASET_NAMES in
# experiment_py/datasets_common.py and with print_usage below.
AVAILABLE_DATASETS=(med-easi mimic-cxr mimic-iii)

DATASET="${1:-med-easi}"
ENGINE="async-litellm-vllm-qwen3:32B"
TEMPERATURE=0.1
# Automatic evaluation metrics (--metric, experiment_py/metrics_common.py):
#   new = dataset-specific metrics: med-easi uses SARI; mimic-cxr averages ROUGE (itself the mean of ROUGE-1/2/L),
#         F1-RadGraph, and F1-CheXbert; mimic-iii averages ROUGE and F1-RadGraph. Run log names end in _metric-new.
#   old = the original mean of BLEU-1..4 and ROUGE-1/2/L (run log names are unchanged).
#   For wo-revert, this metric is recorded only in each round's metric_scores, not used for optimization.
# METRIC_DEVICE: device for the F1-RadGraph / F1-CheXbert models used by new (cpu / cuda / cuda:N / auto).
# Both can be overridden via environment variables (e.g. METRIC=old METRIC_DEVICE=cuda:1 bash <this-script> mimic-cxr).
METRIC="${METRIC:-new}"
METRIC_DEVICE="${METRIC_DEVICE:-cpu}"
# Distribution of replacement severity tags by stage (each value is in [0, 1]; MAJOR + MINOR <= 1; INSIGNIFICANT = 1 - MAJOR - MINOR).
# For example, compute the tag distribution for the full method (textgrad_smooth_wo-revert)
# in jupyter_files/results_label_distribution.ipynb and use it here (Response feedback -> RESPONSE_*,
# Prompt feedback -> PROMPT_*; use fractions, not percentages). Set defaults after :- (e.g. "${RESPONSE_MAJOR_FRAC:-0.45}").
# You can also override these via environment variables (e.g. RESPONSE_MAJOR_FRAC=0.4 ... bash <this-script>). If left empty, the script will not run.
RESPONSE_MAJOR_FRAC="${RESPONSE_MAJOR_FRAC:-}"  # stage B (loss -> response):          P([MAJOR])
RESPONSE_MINOR_FRAC="${RESPONSE_MINOR_FRAC:-}"  # stage B (loss -> response):          P([MINOR])
PROMPT_MAJOR_FRAC="${PROMPT_MAJOR_FRAC:-}"      # stage C (response -> system prompt): P([MAJOR])
PROMPT_MINOR_FRAC="${PROMPT_MINOR_FRAC:-}"      # stage C (response -> system prompt): P([MINOR])
BATCH_SIZES=(128 100 64 32 16 8)
SEEDS=(43)
# Method directory (= run_start.method) and root of the output layout (see above).
METHOD="textgrad_smooth_wo-revert_shuffle-severity"
OUTPUT_ROOT="${RESULTS_ROOT}"

# Usage and the available datasets (printed to stderr).
print_usage() {
  cat >&2 <<'EOF'
Usage: bash bash_scripts/run_textgrad_smooth_wo-revert_shuffle-severity.sh [<dataset>]
Available datasets (passed as --dataset; default: med-easi):
  med-easi   -> Med-EASi_proposal
  mimic-cxr  -> mimic_cxr_proposal
  mimic-iii  -> mimic_iii_proposal
e.g. bash bash_scripts/run_textgrad_smooth_wo-revert_shuffle-severity.sh mimic-cxr
ENGINE / TEMPERATURE / BATCH_SIZES / SEEDS are set in the script.
RESPONSE_MAJOR_FRAC / RESPONSE_MINOR_FRAC / PROMPT_MAJOR_FRAC / PROMPT_MINOR_FRAC (required) are set in the
script or in the environment.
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

# Validate the distributions before the LiteLLM check so missing or invalid values don't cause repeated failures across the sweep.
# Python also performs final checks on the ranges and sums in validate_shuffle_args.
FRACTIONS_OK=1
for NAME in RESPONSE_MAJOR_FRAC RESPONSE_MINOR_FRAC PROMPT_MAJOR_FRAC PROMPT_MINOR_FRAC; do
  VALUE="${!NAME}"
  if [[ -z "${VALUE}" ]]; then
    echo "[run] ${NAME} is empty: set it in the script (or in the environment) before running." >&2
    FRACTIONS_OK=0
  elif ! [[ "${VALUE}" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]]; then
    echo "[run] ${NAME} must be a number in [0, 1], got '${VALUE}'." >&2
    FRACTIONS_OK=0
  fi
done
if [[ ${FRACTIONS_OK} -eq 1 ]]; then
  for STAGE in RESPONSE PROMPT; do
    MAJOR_NAME="${STAGE}_MAJOR_FRAC"
    MINOR_NAME="${STAGE}_MINOR_FRAC"
    if ! awk -v major="${!MAJOR_NAME}" -v minor="${!MINOR_NAME}" \
        'BEGIN { exit !(major <= 1 && minor <= 1 && major + minor <= 1 + 1e-9) }'; then
      echo "[run] ${MAJOR_NAME} (${!MAJOR_NAME}) + ${MINOR_NAME} (${!MINOR_NAME}) must each be <= 1 and sum to <= 1." >&2
      FRACTIONS_OK=0
    fi
  done
fi
if [[ ${FRACTIONS_OK} -eq 0 ]]; then
  print_usage
  exit 1
fi
echo "[run] severity shuffle: response MAJOR ${RESPONSE_MAJOR_FRAC} / MINOR ${RESPONSE_MINOR_FRAC}," \
  "prompt MAJOR ${PROMPT_MAJOR_FRAC} / MINOR ${PROMPT_MINOR_FRAC} (INSIGNIFICANT: the rest)" >&2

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
    # Token budget (see bash_scripts/common_paths.sh): TOKEN_BUDGET_FROM=<budget file> | auto in the
    # environment adds --token_budget_from and writes to ${METHOD}_token-budget.
    token_budget_args "${DATASET}" "${ENGINE}" "${TEMPERATURE}" "${BATCH}" "${SEED}" "${METRIC}" || exit 1
    python experiment_py/textgrad_smooth_wo-revert_shuffle-severity.py \
      --dataset "${DATASET}" \
      --metric "${METRIC}" \
      --metric_device "${METRIC_DEVICE}" \
      --evaluation_engine "${ENGINE}" \
      --batch_size "${BATCH}" \
      --seed "${SEED}" \
      --temperature "${TEMPERATURE}" \
      --response_major_frac "${RESPONSE_MAJOR_FRAC}" \
      --response_minor_frac "${RESPONSE_MINOR_FRAC}" \
      --prompt_major_frac "${PROMPT_MAJOR_FRAC}" \
      --prompt_minor_frac "${PROMPT_MINOR_FRAC}" \
      --max_epochs 1 \
      --output_dir "${RUN_DIR}" \
      ${TOKEN_BUDGET_ARGS[@]+"${TOKEN_BUDGET_ARGS[@]}"}
  done
done
# This experiment does not evaluate the test split; it only records its size in run_start.dataset_sizes.test.
# Final evaluation: python evaluation/evaluation.py --run_log <run log .jsonl> (evaluates run_end.optimized_instructions on the first run_start.dataset_sizes.test examples from the test split, defaults to the LLM and temperature in run_start.models, and writes <stem>_res.jsonl under evaluation/results/). For multiple logs: bash evaluation/run_final_evaluation.sh <run log>...
