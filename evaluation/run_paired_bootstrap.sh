#!/usr/bin/env bash
# ---- Per-trial scores and paired bootstrap CIs of the prompt optimization methods ----
# Usage:
#   bash evaluation/run_paired_bootstrap.sh [<setting> [<prompts .csv> [<step>]]]
#   e.g. bash evaluation/run_paired_bootstrap.sh med-easi_qwen optimized_prompts/med-easi_qwen.csv
#        bash evaluation/run_paired_bootstrap.sh mimic-cxr optimized_prompts/mimic-cxr.csv analyze
# <setting> selects one of the presets below (test set, number of examples, model, temperature):
#   med-easi_qwen (default) | med-easi_medgemma | mimic-cxr | mimic-iii
# <prompts .csv> replaces PROMPTS_CSV; <step> is all (default: generate, then analyze), generate or analyze.
#
# evaluation/paired_bootstrap.py
#   generate: evaluates every prompt of PROMPTS_CSV -- one row per prompt with the columns method, trial
#             and prompt; a method with a single row (Initial Prompt) is evaluated once per trial of the
#             other methods -- on the first DATA_AMOUNT usable rows of TEST_DATA_FILE, with the LLM calls
#             and the metrics of evaluation/evaluation_one-shot.py, and writes the responses and per-example
#             scores of every prompt to OUTPUT_DIR/prompts/ (one file per prompt). It is resumable: run it
#             again after an interruption and the prompts already evaluated are skipped.
#   analyze:  reads them (no LLM) and writes to OUTPUT_DIR per_trial_scores.csv (the per-seed scores),
#             method_summary.csv (mean +- std over the trials, bootstrap CI) and paired_bootstrap.csv
#             (REFERENCE_METHOD - every other method: difference, two-level paired bootstrap CI, p-value,
#             Holm-adjusted p-value), and prints them as tables (scores x100).
# Every (method, trial) costs DATA_AMOUNT generations: 9 methods x 6 trials x 300 examples = 16,200 for
# Med-EASi. BERTScore / F1-CheXbert / F1-RadGraph run on the CPU unless EVAL_ARGS sets a GPU.
# NOTE: if the LiteLLM proxy caches responses, the repeated Initial Prompt trials get the same responses.
# The LiteLLM server can be checked first with: bash bash_scripts/check_litellm.sh
#
# NOTE: save this file with LF line endings (bash fails on CRLF); see .gitattributes / .editorconfig.

SETTING="med-easi_qwen"
PROMPTS_CSV="./optimized_prompts/${SETTING}.csv"
STEP="all"

USAGE="usage: bash evaluation/run_paired_bootstrap.sh [<setting> [<prompts .csv> [all|generate|analyze]]]"
if [[ $# -gt 3 ]]; then
  echo "${USAGE}" >&2
  exit 2
fi
if [[ $# -ge 1 ]]; then
  SETTING="$1"
  PROMPTS_CSV="./optimized_prompts/${SETTING}.csv"
fi
if [[ $# -ge 2 ]]; then
  PROMPTS_CSV="$2"
  # A relative path given as an argument is taken from the current directory: make it absolute before
  # the cd below (the Python script also looks for it in the project root).
  if [[ "${PROMPTS_CSV}" != /* && -e "${PROMPTS_CSV}" ]]; then
    PROMPTS_CSV="$(pwd)/${PROMPTS_CSV}"
  fi
fi
if [[ $# -ge 3 ]]; then
  STEP="$3"
fi

# Presets: test split (the first rows of the raw MIMIC CSVs are training examples, so use the test.csv of
# TextGrad's cache), number of examples, model and temperature of the optimized prompts.
case "${SETTING}" in
  med-easi_qwen)
    TEST_DATA_FILE="./datasets/Med-EASi/test.csv"; DATA_AMOUNT=300
    MODEL="async-litellm-vllm-qwen3:32B"; TEMPERATURE=0.1 ;;
  med-easi_medgemma)
    TEST_DATA_FILE="./datasets/Med-EASi/test.csv"; DATA_AMOUNT=300
    MODEL="async-litellm-vllm-medgemma-27b-text-it"; TEMPERATURE=0.1 ;;
  mimic-cxr)
    TEST_DATA_FILE="./logs/cache_textgrad/mimic_cxr/test.csv"; DATA_AMOUNT=200
    MODEL="async-litellm-vllm-qwen3:32B"; TEMPERATURE=0.1 ;;
  mimic-iii)
    TEST_DATA_FILE="./logs/cache_textgrad/mimic_iii/MR_abdomen/test.csv"; DATA_AMOUNT=200
    MODEL="async-litellm-vllm-qwen3:32B"; TEMPERATURE=0.1 ;;
  *)
    echo "unknown setting: ${SETTING} (med-easi_qwen | med-easi_medgemma | mimic-cxr | mimic-iii)" >&2
    echo "${USAGE}" >&2
    exit 2 ;;
esac

# Results of generate and outputs of analyze (Git ignores evaluation/results/). A run with other settings
# (model, temperature, test examples, metrics) needs another directory.
OUTPUT_DIR="./evaluation/results/paired_bootstrap/${SETTING}/temperature-${TEMPERATURE}"

# Further options of generate (python evaluation/paired_bootstrap.py generate --help), e.g.
#   EVAL_ARGS=(--metric_device cuda:1)    # BERTScore / F1-CheXbert / F1-RadGraph on a free GPU
#   EVAL_ARGS=(--num_threads 16)
EVAL_ARGS=()
# Options of analyze (python evaluation/paired_bootstrap.py analyze --help), e.g.
#   --report_metrics sari,bleu,bleu_corpus,meteor,bertscore,rouge_l   --confidence 0.99
ANALYZE_ARGS=(--reference_method "STextGrad" --n_bootstrap 10000 --seed 0)

case "${STEP}" in
  all|generate|analyze) ;;
  *)
    echo "unknown step: ${STEP} (all | generate | analyze)" >&2
    echo "${USAGE}" >&2
    exit 2 ;;
esac

# Run from the project root so that relative paths (datasets/, logs/, evaluation/results/, .env) resolve
# regardless of the current directory.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

if [[ "${STEP}" != "analyze" ]]; then
  echo "[bootstrap] generate: ${PROMPTS_CSV} on the first ${DATA_AMOUNT} rows of ${TEST_DATA_FILE} (${MODEL}, temperature ${TEMPERATURE})"
  python evaluation/paired_bootstrap.py generate \
    --prompts_csv "${PROMPTS_CSV}" \
    --test_data_file "${TEST_DATA_FILE}" \
    --data_amount "${DATA_AMOUNT}" \
    --model "${MODEL}" \
    --temperature "${TEMPERATURE}" \
    --output_dir "${OUTPUT_DIR}" \
    ${EVAL_ARGS[@]+"${EVAL_ARGS[@]}"} || exit 1
fi

if [[ "${STEP}" != "generate" ]]; then
  echo "[bootstrap] analyze: ${OUTPUT_DIR}"
  python evaluation/paired_bootstrap.py analyze \
    --output_dir "${OUTPUT_DIR}" \
    ${ANALYZE_ARGS[@]+"${ANALYZE_ARGS[@]}"} || exit 1
fi
