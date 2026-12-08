#!/usr/bin/env bash
# ---- Final evaluation of optimized prompts on the test split ----
# Usage:
#   bash evaluation/run_final_evaluation.sh [<run log .jsonl> ...]
#   e.g. bash evaluation/run_final_evaluation.sh \
#          experiment_results/med-easi/medgemma-27b-text-it/temperature-0.5/batch-128_seed-42/*/*.jsonl
# Without arguments the run logs listed in RUN_LOGS below are evaluated.
#
# evaluation/evaluation.py (needs neither TextGrad nor DSPy) is called once per
# run log. For each run log it
#   - takes the prompt run_end.optimized_instructions (a run log without run_end -- the run
#     is still going on or was killed --, of an aborted run or without that prompt is an error;
#     a run stopped by its token budget, run_end.status budget_exceeded, is evaluated with the
#     prompt it reported when it stopped),
#   - sends the inputs of the first run_start.dataset_sizes.test examples of the test split to
#     the LLM (system message: the prompt, user message: the input) through the API of .env
#     (litellm / ngs / ollama / bedrock); the model and the temperature default to those of
#     run_start.models, max_tokens is 2000 for every run log,
#   - scores every response against its reference (evaluation/eval_metrics.py): BLEU, BLEU-1..4,
#     ROUGE-1/2/L and their average with Hugging Face evaluate (+ bleu_corpus, and average_nltk:
#     that average as the experiments compute it), plus the metrics of the dataset (--metrics auto):
#     METEOR for every dataset, and
#     med-easi SARI + BERTScore (roberta-large), mimic-cxr BERTScore (RadSum23) + F1-CheXbert
#     (5 observations, micro) + F1-RadGraph, mimic-iii BERTScore (RadSum23) + F1-RadGraph
#     (radgraph, partial),
#   - writes evaluation/results/<directory of the run log relative to experiment_results>/
#     <run log stem>_res.jsonl: the run log unchanged + a last line {"type": "evaluation_res", ...}
#     (summary of the scores: jq -c 'select(.type == "evaluation_res") | .summary' <file>).
# A run log that fails writes nothing (see its error message); the others go on and the
# script exits with 1 at the end. A metric of the dataset that fails while scoring is left out
# of a result that is written all the same (metric_errors, status "incomplete"); that run log
# counts as failed too. Event logs (*_events.jsonl) and results (*_res.jsonl) matched by a glob
# are skipped.
#
# Packages: requirements.txt (evaluate, sacrebleu, sacremoses for BLEU / ROUGE / SARI; bert-score,
# f1chexbert, radgraph for BERTScore / F1-CheXbert / F1-RadGraph). The evaluate modules and the
# models are downloaded from the Hugging Face Hub at the first use, before any LLM request.
#
# EVAL_ARGS is passed to every call, e.g. to evaluate every prompt with the same LLM:
#   EVAL_ARGS=(--provider litellm --model medgemma-27b-text-it --temperature 0.5)
# to run BERTScore / F1-CheXbert / F1-RadGraph on a free GPU (default: cpu):
#   EVAL_ARGS=(--metric_device cuda:1)
# or to compute BLEU / ROUGE only:
#   EVAL_ARGS=(--metrics lexical)
# (python evaluation/evaluation.py --help lists --num_threads, --max_retries, ...).
# The LiteLLM server can be checked first with: bash bash_scripts/check_litellm.sh
EVAL_ARGS=()

RUN_LOGS=(
  "./experiment_results/med-easi/qwen3_32B/temperature-0.1/batch-128_seed-42/textgrad_smooth_wo-revert/results_Med-EASi_proposal_async-litellm-vllm-qwen3_32B_epoch-1_batch-128_without_eval.jsonl"
  "./experiment_results/med-easi/qwen3_32B/temperature-0.1/batch-100_seed-42/textgrad_smooth_wo-revert/results_Med-EASi_proposal_async-litellm-vllm-qwen3_32B_epoch-1_batch-100_without_eval.jsonl"
  "./experiment_results/med-easi/qwen3_32B/temperature-0.1/batch-64_seed-42/textgrad_smooth_wo-revert/results_Med-EASi_proposal_async-litellm-vllm-qwen3_32B_epoch-1_batch-64_without_eval.jsonl"
  "./experiment_results/med-easi/qwen3_32B/temperature-0.1/batch-32_seed-42/textgrad_smooth_wo-revert/results_Med-EASi_proposal_async-litellm-vllm-qwen3_32B_epoch-1_batch-32_without_eval.jsonl"
  "./experiment_results/med-easi/qwen3_32B/temperature-0.1/batch-16_seed-42/textgrad_smooth_wo-revert/results_Med-EASi_proposal_async-litellm-vllm-qwen3_32B_epoch-1_batch-16_without_eval.jsonl"
)

# Run log arguments relative to the current directory are made absolute before the cd below
# (the others are left to the Python script, which also looks for them in the project root).
if [[ $# -gt 0 ]]; then
  RUN_LOGS=()
  for RUN_LOG in "$@"; do
    if [[ "${RUN_LOG}" != /* && -e "${RUN_LOG}" ]]; then
      RUN_LOG="$(pwd)/${RUN_LOG}"
    fi
    RUN_LOGS+=("${RUN_LOG}")
  done
fi

# Run from the project root so that relative paths (experiment_py/, datasets/,
# experiment_results/, .env) resolve regardless of the current directory.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

COUNT=0
FAILED=()
for RUN_LOG in "${RUN_LOGS[@]}"; do
  case "${RUN_LOG}" in
    *_events.jsonl|*_res.jsonl)
      echo "[eval] skipping ${RUN_LOG} (event log / evaluation result)" >&2
      continue
      ;;
  esac
  COUNT=$((COUNT + 1))
  echo "[eval] (${COUNT}) ${RUN_LOG}"
  if ! python evaluation/evaluation.py --run_log "${RUN_LOG}" ${EVAL_ARGS[@]+"${EVAL_ARGS[@]}"}; then
    FAILED+=("${RUN_LOG}")
  fi
done

if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "[eval] ${#FAILED[@]} of ${COUNT} run log(s) failed (see their errors above):" >&2
  printf '  %s\n' "${FAILED[@]}" >&2
  exit 1
fi
echo "[eval] ${COUNT} run log(s) evaluated."

