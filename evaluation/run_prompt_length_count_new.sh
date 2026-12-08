#!/usr/bin/env bash
# ---- Prompt length (tokens) of every round of run logs (.jsonl) of the current format ----
# Usage:
#   bash evaluation/run_prompt_length_count_new.sh [<run log .jsonl> ...]
#   e.g. bash evaluation/run_prompt_length_count_new.sh \
#          experiment_results/med-easi/qwen3_32B/temperature-0.1/batch-100_seed-42/textgrad_smooth_wo-revert/results_Med-EASi_proposal_async-litellm-vllm-qwen3_32B_epoch-1_batch-100_without_eval.jsonl
#        bash evaluation/run_prompt_length_count_new.sh \
#          experiment_results/med-easi/qwen3_32B/temperature-0.1/*/textgrad_smooth_wo-revert/*.jsonl
# Without arguments the run logs listed in RUN_LOGS below are counted.
# Results files (.json) of the former format: evaluation/run_prompt_length_count_old.sh.
#
# evaluation/prompt_length_count_new.py (needs neither TextGrad nor DSPy and sends nothing to an LLM) is
# called once for all the run logs; the results of evaluation/evaluation.py (<stem>_res.jsonl) work too.
# For every run log it
#   - takes the prompt of every round: round 0 = run_start.baseline_instructions, round k = the prompt in
#     effect after the k-th round line (extra.prompt_after; DSPy: the round's instructions), and the
#     candidate of the round (instructions; it differs only when a w-revert script reverted it),
#   - counts the tokens of every prompt with TOKEN_COUNTER (the counters of experiment_py/token_budget.py,
#     see docs/token_budget.md):
#       tiktoken:o200k_base   (default) the same BPE for every model, an approximation (needs tiktoken)
#       hf:Qwen/Qwen3-32B     the tokenizer of the served model, or hf:<its directory on the server>
#                             (exact; needs transformers and the tokenizer files)
#       chars:4               characters / 4 (needs nothing)
#   - prints the rounds of every run log as a table on the console and writes them to
#     <stem>_prompt_length.csv next to the run log (the _res of <stem>_res.jsonl is dropped), one row
#     per round: file, method, dataset, temperature, batch_size, max_epochs, seed, round, run_log_round,
#     epoch, step, source, prompt_tokens, prompt_chars, prompt_words, delta_tokens, candidate_tokens,
#     accepted, counter -- the columns of evaluation/run_prompt_length_count_old.sh (results files .json of
#     the former format) plus those of the run logs.
# A run log that cannot be counted writes nothing (see its error message); the others go on and the script
# exits with 1. A run log without run_end (still running, or killed) is counted up to its last round.
# Event logs (*_events.jsonl), per-round logs of the former format (*_rounds.jsonl) and files other than
# .jsonl matched by a glob are skipped.
#
# TOKEN_COUNTER can also be set from the environment, e.g.
#   TOKEN_COUNTER=hf:Qwen/Qwen3-32B bash evaluation/run_prompt_length_count_new.sh <run log .jsonl> ...
# COUNT_ARGS holds the further options of the script, e.g.
#   COUNT_ARGS=(--output evaluation_res/prompt_length_new.csv)   # the rows of every run log in one CSV
#   COUNT_ARGS=(--include_prompt)                                 # also the prompt texts (column "prompt")
#   COUNT_ARGS=(--no_table)                                       # only the CSV, no table on the console
# (python evaluation/prompt_length_count_new.py --help lists them all).
#
# NOTE: save this file with LF line endings (bash fails on CRLF); see .gitattributes / .editorconfig.

TOKEN_COUNTER="${TOKEN_COUNTER:-tiktoken:o200k_base}"

# Further options of evaluation/prompt_length_count_new.py (see above).
COUNT_ARGS=()

RUN_LOGS=(
  "./experiment_results/med-easi/qwen3_32B/temperature-0.1/batch-100_seed-42/textgrad_smooth_wo-revert/results_Med-EASi_proposal_async-litellm-vllm-qwen3_32B_epoch-1_batch-100_without_eval.jsonl"
)

# Run log arguments relative to the current directory are made absolute before the cd below (the others are
# left to the Python script, which also looks for them in the project root).
if [[ $# -gt 0 ]]; then
  RUN_LOGS=()
  for RUN_LOG in "$@"; do
    if [[ "${RUN_LOG}" != /* && ! "${RUN_LOG}" =~ ^[A-Za-z]: && -e "${RUN_LOG}" ]]; then
      RUN_LOG="$(pwd)/${RUN_LOG}"
    fi
    RUN_LOGS+=("${RUN_LOG}")
  done
fi

# Run from the project root so that relative paths (experiment_results/, evaluation_res/) resolve
# regardless of the current directory.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

FILES=()
for RUN_LOG in "${RUN_LOGS[@]}"; do
  case "${RUN_LOG}" in
    *_events.jsonl|*_rounds.jsonl)
      echo "[prompt-length] skipping ${RUN_LOG} (event log / per-round log of the former format)" >&2
      continue
      ;;
    *.jsonl)
      ;;
    *)
      echo "[prompt-length] skipping ${RUN_LOG} (not a run log .jsonl; results files .json: evaluation/run_prompt_length_count_old.sh)" >&2
      continue
      ;;
  esac
  FILES+=("${RUN_LOG}")
done

if [[ ${#FILES[@]} -eq 0 ]]; then
  echo "[prompt-length] no run log to count" >&2
  exit 2
fi

echo "[prompt-length] ${#FILES[@]} run log(s), token counter ${TOKEN_COUNTER}"
python evaluation/prompt_length_count_new.py \
  --token_counter "${TOKEN_COUNTER}" \
  ${COUNT_ARGS[@]+"${COUNT_ARGS[@]}"} \
  -- "${FILES[@]}"

