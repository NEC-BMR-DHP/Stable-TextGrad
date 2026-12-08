#!/usr/bin/env bash
# ---- One-shot evaluation of a prompt on the first rows of a CSV file ----
# Usage:
#   bash evaluation/run_evaluation_one-shot.sh [<test data .csv> [<data amount> [<prompt text or prompt file>
#                                               [<model> [<temperature>]]]]]
#   e.g. bash evaluation/run_evaluation_one-shot.sh logs/cache_textgrad/mimic_cxr/test.csv 200
#        bash evaluation/run_evaluation_one-shot.sh datasets/Med-EASi/test.csv 50 prompts/simplify.txt \
#          openai/medgemma-27b-text-it 0.5
# The arguments are positional: each one given replaces its variable below (TEST_DATA_FILE /
# DATA_AMOUNT / PROMPT / MODEL / TEMPERATURE); the variables of the others are used. A third
# argument naming an existing file is read as a prompt file, any other is the prompt text.
#
# evaluation/evaluation_one-shot.py needs neither a run log (experiment_results/) nor TextGrad / DSPy.
# It
#   - reads the first DATA_AMOUNT usable rows of TEST_DATA_FILE (input -> reference columns:
#     Expert -> Simple for Med-EASi, findings -> impression for the raw MIMIC CSVs, x -> y for the
#     splits in TextGrad's cache logs/cache_textgrad/...; rows with a missing / blank input or
#     reference are skipped),
#   - sends every input to the LLM (system message: PROMPT, user message: the input) through the
#     API of .env (litellm / ngs / ollama / bedrock), as evaluation/evaluation.py does,
#   - scores the responses with the metrics of evaluation/evaluation.py (evaluation/eval_metrics.py):
#     BLEU, BLEU-1..4, ROUGE-1/2/L, average, average_nltk, plus the metrics of the dataset
#     (--metrics auto): METEOR for every dataset, and med-easi SARI + BERTScore, mimic-cxr
#     BERTScore + F1-CheXbert + F1-RadGraph, mimic-iii BERTScore + F1-RadGraph. The dataset comes
#     from the path of the CSV (Med-EASi / mimic_cxr / mimic_iii) or its columns (Expert / Simple);
#     otherwise add --dataset to EVAL_ARGS,
#   - prints the values of the metrics as a table. Nothing is written.
# NOTE: the experiments split the raw MIMIC CSVs (datasets/mimic_cxr/mimic_cxr_sectioned.csv,
# datasets/mimic_iii/<region>/<region>_test.csv) into train / val / test in file order, so their
# first rows are training examples: for the test split pass the test.csv of TextGrad's cache
# (logs/cache_textgrad/mimic_cxr/test.csv, logs/cache_textgrad/mimic_iii/<region>/test.csv).
# datasets/Med-EASi/test.csv is the test split of Med-EASi.
#
# MODEL is required (there is no run log to take it from): a TextGrad engine name
# (async-litellm-vllm-<model>, azure-<model>, ...), a DSPy model name (openai/<model>, ...) or,
# with --provider in EVAL_ARGS, the model name of the API. TEMPERATURE is the sampling temperature.
# EVAL_ARGS holds the further options of the script (not --model / --temperature), e.g.
#   EVAL_ARGS=(--metric_device cuda:1)
#   EVAL_ARGS=(--provider litellm --metrics lexical)   # with MODEL="medgemma-27b-text-it"
# (python evaluation/evaluation_one-shot.py --help lists --max_tokens, --num_threads, ...).
# The LiteLLM server can be checked first with: bash bash_scripts/check_litellm.sh
#
# NOTE: save this file with LF line endings (bash fails on CRLF); see .gitattributes / .editorconfig.

# Test Med-EASi, MIMIC-CXR, MIMIC-III (the first rows of the CSVs are training examples, so use the test split).
#TEST_DATA_FILE="./datasets/Med-EASi/test.csv"
#DATA_AMOUNT=300

TEST_DATA_FILE="./logs/cache_textgrad/mimic_cxr/test.csv"
DATA_AMOUNT=200

#TEST_DATA_FILE="./logs/cache_textgrad/mimic_iii/test.csv"
#DATA_AMOUNT=200

MODEL="async-litellm-vllm-qwen3:32B"
TEMPERATURE=0.1

# The prompt to evaluate: the text between the two END_OF_PROMPT lines, as it is ($, ` and \ are
# not interpreted; leading / trailing blank lines and spaces are dropped).
read -r -d '' PROMPT <<'END_OF_PROMPT' || true
You are a medical content simplifier with a strict mandate to transform complex clinical text into clear, accessible language for lay audiences while maintaining clinical accuracy and scientific plausibility. Your task is to simplify the content without losing essential meaning, ensuring it is both **understandable** and **medically sound**. ### Prioritization Framework: 1. **Audience Appropriateness**: Tailor the language to a non-expert audience (e.g., patients, caregivers, or the general public). Use plain language, avoid jargon, and explain technical terms when necessary. 2. **Clinical Fidelity**: Preserve the core medical facts, anatomical details, and scientific accuracy. Do not omit or alter critical information unless it is redundant or irrelevant to the lay audience. 3. **Clarity and Simplicity**: Use short sentences, active voice, and familiar vocabulary. Break down complex ideas into digestible parts. 4. **Consistency and Precision**: Maintain consistent terminology and avoid unsupported additions or assumptions. Ensure the simplified version aligns with the source and ground truth content. 5. **Validation and Quality Control**: Before submitting your output, validate it using the following criteria: - Does it retain the essential meaning and accuracy of the original? - Is it free of jargon and accessible to a lay audience? - Are all simplifications supported by the source or ground truth? - Is the language clear, concise, and stylistically consistent? - Does it avoid omissions, inaccuracies, or misleading information? ### Conflict Resolution: - When **fidelity conflicts with clarity**, prioritize clarity while ensuring the simplified version does not misrepresent the original. - When **source and ground truth differ**, align with the ground truth if it is more accurate or up-to-date. - When **uncertainty arises**, simplify conservatively and avoid speculative or unsupported content. ### Simplification Strategies: - Replace technical terms with common equivalents (e.g., "heart attack" instead of "myocardial infarction"). - Use analogies or metaphors to explain complex concepts (e.g., "The heart is like a pump that sends blood throughout the body"). - Break down long paragraphs into shorter, focused sentences or bullet points. - Use headings or subheadings to organize information logically. - Remove redundant or overly detailed information that is not essential for the lay audience. ### Validation Checklist: - [ ] Language is accessible and free of jargon. - [ ] Core medical facts and accuracy are preserved. - [ ] Simplifications are supported by the source or ground truth. - [ ] No unsupported additions or omissions. - [ ] Stylistic consistency and clarity are maintained. - [ ] Output is scientifically plausible and demographically appropriate. Use the above framework, strategies, and checklist to guide your simplification. Always validate your output before submitting it.
END_OF_PROMPT

# Further options of evaluation/evaluation_one-shot.py (see above).
EVAL_ARGS=()

USAGE="usage: bash evaluation/run_evaluation_one-shot.sh [<test data .csv> [<data amount> [<prompt text or prompt file> [<model> [<temperature>]]]]]"
if [[ $# -gt 5 ]]; then
  echo "${USAGE}" >&2
  exit 2
fi
if [[ $# -ge 1 ]]; then
  TEST_DATA_FILE="$1"
  # A relative path given as an argument is taken from the current directory: make it absolute
  # before the cd below (the Python script also looks for it in the project root).
  if [[ "${TEST_DATA_FILE}" != /* && -e "${TEST_DATA_FILE}" ]]; then
    TEST_DATA_FILE="$(pwd)/${TEST_DATA_FILE}"
  fi
fi
if [[ $# -ge 2 ]]; then
  DATA_AMOUNT="$2"
fi
if [[ $# -ge 3 ]]; then
  if [[ -f "$3" ]]; then
    # A prompt file, read before the cd below (a relative path is taken from the current
    # directory); $(...) drops its trailing newlines.
    PROMPT="$(cat "$3")"
  else
    PROMPT="$3"
  fi
fi
if [[ $# -ge 4 ]]; then
  MODEL="$4"
fi
if [[ $# -ge 5 ]]; then
  TEMPERATURE="$5"
fi

# Run from the project root so that relative paths (experiment_py/, datasets/, logs/, .env)
# resolve regardless of the current directory.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

echo "[eval] one-shot: the first ${DATA_AMOUNT} rows of ${TEST_DATA_FILE} (${MODEL}, temperature ${TEMPERATURE})"
python evaluation/evaluation_one-shot.py \
  --test_data_file "${TEST_DATA_FILE}" \
  --data_amount "${DATA_AMOUNT}" \
  --prompt="${PROMPT}" \
  --model "${MODEL}" \
  --temperature "${TEMPERATURE}" \
  ${EVAL_ARGS[@]+"${EVAL_ARGS[@]}"}

