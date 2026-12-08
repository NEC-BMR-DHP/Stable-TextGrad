#!/usr/bin/env bash
# Output-directory layout shared by every experiment runner (bash_scripts/run_*.sh and
# bash_scripts_smoke/run_*_smoke.sh). Source it from the project root, do not run it:
#   source bash_scripts/common_paths.sh
# It only defines variables and functions (no `set` options, no exit), so it is also
# safe in the runners that use `set -euo pipefail`.
#
# Every run writes its run log (<output>.jsonl) into its own --output_dir
#   <ROOT>/<DATASET>/<MODEL>/temperature-<TEMPERATURE>/batch-<BATCH>_seed-<SEED>/<METHOD>
# (with --log_events all -- the default of the TextGrad scripts -- also its event log
# <output>_events.jsonl next to it)
# where <ROOT> is RESULTS_ROOT (./experiment_results) for the experiments and
# SMOKE_RESULTS_ROOT (./experiment_results/smoke) for the smoke tests. All the methods
# run with the same dataset, model, temperature, batch size and seed therefore sit side
# by side in one directory, e.g.
#   experiment_results/med-easi/medgemma-27b-text-it/temperature-0.5/batch-128_seed-42/
#     dspy_miprov2/  textgrad_smooth_wo-revert/  textgrad_vanilla_wo-revert/  ...
# and a whole comparison can be globbed, e.g.
#   experiment_results/med-easi/medgemma-27b-text-it/temperature-0.5/batch-*_seed-42/*/*.jsonl
# (the glob also matches the *_events.jsonl event logs; python result_logging.py
# skips them, other tools may need ! -name '*_events.jsonl' or similar)
#
#   <MODEL>   the model behind a TextGrad engine name or a DSPy model name, without the
#             way it is served (model_dir_name below), so that both frameworks share it:
#               async-litellm-vllm-medgemma-27b-text-it (TextGrad)   -> medgemma-27b-text-it
#               openai/medgemma-27b-text-it (DSPy, PROVIDER=litellm) -> medgemma-27b-text-it
#             The serving backend is therefore NOT part of the directory; make sure the
#             compared runs use the same one (the full engine / model names are still in
#             the file names and in run_start.models of every run log).
#             The two-engine runners pass the task model (--test_engine); when the engine
#             of the loss / backward pass / optimizer (--evaluation_engine) is another
#             model, "_eval-<its MODEL>" is appended to <METHOD> (see run_output_dir).
#   <BATCH>   the method's own minibatch knob, as passed by each runner:
#               TextGrad (all variants, TSGD-M)  --batch_size                 (training minibatch)
#               DSPy GEPA                        --reflection_minibatch_size  (training examples per reflection)
#               DSPy MIPROv2                     --minibatch_size             (validation examples per minibatch trial)
#               DSPy COPRO                       --train_batch_size           (scheduling only, see run_dspy_copro.sh)
#   <METHOD>  run_start.method of the run log (METHOD.name / METHOD_NAME / METHOD_NAMES in
#             experiment_py/), e.g. textgrad_smooth_wo-revert or dspy_miprov2.
# Write TEMPERATURE / BATCH / SEED the same way in every runner (0.5, not 0.50): they
# enter the directory names verbatim. Every component is made path-safe as in the file
# names (cf. sanitize_for_filename in result_logging.py): each character
# outside [0-9A-Za-z._-] becomes "_", e.g. qwen3:32B -> qwen3_32B (":" is not allowed
# in Windows paths).
# NOTE: a run log is truncated when its run starts, so re-running the same setting of a
# method overwrites its previous run log.
#
# Token budget (matched compute, experiment_py/token_budget.py): every runner reads
#   TOKEN_BUDGET_FROM   unset / empty: no budget (the runs are as before; their token usage is
#                       still recorded). A file: passed as --token_budget_from to every run (a
#                       token budget file *_tokens.json, or a finished metered run log).
#                       "auto": per run, the budget file of the Smooth-TextGrad run
#                       (textgrad_smooth_wo-revert) with the same dataset, model, temperature,
#                       batch size and seed (smooth_budget_file below).
#   TOKEN_BUDGET_BATCH  with "auto": the batch size of the Smooth-TextGrad run to take the
#                       budget from (default: the run's own BATCH). The DSPy runners require it:
#                       their <BATCH> is another knob (see <BATCH> above).
#   TOKEN_BUDGET_SMOOTH_EPOCHS  with "auto": the --max_epochs of that Smooth-TextGrad run
#                       (default: 1; it is part of its file names).
#   TOKEN_COUNTER       the token counter (read by the python scripts themselves, see
#                       --token_counter); it must be the one the budget was counted with.
# A run with a budget writes to <METHOD>_token-budget instead of <METHOD> (token_budget_method;
# <METHOD>_token-budget-from-batch-<TOKEN_BUDGET_BATCH> with "auto" and TOKEN_BUDGET_BATCH), so
# that it never overwrites the run log of the run without a budget. Measure the budget of
# a Smooth-TextGrad run first, from its evaluation result:
#   python experiment_py/token_budget.py measure \
#     evaluation/results/<DATASET>/<MODEL>/temperature-<T>/batch-<B>_seed-<S>/textgrad_smooth_wo-revert/<stem>_res.jsonl \
#     --token_counter hf:/path/to/the/served/model
# (it writes <stem>_tokens.json next to it), then e.g.
#   TOKEN_BUDGET_FROM=auto bash bash_scripts/run_textgrad_vanilla_wo-revert.sh med-easi
#   TOKEN_BUDGET_FROM=auto TOKEN_BUDGET_BATCH=128 bash bash_scripts/run_dspy_miprov2.sh med-easi
# A run stopped by its budget ends with run_end.status budget_exceeded and exits with 0, so the
# sweep goes on; evaluation/evaluation.py evaluates the prompt it reported.

RESULTS_ROOT="./experiment_results"
SMOKE_RESULTS_ROOT="./experiment_results/smoke"
# Where evaluation/evaluation.py writes its results (<stem>_res.jsonl, the run-log layout below
# experiment_results/) and token_budget.py measure the budget files next to them.
EVALUATION_RESULTS_ROOT="./evaluation/results"
# The reference method of the token budgets and the suffix of the budget-limited <METHOD>.
TOKEN_BUDGET_REFERENCE_METHOD="textgrad_smooth_wo-revert"
TOKEN_BUDGET_METHOD_SUFFIX="_token-budget"

# sanitize_path_component <value>
#   Prints <value> with every character outside [0-9A-Za-z._-] replaced by "_".
sanitize_path_component() {
  local value="$1"
  printf '%s\n' "${value//[^0-9A-Za-z._-]/_}"
}

# model_dir_name <engine-or-model>
#   Prints the <MODEL> directory of a TextGrad engine name or a DSPy (LiteLLM) model name:
#   1. the "<provider>/" prefix of a LiteLLM model name (openai/, azure/, ollama_chat/, ...;
#      everything up to the last "/") is dropped, then
#   2. the engine prefix that tg.get_engine strips (stable_textgrad/engine/
#      __init__.py) is dropped: experimental:  async-litellm-vllm-  litellm-vllm-  vllm-
#      azure-  bedrock-  ollama-  together-  groq-
#   e.g. async-litellm-vllm-qwen3:32B and openai/qwen3:32B -> qwen3_32B;
#        azure-openai5.4 -> openai5.4; azure/claude-v4.5sonnet -> claude-v4.5sonnet.
model_dir_name() {
  local name="${1##*/}" prefix
  for prefix in "experimental:" "async-litellm-vllm-" "litellm-vllm-" "vllm-" "azure-" \
                "bedrock-" "ollama-" "together-" "groq-"; do
    if [[ "${name}" == "${prefix}"* ]]; then
      name="${name#"${prefix}"}"
      break
    fi
  done
  sanitize_path_component "${name}"
}

# run_output_dir <root> <dataset> <task-model> <temperature> <batch> <seed> <method> [<eval-engine>]
#   Prints the --output_dir of one run:
#     <root>/<dataset>/<MODEL>/temperature-<temperature>/batch-<batch>_seed-<seed>/<method>
#   <task-model>   the engine / model whose prompt is optimized: --evaluation_engine of the
#                  single-engine TextGrad scripts, --test_engine of the two-engine ones,
#                  --model of the DSPy scripts.
#   <eval-engine>  (two-engine runners only) the --evaluation_engine. When model_dir_name
#                  gives another model than for <task-model>, "_eval-<that MODEL>" is appended
#                  to <method>, so that such runs never share (and overwrite) the directory
#                  of the runs in which one model does everything.
#   Returns 2 (and prints nothing) on a wrong number of arguments or an empty argument, so
#   call it as  RUN_DIR="$(run_output_dir ...)" || exit 1
#   e.g. run_output_dir ./experiment_results med-easi async-litellm-vllm-qwen3:32B 0.5 128 42 \
#          textgrad_vanilla_wo-revert
#        -> ./experiment_results/med-easi/qwen3_32B/temperature-0.5/batch-128_seed-42/textgrad_vanilla_wo-revert
run_output_dir() {
  if [[ $# -lt 7 || $# -gt 8 ]]; then
    echo "run_output_dir: expected 7 or 8 arguments, got $#: $*" >&2
    return 2
  fi
  local arg
  for arg in "${@:1:7}"; do
    if [[ -z "${arg}" ]]; then
      echo "run_output_dir: empty argument in: $*" >&2
      return 2
    fi
  done
  local root="${1%/}" dataset task_model temperature batch seed method eval_model=""
  dataset="$(sanitize_path_component "$2")"
  task_model="$(model_dir_name "$3")"
  temperature="$(sanitize_path_component "$4")"
  batch="$(sanitize_path_component "$5")"
  seed="$(sanitize_path_component "$6")"
  method="$(sanitize_path_component "$7")"
  if [[ -n "${8:-}" ]]; then
    eval_model="$(model_dir_name "$8")"
  fi
  if [[ -n "${eval_model}" && "${eval_model}" != "${task_model}" ]]; then
    method="${method}_eval-${eval_model}"
  fi
  printf '%s/%s/%s/temperature-%s/batch-%s_seed-%s/%s\n' \
    "${root}" "${dataset}" "${task_model}" "${temperature}" "${batch}" "${seed}" "${method}"
}

# token_budget_method <method>
#   Prints the <METHOD> directory of a run: <method>, or <method>_token-budget when
#   TOKEN_BUDGET_FROM is set, so that a budget-limited run never overwrites the run log of the
#   run without a budget (pass the result to run_output_dir). With TOKEN_BUDGET_FROM=auto and
#   TOKEN_BUDGET_BATCH, <method>_token-budget-from-batch-<TOKEN_BUDGET_BATCH>: the runs whose
#   budgets come from Smooth-TextGrad runs of different batch sizes do not overwrite each other
#   either (e.g. the DSPy runners, whose <BATCH> is another knob).
token_budget_method() {
  if [[ -z "${TOKEN_BUDGET_FROM:-}" ]]; then
    printf '%s\n' "$1"
  elif [[ "${TOKEN_BUDGET_FROM}" == "auto" && -n "${TOKEN_BUDGET_BATCH:-}" ]]; then
    printf '%s%s-from-batch-%s\n' "$1" "${TOKEN_BUDGET_METHOD_SUFFIX}" \
      "$(sanitize_path_component "${TOKEN_BUDGET_BATCH}")"
  else
    printf '%s%s\n' "$1" "${TOKEN_BUDGET_METHOD_SUFFIX}"
  fi
}

# require_token_budget_batch <runner>
#   For the runners whose <BATCH> is not the training minibatch of the Smooth-TextGrad runs (the
#   DSPy runners): with TOKEN_BUDGET_FROM=auto, TOKEN_BUDGET_BATCH must say the batch size of the
#   Smooth-TextGrad run to take the budget from. Returns 1 (with a message) when it is missing.
require_token_budget_batch() {
  if [[ "${TOKEN_BUDGET_FROM:-}" == "auto" && -z "${TOKEN_BUDGET_BATCH:-}" ]]; then
    echo "[run] ${1:-this runner}: TOKEN_BUDGET_FROM=auto needs TOKEN_BUDGET_BATCH, the batch size of the" \
         "Smooth-TextGrad run whose token budget the runs get (BATCH is another knob here), e.g." \
         "TOKEN_BUDGET_FROM=auto TOKEN_BUDGET_BATCH=128" >&2
    return 1
  fi
  return 0
}

# smooth_budget_file <dataset> <task-model> <temperature> <batch> <seed> [<metric>]
#   Prints the token budget file (<stem>_tokens.json of python experiment_py/token_budget.py
#   measure) of the Smooth-TextGrad run (TOKEN_BUDGET_REFERENCE_METHOD) with the same dataset,
#   model (model_dir_name: async-litellm-vllm-qwen3:32B and openai/qwen3:32B are the same model),
#   temperature, batch size and seed. It is looked for next to the evaluation result of that
#   run (EVALUATION_RESULTS_ROOT, where measure writes it by default), then next to its run log
#   (RESULTS_ROOT). Only the files of a run with --max_epochs TOKEN_BUDGET_SMOOTH_EPOCHS
#   (default 1) count, and with <metric> (new | old) only those of that --metric (new:
#   *_metric-new_tokens.json). Returns 1 with a message on stderr when there is no such file or
#   more than one (then pass the file itself as TOKEN_BUDGET_FROM), 2 on wrong arguments.
smooth_budget_file() {
  if [[ $# -lt 5 || $# -gt 6 ]]; then
    echo "smooth_budget_file: expected 5 or 6 arguments, got $#: $*" >&2
    return 2
  fi
  local dataset="$1" model="$2" temperature="$3" batch="$4" seed="$5" metric="${6:-}"
  local epochs="${TOKEN_BUDGET_SMOOTH_EPOCHS:-1}" root dir file what
  local -a found=()
  for root in "${EVALUATION_RESULTS_ROOT}" "${RESULTS_ROOT}"; do
    dir="$(run_output_dir "${root}" "${dataset}" "${model}" "${temperature}" "${batch}" "${seed}" \
      "${TOKEN_BUDGET_REFERENCE_METHOD}")" || return 2
    [[ -d "${dir}" ]] || continue
    for file in "${dir}"/*_epoch-"${epochs}"_*_tokens.json; do
      [[ -f "${file}" ]] || continue
      case "${metric}" in
        new) [[ "${file}" == *_metric-new_tokens.json ]] || continue ;;
        old) [[ "${file}" != *_metric-new_tokens.json ]] || continue ;;
      esac
      found+=("${file}")
    done
    if [[ ${#found[@]} -gt 0 ]]; then
      break  # the budget files next to the evaluation results win over those next to the run logs
    fi
  done
  if [[ ${#found[@]} -eq 1 ]]; then
    printf '%s\n' "${found[0]}"
    return 0
  fi
  what="${TOKEN_BUDGET_REFERENCE_METHOD} (${dataset} / $(model_dir_name "${model}") / temperature-${temperature}"
  what="${what} / batch-${batch}_seed-${seed} / epoch-${epochs}${metric:+ / --metric ${metric}})"
  if [[ ${#found[@]} -eq 0 ]]; then
    echo "smooth_budget_file: no token budget file (*_tokens.json) of ${what} in ${EVALUATION_RESULTS_ROOT} or" \
         "${RESULTS_ROOT}; measure it first: python experiment_py/token_budget.py measure <its _res.jsonl>" \
         "--token_counter <spec>" >&2
  else
    echo "smooth_budget_file: ${#found[@]} token budget files of ${what}: ${found[*]};" \
         "set TOKEN_BUDGET_FROM to one of them" >&2
  fi
  return 1
}

# token_budget_args <dataset> <task-model> <temperature> <batch> <seed> [<metric>]
#   Sets the array TOKEN_BUDGET_ARGS to the python arguments of the token budget of one run:
#   none without TOKEN_BUDGET_FROM; with it, --token_budget_from <file>: TOKEN_BUDGET_FROM
#   itself, or with TOKEN_BUDGET_FROM=auto the budget file of the Smooth-TextGrad run with the
#   same dataset / model / temperature / seed and the batch size TOKEN_BUDGET_BATCH (default:
#   <batch>), see smooth_budget_file. Returns 1 (with a message on stderr) when there is none.
#   Call it for every run, as
#     token_budget_args "${DATASET}" "${ENGINE}" "${TEMPERATURE}" "${BATCH}" "${SEED}" "${METRIC}" || exit 1
#   and append ${TOKEN_BUDGET_ARGS[@]+"${TOKEN_BUDGET_ARGS[@]}"} to the python call (this form
#   also works with set -u and an empty array).
TOKEN_BUDGET_ARGS=()
token_budget_args() {
  TOKEN_BUDGET_ARGS=()
  local budget_file="${TOKEN_BUDGET_FROM:-}"
  [[ -n "${budget_file}" ]] || return 0
  if [[ "${budget_file}" == "auto" ]]; then
    if [[ $# -lt 5 ]]; then
      echo "token_budget_args: expected 5 or 6 arguments, got $#: $*" >&2
      return 2
    fi
    budget_file="$(smooth_budget_file "$1" "$2" "$3" "${TOKEN_BUDGET_BATCH:-$4}" "$5" "${6:-}")" || return 1
  elif [[ ! -f "${budget_file}" ]]; then
    echo "token_budget_args: TOKEN_BUDGET_FROM=${budget_file} is neither \"auto\" nor an existing file" >&2
    return 1
  fi
  TOKEN_BUDGET_ARGS=(--token_budget_from "${budget_file}")
  echo "[run] token budget from ${budget_file}" >&2
}

