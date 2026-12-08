# Matched-compute comparisons with a token budget

[Back to the README](../README.md).

In addition to comparing methods after one epoch, you can compare them at the **same LLM input token budget**.
The number of input tokens used by a Smooth-TextGrad (`textgrad_smooth_wo-revert`) run sets budget **B** for the
other methods. A request that would exceed B is not sent, and the run stops immediately. The run log up to
that point is preserved.

Related files:

| File | Role |
|---|---|
| [`experiment_py/token_budget.py`](../experiment_py/token_budget.py) | Token counters, meter, budget files, CLI (`--token_budget` and related options), and `MeteredRunLog` |
| [`experiment_py/token_budget_measure.py`](../experiment_py/token_budget_measure.py) | `measure` subcommand (replays a Smooth-TextGrad run to measure B) |
| [`experiment_py/token_budget_report.py`](../experiment_py/token_budget_report.py) | `report` subcommand (summarizes each method's evaluation budget from run logs) |
| [`result_logging.py`](../result_logging.py) | Writes `run_end` with `status: budget_exceeded` when the budget is exceeded and shows token usage in `summarize_run` |
| [`bash_scripts/common_paths.sh`](../bash_scripts/common_paths.sh) | Runner helpers for finding budget files, adding `--token_budget_from`, and choosing output paths |
| [`evaluation/evaluation.py`](../evaluation/evaluation.py) | Also evaluates `budget_exceeded` runs, using the prompt reported when the run stopped |

## 1. What counts toward the budget

- The unit is **input tokens per LLM request**, counted after applying the chat template.
- Each request is counted once, before it is sent and before the cache lookup.
  - Cached responses still count.
  - A batch is counted as a whole; retries and individual resends after a batch failure are not counted again.
- Output tokens are recorded but do not count toward the budget.
- **Test split evaluations do not count** (`excluded()` records them separately and never refuses them). This includes:
  - TextGrad variants with revert: the initial test evaluation (`initial_test`) and the test evaluation after each step (`test_eval`)
  - DSPy: the final test evaluation (including `--eval_baseline`); for COPRO, this also includes the post-optimization validation check
- Everything else counts, including validation for reverting or selecting prompts, TSGD-M minibatch and full validation,
  and DSPy candidate evaluation, proposal, and reflection.
- Requests that fail after being sent also count (for example, requests exceeding the context window).

### Splits (`by_split`)

Each request is assigned to one split. The log records input, output, and total tokens, plus the number of requests.

| Split | Contents |
|---|---|
| `train` | All budgeted requests other than `val`: TextGrad forward, loss, backward, reduce, and optimizer steps; DSPy candidate evaluation on the training split (GEPA minibatches, COPRO), proposal, and reflection |
| `val` | Validation used to select or revert prompts: TextGrad phases `initial_validation`, `validation`, `minibatch_validation`, and `full_validation` (w-revert metric/judge, TSGD-M); DSPy candidate evaluation on the validation split (MIPROv2 trials and full evaluations, GEPA full validation) |
| `test` | `excluded()` requests (test evaluation and COPRO's post-optimization validation check). Not charged to the budget |

- `total_tokens` = `train` + `val` (input + output): the cost of the method itself.
  `total_with_test_tokens` = `total_tokens` + `test`.
- Budget B is still based on the input tokens of budgeted requests (`train` + `val`).
- Test token counts differ by method. TextGrad variants without revert do not evaluate the test split during
  the run, so their count is zero (evaluation happens later in `evaluation.py`). DSPy and TextGrad variants
  with revert count the test evaluations made during the run. Use `total_tokens` to compare methods.

### Token counters (`--token_counter` / `TOKEN_COUNTER`)

| Value | Meaning |
|---|---|
| `hf:<tokenizer name or path>` | Uses the serving model's tokenizer and chat template (exact). **Prefer a local path**, as MedGemma is gated |
| `tiktoken[:<encoding>]` | Model-independent approximation. Default: `tiktoken:o200k_base` |
| `chars[:<characters per token>]` | Character-count estimate for smoke tests |

Budget files record the counter. A capped run stops with an error if you specify a different counter.
If the counter cannot load (for example, tiktoken cannot download an encoding while offline), the run stops
**before the first LLM request**, even without a budget, so it does not leave a run log without token counts.
When offline, set `TIKTOKEN_CACHE_DIR` to the directory containing the encoding.

## 2. Procedure

Run all commands on the server from the project root (`NAACL-27/`).

### 2.1 Measure B for Smooth-TextGrad

```bash
# 1) Run Smooth-TextGrad for one epoch as usual.
bash bash_scripts/run_textgrad_smooth_wo-revert.sh med-easi

# 2) Run final evaluation (creates <stem>_res.jsonl under evaluation/results/...).
python evaluation/evaluation.py --run_log experiment_results/med-easi/<MODEL>/temperature-<T>/batch-<B>_seed-<S>/textgrad_smooth_wo-revert/<stem>.jsonl

# 3) Measure B (creates <stem>_tokens.json next to <stem>_res.jsonl).
python experiment_py/token_budget.py measure \
  evaluation/results/med-easi/<MODEL>/temperature-<T>/batch-<B>_seed-<S>/textgrad_smooth_wo-revert/<stem>_res.jsonl \
  --token_counter hf:/path/to/served/model

# You can also measure several runs at once.
python experiment_py/token_budget.py measure \
  evaluation/results/*/*/*/*/textgrad_smooth_wo-revert/*_res.jsonl --token_counter hf:/path/to/served/model
```

- Measurement supports completed (`finished`) `textgrad_smooth_wo-revert` runs (run log schema version 3)
  that used batch execution with an `async-litellm-vllm-*` engine.
- Measurement replays each round in the run log through the training code without calling the LLM.
- Input counts for the second and later stages of hierarchical reduction are approximate because the intermediate
  summaries were not logged. The budget file records these estimates under `approximation`.
- If consistency checks fail, no budget file is written unless you specify `--force`.

### 2.2 Run each method with a budget

The runners (`bash_scripts/run_*.sh`) read the environment variables below. If you leave them unset, the runs
behave as before. Token usage is logged even without a budget.

| Environment variable | Meaning |
|---|---|
| `TOKEN_BUDGET_FROM` | `auto` finds Smooth-TextGrad's `*_tokens.json` for the same dataset, model, temperature, batch size, and seed. A file path uses that budget file directly |
| `TOKEN_BUDGET_BATCH` | Which Smooth-TextGrad batch size supplies B in `auto` mode. **Required for DSPy runners**, because DSPy's `<BATCH>` specifies a different setting |
| `TOKEN_BUDGET_SMOOTH_EPOCHS` | Smooth-TextGrad's `--max_epochs` in `auto` mode (default: 1) |
| `TOKEN_COUNTER` | Token counter (normally not needed because the runner uses the counter recorded in the budget file) |

```bash
# TextGrad: use B from the Smooth-TextGrad run with the same batch size and seed.
TOKEN_BUDGET_FROM=auto bash bash_scripts/run_textgrad_vanilla_wo-revert.sh med-easi
TOKEN_BUDGET_FROM=auto bash bash_scripts/run_textgrad_tsgd-m.sh med-easi

# DSPy: specify the Smooth-TextGrad batch size that supplies B.
TOKEN_BUDGET_FROM=auto TOKEN_BUDGET_BATCH=128 bash bash_scripts/run_dspy_miprov2.sh med-easi
TOKEN_BUDGET_FROM=auto TOKEN_BUDGET_BATCH=128 bash bash_scripts/run_dspy_gepa.sh med-easi

# Specify a budget file directly.
TOKEN_BUDGET_FROM=evaluation/results/.../<stem>_tokens.json bash bash_scripts/run_dspy_copro.sh med-easi
```

- In `auto` mode, the runner looks for budget files as follows:
  - Search order: `evaluation/results/...` first, then `experiment_results/...`.
  - Filter by `--metric` (presence or absence of `_metric-new`) and the number of epochs.
  - The runner stops with an error if it finds no match or multiple matches. If it finds multiple matches, specify the file path.
- Budgeted runs use separate output directories to avoid overwriting existing one-epoch logs.

  | Setting | Output directory (`<METHOD>` component) |
  |---|---|
  | No budget | `<METHOD>` (unchanged) |
  | `TOKEN_BUDGET_FROM` set | `<METHOD>_token-budget` |
  | `auto` + `TOKEN_BUDGET_BATCH=<N>` | `<METHOD>_token-budget-from-batch-<N>` |

When running scripts directly, use the arguments below. Specify either `--token_budget` or `--token_budget_from`, not both.

```bash
python experiment_py/textgrad_vanilla_wo-revert.py --dataset med-easi ... --token_budget_from <stem>_tokens.json
python experiment_py/dspy_gepa.py ... --token_budget 2000000 --token_counter hf:/path/to/served/model
```

### 2.3 Inspect and evaluate the results

```bash
# Summary (token_usage: budget, usage, refused requests, stop position, and breakdown by phase and role).
python result_logging.py <run log>.jsonl
# Per-round and cumulative input token counts.
python result_logging.py <run log>.jsonl --rounds

# Inspect the log directly with jq.
jq -c 'select(.type == "run_end") | {status, extra: .extra.token_usage}' <run log>.jsonl
jq -c 'select(.type == "round") | {round, tokens: .extra.tokens.cumulative_input_tokens}' <run log>.jsonl

# Final evaluation (supports finished and budget_exceeded runs).
python evaluation/evaluation.py --run_log <run log>.jsonl
```

### 2.4 Summarize evaluation budgets (`report`)

The report uses run logs to show what each method spent its budget on, without calling the LLM.

```bash
# Mean and sample standard deviation across seeds/trials per dataset, model, temperature, batch, and method.
python experiment_py/token_budget.py report experiment_results/med-easi/qwen3_32B --csv budgets.csv
# Show each run separately.
python experiment_py/token_budget.py report experiment_results/med-easi --per_run
```

- Inputs can be run logs, `evaluation.py` results (`_res.jsonl`), directories (searched recursively for `*.jsonl`,
  excluding event logs), or globs. Passing both a run log and its `_res.jsonl` counts the run once.
- Settings are inferred from the output path: `<dataset>/<model>/temperature-<T>/batch-<B>_seed-<S>/<method>/`.

| Column | Contents |
|---|---|
| `train rollouts` / `val rollouts` | Number of task model generations (prompts times examples). Train: examples at each TextGrad step and DSPy candidate evaluation on training data (GEPA minibatches, COPRO full training evaluation). Validation: evaluations used by the method (revert decisions in w-revert, minibatch and full validation in TSGD-M, trials and full evaluations in MIPROv2, full validation in GEPA) |
| `full val passes` | Number of evaluations on the entire validation split |
| `distinct train ex.` / `distinct val ex.` | Number of distinct examples scored with references using the task model. Excludes examples only read in proposal prompts (such as MIPROv2's data-aware proposer) |
| `selection` | Split used to select the final prompt (`run_end.best_score_split`; `-` means the last prompt is reported as is) |
| `train tok.` / `val tok.` / `test tok.` | Total tokens per split (input + output; see [Splits](#splits-by_split)) |
| `total tok.` / `requests` | Total budgeted tokens and requests (`train` + `val`) |
| `total+test tok.` | `total tok.` + `test tok.` |
| `val share (input)` | Fraction of input tokens used for validation, since budget B counts input tokens |

- Per-split CSV columns have a `train_`, `val_`, or `test_` prefix followed by `input_tokens`, `output_tokens`,
  `total_tokens`, or `requests`. Other columns include `input_tokens`, `output_tokens`, `total_tokens`, and
  `requests` (budgeted only), `total_with_test_tokens`, and `val_token_share`.
- `token_split`: `recorded` means the report used the run log's `by_split` directly. `derived` means the
  report reconstructed split counts from an older metered run: `val` comes from logged phases (TextGrad)
  or the `evaluation` phase of validation rounds (DSPy), `train` is the budgeted total minus `val`, and `test` is `excluded`.
- Rollouts are counted from `round` and `eval` rows, so they are available for unmetered runs (`metered: no`).
  Token columns are blank for these runs (Smooth-TextGrad runs can be measured with `measure`).
- Test evaluation and COPRO's post-optimization validation check (phase `final_eval`) are not used by the
  method, so they are excluded from rollout counts (CSV column `measure_rollouts`).
- Token counts are not comparable across different counters (`counter`). The report warns if counters are mixed.
- With `--csv`, per-run output (`--per_run`) contains the raw values above. Grouped output has
  `<column>_mean`, `<column>_sd`, and `<column>_n` for each column (for example, `total_tokens_mean`,
  `train_total_tokens_mean`, and `val_total_tokens_mean`).

## 3. What happens when the budget is reached

- A request that would exceed the budget is not sent. The run log ends with `run_end` and
  `status: budget_exceeded`. All earlier `round` and `eval` rows are preserved.
- The exception is suppressed, so **the process exits with code 0** and the sweep moves on to the next run.
- `run_end.optimized_instructions` contains the prompt reported by the method when the run stopped.
  `evaluation.py` evaluates that prompt.

| Method | Prompt reported on stop |
|---|---|
| TextGrad wo-revert | `prompt_after` from the last completed round |
| TextGrad w-revert (metric/judge) | Last accepted prompt (and its validation score) |
| TSGD-M (including tgd and tgd_momentum) | Existing final selection (`--final_selection`) |
| DSPy MIPROv2 | Best fully evaluated candidate so far |
| DSPy GEPA | Best fully validated candidate so far |
| DSPy COPRO | Candidate with the best training score so far (including its output prefix) |

## 4. What the run log records

| Location | Contents |
|---|---|
| `run_start.config.token_budget` | Budget, budget source (budget file, run log, or `--token_budget`), counter, and counting rules |
| `round.extra.tokens` | Usage added in the round (input, output, and total tokens; request counts; breakdowns by split, phase, and role) and `cumulative_input_tokens`. DSPy logs usage since the previous candidate evaluation, including proposal and reflection |
| `run_end.extra.token_usage` | Run-wide budget and usage, `total_tokens` and `total_with_test_tokens`, `by_split` (`train` / `val` / `test`), `refused` requests, breakdown by phase and role, and `excluded` usage. If the budget is exceeded, `stopped_at` records the round, epoch, step, and phase, as well as the refused request's phase and role |

Example phases and roles:

- TextGrad roles:
  - `evaluation`: loss, backward, and optimizer
  - `test`: task model
  - `judge`: w-revert-judge decisions
- TextGrad phases include `forward`, `loss`, `backward_response`, `backward_prompt`, `reduce`, `optimizer`,
  and `validation`. TSGD-M also uses `minibatch_validation` and `full_validation`.
- DSPy phases:
  - `evaluation`: candidate evaluation (role `task`)
  - `proposal`: proposal and reflection (role `prompt` for MIPROv2 and COPRO, `reflection` for GEPA)

## 5. Notes

- **Using the full budget**: B is only a cap, so cheaper methods may finish normally after one epoch.
  To let them run up to B, increase the method-specific limit in the runner:
  - TextGrad: `--max_epochs`
  - MIPROv2: `--num_trials`
  - COPRO: `--depth`
  - GEPA: `--auto` / `--max_metric_calls` / `--max_full_evals`
- **Checking token counts**: Run a Smooth-TextGrad smoke test without a budget, evaluate it, and run `measure`.
  Compare the live and replay counts under `checks.online_usage` in the budget file. The counts should match
  except for the approximate reduction inputs.
- **DSPy's `TOKEN_BUDGET_BATCH`**: Choose the Smooth-TextGrad batch size that supplies B based on the
  design of the comparison.
- **Token counters**: Compare only runs that use the same counter as the budget file. For `hf:`, specify
  the tokenizer of the model actually running on the server.
