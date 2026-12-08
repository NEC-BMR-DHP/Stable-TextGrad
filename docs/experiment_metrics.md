# Automatic evaluation metrics for experiments (`--metric`)

[Back to the README](../README.md). See [Installation](../README.md#installation) for the required packages
(for the TextGrad scripts, the `experiments` and `model-metrics` extras of [Install](../README.md#install) also
work) and [Final Evaluation and Outputs](../README.md#final-evaluation-and-outputs) for held-out test evaluation.
Paths below are relative to the project root.

Use `--metric` to select the automatic metrics used for optimization, validation, and logging by the three DSPy
and the six non-LLM-as-a-judge TextGrad scripts in `experiment_py/`. The metrics are defined in
`experiment_py/metrics_common.py`. The runners in `bash_scripts/` and `bash_scripts_smoke/` use
`METRIC` and `METRIC_DEVICE`, which you can override with environment variables, for example:
`METRIC=old bash bash_scripts/run_textgrad_tsgd-m.sh mimic-cxr`.

| `--metric` | Function | med-easi | mimic-cxr | mimic-iii | Run log name |
|---|---|---|---|---|---|
| `new` (default) | `compute_scores_new` | SARI | Mean of ROUGE, F1-RadGraph, and F1-CheXbert | Mean of ROUGE and F1-RadGraph | Ends in `_metric-new` |
| `old` | `compute_scores_old` | Mean of BLEU-1 through BLEU-4 and ROUGE-1/2/L (legacy metric) | Same as med-easi | Same as med-easi | Unchanged |

- Both choices use the per-example `average` as the optimization score and keep the run log format unchanged.
  The metric is recorded in `run_start.config.metric`. TextGrad variants without revert do not use the metric
  for optimization; it only determines the round's `metric_scores`.
- ROUGE counts as one component: the mean (`rouge_mean`) of the ROUGE-1/2/L F-scores from
  `rouge_score` with `use_stemmer=True`.
- SARI is `evaluate`'s `sari` divided by 100. The source text is the input (`Expert`), as in final evaluation.
- F1-RadGraph is the partial reward from `radgraph.F1RadGraph(reward_level="all", model_type="radgraph")`,
  as in final evaluation.
- F1-CheXbert is the per-example F1 on CheXbert's 14 labels (positive and uncertain count as 1).
  It is 1.0 when neither the reference nor the response has a positive label. Final evaluation's
  `f1chexbert` computes micro F1 across all examples on five findings, so the scores differ.
- Examples with empty responses receive zero for every score.
- F1-RadGraph and F1-CheXbert run on `--metric_device` (`cpu` by default; `cuda`, `cuda:N`, and `auto` are also supported).
  Models load before any LLM calls. The run stops at that point if a required package (`evaluate`, `sacrebleu`,
  `sacremoses`, `radgraph`, or `f1chexbert`) or model is missing.
- `--metric old` leaves the metric calculations, GEPA feedback text, and run log names exactly as before.
