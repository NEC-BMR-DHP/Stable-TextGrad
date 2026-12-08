"""Evaluation budgets of runs: ``python experiment_py/token_budget.py report <run log | directory>...``.

What every run of a comparison spent, and on which data, read from its run log (or from the
result of ``evaluation/evaluation.py``, which holds the same lines).  Nothing is replayed and no
LLM is called.  Per run:

rollouts (task-model generations; one per evaluated (prompt, example))
    Read from the ``round`` / ``eval`` lines, so runs made without a token meter have them too.
    ``train_rollouts``: TextGrad -- the examples of every training step; DSPy -- the candidate
    evaluations on the training split (GEPA's minibatches, COPRO's scoring of every candidate on
    the whole training split).  ``val_rollouts``: the validation evaluations the method acts on
    (TextGrad w-revert's revert checks, TSGD-M's minibatch and full validations, MIPROv2's trials
    and full evaluations, GEPA's full validations); ``full_val_passes``: how many of them covered
    the whole validation split.  ``measure_rollouts``: the evaluations that only measure a prompt
    (the test split, and COPRO's validation check after the optimization, phase ``final_eval``);
    the methods are not charged for them.
labelled examples
    ``train_examples`` / ``val_examples``: the distinct examples of each split the task model was
    run on and scored against their reference (empty when the run log does not tell, e.g. DSPy
    with ``--log_examples none``).  Training examples an optimizer only reads in its proposal
    prompts (e.g. MIPROv2's data-aware proposer) are not counted.
    ``selection_split``: the split the reported prompt was chosen on (``run_end.best_score_split``;
    empty: the method reports its last prompt).
tokens (runs made with a token meter, see ``token_budget.py``)
    Per split, each with ``_input_tokens`` / ``_output_tokens`` / ``_total_tokens`` (input +
    output) / ``_requests``: ``train_*`` -- training steps, optimizer, DSPy proposals /
    reflection and evaluations on the training split --, ``val_*`` -- the validation evaluations
    a method selects / reverts prompts with -- and ``test_*`` -- the test-set evaluations (and
    COPRO's validation check after the optimization), which only measure a prompt and are never
    charged.  ``input_tokens`` / ``output_tokens`` / ``total_tokens`` / ``requests``: the charged
    requests (train + val; a run without ``run_end`` gets the running total of its last round as
    ``input_tokens``); ``total_with_test_tokens`` adds the test tokens.  ``val_token_share`` =
    ``val_input_tokens`` / ``input_tokens`` (the budget counts input tokens).
    ``token_split``: ``recorded`` -- the run log holds ``run_end.extra.token_usage.by_split``
    (runs made since the meter files every request under a split) -- or ``derived`` -- an older
    metered run log: ``val`` from the phases of :data:`TEXTGRAD_VALIDATION_PHASES` (TextGrad) or
    from the phase ``evaluation`` of the rounds that evaluated on the validation split (DSPy),
    ``train`` = charged - ``val``, ``test`` = the excluded requests.

The setting of a run (dataset / model / temperature / batch / seed / method) comes from its
place in the output layout of ``bash_scripts/common_paths.sh``
(``<dataset>/<model>/temperature-<T>/batch-<B>_seed-<S>/<method>/<file>``), else from its
``run_start``.  The runs of one setting (dataset, model, temperature, batch, method; usually
the seeds / trials) are summarized as mean and sample standard deviation (``ddof=1``);
``--per_run`` lists every run instead.  The table goes to stdout (Markdown), ``--csv`` writes
it with one column per statistic.
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import re
import statistics
import sys
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

_SCRIPT_DIR: str = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT: str = os.path.dirname(_SCRIPT_DIR)
for _path in (PROJECT_ROOT, _SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from result_logging import (  # noqa: E402
    PHASE_FINAL_EVAL,
    ROUND_TOKENS_KEY,
    RUN_LOG_EXTENSION,
    TOKEN_BUDGET_CONFIG_KEY,
    TOKEN_USAGE_KEY,
    get_logger,
    is_events_log,
    load_run,
)

log = get_logger("token_budget.report")

# Meter phases of the TextGrad validation evaluations a method acts on: the initial and per-step
# validation of the w-revert scripts (textgrad_common.StepTimer / INITIAL_VALIDATION_PHASE of the
# judge script) and TSGD-M's minibatch / full validations (textgrad_tsgd-m.METER_PHASE_*).  The same
# as token_budget.VALIDATION_PHASES, which files them under the split "val"; used for the older run
# logs without by_split.
TEXTGRAD_VALIDATION_PHASES: Tuple[str, ...] = (
    "initial_validation", "validation", "minibatch_validation", "full_validation")
# Meter phase of the DSPy candidate evaluations (dspy_common.TOKEN_PHASE_EVALUATION; not imported:
# dspy_common imports DSPy).
DSPY_EVALUATION_PHASE = "evaluation"
# Splits of the token usage (token_budget.SPLITS; by_split of run_end.extra.token_usage).
TOKEN_SPLITS: Tuple[str, ...] = ("train", "val", "test")

# <dataset>/<model>/temperature-<T>/batch-<B>_seed-<S>/<method>/<file> (bash_scripts/common_paths.sh).
_LAYOUT = re.compile(r"(?:^|/)(?P<dataset>[^/]+)/(?P<model>[^/]+)/temperature-(?P<temperature>[^/]+)/"
                     r"batch-(?P<batch>[^/]+?)_seed-(?P<seed>[^/]+)/(?P<method>[^/]+)/[^/]+$")
# run_start.args holding the batch knob of each method, when the path does not tell (see <BATCH> in
# bash_scripts/common_paths.sh).
_BATCH_ARGS: Tuple[str, ...] = ("batch_size", "reflection_minibatch_size", "minibatch_size", "train_batch_size")

SETTING_COLUMNS: Tuple[str, ...] = ("dataset", "model", "temperature", "batch", "method")
# Numeric columns of a run, summarized over the runs of a setting.
NUMERIC_COLUMNS: Tuple[str, ...] = (
    "rounds", "process_time_s",
    "train_rollouts", "val_rollouts", "full_val_passes", "measure_rollouts",
    "train_examples", "val_examples",
    "input_tokens", "output_tokens", "total_tokens", "requests",
    "train_input_tokens", "train_output_tokens", "train_total_tokens", "train_requests",
    "val_input_tokens", "val_output_tokens", "val_total_tokens", "val_requests", "val_token_share",
    "test_input_tokens", "test_output_tokens", "test_total_tokens", "test_requests",
    "total_with_test_tokens",
)
# The counts of a token usage entry (token_budget._COUNT_KEYS; not imported, see TEXTGRAD_VALIDATION_PHASES).
_USAGE_KEYS: Tuple[str, ...] = ("input_tokens", "output_tokens", "requests")
RUN_COLUMNS: Tuple[str, ...] = (
    *SETTING_COLUMNS, "seed", "framework", "status", "selection_split", "metered", "token_split", "counter",
    "budget", *NUMERIC_COLUMNS, "path",
)
# The Markdown table: (header, column, kind); kind "tokens" is shown in millions.
_TABLE_COLUMNS: Tuple[Tuple[str, str, str], ...] = (
    ("train rollouts", "train_rollouts", "count"),
    ("val rollouts", "val_rollouts", "count"),
    ("full val passes", "full_val_passes", "count"),
    ("distinct train ex.", "train_examples", "count"),
    ("distinct val ex.", "val_examples", "count"),
    ("train tok. (M)", "train_total_tokens", "tokens"),
    ("val tok. (M)", "val_total_tokens", "tokens"),
    ("total tok. (M)", "total_tokens", "tokens"),
    ("test tok. (M)", "test_total_tokens", "tokens"),
    ("total+test tok. (M)", "total_with_test_tokens", "tokens"),
    ("requests", "requests", "count"),
    ("val share (input)", "val_token_share", "share"),
)


# --------------------------------------------------------------------------- #
# Input files
# --------------------------------------------------------------------------- #
def collect_paths(inputs: Iterable[str]) -> List[str]:
    """The run logs among ``inputs`` (files, directories searched recursively for ``*.jsonl``, globs).

    Event logs (``*_events.jsonl``) are skipped; every file is listed once.
    """
    found: List[str] = []
    for item in inputs:
        matches = sorted(glob.glob(item, recursive=True)) if any(ch in item for ch in "*?[") else [item]
        if not matches:
            log.warning("[report] nothing matches %s", item)
        for match in matches:
            if os.path.isdir(match):
                for root, dirs, files in os.walk(match):
                    dirs.sort()
                    found.extend(os.path.join(root, name) for name in sorted(files)
                                 if name.endswith(RUN_LOG_EXTENSION))
            elif os.path.isfile(match):
                found.append(match)
            else:
                log.warning("[report] no such file or directory: %s", match)
    paths: List[str] = []
    seen: Set[str] = set()
    for path in found:
        key = os.path.normcase(os.path.abspath(path))
        if key not in seen and not is_events_log(path):
            seen.add(key)
            paths.append(path)
    return paths


# --------------------------------------------------------------------------- #
# One run
# --------------------------------------------------------------------------- #
def _int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _layout_fields(path: str) -> Dict[str, str]:
    match = _LAYOUT.search(os.path.abspath(path).replace(os.sep, "/"))
    return match.groupdict() if match else {}


def _task_model(run_start: Mapping[str, Any]) -> Optional[str]:
    models = run_start.get("models") or {}
    for role in ("test", "task", "evaluation"):
        model = models.get(role)
        if isinstance(model, Mapping) and model.get("name"):
            return str(model["name"])
        if isinstance(model, Mapping) and model.get("model"):
            return str(model["model"])
    return None


class _Examples:
    """The distinct examples of one split a run used (``None`` when the run log does not tell)."""

    def __init__(self, size: Optional[int]) -> None:
        self.size = size
        self.indices: Set[int] = set()
        self.unknown = False

    def add(self, count: int, indices: Optional[Sequence[Any]] = None) -> None:
        if count <= 0:
            return
        if self.size is not None and count >= self.size:
            self.indices.update(range(self.size))  # the whole split
        elif indices and len(indices) == count and all(_int(index) is not None for index in indices):
            self.indices.update(int(index) for index in indices)
        else:
            self.unknown = True

    def count(self) -> Optional[int]:
        if self.size is not None and len(self.indices) >= self.size:
            return self.size
        return None if self.unknown else len(self.indices)


def _eval_indices(line: Mapping[str, Any]) -> Optional[List[Any]]:
    examples = line.get("examples") or []
    indices = [example.get("dataset_index") for example in examples if isinstance(example, Mapping)]
    return indices if indices and all(index is not None for index in indices) else None


def _counts(entry: Any) -> Dict[str, int]:
    """The input / output tokens and requests of a usage entry (zeros when it is missing)."""
    entry = entry if isinstance(entry, Mapping) else {}
    return {key: int(entry.get(key) or 0) for key in _USAGE_KEYS}


def _phase_usage(usage: Mapping[str, Any], phases: Iterable[str]) -> Dict[str, int]:
    """The input / output tokens and requests of ``usage.by_phase``, summed over ``phases``."""
    by_phase = usage.get("by_phase") or {}
    rows = [_counts(by_phase.get(phase)) for phase in phases]
    return {key: sum(row[key] for row in rows) for key in _USAGE_KEYS}


def _split_usage(usage: Mapping[str, Any], derived_val: Mapping[str, int]) -> Tuple[Dict[str, Dict[str, int]], str]:
    """The usage per split (:data:`TOKEN_SPLITS`) of ``run_end.extra.token_usage`` and where it comes from.

    ``recorded``: its ``by_split``.  ``derived`` (older run logs without it): ``val`` =
    ``derived_val``, ``train`` = the charged requests - ``val``, ``test`` = the excluded requests.
    """
    by_split = usage.get("by_split")
    if isinstance(by_split, Mapping) and by_split:
        return {split: _counts(by_split.get(split)) for split in TOKEN_SPLITS}, "recorded"
    charged, val = _counts(usage), dict(derived_val)
    return {
        "train": {key: charged[key] - val[key] for key in _USAGE_KEYS},
        "val": val,
        "test": _counts(usage.get("excluded")),
    }, "derived"


def run_row(run: Mapping[str, Any]) -> Dict[str, Any]:
    """The budget of one run (:func:`result_logging.load_run`'s dict): a row of :data:`RUN_COLUMNS`."""
    start = run.get("run_start") or {}
    args = run.get("args") or {}
    sizes = start.get("dataset_sizes") or {}
    layout = _layout_fields(run["path"])
    framework = run.get("framework")
    is_dspy = framework == "dspy"

    train, val = _Examples(_int(sizes.get("train"))), _Examples(_int(sizes.get("val")))
    train_rollouts = val_rollouts = full_val_passes = measure_rollouts = 0
    round_val_usage = dict.fromkeys(_USAGE_KEYS, 0)
    for line in run.get("rounds") or []:
        extra = line.get("extra") or {}
        batch = extra.get("batch") if isinstance(extra.get("batch"), Mapping) else {}
        if is_dspy:
            # Every DSPy round is one candidate evaluation (on train or val).
            split = line.get("eval_split") or batch.get("split")
            size = _int(line.get("eval_size"))
            size = size if size is not None else (_int(batch.get("size")) or 0)
            if split == "val":
                val_rollouts += size
                full_val_passes += int(val.size is not None and size >= val.size)
                val.add(size, batch.get("dataset_indices"))
                tokens = _phase_usage(extra.get(ROUND_TOKENS_KEY) or {}, (DSPY_EVALUATION_PHASE,))
                for key in _USAGE_KEYS:
                    round_val_usage[key] += tokens[key]
            else:
                train_rollouts += size
                train.add(size, batch.get("dataset_indices"))
        else:
            # Every TextGrad round is one training step; its validations are eval lines.
            indices = batch.get("dataset_indices")
            size = _int(batch.get("size"))
            if size is None:
                size = len(indices or extra.get("samples") or [])
            train_rollouts += size
            train.add(size, indices)

    for line in run.get("evals") or []:
        split, n = line.get("split"), _int(line.get("n")) or 0
        if split == "test" or line.get("phase") == PHASE_FINAL_EVAL:
            measure_rollouts += n
        elif is_dspy:
            continue  # DSPy's candidate evaluations are its rounds (schema version 2 also wrote eval lines)
        elif split == "val":
            val_rollouts += n
            full_val_passes += int(val.size is not None and n >= val.size)
            val.add(n, _eval_indices(line))
        elif split == "train":
            train_rollouts += n
            train.add(n, _eval_indices(line))

    usage = ((run.get("run_end") or {}).get("extra") or {}).get(TOKEN_USAGE_KEY)
    config = (start.get("config") or {}).get(TOKEN_BUDGET_CONFIG_KEY)
    config = config if isinstance(config, Mapping) else {}
    row: Dict[str, Any] = {
        "dataset": layout.get("dataset") or run.get("dataset") or run.get("task"),
        "model": layout.get("model") or _task_model(start),
        "temperature": layout.get("temperature") or args.get("temperature"),
        "batch": layout.get("batch") or next((args[name] for name in _BATCH_ARGS if args.get(name) is not None),
                                             None),
        "method": layout.get("method") or run.get("method"),
        "seed": layout.get("seed") or args.get("seed"),
        "framework": framework,
        "status": run.get("status"),
        "selection_split": run.get("best_score_split") or "",
        "metered": "no",
        "token_split": "",
        "counter": config.get("counter"),
        "budget": config.get("budget"),
        "rounds": len(run.get("rounds") or []),
        "process_time_s": run.get("process_time"),
        "train_rollouts": train_rollouts,
        "val_rollouts": val_rollouts,
        "full_val_passes": full_val_passes,
        "measure_rollouts": measure_rollouts,
        "train_examples": train.count(),
        "val_examples": val.count(),
        "path": run["path"],
    }
    if isinstance(usage, Mapping):
        input_tokens = _int(usage.get("input_tokens"))
        output_tokens = _int(usage.get("output_tokens"))
        derived_val = round_val_usage if is_dspy else _phase_usage(usage, TEXTGRAD_VALIDATION_PHASES)
        splits, token_split = _split_usage(usage, derived_val)
        total_tokens = None if input_tokens is None or output_tokens is None else input_tokens + output_tokens
        test_total = splits["test"]["input_tokens"] + splits["test"]["output_tokens"]
        row.update(
            metered="yes",
            token_split=token_split,
            counter=usage.get("counter") or row["counter"],
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            requests=_int(usage.get("requests")),
            val_token_share=(round(splits["val"]["input_tokens"] / input_tokens, 4) if input_tokens else None),
            total_with_test_tokens=None if total_tokens is None else total_tokens + test_total,
        )
        for split, counts in splits.items():
            row.update({f"{split}_{key}": value for key, value in counts.items()})
            row[f"{split}_total_tokens"] = counts["input_tokens"] + counts["output_tokens"]
    else:
        # No run_end (still running / killed): the running total of the last metered round.
        for line in reversed(run.get("rounds") or []):
            tokens = (line.get("extra") or {}).get(ROUND_TOKENS_KEY)
            if isinstance(tokens, Mapping) and tokens.get("cumulative_input_tokens") is not None:
                row.update(metered="partial", input_tokens=_int(tokens["cumulative_input_tokens"]))
                break
    return {column: row.get(column) for column in RUN_COLUMNS}


def load_rows(paths: Sequence[str]) -> List[Dict[str, Any]]:
    """One :func:`run_row` per run; a run given twice (run log and evaluation result) counts once."""
    rows: List[Dict[str, Any]] = []
    seen: Dict[Tuple[Any, Any], str] = {}
    for path in paths:
        try:
            run = load_run(path)
        except (OSError, ValueError) as error:
            log.warning("[report] skipped %s: %s", path, error)
            continue
        start = run.get("run_start")
        if not start:
            log.warning("[report] skipped %s: no run_start line (not a run log)", path)
            continue
        key = (start.get("output"), start.get("time"))
        if key in seen:
            log.info("[report] %s is the same run as %s; counted once", path, seen[key])
            continue
        seen[key] = path
        rows.append(run_row(run))
    return rows


# --------------------------------------------------------------------------- #
# Settings (runs of the same dataset / model / temperature / batch / method)
# --------------------------------------------------------------------------- #
def _mean_sd(values: Sequence[float]) -> Tuple[Optional[float], Optional[float]]:
    if not values:
        return None, None
    mean = statistics.fmean(values)
    return mean, (statistics.stdev(values) if len(values) > 1 else None)


def _sort_key(value: Any) -> Tuple[int, Any]:
    number = None
    try:
        number = float(value)
    except (TypeError, ValueError):
        pass
    return (0, number) if number is not None and math.isfinite(number) else (1, str(value))


def _joined(values: Iterable[Any]) -> str:
    counts = Counter("" if value is None else str(value) for value in values)
    return ", ".join(f"{value or '-'}" + (f" x{count}" if len(counts) > 1 else "")
                     for value, count in sorted(counts.items()))


def summarize_settings(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The runs of every setting (:data:`SETTING_COLUMNS`): their number, and mean / sd of every numeric column."""
    groups: Dict[Tuple[Any, ...], List[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(row.get(column) for column in SETTING_COLUMNS), []).append(row)
    summaries: List[Dict[str, Any]] = []
    for key in sorted(groups, key=lambda key: tuple(_sort_key(part) for part in key)):
        members = groups[key]
        summary: Dict[str, Any] = dict(zip(SETTING_COLUMNS, key))
        summary.update(
            runs=len(members),
            seeds=", ".join(sorted({str(row.get("seed")) for row in members}, key=_sort_key)),
            status=_joined(row.get("status") for row in members),
            selection_split=_joined(row.get("selection_split") for row in members),
            metered=_joined(row.get("metered") for row in members),
            token_split=_joined(row.get("token_split") for row in members if row.get("token_split")),
            counter=_joined(row.get("counter") for row in members if row.get("counter")),
        )
        for column in NUMERIC_COLUMNS:
            values = [float(row[column]) for row in members if isinstance(row.get(column), (int, float))]
            summary[f"{column}_mean"], summary[f"{column}_sd"] = _mean_sd(values)
            summary[f"{column}_n"] = len(values)
        summaries.append(summary)
    return summaries


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def _format(value: Optional[float], kind: str) -> str:
    if value is None:
        return "-"
    if kind == "tokens":
        return f"{value / 1e6:.2f}"
    if kind == "share":
        return f"{value * 100:.1f}%"
    return f"{value:,.0f}"


def _cell(mean: Optional[float], sd: Optional[float], kind: str) -> str:
    text = _format(mean, kind)
    return text if sd is None or mean is None else f"{text} ± {_format(sd, kind)}"


def markdown_table(rows: Sequence[Mapping[str, Any]], *, per_run: bool) -> str:
    """The rows (runs, or the settings of :func:`summarize_settings`) as a Markdown table."""
    lead = [("dataset", "dataset"), ("model", "model"), ("T", "temperature"), ("batch", "batch"),
            ("method", "method")]
    lead += [("seed", "seed"), ("status", "status")] if per_run else [("runs", "runs"), ("status", "status")]
    lead += [("selection", "selection_split")]
    headers = [header for header, _ in lead] + [header for header, _, _ in _TABLE_COLUMNS]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for row in rows:
        cells = [str(row.get(column) if row.get(column) not in (None, "") else "-") for _, column in lead]
        for _, column, kind in _TABLE_COLUMNS:
            if per_run:
                value = row.get(column)
                cells.append(_format(float(value), kind) if isinstance(value, (int, float)) else "-")
            else:
                cells.append(_cell(row.get(f"{column}_mean"), row.get(f"{column}_sd"), kind))
        lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |")
    return "\n".join(lines)


def write_csv(rows: Sequence[Mapping[str, Any]], path: str) -> None:
    columns: List[str] = []
    for row in rows:
        columns.extend(column for column in row if column not in columns)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def add_report_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("paths", nargs="+", metavar="PATH",
                        help="Run logs (<output>.jsonl), results of evaluation/evaluation.py (<stem>_res.jsonl), "
                             "directories (searched recursively for *.jsonl; event logs are skipped) or globs, "
                             "e.g. experiment_results/med-easi/qwen3_32B.")
    parser.add_argument("--per_run", action="store_true",
                        help="List every run instead of the mean / sd over the runs of a setting (dataset, model, "
                             "temperature, batch, method).")
    parser.add_argument("--csv", type=str, default=None, metavar="FILE",
                        help="Also write the table as CSV (every column, mean / sd / number of values separately).")
    return parser


def run_report_command(args: argparse.Namespace) -> int:
    """``report``: print the budgets of the runs of ``args.paths`` (and write ``args.csv``)."""
    paths = collect_paths(args.paths)
    rows = load_rows(paths)
    if not rows:
        log.error("[report] no run log among %s", " ".join(args.paths))
        return 1
    table = rows if args.per_run else summarize_settings(rows)
    if args.per_run:
        table.sort(key=lambda row: tuple(_sort_key(row.get(column)) for column in (*SETTING_COLUMNS, "seed")))
    print(markdown_table(table, per_run=args.per_run))
    counters = {row["counter"] for row in rows if row.get("counter")}
    unmetered = sum(1 for row in rows if row.get("metered") != "yes")
    notes = [f"{len(rows)} run(s) from {len(paths)} file(s)."]
    if len(counters) > 1:
        notes.append(f"WARNING: the token counts come from different counters ({', '.join(sorted(counters))}); "
                     "only the counts of one counter are comparable.")
    if unmetered:
        notes.append(f"{unmetered} run(s) without the token usage of the whole run (metered: no / partial): their "
                     "rollouts are complete, their tokens are missing or partial (Smooth-TextGrad runs: "
                     "python experiment_py/token_budget.py measure).")
    print("\n" + "\n".join(notes))
    if args.csv:
        write_csv(table, args.csv)
        print(f"CSV: {os.path.abspath(args.csv)}")
    return 0
