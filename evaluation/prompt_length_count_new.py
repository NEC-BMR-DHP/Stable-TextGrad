r"""Prompt length (tokens) of every round of run logs of the current format -- without TextGrad or DSPy.

Every experiment script writes one run log per run, ``<output>.jsonl`` (see ``result_logging.py``), e.g.
``experiment_results/med-easi/qwen3_32B/temperature-0.1/batch-100_seed-42/textgrad_smooth_wo-revert/
results_Med-EASi_proposal_async-litellm-vllm-qwen3_32B_epoch-1_batch-100_without_eval.jsonl``; the results of
``evaluation/evaluation.py`` (``<stem>_res.jsonl``: the run log + an ``evaluation_res`` line) are read alike.
For every run log this script takes the prompt of every round, counts its tokens and writes one CSV row per
round, with the columns of ``evaluation/prompt_length_count_old.py`` (the results files ``.json`` of the former
format) plus those of the run logs.  The run logs are only read, and nothing is sent to an LLM.

Prompts of the rounds
---------------------

``round`` 0 is the initial prompt, ``round`` k (k >= 1) the prompt in effect after the k-th ``round`` line of
the run log (its own, 0-based ``round`` is ``run_log_round`` = k - 1):

- round 0: ``run_start.baseline_instructions``, else the prompt the first round started from
  (``extra.batch.prompt``; schema version 2: ``extra.prompt_before``);
- round k: ``extra.prompt_after`` (TextGrad, TSGD-M), else the round's ``instructions`` (DSPy: the evaluated
  candidate) -- the prompt of a round as ``result_logging`` reads it.  The instructions of several predictors
  are joined by a blank line.

``candidate_tokens`` counts the round's ``instructions``, the candidate the optimizer proposed: it differs from
``prompt_tokens`` only when a w-revert script reverted the candidate (``accepted`` false).  Neither the
``event`` lines (in the run log before schema version 3, else in ``<stem>_events.jsonl``) nor the ``eval``
lines are used.

Tokens
------

``prompt_tokens`` counts the prompt text alone -- no chat template, no special tokens
(``TokenCounter.count_text``) -- with a counter of ``experiment_py/token_budget.py`` (``--token_counter``,
else ``$TOKEN_COUNTER``, else ``tiktoken:o200k_base``; see ``docs/token_budget.md``), e.g.
``hf:Qwen/Qwen3-32B`` for the tokenizer of the served model -- as ``evaluation/prompt_length_count_old.py``
does, so that both CSVs compare.  These are not the input tokens the run sent to the LLM (``extra.tokens`` of
the rounds of a metered run: ``python result_logging.py <run log> --rounds``).

Output
------

``<stem>_prompt_length.csv`` next to every run log (the ``_res`` of ``<stem>_res.jsonl`` is dropped;
``--output`` writes the rows of every run log to one CSV instead), one row per round:

- ``file``: the run log (relative to the project root when it is inside it);
- ``method`` / ``dataset``: of ``run_start``;
- ``temperature`` / ``batch_size`` / ``max_epochs`` / ``seed``: of ``run_start.args`` (empty when absent);
- ``round``: 0 = the initial prompt, k = the prompt after round k;
- ``run_log_round``: the ``round`` of the line (empty for round 0), e.g. for
  ``jq -c 'select(.type == "round" and .round == 3)' <run log>``;
- ``epoch`` / ``step``: of the round (empty when not recorded, e.g. DSPy);
- ``source``: where the prompt was read (``run_start.baseline_instructions``, ``extra.prompt_after``,
  ``instructions[0]``, ...);
- ``prompt_tokens`` / ``prompt_chars`` / ``prompt_words``: tokens, characters and whitespace-separated words of
  the prompt;
- ``delta_tokens``: ``prompt_tokens`` minus that of the previous row of the file (empty for its first row);
- ``candidate_tokens``: tokens of the round's ``instructions`` (empty for round 0);
- ``accepted``: ``extra.accepted`` of the round (TextGrad; empty when not recorded);
- ``counter``: the token counter;
- ``prompt``: the prompt itself (only with ``--include_prompt``).

The rows of every run log are also printed on the console as a table (``round`` / ``run_log_round`` /
``epoch`` / ``step`` / ``prompt_tokens`` / ``delta_tokens`` / ``prompt_chars`` / ``prompt_words`` / ``source``,
plus ``candidate_tokens`` / ``accepted`` when a round's candidate was reverted; the columns without any value are
left out), below the name and the settings of the run; ``--no_table`` turns it off.

The prompt ``evaluation/evaluation.py`` evaluates (``run_end.optimized_instructions``) is reported on the
console with the round it equals.  A run log without ``run_end`` (the run is still going on, or was killed) is
counted up to its last round.  A run log that cannot be counted is reported and nothing is written for it; the
others go on and the exit code is 1.

Usage (from the project root; ``evaluation/run_prompt_length_count_new.sh`` calls it)::

    python evaluation/prompt_length_count_new.py \
        experiment_results/med-easi/qwen3_32B/temperature-0.1/batch-100_seed-42/textgrad_smooth_wo-revert/results_Med-EASi_proposal_async-litellm-vllm-qwen3_32B_epoch-1_batch-100_without_eval.jsonl

    # every batch size in one CSV, counted with the tokenizer of Qwen3-32B
    python evaluation/prompt_length_count_new.py \
        experiment_results/med-easi/qwen3_32B/temperature-0.1/*/textgrad_smooth_wo-revert/*.jsonl \
        --token_counter hf:Qwen/Qwen3-32B --output evaluation_res/prompt_length_smooth_wo-revert.csv
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# This script lives in <project root>/evaluation/: the run-log helpers (``result_logging``) are in the project
# root, the token counters (``token_budget``) in experiment_py/.
EVALUATION_DIR: str = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT: str = os.path.dirname(EVALUATION_DIR)
EXPERIMENT_DIR: str = os.path.join(PROJECT_ROOT, "experiment_py")
for _path in (PROJECT_ROOT, EXPERIMENT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# Neither module imports TextGrad or DSPy; token_budget imports tiktoken / transformers only when a counter
# needs them.
from result_logging import (  # noqa: E402
    EVENTS_LOG_SUFFIX,
    RUN_LOG_EXTENSION,
    STATUS_INCOMPLETE,
    describe_error,
    format_duration,
    get_logger,
    is_events_log,
    read_run_log,
    resolve_output_path,
    setup_console_logging,
)
from token_budget import (  # noqa: E402
    DEFAULT_COUNTER_SPEC,
    EVALUATION_RESULT_SUFFIX,
    TOKEN_COUNTER_ENV_VAR,
    TokenBudgetError,
    TokenCounter,
    TokenCounterError,
    build_counter,
    canonical_counter_spec,
)


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
OUTPUT_SUFFIX = "_prompt_length.csv"
CSV_EXTENSION = ".csv"
# Results files of the former format and their per-round logs: evaluation/prompt_length_count_old.py.
LEGACY_RESULTS_EXTENSION = ".json"
LEGACY_ROUNDS_LOG_SUFFIX = "_rounds.jsonl"
OLD_SCRIPT = "evaluation/prompt_length_count_old.py"

# The settings of run_start.args written to every row.
SETTING_ARGS: Tuple[str, ...] = ("temperature", "batch_size", "max_epochs", "seed")
# The columns of the CSV (+ PROMPT_COLUMN with --include_prompt).
COLUMNS: Tuple[str, ...] = ("file", "method", "dataset", *SETTING_ARGS, "round", "run_log_round", "epoch", "step",
                            "source", "prompt_tokens", "prompt_chars", "prompt_words", "delta_tokens",
                            "candidate_tokens", "accepted", "counter")
PROMPT_COLUMN = "prompt"
# The columns of the table printed on the console (those without any value are left out) ...
TABLE_COLUMNS: Tuple[str, ...] = ("round", "run_log_round", "epoch", "step", "prompt_tokens", "delta_tokens",
                                  "candidate_tokens", "accepted", "prompt_chars", "prompt_words", "source")
# ... of which these only when a round's candidate differs from the prompt in effect (a w-revert script reverted it).
CANDIDATE_COLUMNS: Tuple[str, ...] = ("candidate_tokens", "accepted")

log = get_logger("prompt_length")


# --------------------------------------------------------------------------- #
# Errors and records
# --------------------------------------------------------------------------- #
class PromptLengthError(Exception):
    """A run log that cannot be counted; nothing is written for it."""


@dataclass
class RunLogLines:
    """The lines of a run log the count reads."""

    run_start: Dict[str, Any]
    rounds: List[Dict[str, Any]]
    run_end: Optional[Dict[str, Any]]  # None: the run is still going on, or was killed


@dataclass
class RoundPrompt:
    """The prompt of one row: ``round_number`` 0 = the initial prompt, k = the prompt after round k."""

    round_number: int
    source: str                          # where the prompt was read, e.g. "extra.prompt_after"
    text: str
    run_log_round: Optional[int] = None  # the ``round`` of the line (None for round 0)
    epoch: Optional[int] = None
    step: Optional[int] = None
    candidate: Optional[str] = None      # the round's instructions (the optimizer's candidate)
    accepted: Optional[bool] = None      # extra.accepted (TextGrad)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _optional_int(value: Any) -> Optional[int]:
    """``value`` when it is an integer (not a bool), else ``None``."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _prompt_text(value: Any) -> Optional[str]:
    """The text of a recorded prompt: a string, or the prompts of several predictors (a list) joined by a blank line."""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        texts = [text for text in (_prompt_text(item) for item in value) if text is not None]
        return "\n\n".join(texts) if texts else None
    return None


def _same_prompt(first: Optional[str], second: Optional[str]) -> bool:
    """Whether two prompts are the same text (surrounding whitespace aside)."""
    return first is not None and second is not None and first.strip() == second.strip()


def _extra(line: Mapping[str, Any]) -> Mapping[str, Any]:
    """``extra`` of a line (``{}`` when missing)."""
    extra = line.get("extra")
    return extra if isinstance(extra, Mapping) else {}


def display_path(path: str) -> str:
    """``path`` relative to the project root (with ``/``) when it is inside it, else absolute."""
    path = os.path.abspath(path)
    try:
        relative = os.path.relpath(path, PROJECT_ROOT)
    except ValueError:  # another drive (Windows)
        return path
    if relative == os.pardir or relative.startswith(os.pardir + os.sep):
        return path
    return relative.replace(os.sep, "/")


def resolve_input_path(path: str) -> str:
    """``path`` as given (relative to the current directory), else relative to the project root."""
    candidates = [path]
    if not os.path.isabs(path):
        candidates.append(os.path.join(PROJECT_ROOT, path))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    raise PromptLengthError(f"not found: {path} (current directory: {os.getcwd()}, project root: {PROJECT_ROOT})")


def default_output_path(path: str) -> str:
    """``<stem>_prompt_length.csv`` next to the run log (the ``_res`` of an evaluation result is dropped)."""
    directory, filename = os.path.split(os.path.abspath(path))
    stem = os.path.splitext(filename)[0]
    if stem.endswith(EVALUATION_RESULT_SUFFIX):
        stem = stem[:-len(EVALUATION_RESULT_SUFFIX)]
    return os.path.join(directory, stem + OUTPUT_SUFFIX)


# --------------------------------------------------------------------------- #
# Reading a run log
# --------------------------------------------------------------------------- #
def read_lines(path: str) -> RunLogLines:
    """The ``run_start`` / ``round`` / ``run_end`` lines of a run log; :class:`PromptLengthError` when it is none."""
    label = display_path(path)
    extension = os.path.splitext(path)[1].lower()
    if extension == LEGACY_RESULTS_EXTENSION:
        raise PromptLengthError(f"{label}: a results file of the former format ({LEGACY_RESULTS_EXTENSION}); "
                                f"count it with {OLD_SCRIPT}")
    if extension != RUN_LOG_EXTENSION:
        raise PromptLengthError(f"{label}: not a run log ({RUN_LOG_EXTENSION})")
    if is_events_log(path):
        run_log = os.path.splitext(path)[0][:-len(EVENTS_LOG_SUFFIX)] + RUN_LOG_EXTENSION
        raise PromptLengthError(f"{label} is an event log; pass its run log {display_path(run_log)}")
    if path.endswith(LEGACY_ROUNDS_LOG_SUFFIX):
        results_file = path[:-len(LEGACY_ROUNDS_LOG_SUFFIX)] + LEGACY_RESULTS_EXTENSION
        if os.path.isfile(results_file):
            raise PromptLengthError(f"{label}: the per-round log of {display_path(results_file)}, a results file of "
                                    f"the former format; count that file with {OLD_SCRIPT}")
    try:
        lines = read_run_log(path, ("run_start", "round", "run_end"))
    except (OSError, ValueError, AttributeError) as error:  # ValueError: JSON / UTF-8 decoding
        raise PromptLengthError(f"{label}: cannot be read ({describe_error(error)})") from error
    run_start: Optional[Dict[str, Any]] = None
    run_end: Optional[Dict[str, Any]] = None
    rounds: List[Dict[str, Any]] = []
    for line in lines:  # the first run_start line, every round line, the last run_end line
        kind = line.get("type")
        if kind == "run_start" and run_start is None:
            run_start = line
        elif kind == "round":
            rounds.append(line)
        elif kind == "run_end":
            run_end = line
    if run_start is None:
        raise PromptLengthError(f"{label}: no run_start line -- not a run log of the current format (results files "
                                f"of the former format: {OLD_SCRIPT})")
    return RunLogLines(run_start=run_start, rounds=rounds, run_end=run_end)


def _instructions(line: Mapping[str, Any]) -> Tuple[Optional[str], str]:
    """The round's ``instructions`` -- its candidate, several predictors joined -- and the key it was read from."""
    value = line.get("instructions")
    text = _prompt_text(value)
    if text is None:
        return None, ""
    return text, "instructions[0]" if isinstance(value, list) and len(value) == 1 else "instructions"


def _prompt_after(line: Mapping[str, Any]) -> Tuple[Optional[str], str]:
    """The prompt in effect after a round and its key: ``extra.prompt_after``, else the round's ``instructions``."""
    extra = _extra(line)
    for key, value in (("extra.prompt_after", extra.get("prompt_after")), ("prompt_after", line.get("prompt_after"))):
        text = _prompt_text(value)
        if text is not None:
            return text, key
    return _instructions(line)


def _prompt_before(line: Mapping[str, Any]) -> Tuple[Optional[str], str]:
    """The prompt a round started from and its key (``extra.batch.prompt``; schema version 2: ``extra.prompt_before``)."""
    extra = _extra(line)
    batch = extra.get("batch") if isinstance(extra.get("batch"), Mapping) else {}
    for key, value in (("extra.batch.prompt", batch.get("prompt")),
                       ("extra.prompt_before", extra.get("prompt_before"))):
        text = _prompt_text(value)
        if text is not None:
            return text, key
    return None, ""


def round_prompts(lines: RunLogLines, label: str) -> List[RoundPrompt]:
    """The prompt of every row, in order: the initial prompt (round 0), then one per ``round`` line."""
    prompts: List[RoundPrompt] = []
    initial = _prompt_text(lines.run_start.get("baseline_instructions"))
    source = "run_start.baseline_instructions"
    if (initial is None or not initial.strip()) and lines.rounds:
        initial, key = _prompt_before(lines.rounds[0])
        source = f"{key} (first round)"
    if initial is not None and initial.strip():
        prompts.append(RoundPrompt(round_number=0, source=source, text=initial))
    else:
        log.warning("%s: no initial prompt (run_start.baseline_instructions): the CSV has no round 0", label)
    for position, line in enumerate(lines.rounds):
        number = _optional_int(line.get("round"))
        number = position if number is None else number
        text, key = _prompt_after(line)
        if text is None:
            log.warning("%s: round %d holds no prompt (extra.prompt_after / instructions); skipped", label, number)
            continue
        accepted = _extra(line).get("accepted")
        prompts.append(RoundPrompt(round_number=number + 1, source=key, text=text, run_log_round=number,
                                   epoch=_optional_int(line.get("epoch")), step=_optional_int(line.get("step")),
                                   candidate=_instructions(line)[0],
                                   accepted=accepted if isinstance(accepted, bool) else None))
    return prompts


def run_settings(run_start: Mapping[str, Any]) -> Dict[str, Any]:
    """``method`` / ``dataset`` of ``run_start`` and the :data:`SETTING_ARGS` of its ``args``."""
    args = run_start.get("args") if isinstance(run_start.get("args"), Mapping) else {}
    settings: Dict[str, Any] = {"method": run_start.get("method"), "dataset": run_start.get("dataset")}
    for key in SETTING_ARGS:
        value = args.get(key)
        settings[key] = None if isinstance(value, (bool, dict, list)) else value
    return settings


def report_run(lines: RunLogLines, prompts: Sequence[RoundPrompt], counter: TokenCounter, label: str) -> None:
    """Console notes: reverted rounds, an incomplete run, ``run_end.num_rounds`` and the evaluated prompt."""
    reverted = [prompt.round_number for prompt in prompts if prompt.accepted is False]
    if reverted:
        log.info("%s: %d round(s) reverted their candidate (see candidate_tokens): %s", label, len(reverted),
                 ", ".join(str(number) for number in reverted))
    end = lines.run_end
    if end is None:
        log.warning("%s: no run_end line (%s: the run is still going on, or was killed); counted up to its last "
                    "round", label, STATUS_INCOMPLETE)
        return
    num_rounds = _optional_int(end.get("num_rounds"))
    if num_rounds is not None and num_rounds != len(lines.rounds):
        log.warning("%s: run_end.num_rounds is %d, but the run log holds %d round line(s)", label, num_rounds,
                    len(lines.rounds))
    final = _prompt_text(end.get("optimized_instructions"))
    if final is None:
        return
    match = next((prompt for prompt in reversed(prompts) if _same_prompt(prompt.text, final)), None)
    where = "no round's prompt" if match is None else f"the prompt of round {match.round_number}"
    log.info("%s: run_end.optimized_instructions (status %s; what evaluation/evaluation.py evaluates) equals %s: "
             "%s tokens", label, end.get("status"), where, f"{counter.count_text(final):,}")


# --------------------------------------------------------------------------- #
# Counting and writing
# --------------------------------------------------------------------------- #
def count_rows(label: str, prompts: Sequence[RoundPrompt], counter: TokenCounter, settings: Mapping[str, Any],
               include_prompt: bool) -> List[Dict[str, Any]]:
    """One CSV row per prompt (see the module docstring)."""
    rows: List[Dict[str, Any]] = []
    previous: Optional[int] = None
    for prompt in prompts:
        tokens = counter.count_text(prompt.text)
        candidate_tokens: Optional[int] = None
        if prompt.candidate is not None:
            candidate_tokens = tokens if prompt.candidate == prompt.text else counter.count_text(prompt.candidate)
        row: Dict[str, Any] = {
            "file": label,
            **settings,
            "round": prompt.round_number,
            "run_log_round": prompt.run_log_round,
            "epoch": prompt.epoch,
            "step": prompt.step,
            "source": prompt.source,
            "prompt_tokens": tokens,
            "prompt_chars": len(prompt.text),
            "prompt_words": len(prompt.text.split()),
            "delta_tokens": None if previous is None else tokens - previous,
            "candidate_tokens": candidate_tokens,
            "accepted": prompt.accepted,
            "counter": counter.spec,
        }
        if include_prompt:
            row[PROMPT_COLUMN] = prompt.text
        rows.append(row)
        previous = tokens
    return rows


def describe_counts(rows: Sequence[Mapping[str, Any]]) -> str:
    """E.g. ``12 prompt(s) (round 0..11): tokens min 12 / mean 640.3 / max 812; round 0 -> round 11: 12 -> 790``."""
    tokens = [int(row["prompt_tokens"]) for row in rows]
    first, last = rows[0], rows[-1]
    return (f"{len(rows)} prompt(s) (round {first['round']}..{last['round']}): tokens min {min(tokens):,} / mean "
            f"{sum(tokens) / len(tokens):,.1f} / max {max(tokens):,}; round {first['round']} -> round "
            f"{last['round']}: {first['prompt_tokens']:,} -> {last['prompt_tokens']:,}")


def describe_settings(settings: Mapping[str, Any], counter: TokenCounter) -> str:
    """E.g. ``method textgrad_smooth_wo-revert / dataset med-easi / ... / counter tiktoken:o200k_base``."""
    parts = [f"{key} {value}" for key, value in settings.items() if value is not None]
    return " / ".join([*parts, f"counter {counter.spec}"])


def table_columns(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    """:data:`TABLE_COLUMNS`, without :data:`CANDIDATE_COLUMNS` when every candidate is the prompt in effect."""
    reverted = any(row.get("accepted") is False or row.get("candidate_tokens") not in (None, row.get("prompt_tokens"))
                   for row in rows)
    return [column for column in TABLE_COLUMNS if reverted or column not in CANDIDATE_COLUMNS]


def format_table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
    """``rows`` as an aligned text table: the columns without any value are left out, numbers are right-aligned."""
    shown = [column for column in columns if any(row.get(column) not in (None, "") for row in rows)]
    cells = [["" if row.get(column) is None else str(row.get(column)) for column in shown] for row in rows]
    widths = [max([len(column)] + [len(values[index]) for values in cells]) for index, column in enumerate(shown)]
    right = [all(row.get(column) is None or (isinstance(row.get(column), (int, float))
                                             and not isinstance(row.get(column), bool)) for row in rows)
             for column in shown]

    def text_line(values: Sequence[str]) -> str:
        return "  ".join(value.rjust(width) if numeric else value.ljust(width)
                         for value, width, numeric in zip(values, widths, right)).rstrip()

    return "\n".join([text_line(shown), text_line(["-" * width for width in widths]),
                      *(text_line(values) for values in cells)])


def print_table(label: str, details: str, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    """Print the rows of one run log on the console (stdout): its name, its settings, then the table."""
    print(f"\n== {label}\n   {details}\n{format_table(rows, columns)}\n", flush=True)


def write_csv(path: str, rows: Sequence[Mapping[str, Any]], include_prompt: bool) -> str:
    """Write ``rows`` as CSV (``None`` as an empty cell) and return the path.

    The CSV is written to a temporary sibling first and then moved into place, so an interrupted write never
    leaves a truncated file behind.
    """
    columns = list(COLUMNS) + ([PROMPT_COLUMN] if include_prompt else [])
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    try:
        with open(tmp_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({column: "" if row.get(column) is None else row.get(column) for column in columns})
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp_path)
        raise
    return path


def count_file(path: str, counter: TokenCounter, args: argparse.Namespace) -> List[Dict[str, Any]]:
    """The CSV rows of one run log (one per round); :class:`PromptLengthError` when it cannot be counted."""
    label = display_path(path)
    lines = read_lines(path)
    start = lines.run_start
    log.info("%s: %s (schema version %s), %d round line(s), status %s", label, start.get("method"),
             start.get("schema_version"), len(lines.rounds), (lines.run_end or {}).get("status", STATUS_INCOMPLETE))
    prompts = round_prompts(lines, label)
    if not prompts:
        raise PromptLengthError(f"{label}: no prompt to count (neither run_start.baseline_instructions nor a round "
                                "with a prompt)")
    settings = run_settings(start)
    rows = count_rows(label, prompts, counter, settings, args.include_prompt)
    for row in rows:
        log.debug("%s: round %s (%s): %s tokens", label, row["round"], row["source"], f"{row['prompt_tokens']:,}")
    if not args.no_table:
        print_table(label, describe_settings(settings, counter), rows, table_columns(rows))
    log.info("%s: %s", label, describe_counts(rows))
    report_run(lines, prompts, counter, label)
    return rows


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Count the tokens of the prompt of every round of run logs (.jsonl) of the current format -- "
                    "or of their results <stem>_res.jsonl of evaluation/evaluation.py -- and write them as CSV, "
                    "one row per round (round 0 = the initial prompt). Needs neither TextGrad nor DSPy; nothing "
                    "is sent to an LLM. Results files (.json) of the former format: " + OLD_SCRIPT + ".")
    parser.add_argument("paths", nargs="+", metavar="RUN_LOG",
                        help="Run logs (.jsonl). Relative paths are taken from the current directory, then from the "
                             "project root. Event logs (<stem>_events.jsonl) are skipped.")
    parser.add_argument("--token_counter", default=None,
                        help="Token counter of experiment_py/token_budget.py: tiktoken[:<encoding>], "
                             "hf:<tokenizer name or path> (e.g. hf:Qwen/Qwen3-32B, the tokenizer of the served "
                             "model) or chars[:<characters per token>]. Default: $" + TOKEN_COUNTER_ENV_VAR
                             + ", else " + DEFAULT_COUNTER_SPEC + ".")
    parser.add_argument("--output", default=None,
                        help="Write the rows of every run log to this one CSV (relative paths are taken from the "
                             "project root). Default: <stem>_prompt_length.csv next to every run log.")
    parser.add_argument("--include_prompt", action="store_true",
                        help="Also write the prompt itself (column 'prompt').")
    parser.add_argument("--no_table", action="store_true",
                        help="Do not print the rounds of every run log as a table on the console (the CSV is "
                             "written all the same).")
    parser.add_argument("--verbose", action="store_true",
                        help="Also print the tokens of every round.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        spec = canonical_counter_spec(args.token_counter or os.getenv(TOKEN_COUNTER_ENV_VAR) or DEFAULT_COUNTER_SPEC)
    except TokenBudgetError as error:
        parser.error(f"--token_counter: {error}")
    output: Optional[str] = str(resolve_output_path(args.output)) if args.output else None
    if output is not None and os.path.splitext(output)[1].lower() != CSV_EXTENSION:
        parser.error(f"--output must be a {CSV_EXTENSION} file (got {args.output})")
    if hasattr(sys.stdout, "reconfigure"):  # e.g. a cp932 Windows console must not fail on a file name
        sys.stdout.reconfigure(errors="replace")
    setup_console_logging(args.verbose)

    start_time = time.time()
    try:
        counter = build_counter(spec)
    except (TokenBudgetError, TokenCounterError) as error:
        log.error("%s", error)
        log.error("nothing was written")
        return 1
    log.info("token counter: %s", counter.spec)

    combined: List[Dict[str, Any]] = []
    counted: List[str] = []
    failed: List[str] = []
    seen = set()
    for given in args.paths:
        try:
            path = resolve_input_path(given)
        except PromptLengthError as error:
            failed.append(given)
            log.error("%s", error)
            continue
        if is_events_log(path):
            log.info("%s is an event log: skipped", display_path(path))
            continue
        if os.path.normcase(path) in seen:
            log.info("%s is given more than once: counted once", display_path(path))
            continue
        seen.add(os.path.normcase(path))
        try:
            rows = count_file(path, counter, args)
            if output is None:
                written = write_csv(default_output_path(path), rows, args.include_prompt)
                log.info("%s -> %s", display_path(path), display_path(written))
        except PromptLengthError as error:
            failed.append(given)
            log.error("%s", error)
            log.error("nothing was written for %s", display_path(path))
            continue
        except Exception:  # one broken run log must not stop the others
            failed.append(given)
            log.exception("counting the prompts of %s failed; nothing was written for it", display_path(path))
            continue
        counted.append(path)
        if output is not None:
            combined.extend(rows)

    if output is not None and combined:
        try:
            written = write_csv(output, combined, args.include_prompt)
        except OSError as error:
            log.error("cannot write %s (%s)", display_path(output), describe_error(error))
            return 1
        log.info("%d row(s) of %d run log(s) -> %s", len(combined), len(counted), display_path(written))
    if failed:
        log.error("%d of %d run log(s) could not be counted (see above): %s", len(failed), len(failed) + len(counted),
                  ", ".join(failed))
        return 1
    if not counted:
        log.error("no run log was counted")
        return 1
    log.info("done in %s: %d run log(s) counted", format_duration(time.time() - start_time), len(counted))
    return 0


if __name__ == "__main__":
    sys.exit(main())

