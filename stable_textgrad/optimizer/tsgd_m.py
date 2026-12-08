"""TSGD-M: Textual Stochastic Gradient Descent with sampling-based Momentum.

Reference
---------
Ding et al., "Scaling Textual Gradients via Sampling-Based Momentum",
ACM Conference on AI and Agentic Systems (CAIS '26),
https://doi.org/10.1145/3786335.3813168  (Algorithm 1 / Algorithm 2).

What is implemented
-------------------
Vanilla TextGrad (TSGD) always rewrites the *latest* prompt from the textual
gradient of the current minibatch.  TSGD-M keeps a pool ``Phi`` of every prompt
generated so far together with the textual gradient that was computed for it,
and in every iteration

1. draws a small validation minibatch ``B_val`` (shared by everything below),
2. scores the current prompt on ``B_val`` and appends the score to its running
   history (the running mean over minibatches is the momentum "weight"),
3. shortlists ``K`` historical prompts with the Gumbel-Top-K trick, i.e. samples
   them *without replacement* from ``softmax(beta * running_mean)``
   (exploration),
4. scores the remaining shortlisted prompts on the *same* ``B_val`` and then
   generates the next prompt from the shortlist (exploitation):

   * ``promptwise`` -- take the shortlisted prompt with the best fresh score
     ``pi*`` and apply the ordinary TGD update to ``(pi*, g*)`` once;
   * ``blockwise``  -- generate the next prompt in blocks of ``b`` tokens and
     draw the source ``(pi_k, g_k)`` of every block uniformly from the shortlist.

No historical prompt is concatenated into the optimizer's context, so the
context length stays that of vanilla TextGrad.

The optimizer is deliberately independent of datasets and of the forward model:
the caller injects ``sample_minibatch`` (draws ``B_val``) and ``score_fn``
(scores a list of prompt texts on ``B_val``).
"""

import math
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from textgrad import logger
from ..config import validate_engine_or_get_default
from textgrad.engine import EngineLM
from textgrad.variable import Variable

from ..cache_utils import bypass_cache
from .optimizer import Optimizer, get_gradient_and_context_text
from textgrad.optimizer.optimizer_prompts import OPTIMIZER_SYSTEM_PROMPT, construct_tgd_prompt

# ``sample_minibatch() -> minibatch`` (opaque to the optimizer) and
# ``score_fn(prompt_texts, minibatch) -> one score (mean metric) per prompt``.
MinibatchSampler = Callable[[], Any]
ScoreFn = Callable[[Sequence[str], Any], Sequence[float]]


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def short_value(text: str, n_words_offset: int = 10) -> str:
    """Same truncation as :meth:`Variable.get_short_value` (first/last ``n`` words)."""
    words = text.split(" ")
    if len(words) <= 2 * n_words_offset:
        return text
    return " ".join(words[:n_words_offset]) + " (...) " + " ".join(words[-n_words_offset:])


def to_builtin(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays (and NaN/inf) into JSON-safe builtins."""
    if isinstance(obj, dict):
        return {str(key): to_builtin(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_builtin(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return to_builtin(obj.tolist())
    if isinstance(obj, np.generic):
        return to_builtin(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def gumbel_top_k(
    logits: Sequence[float],
    k: int,
    rng: np.random.Generator,
    beta: float = 1.0,
    return_perturbed: bool = False,
):
    """Gumbel-Top-K trick (Kool et al., 2019; Proposition 1 of the TSGD-M paper).

    Adds i.i.d. Gumbel(0, 1) noise to ``beta * logits`` and returns the indices of
    the ``k`` largest perturbed values.  The returned indices are an ordered sample
    *without replacement* from ``Categorical(softmax(beta * logits))``.

    :param logits: unnormalised scores (larger = more likely).
    :param k: number of distinct indices to return (clipped to ``len(logits)``).
    :param rng: numpy random generator providing the noise.
    :param beta: inverse temperature.  ``beta=0`` samples uniformly at random and
        ``beta=inf`` is a deterministic top-k.
    :param return_perturbed: additionally return the perturbed scores.
    """
    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    n = values.size
    if n == 0 or k <= 0:
        return ([], values) if return_perturbed else []
    k = min(int(k), n)
    if math.isfinite(beta):
        perturbed = beta * values + rng.gumbel(loc=0.0, scale=1.0, size=n)
    else:  # beta = inf: no exploration
        perturbed = values.copy()
    order = np.argsort(-perturbed, kind="stable")[:k]
    chosen = [int(i) for i in order]
    return (chosen, perturbed) if return_perturbed else chosen


# --------------------------------------------------------------------------- #
# The prompt pool (the cache ``Phi`` of Algorithm 1)
# --------------------------------------------------------------------------- #
@dataclass
class PromptRecord:
    """One historical prompt of the pool."""

    pid: int
    text: str
    parent_id: Optional[int] = None
    created_step: int = 0
    # textual gradient (incl. its context) that was computed while this prompt
    # was the current prompt; the (prompt, gradient) pair is what a later update
    # is generated from.
    gradient_text: Optional[str] = None
    gradient_step: Optional[int] = None
    # minibatch validation scores collected so far (one entry per evaluation)
    scores: List[float] = field(default_factory=list)
    score_steps: List[int] = field(default_factory=list)
    # accuracy on the *full* validation set (used for the final selection only)
    full_val_score: Optional[float] = None
    full_val_step: Optional[int] = None
    times_selected: int = 0

    @property
    def n_evals(self) -> int:
        return len(self.scores)

    @property
    def mean_score(self) -> Optional[float]:
        return float(np.mean(self.scores)) if self.scores else None


class PromptPool:
    """All prompts seen so far, deduplicated by text.

    Every distinct prompt text is one class of the categorical distribution the
    Gumbel-Top-K trick samples from; a prompt that is produced twice is *not*
    counted twice.
    """

    ESTIMATORS = ("running_mean", "single")

    def __init__(self, estimator: str = "running_mean"):
        if estimator not in self.ESTIMATORS:
            raise ValueError(f"estimator must be one of {self.ESTIMATORS}, got {estimator!r}")
        # ``running_mean``: average of all minibatch scores of a prompt (Sec. 5.3).
        # ``single``: only the most recent minibatch score (ablation, Table 5).
        self.estimator = estimator
        self._records: List[PromptRecord] = []
        self._by_text: Dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self):
        return iter(self._records)

    @property
    def records(self) -> List[PromptRecord]:
        return list(self._records)

    def get(self, pid: int) -> PromptRecord:
        return self._records[pid]

    def find(self, text: str) -> Optional[PromptRecord]:
        pid = self._by_text.get(text)
        return None if pid is None else self._records[pid]

    def add(self, text: str, *, parent_id: Optional[int] = None, step: int = 0) -> Tuple[PromptRecord, bool]:
        """Insert ``text`` unless it is already in the pool.  Returns ``(record, is_new)``."""
        existing = self.find(text)
        if existing is not None:
            return existing, False
        record = PromptRecord(pid=len(self._records), text=text, parent_id=parent_id, created_step=int(step))
        self._records.append(record)
        self._by_text[text] = record.pid
        return record, True

    def record_score(self, pid: int, score: float, step: int) -> None:
        record = self._records[pid]
        record.scores.append(float(score))
        record.score_steps.append(int(step))

    def estimate(self, pid: int) -> Optional[float]:
        """Validation-accuracy estimate of a prompt, ``None`` if it was never scored."""
        record = self._records[pid]
        if not record.scores:
            return None
        if self.estimator == "single":
            return record.scores[-1]
        return float(np.mean(record.scores))

    def eligible(self) -> List[PromptRecord]:
        """Prompts that have at least one score (i.e. that can be sampled)."""
        return [record for record in self._records if record.scores]

    def select_final(self, mode: str = "full_val", *, current_pid: Optional[int] = None,
                     min_evals: int = 1) -> PromptRecord:
        """Pick the prompt to report at the end of training.

        * ``full_val``     -- best accuracy on the full validation set (ties: higher
          running mean, then the earlier prompt); falls back to ``running_mean``
          when nothing was validated on the full set.
        * ``running_mean`` -- best running mean of the minibatch scores among the
          prompts evaluated at least ``min_evals`` times.
        * ``last``         -- the most recent prompt.
        """
        if not self._records:
            raise ValueError("the prompt pool is empty")

        def mean_or_worst(record: PromptRecord) -> float:
            return record.mean_score if record.mean_score is not None else -math.inf

        if mode == "last":
            if current_pid is not None:
                return self._records[current_pid]
            return max(self._records, key=lambda r: (r.created_step, r.pid))

        if mode == "full_val":
            validated = [r for r in self._records if r.full_val_score is not None]
            if validated:
                return min(validated, key=lambda r: (-r.full_val_score, -mean_or_worst(r), r.created_step, r.pid))
            mode = "running_mean"

        if mode == "running_mean":
            scored = [r for r in self._records if r.n_evals >= max(1, min_evals)] or self.eligible()
            if scored:
                return min(scored, key=lambda r: (-mean_or_worst(r), r.created_step, r.pid))
            return self._records[0]

        raise ValueError(f"unknown final-selection mode {mode!r}")

    def to_list(self, include_text: bool = True) -> List[Dict[str, Any]]:
        """JSON-friendly dump of the pool (gradients are omitted, they live in the round log)."""
        rows = []
        for record in self._records:
            row = {
                "pid": record.pid,
                "parent_id": record.parent_id,
                "created_step": record.created_step,
                "n_evals": record.n_evals,
                "mean_score": record.mean_score,
                "scores": list(record.scores),
                "score_steps": list(record.score_steps),
                "full_val_score": record.full_val_score,
                "full_val_step": record.full_val_step,
                "times_selected": record.times_selected,
                "gradient_step": record.gradient_step,
            }
            if include_text:
                row["text"] = record.text
            rows.append(row)
        return to_builtin(rows)


# --------------------------------------------------------------------------- #
# The optimizer
# --------------------------------------------------------------------------- #
class TSGDMOptimizer(Optimizer):
    """Textual SGD with sampling-based momentum (see the module docstring).

    Drop-in replacement for :class:`TextualGradientDescent` for a single text
    variable: run the forward pass and ``backward()`` as usual, then call
    :meth:`step`.  :meth:`step` returns a JSON-friendly ``dict`` describing the
    iteration (shortlist, scores, chosen parent, generation details, ...).

    :param parameters: exactly one text variable (the system prompt).
    :param engine: engine used for the update (the "backward" LLM).  Its sampling
        temperature must be > 0, otherwise re-using the same historical prompt
        yields the same update every time.
    :param sample_minibatch: callable returning a fresh validation minibatch.
    :param score_fn: callable ``(prompt_texts, minibatch) -> scores`` (mean metric
        in ``[0, 1]`` per prompt) that runs the *forward* model with each prompt.
    :param momentum_k: shortlist size ``K`` of the Gumbel-Top-K trick (window size).
    :param beta: inverse temperature of the softmax the shortlist is drawn from.
    :param score_scale: scores are multiplied by this before the softmax, so that
        ``beta`` acts on percentage points when ``score_scale=100``.
    :param selection: ``gumbel_topk`` (TSGD-M), ``gumbel_max`` (K=1 Gumbel-Max,
        ablation) or ``argmax`` (deterministic best running mean, ablation).
    :param exploit: how ``pi*`` is chosen from the shortlist in promptwise mode --
        ``fresh_argmax`` (best score on the shared fresh minibatch, TSGD-M) or
        ``gumbel_max`` (Gumbel-Max on the running means, ablation).
    :param val_estimator: ``running_mean`` (TSGD-M) or ``single`` (latest minibatch only).
    :param generation: ``promptwise`` or ``blockwise``.
    :param block_size: tokens per block (blockwise only).
    :param max_gen_tokens: generation budget of one update (blockwise only; the
        promptwise update uses the engine's own ``max_tokens``).
    :param num_candidates: number of children to generate per step (``c`` of
        Algorithm 2); with ``c > 1`` the child that scores best on the shared
        minibatch is kept.
    :param show_full_variable: show the *full* historical prompt in the update
        prompt instead of TextGrad's "first/last 10 words" view.
    :param max_parse_retries: re-generate up to this many times when the reply has
        no ``<IMPROVED_VARIABLE>`` block; afterwards the parent prompt is kept.
    :param seed: seed (or ``SeedSequence``) of the generator that drives the Gumbel
        noise and the block sources.
    """

    SELECTIONS = ("gumbel_topk", "gumbel_max", "argmax")
    EXPLOITS = ("fresh_argmax", "gumbel_max")
    GENERATIONS = ("promptwise", "blockwise")

    def __init__(
        self,
        parameters: List[Variable],
        engine: Union[EngineLM, str] = None,
        *,
        sample_minibatch: MinibatchSampler,
        score_fn: ScoreFn,
        momentum_k: int = 5,
        beta: float = 1.0,
        score_scale: float = 100.0,
        selection: str = "gumbel_topk",
        exploit: str = "fresh_argmax",
        val_estimator: str = "running_mean",
        generation: str = "promptwise",
        block_size: int = 50,
        max_gen_tokens: int = 2000,
        num_candidates: int = 1,
        show_full_variable: bool = False,
        constraints: List[str] = None,
        new_variable_tags: List[str] = None,
        optimizer_system_prompt: str = OPTIMIZER_SYSTEM_PROMPT,
        in_context_examples: List[str] = None,
        max_parse_retries: int = 2,
        seed: Any = None,
        verbose: int = 0,
    ):
        super().__init__(parameters)
        if len(self.parameters) != 1:
            raise ValueError("TSGDMOptimizer optimizes exactly one text variable (the prompt pool is per variable).")
        if selection not in self.SELECTIONS:
            raise ValueError(f"selection must be one of {self.SELECTIONS}, got {selection!r}")
        if exploit not in self.EXPLOITS:
            raise ValueError(f"exploit must be one of {self.EXPLOITS}, got {exploit!r}")
        if generation not in self.GENERATIONS:
            raise ValueError(f"generation must be one of {self.GENERATIONS}, got {generation!r}")
        if momentum_k < 1:
            raise ValueError("momentum_k must be >= 1")
        if num_candidates < 1:
            raise ValueError("num_candidates must be >= 1")
        if block_size < 1 or max_gen_tokens < 1:
            raise ValueError("block_size and max_gen_tokens must be >= 1")

        if new_variable_tags is None:
            new_variable_tags = ["<IMPROVED_VARIABLE>", "</IMPROVED_VARIABLE>"]

        self.engine = validate_engine_or_get_default(engine)
        if generation == "blockwise":
            if not hasattr(self.engine, "continue_generate"):
                raise NotImplementedError(
                    f"{type(self.engine).__name__} cannot continue a partially written assistant message "
                    "(no `continue_generate`), which blockwise generation needs (currently implemented for the "
                    "LiteLLM/vLLM engine).  Use generation='promptwise' instead."
                )
            if any(tag != tag.strip() for tag in new_variable_tags):
                raise ValueError("new_variable_tags must not start/end with whitespace for blockwise generation")
        self._warn_if_deterministic()

        self.sample_minibatch = sample_minibatch
        self.score_fn = score_fn
        self.momentum_k = int(momentum_k)
        self.beta = float(beta)
        self.score_scale = float(score_scale)
        self.selection = selection
        self.exploit = exploit
        self.generation = generation
        self.block_size = int(block_size)
        self.max_gen_tokens = int(max_gen_tokens)
        self.num_candidates = int(num_candidates)
        self.show_full_variable = bool(show_full_variable)
        self.max_parse_retries = int(max_parse_retries)
        self.verbose = verbose

        self.constraints = constraints if constraints is not None else []
        self.do_constrained = len(self.constraints) > 0
        self.new_variable_tags = list(new_variable_tags)
        self.optimizer_system_prompt = optimizer_system_prompt.format(
            new_variable_start_tag=self.new_variable_tags[0],
            new_variable_end_tag=self.new_variable_tags[1],
        )
        self.in_context_examples = in_context_examples if in_context_examples is not None else []
        self.do_in_context_examples = len(self.in_context_examples) > 0

        self.rng = np.random.default_rng(seed)
        self.pool = PromptPool(estimator=val_estimator)
        self.iteration = 0
        self.last_info: Optional[Dict[str, Any]] = None
        root, _ = self.pool.add(self.parameters[0].value, parent_id=None, step=0)
        self._current_pid = root.pid

    # ------------------------------------------------------------------ utils
    def _warn_if_deterministic(self) -> None:
        temperature = getattr(self.engine, "default_temperature", None)
        if not temperature:
            warnings.warn(
                "TSGDMOptimizer: the update engine samples with temperature 0/None. Updates generated from the same "
                "historical (prompt, gradient) pair will then be (nearly) identical and the pool stops growing. "
                "Use a temperature > 0.",
                RuntimeWarning,
                stacklevel=3,
            )

    @property
    def constraint_text(self) -> str:
        ordered = [f"Constraint {i + 1}: {constraint}" for i, constraint in enumerate(self.constraints)]
        return "\n".join(ordered)

    @property
    def current_record(self) -> PromptRecord:
        return self.pool.get(self._current_pid)

    def best_record(self, mode: str = "full_val", min_evals: int = 1) -> PromptRecord:
        """Prompt to report (see :meth:`PromptPool.select_final`)."""
        return self.pool.select_final(mode, current_pid=self._current_pid, min_evals=min_evals)

    def zero_grad(self):
        """Clear gradients *and* their contexts (otherwise old contexts pile up in memory)."""
        for parameter in self.parameters:
            parameter.gradients = set()
            parameter.gradients_context = defaultdict(lambda: None)

    def _gradient_text(self, variable: Variable) -> str:
        text = get_gradient_and_context_text(variable)
        if isinstance(text, str):
            return text
        raise NotImplementedError("TSGDMOptimizer only supports text gradients (no multimodal contexts).")

    def _score(self, prompts: Sequence[str], minibatch: Any) -> List[float]:
        scores = list(self.score_fn(list(prompts), minibatch))
        if len(scores) != len(prompts):
            raise RuntimeError(f"score_fn returned {len(scores)} scores for {len(prompts)} prompts")
        cleaned = []
        for score in scores:
            score = float(score)
            if not math.isfinite(score):
                logger.warning("TSGDMOptimizer: non-finite validation score replaced by 0.0")
                score = 0.0
            cleaned.append(score)
        return cleaned

    # ----------------------------------------------------- shortlist / exploit
    def _select_shortlist(self) -> Tuple[List[PromptRecord], Dict[int, float], Dict[int, float]]:
        """Exploration step: shortlist historical prompts by their (noisy) running mean.

        Returns ``(shortlist, estimates, perturbed)`` where the two dicts map a prompt id
        to the estimate the sampler saw and to its Gumbel-perturbed logit (for logging).
        """
        eligible = self.pool.eligible()
        estimates = np.array([self.pool.estimate(record.pid) for record in eligible], dtype=np.float64)
        logits = estimates * self.score_scale
        if self.selection == "argmax":
            chosen = [int(np.argsort(-logits, kind="stable")[0])]
            perturbed = logits
        elif self.selection == "gumbel_max":
            chosen, perturbed = gumbel_top_k(logits, 1, self.rng, self.beta, return_perturbed=True)
        else:
            chosen, perturbed = gumbel_top_k(logits, self.momentum_k, self.rng, self.beta, return_perturbed=True)
        shortlist = [eligible[i] for i in chosen]
        estimate_by_pid = {record.pid: float(estimates[i]) for i, record in enumerate(eligible)}
        perturbed_by_pid = {record.pid: float(perturbed[i]) for i, record in enumerate(eligible)}
        return shortlist, estimate_by_pid, perturbed_by_pid

    def _exploit(self, shortlist: List[PromptRecord], fresh: Dict[int, float]) -> PromptRecord:
        """Promptwise exploitation: pick ``pi*`` out of the shortlist."""
        if self.exploit == "fresh_argmax":
            # Best score on the shared fresh minibatch (Bayes-optimal, Theorem D.1);
            # ties -> higher running mean -> earlier prompt.
            return max(shortlist, key=lambda r: (fresh[r.pid], self.pool.estimate(r.pid), -r.pid))
        logits = np.array([self.pool.estimate(r.pid) for r in shortlist], dtype=np.float64) * self.score_scale
        chosen = gumbel_top_k(logits, 1, self.rng, self.beta)
        return shortlist[chosen[0]]

    # ------------------------------------------------------------- generation
    def _build_update_prompt(self, record: PromptRecord, variable: Variable) -> str:
        """The ordinary TGD update prompt for the stored ``(prompt, gradient)`` pair."""
        optimizer_information = {
            "variable_desc": variable.get_role_description(),
            "variable_value": record.text,
            "variable_grad": record.gradient_text or "",
            "variable_short": record.text if self.show_full_variable else short_value(record.text),
            "constraint_text": self.constraint_text,
            "new_variable_start_tag": self.new_variable_tags[0],
            "new_variable_end_tag": self.new_variable_tags[1],
            "in_context_examples": "\n".join(self.in_context_examples),
        }
        return construct_tgd_prompt(
            do_constrained=self.do_constrained,
            do_in_context_examples=self.do_in_context_examples,
            **optimizer_information,
        )

    def _parse_between_tags(self, text: Any) -> Optional[str]:
        if not isinstance(text, str):
            return None
        try:
            value = text.split(self.new_variable_tags[0])[1].split(self.new_variable_tags[1])[0].strip()
        except IndexError:
            return None
        return value or None

    def _generate_promptwise(self, parent: PromptRecord, variable: Variable) -> Tuple[Optional[str], Dict[str, Any]]:
        """One ordinary TGD update of ``(parent.text, parent.gradient_text)``."""
        prompt = self._build_update_prompt(parent, variable)
        gen_info: Dict[str, Any] = {
            "mode": "promptwise", "attempts": 0, "parse_failed": True,
            "update_prompt_chars": len(prompt), "raw_output": "",
        }
        for attempt in range(self.max_parse_retries + 1):
            gen_info["attempts"] = attempt + 1
            # The cache must be off: the same (parent, gradient) pair is legitimately
            # sampled again and again and each time needs a *new* sample.
            with bypass_cache():
                raw = self.engine(prompt, system_prompt=self.optimizer_system_prompt)
            gen_info["raw_output"] = raw if isinstance(raw, str) else str(raw)
            logger.info("TSGDMOptimizer promptwise response", extra={"optimizer.response": gen_info["raw_output"]})
            text = self._parse_between_tags(raw)
            if text:
                gen_info["parse_failed"] = False
                return text, gen_info
        return None, gen_info

    def _generate_blockwise(self, shortlist: List[PromptRecord], variable: Variable) -> Tuple[Optional[str], Dict[str, Any]]:
        """Generate the update block by block, drawing each block's source from the shortlist."""
        start_tag, end_tag = self.new_variable_tags
        prompts = [self._build_update_prompt(record, variable) for record in shortlist]
        n_blocks = max(1, int(math.ceil(self.max_gen_tokens / float(self.block_size))))
        gen_info: Dict[str, Any] = {
            "mode": "blockwise", "attempts": 0, "parse_failed": True, "block_size": self.block_size,
            "block_sources": [], "n_blocks": 0, "finish_reason": None, "raw_output": "",
        }
        for attempt in range(self.max_parse_retries + 1):
            gen_info["attempts"] = attempt + 1
            generated = start_tag
            sources: List[int] = []
            finish = None
            for _ in range(n_blocks):
                choice = int(self.rng.integers(len(shortlist)))
                sources.append(int(shortlist[choice].pid))
                # Chat templates (HF ``continue_final_message``) drop trailing whitespace of the
                # open assistant message, so the model re-generates it: send the stripped prefix
                # and keep the stripped text so that both sides agree on what was written.
                prefix = generated.rstrip()
                with bypass_cache():
                    piece, finish = self.engine.continue_generate(
                        prompts[choice],
                        prefix,
                        system_prompt=self.optimizer_system_prompt,
                        max_tokens=self.block_size,
                    )
                generated = prefix + (piece or "")
                if end_tag in generated[len(start_tag):]:
                    break
                if finish != "length":  # the model stopped by itself
                    break
            logger.info("TSGDMOptimizer blockwise response", extra={"optimizer.response": generated})
            gen_info.update(block_sources=sources, n_blocks=len(sources), finish_reason=finish, raw_output=generated)
            text = self._parse_between_tags(generated)
            if text:
                gen_info["parse_failed"] = False
                return text, gen_info
        return None, gen_info

    # ------------------------------------------------------------------- step
    def step(self) -> Dict[str, Any]:
        """One TSGD-M iteration (lines 3-18 of Algorithm 2); updates the variable in place.

        Must be called after ``backward()`` so that the variable carries the textual
        gradient of the current training minibatch.
        """
        variable = self.parameters[0]
        t = self.iteration
        info: Dict[str, Any] = {"iteration": t, "generation": self.generation, "selection": self.selection}

        # (1) the current prompt pi_t and the textual gradient g_t computed for it
        current, _ = self.pool.add(variable.value, parent_id=None, step=t)
        current.gradient_text = self._gradient_text(variable)
        current.gradient_step = t
        self._current_pid = current.pid

        # (2) one fresh validation minibatch, shared by every evaluation of this iteration
        minibatch = self.sample_minibatch()
        try:
            info["val_minibatch_size"] = len(minibatch)
        except TypeError:
            pass

        # (3) score pi_t on it and add the score to its history
        current_score = self._score([current.text], minibatch)[0]
        self.pool.record_score(current.pid, current_score, t)

        # (4) exploration: shortlist historical prompts (Gumbel-Top-K on the running means)
        shortlist, estimates, perturbed = self._select_shortlist()

        # (5) score the rest of the shortlist on the *same* minibatch (pi_t is not scored twice)
        fresh: Dict[int, float] = {current.pid: current_score}
        others = [record for record in shortlist if record.pid != current.pid]
        if others:
            for record, score in zip(others, self._score([r.text for r in others], minibatch)):
                self.pool.record_score(record.pid, score, t)
                fresh[record.pid] = score

        info["pool_size"] = len(self.pool)
        info["current"] = {"pid": current.pid, "fresh_score": current_score}
        info["shortlist"] = [
            {
                "pid": record.pid,
                "estimate_before": estimates.get(record.pid),
                "perturbed_logit": perturbed.get(record.pid),
                "fresh_score": fresh.get(record.pid),
                "estimate_after": self.pool.estimate(record.pid),
                "n_evals": record.n_evals,
            }
            for record in shortlist
        ]

        # (6) exploitation + generation of c candidate children
        if self.generation == "promptwise":
            parent = self._exploit(shortlist, fresh)
            parent.times_selected += 1
            info["parent_pid"] = parent.pid
            fallback_text = parent.text
            candidates = [self._generate_promptwise(parent, variable) for _ in range(self.num_candidates)]
        else:
            fallback_text = current.text
            candidates = [self._generate_blockwise(shortlist, variable) for _ in range(self.num_candidates)]
        info["candidates"] = [dict(gen_info, text_chars=len(text) if text else 0) for text, gen_info in candidates]

        # (7) keep the best candidate (c=1: the only one); fall back to the parent if generation failed
        valid = [(text, gen_info) for text, gen_info in candidates if text]
        if not valid:
            child_text, chosen_info = fallback_text, {}
            info["fallback"] = True
        elif len(valid) == 1:
            child_text, chosen_info = valid[0]
        else:
            candidate_scores = self._score([text for text, _ in valid], minibatch)
            best = int(np.argmax(candidate_scores))
            child_text, chosen_info = valid[best]
            info["candidate_scores"] = candidate_scores

        if self.generation == "blockwise":
            sources = chosen_info.get("block_sources") or []
            for pid in sources:
                self.pool.get(pid).times_selected += 1
            parent_pid = max(set(sources), key=lambda pid: (sources.count(pid), -pid)) if sources else current.pid
            info["parent_pid"] = parent_pid
        else:
            parent_pid = info["parent_pid"]

        # (8) install the child as the new current prompt
        child, is_new = self.pool.add(child_text, parent_id=parent_pid, step=t + 1)
        variable.set_value(child_text)
        self._current_pid = child.pid
        self.iteration += 1
        info["child"] = {
            "pid": child.pid, "is_new": is_new, "parent_pid": parent_pid,
            "identical_to_current": child.pid == current.pid, "chars": len(child_text),
        }
        info = to_builtin(info)
        self.last_info = info

        if self.verbose:
            print(
                f"[TSGD-M] iter {t}: pool={len(self.pool)} current={current.pid}({current_score:.4f}) "
                f"shortlist={[r.pid for r in shortlist]} parent={parent_pid} -> child={child.pid} (new={is_new})"
            )
        return info

