"""
Batch the backward pass by stage.
As an alternative to tg.sum(losses).backward(), group LLM calls into two
batches: one from loss to response and one from response to system prompt.

- The backward engine must implement batch_generate(prompts, system_prompt=...).
  Otherwise, run_batch_backward returns False so the caller can fall back to
  the standard backward pass.
- The computation graph must have two stages: system_prompt -> response_i -> loss_i.
- The optional stage_timer wraps each stage (B, C, and hierarchical reduction)
  in ``with stage_timer(stage_name):`` to log its elapsed time.
- The optional gradient_transform in run_batch_backward_proposal rewrites stage B
  and C gradients before registration for ablations such as severity-tag shuffling.
"""


from contextlib import nullcontext
from typing import Callable, ContextManager, List, Optional
from textgrad.variable import Variable
from .llm_ops import LLMCall
from .llm_backward_prompts import CONVERSATION_TEMPLATE, BACKWARD_SYSTEM_PROMPT, BACKWARD_SYSTEM_PROMPT_PROPOSAL
from .reduce_prompts import construct_reduce_prompt, REDUCE_MEAN_SYSTEM_PROMPT, REDUCE_MEAN_SYSTEM_PROMPT_PROPOSAL
from .algebra import _reduce_gradients_mean


# ----------------------------------------------------------------------------
# Per-stage timing hook (stage_timer)
# ----------------------------------------------------------------------------
# The experiment scripts pass StepTimer.timed from experiment_py/textgrad_common.py
# to record each stage's elapsed time and LLM call count in INFO logs and the
# round's timings / timing_details. Omitting the hook leaves the calls unchanged.
STAGE_BACKWARD_RESPONSE = "backward_response"  # Stage B: loss_i -> response_i
STAGE_BACKWARD_PROMPT = "backward_prompt"      # Stage C: response_i -> system_prompt
STAGE_REDUCE = "reduce"                        # Hierarchical reduction of two or more gradients

# stage_timer(stage_name) returns a context manager for that stage.
StageTimer = Callable[[str], ContextManager]

# gradient_transform(stage_name, sample_idx, text) returns the text to register.
# The stage is STAGE_BACKWARD_RESPONSE (B) or STAGE_BACKWARD_PROMPT (C).
# sample_idx is the position in losses / responses.
GradientTransform = Callable[[str, int, str], str]


def _stage(stage_timer: Optional[StageTimer], name: str) -> ContextManager:
    """Return ``stage_timer(name)`` or a no-op context if the hook is absent."""
    return stage_timer(name) if stage_timer is not None else nullcontext()


def _register_gradient(target: Variable, gradient_text: str, backward_info: dict):
    """Register a gradient in the same format as _backward_through_llm_base/chain."""
    conversation = CONVERSATION_TEMPLATE.format(**backward_info)
    var_grad = Variable(
        value=gradient_text,
        role_description=f"feedback to {target.get_role_description()}",
    )
    target.gradients.add(var_grad)
    target.gradients_context[var_grad] = {
        "context": conversation,
        "response_desc": backward_info["response_desc"],
        "variable_desc": backward_info["variable_desc"],
    }


def _base_backward_info(response_like: Variable, target: Variable, prompt: str, system_prompt: str) -> dict:
    """Build backward_info for output with no gradient (stage B: loss -> response)."""
    return {
        "response_desc": response_like.get_role_description(),
        "response_value": response_like.get_value(),
        "prompt": prompt,
        "system_prompt": system_prompt,
        "variable_desc": target.get_role_description(),
        "variable_short": target.get_short_value(),
    }


def _chain_backward_info(response_like: Variable, target: Variable, prompt: str, system_prompt: str) -> dict:
    """Build backward_info for output with gradients (stage C: response -> system_prompt)."""
    return {
        "response_desc": response_like.get_role_description(),
        "response_value": response_like.get_value(),
        "response_gradient": response_like.get_gradient_text(),
        "prompt": prompt,
        "system_prompt": system_prompt,
        "variable_desc": target.get_role_description(),
        "variable_short": target.get_short_value(),
    }

# ----------------------------------------------------------------------------
# Hierarchical reduction: split into chunks, summarize, then summarize again.
# ----------------------------------------------------------------------------
def _estimate_tokens(text: str) -> int:
    """Estimate tokens conservatively at about 3.5 characters per token."""
    return int(len(text) / 3.5) + 1

def _make_chunks(grad_list: List[Variable], max_input_tokens: int, chunk_size: int):
    """Group gradients into chunks that respect both token and item limits."""
    chunks = []
    i = 0
    n = len(grad_list)
    while i < n:
        chunk = []
        tok = 0
        while i < n and len(chunk) < chunk_size:
            g = grad_list[i]
            g_tok = _estimate_tokens(g.get_value())
            # Start a new chunk if adding to this nonempty one exceeds a limit.
            if chunk and (tok + g_tok > max_input_tokens):
                break
            chunk.append(g)
            tok += g_tok
            i += 1
        chunks.append(chunk)
    return chunks


def _hierarchical_reduce(
    gradients,
    backward_engine,
    max_input_tokens: int = 24000,
    chunk_size: int = 8,
    use_batch: bool = True,
    reduce_system_prompt: str = REDUCE_MEAN_SYSTEM_PROMPT,
) -> Variable:
    """
    Summarize gradients hierarchically into one Variable.
    - Split gradients into chunks to fit within the context window.
    - If multiple summaries remain, summarize them again (tree reduction).
    - When use_batch=True and backward_engine supports batch_generate, send
      the chunk summaries for each stage in one batch.
    - Both batch and sequential summarization use reduce_system_prompt.
    """
    grad_list = list(gradients)
    if len(grad_list) <= 1:
        return grad_list[0] if grad_list else None

    can_batch = use_batch and hasattr(backward_engine, "batch_generate")

    while len(grad_list) > 1:
        chunks = _make_chunks(grad_list, max_input_tokens, chunk_size)

        # Stop if every chunk has one item and cannot be reduced further.
        if all(len(c) == 1 for c in chunks):
            break

        multi = [c for c in chunks if len(c) > 1]   # Summarize these chunks.
        singles = [c[0] for c in chunks if len(c) == 1]  # Carry these forward unchanged.

        if can_batch:
            prompts = [construct_reduce_prompt(set(c)) for c in multi]
            reduced_texts = backward_engine.batch_generate(
                prompts, system_prompt=reduce_system_prompt
            )
            reduced_vars = [
                Variable(t, role_description="reduced feedback to the variable")
                for t in reduced_texts
            ]
        else:
            reduced_vars = []
            for c in multi:
                text = backward_engine(
                    construct_reduce_prompt(set(c)),
                    system_prompt=reduce_system_prompt,
                )
                reduced_vars.append(
                    Variable(text, role_description="reduced feedback to the variable")
                )

        next_level = reduced_vars + singles

        # Stop if the count does not shrink to avoid looping indefinitely.
        if len(next_level) >= len(grad_list):
            grad_list = next_level
            break
        grad_list = next_level

    return grad_list[0]

def run_batch_backward(
    losses: List[Variable],
    responses: List[Variable],
    system_prompt: Variable,
    backward_engine,
    reduce_gradients: bool = True,
    max_input_tokens: int = 24000,
    chunk_size: int = 8,
    stage_timer: Optional[StageTimer] = None,
    reduce_system_prompt: str = REDUCE_MEAN_SYSTEM_PROMPT,
) -> bool:
    """
    Run the two-stage batched backward pass and hierarchical reduction.
    :param stage_timer: Optional. Wraps stages B and C, and reduction if needed,
        in ``with stage_timer(stage_name):``.
    :param reduce_system_prompt: System prompt for hierarchical reduction
        (default: REDUCE_MEAN_SYSTEM_PROMPT).
    :return: True if batching ran, or False if backward_engine lacks batch_generate.
    """
    if not hasattr(backward_engine, "batch_generate"):
        return False

    # ---------- Stage B: loss_i -> response_i (base path) ----------
    with _stage(stage_timer, STAGE_BACKWARD_RESPONSE):
        b_prompts, b_targets, b_infos = [], [], []
        for loss, response in zip(losses, responses):
            kwargs = loss.get_grad_fn().kwargs
            info = _base_backward_info(loss, response, kwargs["prompt"], kwargs["system_prompt"])
            b_prompts.append(LLMCall._construct_llm_base_backward_prompt(info))
            b_targets.append(response)
            b_infos.append(info)

        b_grads = backward_engine.batch_generate(b_prompts, system_prompt=BACKWARD_SYSTEM_PROMPT)
        for response, grad, info in zip(b_targets, b_grads, b_infos):
            _register_gradient(response, grad, info)

    # ---------- Stage C: response_i -> system_prompt (chain path) ----------
    with _stage(stage_timer, STAGE_BACKWARD_PROMPT):
        c_prompts, c_infos = [], []
        for response in responses:
            kwargs = response.get_grad_fn().kwargs
            info = _chain_backward_info(response, system_prompt, kwargs["prompt"], kwargs["system_prompt"])
            c_prompts.append(LLMCall._construct_llm_chain_backward_prompt(info))
            c_infos.append(info)

        c_grads = backward_engine.batch_generate(c_prompts, system_prompt=BACKWARD_SYSTEM_PROMPT)
        for grad, info in zip(c_grads, c_infos):
            _register_gradient(system_prompt, grad, info)

    # ---------- Hierarchical reduction: combine gradients to fit the context window ----------
    if reduce_gradients and len(system_prompt.gradients) > 1:
        with _stage(stage_timer, STAGE_REDUCE):
            reduced = _hierarchical_reduce(
                system_prompt.gradients,
                backward_engine,
                max_input_tokens=max_input_tokens,
                chunk_size=chunk_size,
                reduce_system_prompt=reduce_system_prompt,
            )
        if reduced is not None:
            system_prompt.gradients = {reduced}

    return True

def run_batch_backward_proposal(
    losses: List[Variable],
    responses: List[Variable],
    system_prompt: Variable,
    backward_engine,
    reduce_gradients: bool = True,
    max_input_tokens: int = 24000,
    chunk_size: int = 8,
    stage_timer: Optional[StageTimer] = None,
    reduce_system_prompt: str = REDUCE_MEAN_SYSTEM_PROMPT_PROPOSAL,
    gradient_transform: Optional[GradientTransform] = None,
) -> bool:
    """
    Run the two-stage batched backward pass and hierarchical reduction for Smooth-TextGrad.

    Unlike run_batch_backward, this uses BACKWARD_SYSTEM_PROMPT_PROPOSAL to ask for a
    leading severity tag ([MAJOR], [MINOR], or [INSIGNIFICANT]) on stage B and C
    gradients, defaults to REDUCE_MEAN_SYSTEM_PROMPT_PROPOSAL for reduction, and can
    transform gradients before registration.

    :param reduce_gradients: If True (default), summarize the gradients registered
        on system_prompt into one. If False, keep the individual gradients.
    :param stage_timer: Optional. Wraps stages B and C, and reduction if needed,
        in ``with stage_timer(stage_name):``.
    :param reduce_system_prompt: System prompt for hierarchical reduction
        (default: REDUCE_MEAN_SYSTEM_PROMPT_PROPOSAL).
    :param gradient_transform: Optional. None leaves the text unchanged.
        Register the result of ``gradient_transform(STAGE_BACKWARD_RESPONSE, i, text)``
        on response_i as the stage B gradient; the stage C prompt uses this updated text.
        Register the result of ``gradient_transform(STAGE_BACKWARD_PROMPT, i, text)``
        on system_prompt as the stage C gradient; reduction uses this updated text.
    :return: True if batching ran, or False if backward_engine lacks batch_generate.
    """
    if not hasattr(backward_engine, "batch_generate"):
        return False

    # ---------- Stage B: loss_i -> response_i (base path) ----------
    with _stage(stage_timer, STAGE_BACKWARD_RESPONSE):
        b_prompts, b_targets, b_infos = [], [], []
        for loss, response in zip(losses, responses):
            kwargs = loss.get_grad_fn().kwargs
            info = _base_backward_info(
                loss,
                response,
                kwargs["prompt"],
                kwargs["system_prompt"],
            )
            b_prompts.append(LLMCall._construct_llm_base_backward_prompt(info))
            b_targets.append(response)
            b_infos.append(info)

        b_grads = backward_engine.batch_generate(
            b_prompts,
            system_prompt=BACKWARD_SYSTEM_PROMPT_PROPOSAL,
        )
        if gradient_transform is not None:
            b_grads = [gradient_transform(STAGE_BACKWARD_RESPONSE, index, grad) for index, grad in enumerate(b_grads)]
        for response, grad, info in zip(b_targets, b_grads, b_infos):
            _register_gradient(response, grad, info)

    # ---------- Stage C: response_i -> system_prompt (chain path) ----------
    with _stage(stage_timer, STAGE_BACKWARD_PROMPT):
        c_prompts, c_infos = [], []
        for response in responses:
            kwargs = response.get_grad_fn().kwargs
            info = _chain_backward_info(
                response,
                system_prompt,
                kwargs["prompt"],
                kwargs["system_prompt"],
            )
            c_prompts.append(LLMCall._construct_llm_chain_backward_prompt(info))
            c_infos.append(info)

        c_grads = backward_engine.batch_generate(
            c_prompts,
            system_prompt=BACKWARD_SYSTEM_PROMPT_PROPOSAL,
        )
        if gradient_transform is not None:
            c_grads = [gradient_transform(STAGE_BACKWARD_PROMPT, index, grad) for index, grad in enumerate(c_grads)]
        for grad, info in zip(c_grads, c_infos):
            _register_gradient(system_prompt, grad, info)

    # ---------- Hierarchical reduction: combine gradients to fit the context window ----------
    if reduce_gradients and len(system_prompt.gradients) > 1:
        with _stage(stage_timer, STAGE_REDUCE):
            reduced = _hierarchical_reduce(
                system_prompt.gradients,
                backward_engine,
                max_input_tokens=max_input_tokens,
                chunk_size=chunk_size,
                reduce_system_prompt=reduce_system_prompt,
            )
        if reduced is not None:
            system_prompt.gradients = {reduced}

    return True