"""Offline tests of ``stable_textgrad.optimize_prompt`` (no LLM / network access needed).

Run with::

    python -m pytest stable_textgrad/tests/test_optimize_prompt.py   (from the NAACL-27 directory)
"""

import os

os.environ.setdefault("TEXTGRAD_DISABLE_LOGGING", "1")

import pytest

from stable_textgrad import optimize_prompt
from stable_textgrad.autograd.llm_backward_prompts import BACKWARD_SYSTEM_PROMPT_PROPOSAL
from stable_textgrad.engine.base import EngineLM

START, END = "<IMPROVED_VARIABLE>", "</IMPROVED_VARIABLE>"
DATA = [(f"input {i}", f"reference {i}") for i in range(5)]


class FakeEngine(EngineLM):
    """Rewrites the prompt to ``prompt v<N>`` on every optimizer call; any other call gets a critique."""

    model_string = "fake"

    def __init__(self):
        self.calls = []  # (system_prompt, prompt)
        self.updates = 0

    def generate(self, prompt, system_prompt=None, **kwargs):
        self.calls.append((system_prompt, prompt))
        if system_prompt and START in system_prompt:
            self.updates += 1
            return f"{START}prompt v{self.updates}{END}"
        return "[MAJOR] the output misses the key point"

    def __call__(self, prompt, **kwargs):
        return self.generate(prompt, **kwargs)


class FakeBatchEngine(FakeEngine):
    def __init__(self):
        super().__init__()
        self.batch_calls = 0

    def batch_generate(self, prompts, system_prompt=None, **kwargs):
        self.batch_calls += 1
        return [self.generate(prompt, system_prompt=system_prompt) for prompt in prompts]


@pytest.mark.parametrize("engine_cls", [FakeBatchEngine, FakeEngine])
def test_one_update_per_minibatch_with_severity_feedback(engine_cls):
    engine = engine_cls()
    steps = []

    result = optimize_prompt("p0", DATA, engine, batch_size=2, seed=0, on_step=lambda *step: steps.append(step))

    # 5 examples in minibatches of 2 -> 3 steps, each continuing from the previous prompt.
    assert steps == [(1, "prompt v1"), (2, "prompt v2"), (3, "prompt v3")]
    assert result == "prompt v3"
    task_prompts = [system for system, prompt in engine.calls if prompt.startswith("input ")]
    assert task_prompts == ["p0", "p0", "prompt v1", "prompt v1", "prompt v2"]
    assert any(system == BACKWARD_SYSTEM_PROMPT_PROPOSAL for system, _ in engine.calls)
    if isinstance(engine, FakeBatchEngine):
        assert engine.batch_calls > 0


def test_max_steps_counts_steps_across_epochs():
    engine = FakeBatchEngine()

    result = optimize_prompt("p0", DATA[:4], engine, batch_size=2, epochs=3, max_steps=3)

    assert (result, engine.updates) == ("prompt v3", 3)


@pytest.mark.parametrize("kwargs", [
    {"train_data": []},
    {"train_data": [("only input",)]},
    {"initial_prompt": " "},
    {"batch_size": 0},
    {"max_steps": 0},
    {"input_role": "text (e.g. notes)"},
    {"reference_role": "input text"},
    {"temperature": 0.5},
])
def test_invalid_arguments_raise(kwargs):
    args = {"initial_prompt": "p0", "train_data": DATA, "engine": FakeBatchEngine(), **kwargs}

    with pytest.raises(ValueError):
        optimize_prompt(**args)
