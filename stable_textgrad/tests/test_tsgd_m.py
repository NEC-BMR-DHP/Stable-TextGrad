"""Offline unit tests of TSGD-M (no LLM / network access needed).

Run with::

    python -m pytest stable_textgrad/tests/test_tsgd_m.py   (from the NAACL-27 directory)
"""

import json
import os
import threading
import types

os.environ.setdefault("TEXTGRAD_DISABLE_LOGGING", "1")

import numpy as np
import pytest

from textgrad import Variable
from stable_textgrad.cache_utils import bypass_cache, is_cache_bypassed
from stable_textgrad.engine.base import CachedEngine, EngineLM
from stable_textgrad.optimizer import TextualGradientDescentwithMomentum
from stable_textgrad.optimizer.tsgd_m import PromptPool, TSGDMOptimizer, gumbel_top_k, short_value, to_builtin

START, END = "<IMPROVED_VARIABLE>", "</IMPROVED_VARIABLE>"


def wrap(text):
    return f"{START}{text}{END}"


# --------------------------------------------------------------------------- #
# Test doubles
# --------------------------------------------------------------------------- #
class ScriptedEngine(EngineLM):
    """Returns the queued replies and records every ``(prompt, system_prompt)``."""

    model_string = "scripted"
    default_temperature = 0.5  # keeps TSGDMOptimizer from warning about temperature 0

    def __init__(self, replies=()):
        self.replies = list(replies)
        self.calls = []

    def generate(self, prompt, system_prompt=None, **kwargs):
        self.calls.append((prompt, system_prompt))
        return self.replies.pop(0) if self.replies else wrap("fallback")

    def __call__(self, prompt, system_prompt=None, **kwargs):
        return self.generate(prompt, system_prompt=system_prompt)


class BlockEngine(ScriptedEngine):
    """Engine that can continue a partial assistant message (queued ``(text, finish_reason)``)."""

    def __init__(self, pieces):
        super().__init__()
        self.pieces = list(pieces)
        self.block_calls = []

    def continue_generate(self, prompt, assistant_prefix, system_prompt=None, max_tokens=50, **kwargs):
        self.block_calls.append({"prompt": prompt, "prefix": assistant_prefix, "max_tokens": max_tokens})
        return self.pieces.pop(0)


def make_optimizer(engine, score_of, *, text="p0", **kwargs):
    """Optimizer whose validation "minibatch" is just a running counter (an opaque token)."""
    variable = Variable(text, requires_grad=True, role_description="system prompt")
    seen = []  # the minibatch token of every score_fn call
    counter = iter(range(10_000))

    def sample_minibatch():
        return next(counter)

    def score_fn(prompts, minibatch):
        seen.append(minibatch)
        return [score_of(prompt) for prompt in prompts]

    kwargs.setdefault("seed", 0)
    optimizer = TSGDMOptimizer(
        [variable], engine=engine, sample_minibatch=sample_minibatch, score_fn=score_fn, **kwargs
    )
    return variable, optimizer, seen


def give_gradient(variable, text):
    variable.gradients.add(Variable(text, role_description="feedback"))


# --------------------------------------------------------------------------- #
# Gumbel-Top-K
# --------------------------------------------------------------------------- #
def test_gumbel_top_k_samples_without_replacement_from_the_softmax():
    rng = np.random.default_rng(0)
    logits = np.array([0.0, 1.0, 2.0])
    probs = np.exp(logits) / np.exp(logits).sum()
    n = 20000
    first = np.zeros(3)
    pairs = {}
    for _ in range(n):
        top2 = gumbel_top_k(logits, 2, rng)
        assert len(set(top2)) == 2
        first[top2[0]] += 1
        pairs[tuple(top2)] = pairs.get(tuple(top2), 0) + 1

    assert np.allclose(first / n, probs, atol=0.02)
    # P(1st = 2, 2nd = 1) = p2 * p1 / (1 - p2) for sampling without replacement
    expected = probs[2] * probs[1] / (1 - probs[2])
    assert abs(pairs.get((2, 1), 0) / n - expected) < 0.02


def test_gumbel_top_k_beta_extremes():
    rng = np.random.default_rng(1)
    assert gumbel_top_k([0.1, 0.9, 0.5], 2, rng, beta=float("inf")) == [1, 2]

    counts = np.zeros(3)
    for _ in range(6000):  # beta = 0 -> uniform, whatever the logits are
        counts[gumbel_top_k([0.0, 5.0, 100.0], 1, rng, beta=0.0)[0]] += 1
    assert np.allclose(counts / 6000, 1 / 3, atol=0.05)


def test_gumbel_top_k_clips_k_and_handles_empty_input():
    rng = np.random.default_rng(2)
    assert gumbel_top_k([], 3, rng) == []
    chosen = gumbel_top_k([1.0, 2.0], 5, rng)
    assert sorted(chosen) == [0, 1]
    chosen, perturbed = gumbel_top_k([1.0, 2.0], 1, rng, return_perturbed=True)
    assert len(chosen) == 1 and len(perturbed) == 2


# --------------------------------------------------------------------------- #
# Pool
# --------------------------------------------------------------------------- #
def test_pool_deduplicates_and_tracks_the_running_mean():
    pool = PromptPool()
    a, is_new = pool.add("a", step=0)
    assert is_new and a.pid == 0
    again, is_new = pool.add("a", parent_id=5, step=3)
    assert again is a and not is_new and a.parent_id is None
    assert pool.estimate(a.pid) is None and pool.eligible() == []

    pool.record_score(a.pid, 0.2, 0)
    pool.record_score(a.pid, 0.6, 1)
    assert pool.estimate(a.pid) == pytest.approx(0.4)
    assert pool.eligible() == [a]

    single = PromptPool(estimator="single")
    s, _ = single.add("s")
    single.record_score(s.pid, 0.2, 0)
    single.record_score(s.pid, 0.6, 1)
    assert single.estimate(s.pid) == pytest.approx(0.6)

    with pytest.raises(ValueError):
        PromptPool(estimator="nope")


def test_pool_select_final_modes():
    pool = PromptPool()
    for text in ("p0", "p1", "p2"):
        pool.add(text)
    pool.record_score(0, 0.5, 0)
    pool.record_score(1, 0.9, 1)
    pool.record_score(2, 0.7, 2)
    pool.get(0).full_val_score = 0.8
    pool.get(2).full_val_score = 0.6

    assert pool.select_final("full_val").pid == 0  # best of the fully validated prompts
    assert pool.select_final("running_mean").pid == 1
    assert pool.select_final("last").pid == 2
    assert pool.select_final("last", current_pid=1).pid == 1

    pool.get(2).full_val_score = 0.8  # tie on the full validation set -> higher running mean wins
    assert pool.select_final("full_val").pid == 2

    pool.get(0).full_val_score = None  # nothing validated -> falls back to the running mean
    pool.get(2).full_val_score = None
    assert pool.select_final("full_val").pid == 1

    with pytest.raises(ValueError):
        pool.select_final("bogus")


def test_pool_to_list_is_json_serialisable():
    pool = PromptPool()
    record, _ = pool.add("p0")
    pool.record_score(record.pid, np.float64(0.5), np.int64(3))
    record.full_val_score = np.float64(0.25)
    rows = json.loads(json.dumps(pool.to_list()))
    assert rows[0]["scores"] == [0.5] and rows[0]["score_steps"] == [3] and rows[0]["text"] == "p0"


@pytest.mark.parametrize("n_words", [0, 1, 5, 20, 21, 60])
def test_short_value_matches_variable_get_short_value(n_words):
    text = " ".join(f"w{i}" for i in range(n_words))
    assert short_value(text) == Variable(text, role_description="x", requires_grad=False).get_short_value()


def test_to_builtin_makes_numpy_json_safe():
    data = {"a": np.int64(3), "b": np.float64(0.5), "c": [np.float32(1.5), float("nan")], "d": np.array([1, 2])}
    out = to_builtin(data)
    json.dumps(out)
    assert out["a"] == 3 and out["c"][1] is None and out["d"] == [1, 2]


# --------------------------------------------------------------------------- #
# Promptwise generation
# --------------------------------------------------------------------------- #
def test_first_step_is_a_plain_tgd_update():
    engine = ScriptedEngine([wrap("child one")])
    variable, optimizer, seen = make_optimizer(engine, lambda p: 0.5)
    give_gradient(variable, "grad-p0")

    info = optimizer.step()

    assert variable.get_value() == "child one"
    assert len(engine.calls) == 1
    prompt, system_prompt = engine.calls[0]
    assert "grad-p0" in prompt and "system prompt" in prompt
    assert START in system_prompt
    assert info["child"] == {"pid": 1, "is_new": True, "parent_pid": 0,
                             "identical_to_current": False, "chars": len("child one")}
    assert [row["pid"] for row in info["shortlist"]] == [0]
    assert len(seen) == 1  # only pi_0 had to be scored


def test_parent_is_the_best_fresh_score_among_the_shortlist():
    scores = {"p0": 0.6, "c1": 0.4}
    engine = ScriptedEngine([wrap("c1"), wrap("c2")])
    variable, optimizer, _ = make_optimizer(engine, lambda p: scores.get(p, 0.0), momentum_k=5)

    give_gradient(variable, "grad-p0")
    optimizer.step()  # p0 -> c1
    assert variable.get_value() == "c1"

    optimizer.zero_grad()
    give_gradient(variable, "grad-c1")
    info = optimizer.step()  # c1 is current (0.4) but the older p0 (0.6) is shortlisted as well

    assert info["parent_pid"] == 0
    prompt = engine.calls[-1][0]
    assert "grad-p0" in prompt and "grad-c1" not in prompt  # the *stored* gradient of the old prompt
    assert variable.get_value() == "c2"
    assert optimizer.pool.get(0).times_selected == 2


def test_all_evaluations_of_one_iteration_share_one_minibatch():
    engine = ScriptedEngine([wrap("c1"), wrap("c2")])
    variable, optimizer, seen = make_optimizer(engine, lambda p: 0.5)
    give_gradient(variable, "g0")
    optimizer.step()
    optimizer.zero_grad()
    give_gradient(variable, "g1")
    optimizer.step()
    # iteration 0: pi_0; iteration 1: pi_1 first and then the rest of the shortlist -- same token
    assert seen == [0, 1, 1]


def test_the_current_prompt_is_scored_once_per_iteration():
    engine = ScriptedEngine([wrap("c1"), wrap("c2")])
    variable, optimizer, _ = make_optimizer(engine, lambda p: 0.5)
    give_gradient(variable, "g0")
    optimizer.step()
    optimizer.zero_grad()
    give_gradient(variable, "g1")
    optimizer.step()
    assert optimizer.pool.get(0).n_evals == 2  # iteration 0 (current) + iteration 1 (shortlisted)
    assert optimizer.pool.get(1).n_evals == 1  # iteration 1 only, although it is shortlisted, too


def test_unparsable_reply_keeps_the_parent_and_is_reported():
    engine = ScriptedEngine(["no tags here"] * 3)
    variable, optimizer, _ = make_optimizer(engine, lambda p: 0.5, max_parse_retries=2)
    give_gradient(variable, "g")

    info = optimizer.step()

    assert len(engine.calls) == 3  # first attempt + 2 retries
    assert info["fallback"] is True
    assert variable.get_value() == "p0"
    assert info["candidates"][0]["parse_failed"] is True
    assert info["child"]["is_new"] is False and info["child"]["identical_to_current"] is True


def test_a_regenerated_prompt_is_not_added_twice():
    engine = ScriptedEngine([wrap("same"), wrap("same")])
    variable, optimizer, _ = make_optimizer(engine, lambda p: 0.5)
    give_gradient(variable, "g0")
    optimizer.step()
    optimizer.zero_grad()
    give_gradient(variable, "g1")
    info = optimizer.step()
    assert len(optimizer.pool) == 2
    assert info["child"]["is_new"] is False and info["child"]["identical_to_current"] is True


def test_num_candidates_keeps_the_best_scoring_child():
    scores = {"p0": 0.5, "weak": 0.1, "strong": 0.9}
    engine = ScriptedEngine([wrap("weak"), wrap("strong")])
    variable, optimizer, seen = make_optimizer(engine, lambda p: scores.get(p, 0.0), num_candidates=2)
    give_gradient(variable, "g")

    info = optimizer.step()

    assert variable.get_value() == "strong"
    assert info["candidate_scores"] == [0.1, 0.9]
    assert seen == [0, 0]  # pi_0, then both candidates on the very same minibatch


def test_argmax_selection_shortlists_only_the_best_running_mean():
    scores = {"p0": 0.9, "c1": 0.2}
    engine = ScriptedEngine([wrap("c1"), wrap("c2")])
    variable, optimizer, _ = make_optimizer(engine, lambda p: scores.get(p, 0.0), selection="argmax")
    give_gradient(variable, "g0")
    optimizer.step()
    optimizer.zero_grad()
    give_gradient(variable, "g1")
    info = optimizer.step()
    assert [row["pid"] for row in info["shortlist"]] == [0]  # p0 (0.9), although c1 is the current prompt
    assert info["parent_pid"] == 0


def test_gumbel_max_exploit_picks_a_shortlisted_prompt():
    engine = ScriptedEngine([wrap("c1"), wrap("c2")])
    variable, optimizer, _ = make_optimizer(engine, lambda p: 0.5, exploit="gumbel_max")
    give_gradient(variable, "g0")
    optimizer.step()
    optimizer.zero_grad()
    give_gradient(variable, "g1")
    info = optimizer.step()
    assert info["parent_pid"] in [row["pid"] for row in info["shortlist"]]


def test_gradient_context_is_stored_with_the_prompt():
    engine = ScriptedEngine([wrap("c1")])
    variable, optimizer, _ = make_optimizer(engine, lambda p: 0.5)
    gradient = Variable("feedback-text", role_description="feedback")
    variable.gradients.add(gradient)
    variable.gradients_context[gradient] = {
        "context": "the-conversation", "response_desc": "a response", "variable_desc": "a prompt",
    }
    optimizer.step()
    stored = optimizer.pool.get(0).gradient_text
    assert "the-conversation" in stored and "feedback-text" in stored


def test_zero_grad_clears_gradients_and_contexts():
    variable, optimizer, _ = make_optimizer(ScriptedEngine(), lambda p: 0.5)
    gradient = Variable("g", role_description="feedback")
    variable.gradients.add(gradient)
    variable.gradients_context[gradient] = {"context": "c", "response_desc": "r", "variable_desc": "v"}
    optimizer.zero_grad()
    assert variable.gradients == set() and len(variable.gradients_context) == 0
    assert variable.gradients_context["anything"] is None  # still a defaultdict(lambda: None)


def test_constructor_validation_and_temperature_warning():
    variable = Variable("p", requires_grad=True, role_description="prompt")
    other = Variable("q", requires_grad=True, role_description="prompt")

    def build(parameters, **kwargs):
        return TSGDMOptimizer(parameters, engine=ScriptedEngine(), sample_minibatch=lambda: 0,
                              score_fn=lambda prompts, mb: [0.0] * len(prompts), **kwargs)

    with pytest.raises(ValueError):
        build([variable, other])
    with pytest.raises(ValueError):
        build([variable], selection="nope")
    with pytest.raises(ValueError):
        build([variable], momentum_k=0)

    cold = ScriptedEngine()
    cold.default_temperature = 0
    with pytest.warns(RuntimeWarning):
        TSGDMOptimizer([variable], engine=cold, sample_minibatch=lambda: 0, score_fn=lambda p, m: [0.0] * len(p))


# --------------------------------------------------------------------------- #
# Blockwise generation
# --------------------------------------------------------------------------- #
def test_blockwise_needs_an_engine_that_can_continue():
    with pytest.raises(NotImplementedError):
        make_optimizer(ScriptedEngine(), lambda p: 0.5, generation="blockwise")


def test_blockwise_generation_strips_the_prefix_and_stops_at_the_end_tag():
    engine = BlockEngine([("Be ", "length"), (" concise", "length"), (" and kind" + END, "stop")])
    variable, optimizer, _ = make_optimizer(
        engine, lambda p: 0.5, generation="blockwise", block_size=10, max_gen_tokens=100
    )
    give_gradient(variable, "g0")

    info = optimizer.step()

    assert variable.get_value() == "Be concise and kind"
    assert engine.calls == []  # blockwise never uses the one-shot update
    assert [call["prefix"] for call in engine.block_calls] == [START, START + "Be", START + "Be concise"]
    assert all(call["max_tokens"] == 10 for call in engine.block_calls)
    candidate = info["candidates"][0]
    assert candidate["n_blocks"] == 3 and candidate["finish_reason"] == "stop"
    assert candidate["block_sources"] == [0, 0, 0] and info["parent_pid"] == 0


def test_blockwise_sources_come_from_the_shortlist():
    engine = BlockEngine([("first" + END, "stop"), ("x", "length"), ("y", "length"), ("z" + END, "stop")])
    variable, optimizer, _ = make_optimizer(
        engine, lambda p: 0.5, generation="blockwise", block_size=10, max_gen_tokens=100, momentum_k=5
    )
    give_gradient(variable, "grad-p0")
    optimizer.step()  # -> "first"
    optimizer.zero_grad()
    give_gradient(variable, "grad-first")

    info = optimizer.step()

    assert variable.get_value() == "xyz"
    sources = info["candidates"][0]["block_sources"]
    assert len(sources) == 3 and set(sources) <= {0, 1}
    gradient_of = {0: "grad-p0", 1: "grad-first"}
    for pid, call in zip(sources, engine.block_calls[1:]):  # the first call belongs to step 0
        assert gradient_of[pid] in call["prompt"]  # each block was written from its own (prompt, gradient)
    assert info["parent_pid"] in sources


def test_blockwise_hitting_the_budget_without_end_tag_still_returns_the_text():
    engine = BlockEngine([("abc", "length"), ("def", "length")])
    variable, optimizer, _ = make_optimizer(
        engine, lambda p: 0.5, generation="blockwise", block_size=10, max_gen_tokens=20
    )
    give_gradient(variable, "g")
    info = optimizer.step()
    assert variable.get_value() == "abcdef"
    assert info["candidates"][0]["finish_reason"] == "length" and info["candidates"][0]["n_blocks"] == 2


# --------------------------------------------------------------------------- #
# Cache bypass
# --------------------------------------------------------------------------- #
class CountingCachedEngine(EngineLM, CachedEngine):
    """A cached engine that answers ``child-<n>`` where ``n`` counts the *real* generations."""

    model_string = "counting"
    default_temperature = 0.5

    def __init__(self, cache_path):
        super().__init__(cache_path=cache_path)
        self.real_calls = 0

    def generate(self, prompt, system_prompt=None, **kwargs):
        hit = self._check_cache(prompt)
        if hit is not None:
            return hit
        self.real_calls += 1
        reply = wrap(f"child-{self.real_calls}")
        self._save_cache(prompt, reply)
        return reply

    def __call__(self, prompt, system_prompt=None, **kwargs):
        return self.generate(prompt, system_prompt=system_prompt)


def test_bypass_cache_skips_reads_and_writes(tmp_path, monkeypatch):
    monkeypatch.delenv("TEXTGRAD_DISABLE_CACHE", raising=False)
    engine = CountingCachedEngine(str(tmp_path / "cache"))
    engine._save_cache("k", "v")
    assert engine._check_cache("k") == "v" and not is_cache_bypassed()

    with bypass_cache():
        assert is_cache_bypassed()
        assert engine._check_cache("k") is None
        engine._save_cache("k2", "v2")
        with bypass_cache():  # nesting
            assert is_cache_bypassed()
        assert is_cache_bypassed()

    assert not is_cache_bypassed()
    assert engine._check_cache("k2") is None  # nothing was written inside the block
    assert engine._check_cache("k") == "v"


def test_bypass_cache_is_thread_local():
    seen = []
    with bypass_cache():
        worker = threading.Thread(target=lambda: seen.append(is_cache_bypassed()))
        worker.start()
        worker.join()
    assert seen == [False]


def test_updates_from_the_same_parent_are_resampled_not_served_from_the_cache(tmp_path, monkeypatch):
    monkeypatch.delenv("TEXTGRAD_DISABLE_CACHE", raising=False)
    engine = CountingCachedEngine(str(tmp_path / "cache"))
    variable, optimizer, _ = make_optimizer(engine, lambda p: 0.5, num_candidates=2)
    give_gradient(variable, "g")

    info = optimizer.step()

    # both candidates were generated from the *identical* (parent, gradient) prompt
    assert engine.real_calls == 2
    assert [c["raw_output"] for c in info["candidates"]] == [wrap("child-1"), wrap("child-2")]


# --------------------------------------------------------------------------- #
# Engine: continue_generate request format
# --------------------------------------------------------------------------- #
class FakeCompletions:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        message = types.SimpleNamespace(content=" and more")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message, finish_reason="length")])


def test_continue_generate_sends_an_open_assistant_message(tmp_path, monkeypatch):
    import stable_textgrad.engine.litellm as litellm_engine

    monkeypatch.setenv("TEXTGRAD_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(litellm_engine, "LITELLM_PREFLIGHT", "off")
    monkeypatch.setattr(litellm_engine, "LITELLM_BYPASS_PROXY", False)
    engine = litellm_engine.ChatLiteLLMVLLM(model_string="m", base_url="http://127.0.0.1:9/v1", temperature=0.5)
    fake = FakeCompletions()
    engine.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=fake))

    text, finish = engine.continue_generate("user says", "prefix so far", system_prompt="sys", max_tokens=7)

    assert (text, finish) == (" and more", "length")
    kwargs = fake.kwargs
    assert kwargs["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "user says"},
        {"role": "assistant", "content": "prefix so far"},
    ]
    assert kwargs["max_tokens"] == 7 and kwargs["temperature"] == 0.5
    assert kwargs["extra_body"]["continue_final_message"] is True
    assert kwargs["extra_body"]["add_generation_prompt"] is False


def test_batch_generate_reports_the_cause_of_per_request_failures(tmp_path, monkeypatch, capsys):
    import litellm
    import stable_textgrad.engine.litellm as litellm_engine

    monkeypatch.setenv("TEXTGRAD_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(litellm_engine, "LITELLM_PREFLIGHT", "off")
    monkeypatch.setattr(litellm_engine, "LITELLM_BYPASS_PROXY", False)
    engine = litellm_engine.ChatLiteLLMVLLM(model_string="m", base_url="http://127.0.0.1:9/v1", temperature=0.5)
    ok = types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="a"))])
    timeout = TimeoutError("Request timed out.")
    monkeypatch.setattr(litellm, "batch_completion", lambda **kwargs: [ok, timeout, timeout])
    monkeypatch.setattr(engine, "generate", lambda prompt, **kwargs: f"retried {prompt}")

    assert engine.batch_generate(["p0", "p1", "p2"]) == ["a", "retried p1", "retried p2"]
    out = capsys.readouterr().out
    assert "2/3 requests failed in batch_completion (2x TimeoutError: Request timed out.)" in out
    assert litellm.suppress_debug_info is True


@pytest.mark.parametrize("server_answers", [True, False])
def test_batch_generate_aborts_without_per_prompt_retries_when_the_server_is_down(tmp_path, monkeypatch, server_answers):
    import litellm
    import stable_textgrad.engine.litellm as litellm_engine

    monkeypatch.setenv("TEXTGRAD_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(litellm_engine, "LITELLM_PREFLIGHT", "off")
    monkeypatch.setattr(litellm_engine, "LITELLM_BYPASS_PROXY", False)
    engine = litellm_engine.ChatLiteLLMVLLM(model_string="m", base_url="http://127.0.0.1:9/v1", temperature=0.5)
    refused = ConnectionError("Connection refused")
    monkeypatch.setattr(litellm, "batch_completion", lambda **kwargs: [refused, refused])
    monkeypatch.setattr(litellm_engine, "_get_models", lambda *args: (server_answers, "probe detail"))
    monkeypatch.setattr(litellm_engine, "_probe_tcp", lambda host, port: "tcp detail")
    retried = []
    monkeypatch.setattr(engine, "generate", lambda prompt, **kwargs: retried.append(prompt) or f"retried {prompt}")

    if server_answers:
        assert engine.batch_generate(["p0", "p1"]) == ["retried p0", "retried p1"]
    else:
        with pytest.raises(RuntimeError, match=r"all 2 requests failed \(2x ConnectionError: Connection refused\)"):
            engine.batch_generate(["p0", "p1"])
        assert retried == []


@pytest.mark.parametrize("base_url, hinted", [(None, True), ("http://127.0.0.1:9/v1", False)])
def test_preflight_names_an_unset_litellm_base_url_as_the_cause(tmp_path, monkeypatch, capsys, base_url, hinted):
    import stable_textgrad.engine.litellm as litellm_engine

    monkeypatch.setenv("TEXTGRAD_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("LITELLM_BASE_URL", raising=False)
    monkeypatch.setattr(litellm_engine, "LITELLM_PREFLIGHT", "warn")
    monkeypatch.setattr(litellm_engine, "LITELLM_BYPASS_PROXY", False)
    monkeypatch.setattr(litellm_engine, "_PREFLIGHT_DONE", set())
    monkeypatch.setattr(litellm_engine, "_get_models", lambda *args: (False, "no HTTP response"))
    monkeypatch.setattr(litellm_engine, "_probe_tcp", lambda host, port: "REFUSED")

    litellm_engine.ChatLiteLLMVLLM(model_string="m", base_url=base_url)

    out = capsys.readouterr().out
    assert "PREFLIGHT FAILED" in out
    assert ("LITELLM_BASE_URL is not set" in out) is hinted


@pytest.mark.parametrize("env_key, explicit_key, expected", [
    ("from-env", None, "from-env"),
    ("from-env", "explicit", "explicit"),
    (None, None, "dummy"),
])
def test_litellm_engine_api_key_falls_back_to_the_environment(tmp_path, monkeypatch, env_key, explicit_key, expected):
    import stable_textgrad.engine.litellm as litellm_engine

    monkeypatch.setenv("TEXTGRAD_CACHE_DIR", str(tmp_path))
    if env_key is None:
        monkeypatch.delenv("LITELLM_API_KEY", raising=False)
    else:
        monkeypatch.setenv("LITELLM_API_KEY", env_key)
    monkeypatch.setattr(litellm_engine, "LITELLM_PREFLIGHT", "off")
    monkeypatch.setattr(litellm_engine, "LITELLM_BYPASS_PROXY", False)

    engine = litellm_engine.ChatLiteLLMVLLM(model_string="m", base_url="http://127.0.0.1:9/v1", api_key=explicit_key)

    assert engine.api_key == expected
    assert engine.client.api_key == expected


def test_litellm_engine_cache_works_for_model_aliases_with_a_colon(tmp_path, monkeypatch):
    import stable_textgrad.engine.litellm as litellm_engine

    monkeypatch.setenv("TEXTGRAD_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(litellm_engine, "LITELLM_PREFLIGHT", "off")
    monkeypatch.setattr(litellm_engine, "LITELLM_BYPASS_PROXY", False)

    engine = litellm_engine.ChatLiteLLMVLLM(model_string="qwen3:32B", base_url="http://127.0.0.1:9/v1")
    engine._save_cache("prompt", "answer")

    assert engine._check_cache("prompt") == "answer"


@pytest.mark.parametrize("os_name, expected", [("posix", "cache_qwen3:32B.db"), ("nt", "cache_qwen3_32B.db")])
def test_safe_file_name_changes_names_on_windows_only(monkeypatch, os_name, expected):
    from stable_textgrad import cache_utils

    monkeypatch.setattr(cache_utils.os, "name", os_name)

    assert cache_utils.safe_file_name("cache_qwen3:32B.db") == expected


# --------------------------------------------------------------------------- #
# TextualGradientDescentwithMomentum (constructor / return-value fixes)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("window", [0, 2])
def test_momentum_optimizer_runs_with_and_without_a_window(window):
    engine = ScriptedEngine([wrap("new value")])
    variable = Variable("old", requires_grad=True, role_description="prompt")
    variable.gradients.add(Variable("g", role_description="feedback"))
    optimizer = TextualGradientDescentwithMomentum(engine=engine, parameters=[variable], momentum_window=window)

    optimizer.step()

    assert variable.get_value() == "new value"
    assert ("PAST_ITERATIONS" in engine.calls[0][0]) == (window > 0)

