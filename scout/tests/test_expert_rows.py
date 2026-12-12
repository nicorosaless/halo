"""Rows with the expert's completion (scout.train.expert_rows): its text is the chat template's, parses back to the
same calls and counts as canonical; near ties are dropped; the expert column points at the expert. Needs the
Qwen3.5 tokenizer (no token); skips without it."""

import json

import pytest

from scout import episode as E
from scout.train import expert as X
from scout.train import expert_rows as XR
from scout.train import turn_coverage as TC

TASK = {
    "id": "t-1",
    "repo": "o/r",
    "base_commit": "0" * 40,
    "issue_text": "Calling `frobnicate` crashes.",
    "gold": [{"path": "src/core.py", "ranges": [[3, 4]]}],
}


@pytest.fixture(scope="module")
def adapter():
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    from scout.chat.qwen import QwenAdapter

    try:
        return QwenAdapter(tokenizer=AutoTokenizer.from_pretrained(QwenAdapter.default_model))
    except Exception as e:  # offline without a cached tokenizer
        pytest.skip(f"tokenizer unavailable: {type(e).__name__}")


def test_rank_and_dense():
    assert XR._rank([0.2, 0.9, 0.9, 0.1], 1) == 1
    assert XR._rank([0.2, 0.9, 0.9, 0.1], 0) == 3
    assert XR.dense({"surfaced_share": 0.5, "read_share": 0.25}) == pytest.approx(0.375)


def test_an_expert_turn_renders_parses_back_and_is_canonical(adapter, tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "core.py").write_text("a = 1\n\ndef frobnicate(x):\n    return x + 1\n")
    st = E.new_state(TASK, E.EpisodeConfig(), root=tmp_path)
    prompt = st["messages"]
    tools = E.tool_specs_for(st["config"])
    msg = X.turn_message(
        [
            {"name": "grep", "args": {"pattern": "frobnicate"}},
            {"name": "grep", "args": {"pattern": X.DEF_PATTERN.format(name="frobnicate")}},
            {"name": "read", "args": {"path": "src/core.py", "start": 1, "end": 61}},
        ]
    )
    raw, parsed, issues = XR.expert_text(adapter, prompt, msg, tools)
    assert issues == [] and XR._same_calls(parsed, msg)
    assert raw.endswith("<|im_end|>") and "<function=grep>" in raw
    model = {"role": "assistant", "content": "", "tool_calls": [msg["tool_calls"][0]]}
    mraw, mparsed, _ = XR.expert_text(adapter, prompt, model, tools)
    items = [
        (mparsed, 0.1, {"text": mraw, "finish_reason": "stop"}, False, {"final": 0.3, "coverage": [0.0, 0.2]}),
        (parsed, 0.9, {"text": raw, "finish_reason": "stop"}, True, {"final": None, "coverage": [1.0, 0.8]}),
    ]
    row, why, idx = XR._row(adapter, prompt, items, tools, {"task_id": "t-1", "turn": 1}, 0.05)
    assert why == "ok" and idx == 1 and row["canonical"] == [True, True]
    assert row["expert"] == 1 and row["rewards_final"] == [0.3, None]
    shaped = adapter.template_input(adapter.template_messages(row["completions"][1]))
    assert json.loads(json.dumps(shaped))[0]["tool_calls"][0]["function"]["arguments"]["patterns"][1].startswith("(?:def")
    items[1] = (parsed, 0.12, *items[1][2:])
    assert XR._row(adapter, prompt, items, tools, {"task_id": "t-1", "turn": 1}, 0.05)[1] == "near_tie"


def test_an_expert_final_renders_as_the_answer_text(adapter, tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "core.py").write_text("a = 1\n\ndef frobnicate(x):\n    return x + 1\n")
    st = E.new_state(TASK, E.EpisodeConfig(), root=tmp_path)
    TC._step(st, tmp_path, X.turn_message([{"name": "read", "args": {"path": "src/core.py", "start": 1, "end": 4}}]))
    answer = X.oracle_answer(TASK["gold"], st["tool_calls"])
    assert answer == "src/core.py:3-4"
    from scout.train import sample_finals as SF

    prompt = SF.final_prompt(st)
    tools = adapter.final_tools(E.tool_specs_for(st["config"]))
    raw, parsed, issues = XR.expert_text(adapter, prompt, {"role": "assistant", "content": answer}, tools, final=True)
    assert issues == [] and parsed["content"] == answer and raw == answer + "<|im_end|>"
